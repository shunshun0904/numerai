"""Loading trained models (single or ensemble) and predicting with them.

A single model is models/<name>.txt (LightGBM booster) plus models/<name>.json.
An ensemble is only models/<name>.json with "members" (names of single models)
and "weights"; its prediction is the weighted mean of each member's per-date
percentile rank.
"""

import json
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from . import config, data


@dataclass
class Member:
    booster: lgb.Booster
    meta: dict
    weight: float


def load(name: str) -> list[Member]:
    """Members of a model: one for a single model, several for an ensemble."""
    booster_path, meta_path = config.model_paths(name)
    with open(meta_path) as f:
        meta = json.load(f)
    if "members" not in meta:
        return [Member(lgb.Booster(model_file=str(booster_path)), meta, 1.0)]
    members = []
    for member_name, weight in zip(meta["members"], meta["weights"], strict=True):
        (member,) = load(member_name)  # ensembles of ensembles are not supported
        members.append(Member(member.booster, member.meta, weight))
    return members


def feature_union(members: list[Member]) -> list[str]:
    """All features any member needs, in first-seen order."""
    return list(dict.fromkeys(f for m in members for f in m.meta["features"]))


def trained_on_validation(members: list[Member]) -> bool:
    return any("validation.parquet" in m.meta["trained_on"] for m in members)


def last_train_date(members: list[Member]) -> str:
    return max(m.meta["last_train_date"] for m in members)


def predict_raw(booster: lgb.Booster, matrix: data.Matrix, names: list[str], chunk_rows: int = 500_000) -> np.ndarray:
    """Predict in chunks so the float copy of the input stays small.

    `names` are the features the booster was trained on, in its order.
    """
    out = np.empty(len(matrix), dtype=np.float64)
    for start in range(0, len(matrix), chunk_rows):
        out[start : start + chunk_rows] = booster.predict(matrix.rows(slice(start, start + chunk_rows), names=names))
    return out


def predict_member(member: Member, matrix: data.Matrix, dates: pd.Series) -> np.ndarray:
    """Per-date percentile rank of one member's predictions."""
    raw = predict_raw(member.booster, matrix, member.meta["features"])
    return pd.Series(raw).groupby(dates.to_numpy()).rank(pct=True).to_numpy()


def predict(members: list[Member], matrix: data.Matrix, dates: pd.Series) -> np.ndarray:
    """Weighted mean of the members' per-date percentile ranks."""
    total = np.zeros(len(matrix), dtype=np.float64)
    for member in members:
        total += member.weight * predict_member(member, matrix, dates)
    return total / sum(m.weight for m in members)
