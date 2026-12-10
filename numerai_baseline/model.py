"""Loading trained models (single or ensemble) and predicting with them.

A single model is models/<name>.txt (LightGBM booster) plus models/<name>.json.
An ensemble is only models/<name>.json with "members" (names of single models)
and "weights"; its prediction is the weighted mean of each member's per-date
percentile rank. An ensemble may also have "tilts" (feature -> weight): linear
terms added on top of the members, see `predict`.
"""

import json
from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from numerai_tools.scoring import gaussian, tie_kept_rank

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


def load_tilts(name: str) -> dict[str, float]:
    """The ensemble's tilts (feature -> weight); empty for a single model or no tilts."""
    _, meta_path = config.model_paths(name)
    with open(meta_path) as f:
        return {feature: float(weight) for feature, weight in json.load(f).get("tilts", {}).items()}


def feature_union(members: list[Member], extra: list[str] = ()) -> list[str]:
    """All features any member needs, then `extra` (e.g. tilt features), in first-seen order."""
    return list(dict.fromkeys([f for m in members for f in m.meta["features"]] + list(extra)))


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


def predict(
    members: list[Member], matrix: data.Matrix, dates: pd.Series, tilts: dict[str, float] | None = None
) -> np.ndarray:
    """Weighted mean of the members' per-date percentile ranks.

    With `tilts`, the mean rank is Gaussianized per date and each tilt adds its weight
    times the per-date z-score of its feature (a missing value counts as 0). Either
    way only the per-date order of the result matters: callers rank it again.
    """
    total = np.zeros(len(matrix), dtype=np.float64)
    for member in members:
        total += member.weight * predict_member(member, matrix, dates)
    combined = total / sum(m.weight for m in members)
    if not tilts:
        return combined
    by_date = list(pd.Series(dates.to_numpy()).groupby(dates.to_numpy()).indices.values())
    out = np.empty_like(combined)
    for rows in by_date:
        out[rows] = gaussian(tie_kept_rank(pd.DataFrame({"p": combined[rows]}))).to_numpy()[:, 0]
    for feature, weight in tilts.items():
        values = pd.Series(matrix.rows(slice(None), dtype=np.float64, names=[feature])[:, 0])
        for rows in by_date:
            day = values.iloc[rows]
            out[rows] += weight * ((day - day.mean()) / day.std()).fillna(0.0).to_numpy()
    return out
