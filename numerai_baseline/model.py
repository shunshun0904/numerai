"""Loading a trained model and predicting with it."""

import json

import lightgbm as lgb
import numpy as np

from . import config


def load(name: str) -> tuple[lgb.Booster, dict]:
    booster_path, meta_path = config.model_paths(name)
    with open(meta_path) as f:
        meta = json.load(f)
    return lgb.Booster(model_file=str(booster_path)), meta


def predict(booster: lgb.Booster, matrix: np.ndarray, chunk_rows: int = 500_000) -> np.ndarray:
    """Predict in chunks so the float copy LightGBM makes of the input stays small."""
    out = np.empty(len(matrix), dtype=np.float64)
    for start in range(0, len(matrix), chunk_rows):
        out[start : start + chunk_rows] = booster.predict(matrix[start : start + chunk_rows])
    return out
