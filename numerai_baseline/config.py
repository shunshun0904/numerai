"""Shared settings for the baseline pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
OUTPUT_DIR = ROOT / "outputs"

DATA_VERSION = "v6.0"

# `target` is only an alias in the parquet files (currently target_jupiter_60).
# Use the explicit column so a future alias change cannot silently change the model.
TARGET = "target_jupiter_60"
TARGET_HORIZON_BDAYS = 60

FEATURE_SET = "all"
# Weekly dates overlap heavily for a 60-day target, so every second date loses little
# and keeps the all-features dataset within 16 GB of memory.
DATE_STRIDE = 2
ID_COL = "numerai_ticker"
DATE_COL = "date"

BENCHMARK_MODEL = "lgbm_jupiter_60"

# Default models: rank averages of two models trained on alternate weeks, with a small
# tilt towards two liquidity residual features (see README).
LIVE_MODEL = "live_all_fr_jupiter_60_bag_liq"         # trained on train + validation, submitted
VALIDATION_MODEL = "train_all_fr_jupiter_60_bag_liq"  # trained on train only, scored on validation

# Parameters of the official example model (numerai/example-scripts, example_model.ipynb).
LGBM_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.01,
    "max_depth": 5,
    "num_leaves": 2**5 - 1,
    "colsample_bytree": 0.1,
    "verbosity": -1,
}
NUM_BOOST_ROUND = 3000


def data_path(filename: str) -> Path:
    return DATA_DIR / DATA_VERSION / filename


def model_name(prefix: str, feature_set: str = FEATURE_SET, target: str = TARGET) -> str:
    """Name of a trained model; the prefix is "train" (train.parquet only) or "live" (all data)."""
    return f"{prefix}_{feature_set}_{target.removeprefix('target_')}"


def model_paths(name: str) -> tuple[Path, Path]:
    """Return (booster file, metadata json) for a model name."""
    return MODEL_DIR / f"{name}.txt", MODEL_DIR / f"{name}.json"
