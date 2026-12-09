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

FEATURE_SET = "medium"
# feature_country is a text column; the model uses numeric features only.
NON_NUMERIC_FEATURES = {"feature_country"}

ID_COL = "numerai_ticker"
DATE_COL = "date"

BENCHMARK_MODEL = "lgbm_jupiter_60"

# Parameters of the official example model (numerai/example-scripts, example_model.ipynb).
LGBM_PARAMS = {
    "objective": "regression",
    "learning_rate": 0.01,
    "max_depth": 5,
    "num_leaves": 2**5 - 1,
    "colsample_bytree": 0.1,
    "verbosity": -1,
}
NUM_BOOST_ROUND = 2000


def data_path(filename: str) -> Path:
    return DATA_DIR / DATA_VERSION / filename


def model_paths(name: str) -> tuple[Path, Path]:
    """Return (booster file, metadata json) for a model name."""
    return MODEL_DIR / f"{name}.txt", MODEL_DIR / f"{name}.json"
