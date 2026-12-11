"""Downloading and loading Numerai v6 data without blowing up memory."""

import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from numerapi import NumerAPI

from . import config

TRAIN_FILES = ["features.json", "train.parquet"]
VALIDATION_FILES = [
    "features.json",
    "validation.parquet",
    "validation_benchmark_models.parquet",
    "validation_neutralizer.parquet",
]
LIVE_FILES = ["live.parquet"]
# The neutralizer file that goes with each data file (same stocks and dates).
NEUTRALIZER_FILES = {
    "train.parquet": "train_neutralizer.parquet",
    "validation.parquet": "validation_neutralizer.parquet",
    "live.parquet": "live_neutralizer.parquet",
}

RESIDUAL_PREFIX = "resid_"
LIQUIDITY_FEATURES = [
    "feature_impact_cost_factor",
    "feature_adv_20d_factor",
    "feature_market_cap_factor",
]


def download(filenames: list[str], force: bool = False, retries: int = 5) -> None:
    """Download dataset files into data/<version>/, skipping files already present."""
    napi = NumerAPI()
    for filename in filenames:
        dest = config.data_path(filename)
        if dest.exists() and not force:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if force:
            dest.unlink(missing_ok=True)
        for attempt in range(1, retries + 1):
            try:
                napi.download_dataset(f"{config.DATA_VERSION}/{filename}", str(dest))
                break
            except Exception as exc:  # large files occasionally drop mid-transfer
                if attempt == retries:
                    raise
                print(f"download of {filename} failed ({exc!r}); retry {attempt}/{retries}")
                time.sleep(10 * attempt)


def _feature_sets() -> dict[str, list[str]]:
    with open(config.data_path("features.json")) as f:
        return json.load(f)["feature_sets"]


def _train_schema() -> pa.Schema:
    return pq.ParquetFile(config.data_path("train.parquet")).schema_arrow


def float_feature_names() -> list[str]:
    """The 22 float features restored from Signals: original values, can be missing."""
    schema = _train_schema()
    return [name for name in _feature_sets()["signals"] if pa.types.is_floating(schema.field(name).type)]


def residual_name(feature: str) -> str:
    """Name of the residual feature (see residuals.py) derived from a float feature."""
    return RESIDUAL_PREFIX + feature.removeprefix("feature_")


def residual_source(name: str) -> str:
    return "feature_" + name.removeprefix(RESIDUAL_PREFIX)


def load_feature_names(feature_set: str = config.FEATURE_SET) -> list[str]:
    """Feature names of a feature set written as "<small|medium|all>[_<extras>]".

    The base set gives its binned (int8) features in the order of features.json.
    Each letter of the extras adds columns after them:
        f  the 22 float features restored from Signals
        r  the residual features of those 22 (see residuals.py)
        l  the residual features of the three liquidity features only
    The text column feature_country is never used.
    """
    base, _, extras = feature_set.partition("_")
    sets = _feature_sets()
    if base not in ("small", "medium", "all") or set(extras) - set("frl"):
        raise ValueError(f"unknown feature set {feature_set!r}")
    schema = _train_schema()
    names = [name for name in sets[base] if pa.types.is_int8(schema.field(name).type)]
    floats = float_feature_names()
    if "f" in extras:
        names += floats
    if "r" in extras:
        names += [residual_name(name) for name in floats]
    elif "l" in extras:
        names += [residual_name(name) for name in LIQUIDITY_FEATURES]
    return names


@dataclass
class Matrix:
    """Feature matrix: int8 for the binned features, float32 for the few others.

    Keeping the 1,017 binned features as int8 is what lets the whole dataset fit in
    memory; rows become floats only in the batches LightGBM asks for.
    """

    names: list[str]    # binned features first, then the others
    binned: np.ndarray  # int8, (rows, binned features)
    extra: np.ndarray   # float32, (rows, other features); NaN = missing

    def __len__(self) -> int:
        return len(self.binned)

    def rows(self, index, dtype=np.float32, names: list[str] | None = None) -> np.ndarray:
        """Rows as one float array. `index` is an int, a slice or a list of ints;
        `names` picks columns (default: all, in the order of `self.names`)."""
        binned, extra = self.binned[index], self.extra[index]
        if names is None or names == self.names:
            return np.concatenate([binned.astype(dtype), extra.astype(dtype)], axis=-1)
        position = {name: i for i, name in enumerate(self.names)}
        columns = np.array([position[name] for name in names])
        is_binned = columns < self.binned.shape[1]
        out = np.empty(binned.shape[:-1] + (len(columns),), dtype=dtype)
        out[..., is_binned] = binned[..., columns[is_binned]]
        out[..., ~is_binned] = extra[..., columns[~is_binned] - self.binned.shape[1]]
        return out


def split_features(features: list[str], schema: pa.Schema | None = None) -> tuple[list[str], list[str], list[str]]:
    """Split feature names into (binned, float, residual) names, keeping their order.

    The column types come from `schema`, by default the training data's.
    """
    schema = schema if schema is not None else _train_schema()
    binned, floats, residuals = [], [], []
    for name in features:
        if name.startswith(RESIDUAL_PREFIX):
            residuals.append(name)
        elif pa.types.is_int8(schema.field(name).type):
            binned.append(name)
        elif pa.types.is_floating(schema.field(name).type):
            floats.append(name)
        else:
            raise ValueError(f"{name} is neither a binned nor a float feature")
    return binned, floats, residuals


def load_matrix(
    filename: str,
    features: list[str],
    targets: list[str],
    data_type: str | None = None,
    min_date: str | None = None,
    date_stride: int = 1,
    date_offset: int = 0,
) -> tuple[pd.DataFrame, Matrix]:
    """Load rows whose targets have all matured as (meta frame, feature matrix).

    Reads the parquet file one row group at a time into preallocated arrays, so
    peak memory stays close to the size of the final matrix.

    meta has the columns numerai_ticker, date and the targets, aligned with the matrix.
    `min_date` keeps only dates strictly after it; `date_stride` keeps every n-th date,
    starting from the `date_offset`-th.
    """
    path = config.data_path(filename)
    meta = pd.read_parquet(path, columns=[config.ID_COL, config.DATE_COL, "data_type"] + targets)
    keep = meta[targets].notna().all(axis=1).to_numpy()
    if data_type is not None:
        keep &= (meta["data_type"] == data_type).to_numpy()
    if min_date is not None:
        keep &= (meta[config.DATE_COL] > min_date).to_numpy()
    if date_stride > 1:
        dates = np.sort(meta.loc[keep, config.DATE_COL].unique())
        keep &= meta[config.DATE_COL].isin(dates[date_offset::date_stride]).to_numpy()

    binned, floats, residual_names = split_features(features)
    n_rows = int(keep.sum())
    binned_matrix = np.empty((n_rows, len(binned)), dtype=np.int8)
    float_matrix = np.empty((n_rows, len(floats)), dtype=np.float32)
    parquet = pq.ParquetFile(path)
    row_start = out_start = 0
    for group in range(parquet.metadata.num_row_groups):
        table = parquet.read_row_group(group, columns=binned + floats)
        group_keep = keep[row_start : row_start + table.num_rows]
        row_start += table.num_rows
        if not group_keep.any():
            continue
        block = table.to_pandas()
        n_block = int(group_keep.sum())
        binned_matrix[out_start : out_start + n_block] = block[binned].to_numpy(dtype=np.int8)[group_keep]
        float_matrix[out_start : out_start + n_block] = block[floats].to_numpy(dtype=np.float32)[group_keep]
        out_start += n_block
    assert row_start == len(meta) and out_start == n_rows

    extra = float_matrix
    if residual_names:
        from . import residuals  # imported here because residuals.py builds on this module

        extra = np.concatenate([float_matrix, residuals.load(filename, residual_names)[keep]], axis=1)
    meta = meta.loc[keep, [config.ID_COL, config.DATE_COL] + targets].reset_index(drop=True)
    return meta, Matrix(binned + floats + residual_names, binned_matrix, extra)


def load_live(features: list[str]) -> tuple[pd.DataFrame, Matrix]:
    """Download the current round's live data and return (ticker/date frame, feature matrix).

    Needs only the live files, so it also runs on a fresh checkout (GitHub Actions).
    """
    has_residuals = any(name.startswith(RESIDUAL_PREFIX) for name in features)
    files = LIVE_FILES + ([NEUTRALIZER_FILES["live.parquet"]] if has_residuals else [])
    download(files, force=True)  # live data changes every round
    path = config.data_path("live.parquet")
    binned, floats, residual_names = split_features(features, pq.ParquetFile(path).schema_arrow)
    sources = [residual_source(name) for name in residual_names]
    columns = list(dict.fromkeys(binned + floats + sources))
    live = pd.read_parquet(path, columns=[config.ID_COL, config.DATE_COL] + columns)
    assert live[config.ID_COL].is_unique, "duplicate tickers in live data"

    extra = live[floats].to_numpy(dtype=np.float32)
    if residual_names:
        from . import residuals

        neutralizers = pd.read_parquet(config.data_path(NEUTRALIZER_FILES["live.parquet"]))
        live_dates, neutralizer_dates = set(live[config.DATE_COL]), set(neutralizers[config.DATE_COL])
        assert live_dates == neutralizer_dates, f"live data is for {live_dates}, its neutralizers for {neutralizer_dates}"
        neutralizers = neutralizers.set_index(config.ID_COL)
        neutralizers = neutralizers[[c for c in neutralizers.columns if c.startswith("neutralizer_column_")]]
        resid = residuals.compute(live.set_index(config.ID_COL)[sources], neutralizers)
        covered = resid.notna().any(axis=1).mean()
        assert covered > 0.95, f"only {covered:.1%} of the live stocks have neutralizers"
        extra = np.concatenate([extra, resid.to_numpy(dtype=np.float32)], axis=1)
    matrix = Matrix(binned + floats + residual_names, live[binned].to_numpy(dtype=np.int8), extra)
    return live[[config.ID_COL, config.DATE_COL]], matrix


class Neutralizers:
    """Reads one date of a multi-GB neutralizer file at a time.

    The train and validation neutralizer files are written one date per row group,
    so the row-group statistics tell which groups to read for a date.
    """

    def __init__(self, filename: str = "validation_neutralizer.parquet"):
        self.file = pq.ParquetFile(config.data_path(filename))
        names = self.file.schema_arrow.names
        self.columns = [c for c in names if c.startswith("neutralizer_column_")]
        assert self.columns, "the neutralizer file has no neutralizer columns"
        date_idx = names.index(config.DATE_COL)
        self.ranges = []
        for group in range(self.file.metadata.num_row_groups):
            stats = self.file.metadata.row_group(group).column(date_idx).statistics
            self.ranges.append((stats.min, stats.max))

    def load(self, date: str) -> pd.DataFrame:
        groups = [i for i, (lo, hi) in enumerate(self.ranges) if lo <= date <= hi]
        frame = self.file.read_row_groups(
            groups, columns=[config.ID_COL, config.DATE_COL] + self.columns
        ).to_pandas()
        frame = frame[frame[config.DATE_COL] == date].drop(columns=config.DATE_COL)
        frame = frame.set_index(config.ID_COL)
        assert frame.index.is_unique and not frame.isna().any().any(), f"bad neutralizers on {date}"
        return frame
