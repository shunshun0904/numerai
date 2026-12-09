"""Downloading and loading Numerai v6 data without blowing up memory."""

import json
import time

import numpy as np
import pandas as pd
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


def load_feature_names(feature_set: str = config.FEATURE_SET) -> list[str]:
    """Numeric feature names of a feature set, in the order given by features.json."""
    with open(config.data_path("features.json")) as f:
        metadata = json.load(f)
    return [
        name
        for name in metadata["feature_sets"][feature_set]
        if name not in config.NON_NUMERIC_FEATURES
    ]


def load_matrix(
    filename: str,
    features: list[str],
    target: str,
    data_type: str | None = None,
    min_date: str | None = None,
    date_stride: int = 1,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Load rows with a matured target as (meta frame, int8 feature matrix).

    Reads the parquet file one row group at a time into a preallocated int8 array,
    so peak memory stays close to the size of the final matrix.

    meta has the columns numerai_ticker, date and the target, aligned with the matrix.
    `min_date` keeps only dates strictly after it; `date_stride` keeps every n-th date.
    """
    path = config.data_path(filename)
    meta = pd.read_parquet(path, columns=[config.ID_COL, config.DATE_COL, "data_type", target])
    keep = meta[target].notna().to_numpy()
    if data_type is not None:
        keep &= (meta["data_type"] == data_type).to_numpy()
    if min_date is not None:
        keep &= (meta[config.DATE_COL] > min_date).to_numpy()
    if date_stride > 1:
        dates = np.sort(meta.loc[keep, config.DATE_COL].unique())
        keep &= meta[config.DATE_COL].isin(dates[::date_stride]).to_numpy()

    matrix = np.empty((int(keep.sum()), len(features)), dtype=np.int8)
    parquet = pq.ParquetFile(path)
    row_start = out_start = 0
    for group in range(parquet.metadata.num_row_groups):
        table = parquet.read_row_group(group, columns=features)
        group_keep = keep[row_start : row_start + table.num_rows]
        row_start += table.num_rows
        if not group_keep.any():
            continue
        block = table.to_pandas()[features].to_numpy(dtype=np.int8)[group_keep]
        matrix[out_start : out_start + len(block)] = block
        out_start += len(block)
    assert row_start == len(meta) and out_start == len(matrix)

    meta = meta.loc[keep, [config.ID_COL, config.DATE_COL, target]].reset_index(drop=True)
    return meta, matrix
