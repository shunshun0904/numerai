"""Residual features: the part of a float feature the neutralizers do not explain.

Numerai scores a prediction after removing whatever the 300 neutralizer columns
explain, and the payout target is itself (almost exactly) orthogonal to them. The
neutralizers explain 50-97 % of the variance of the 22 float features, so the part
that can earn a score is a small remainder that a tree hardly finds in the raw
value. `resid_<name>` is that remainder: per date, the Gaussianized rank of the
feature is regressed on the neutralizers and the residual is scaled to unit variance.

Example:
    python -m numerai_baseline.residuals            # build the caches for train and validation

The caches are data/<version>/derived/residuals_<file>.parquet, row-aligned with the
data file. Live data is small enough to compute on the fly (data.load_live).
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numerai_tools.scoring import gaussian, tie_kept_rank
from threadpoolctl import threadpool_limits

from . import config, data


def compute(values: pd.DataFrame, neutralizers: pd.DataFrame) -> pd.DataFrame:
    """Residual features of the stocks of one date.

    `values` holds float features indexed by ticker, `neutralizers` the neutralizer
    columns indexed by ticker. A missing feature value stays missing, and a stock
    without neutralizers gets no residuals.
    """
    out = pd.DataFrame(
        np.nan, index=values.index, columns=[data.residual_name(c) for c in values.columns], dtype=np.float32
    )
    common = values.index.intersection(neutralizers.index)
    if len(common) <= neutralizers.shape[1] + 1:
        return out  # too few stocks to fit the neutralizers
    known = values.loc[common].reset_index(drop=True)
    # The regression needs complete columns; the gaps are put back afterwards.
    filled = known.fillna(known.median()).fillna(0.0)
    ranks = gaussian(tie_kept_rank(filled)).to_numpy(dtype=np.float64)
    design = np.column_stack([neutralizers.loc[common].to_numpy(dtype=np.float64), np.ones(len(common))])
    coefficients = np.linalg.lstsq(design, ranks, rcond=1e-6)[0]
    residual = ranks - design @ coefficients
    spread = residual.std(axis=0)
    residual = np.divide(residual, spread, out=np.zeros_like(residual), where=spread > 1e-9)
    residual[known.isna().to_numpy()] = np.nan
    out.loc[common] = residual.astype(np.float32)
    return out


def cache_path(filename: str) -> Path:
    return config.data_path("derived") / f"residuals_{Path(filename).stem}.parquet"


def build(filename: str) -> Path:
    """Compute the residual features of every row of a data file and cache them."""
    floats = data.float_feature_names()
    data.download([filename, data.NEUTRALIZER_FILES[filename]])
    frame = pd.read_parquet(config.data_path(filename), columns=[config.ID_COL, config.DATE_COL] + floats)
    neutralizers = data.Neutralizers(data.NEUTRALIZER_FILES[filename])
    out = np.full((len(frame), len(floats)), np.nan, dtype=np.float32)
    start = time.time()
    # The per-date regressions are small; multi-threaded BLAS only adds overhead.
    with threadpool_limits(limits=1):
        for done, (date, rows) in enumerate(frame.groupby(config.DATE_COL).indices.items(), 1):
            day = frame.iloc[rows].set_index(config.ID_COL)[floats]
            out[rows] = compute(day, neutralizers.load(date)).to_numpy()
            if done % 100 == 0:
                print(f"  {filename}: {done} dates in {(time.time() - start) / 60:.1f} min", flush=True)
    table = pd.DataFrame(out, columns=[data.residual_name(name) for name in floats])
    table.insert(0, config.DATE_COL, frame[config.DATE_COL].to_numpy())
    table.insert(0, config.ID_COL, frame[config.ID_COL].to_numpy())
    path = cache_path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(path, index=False)
    print(f"saved {path}: {len(table):,} rows, {table.iloc[:, 2:].notna().mean().mean():.1%} of the values present")
    return path


def load(filename: str, names: list[str]) -> np.ndarray:
    """Residual features `names` for every row of a data file, in the file's row order."""
    path = cache_path(filename)
    source_rows = pq.ParquetFile(config.data_path(filename)).metadata.num_rows
    if not path.exists() or pq.ParquetFile(path).metadata.num_rows != source_rows:
        build(filename)  # missing, or the data file has changed since (validation grows every week)
    table = pd.read_parquet(path, columns=[config.DATE_COL] + names)
    source_dates = pd.read_parquet(config.data_path(filename), columns=[config.DATE_COL])[config.DATE_COL]
    assert (table[config.DATE_COL].to_numpy() == source_dates.to_numpy()).all(), f"{path} is not aligned with {filename}"
    return table[names].to_numpy(dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--files", nargs="+", default=["train.parquet", "validation.parquet"])
    args = parser.parse_args()
    data.download(["features.json"])
    for filename in args.files:
        build(filename)


if __name__ == "__main__":
    main()
