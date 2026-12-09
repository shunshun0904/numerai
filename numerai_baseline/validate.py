"""Score a model on the validation data with Numerai's own scoring functions.

Per weekly date it computes:
    corr            numerai_corr with the target (the classic CORR)
    ncorr           neutral correlation (NCORR), a payout score since round 1393
    bench_contrib   neutral contribution relative to the public benchmark model,
                    an offline stand-in for NMMC (the Meta Model itself is not public)
    churn           neutral churn against the previous week's predictions
and the same corr / ncorr for the benchmark model as a reference.

Example:
    python -m numerai_baseline.validate --name lgbm_medium_train
"""

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numerai_tools.scoring import neutral_contribution, neutral_correlation, numerai_corr
from numerai_tools.signals import neutral_churn, neutral_churn_penalty
from threadpoolctl import threadpool_limits

from . import config, data, model


class Neutralizers:
    """Reads one date of the multi-GB neutralizer file at a time.

    The file is written one date per row group, so the row-group statistics tell
    which groups to read for a date.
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


def summarize(per_date: pd.Series) -> dict:
    per_date = per_date.dropna()
    cumulative = per_date.cumsum()
    std = per_date.std(ddof=0)
    return {
        "mean": per_date.mean(),
        "std": std,
        "sharpe": per_date.mean() / std,
        "max_drawdown": (cumulative.cummax() - cumulative).max(),
        "positive_share": (per_date > 0).mean(),
        "n_dates": int(len(per_date)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", default="lgbm_medium_train")
    args = parser.parse_args()

    booster, meta = model.load(args.name)
    if "validation.parquet" in meta["trained_on"]:
        raise SystemExit(f"{args.name} was trained on validation.parquet; its validation scores would be in-sample")
    target, features = meta["target"], meta["features"]

    data.download(data.VALIDATION_FILES)

    # Weekly dates overlap with a 60-business-day target, so skip the validation
    # dates whose target window still overlaps the last training date.
    cutoff = (pd.Timestamp(meta["last_train_date"]) + pd.offsets.BDay(config.TARGET_HORIZON_BDAYS)).strftime("%Y-%m-%d")
    frame, matrix = data.load_matrix(
        "validation.parquet", features, target, data_type="validation", min_date=cutoff
    )
    frame["prediction"] = model.predict(booster, matrix)
    del matrix

    benchmark = pd.read_parquet(
        config.data_path("validation_benchmark_models.parquet"),
        columns=[config.ID_COL, config.DATE_COL, config.BENCHMARK_MODEL],
    )
    frame = frame.merge(benchmark, on=[config.ID_COL, config.DATE_COL], how="left", validate="one_to_one")
    del benchmark
    print(f"scoring {len(frame):,} rows on {frame[config.DATE_COL].nunique()} dates "
          f"({frame[config.DATE_COL].min()} to {frame[config.DATE_COL].max()}), embargo cutoff {cutoff}")

    neutralizers = Neutralizers()
    rows, previous = {}, None
    # The per-date regressions are small; multi-threaded BLAS only adds overhead
    # and stalls badly when other jobs share the machine.
    blas_limit = threadpool_limits(limits=1)
    for date, day in frame.groupby(config.DATE_COL):
        day = day.set_index(config.ID_COL)
        neut = neutralizers.load(date)
        scores = {
            "corr": numerai_corr(day[["prediction"]], day[target])["prediction"],
            "ncorr": neutral_correlation(day[["prediction"]], neut, day[target])["prediction"],
        }
        with_bench = day.dropna(subset=[config.BENCHMARK_MODEL])
        if len(with_bench) > 0.8 * len(day):
            bench = with_bench[[config.BENCHMARK_MODEL]]
            scores["bench_contrib"] = neutral_contribution(
                with_bench[["prediction"]], with_bench[config.BENCHMARK_MODEL], neut, with_bench[target]
            )["prediction"]
            scores["bench_corr"] = numerai_corr(bench, with_bench[target])[config.BENCHMARK_MODEL]
            scores["bench_ncorr"] = neutral_correlation(bench, neut, with_bench[target])[config.BENCHMARK_MODEL]
            scores["corr_with_bench"] = with_bench["prediction"].corr(
                with_bench[config.BENCHMARK_MODEL], method="spearman"
            )
        if previous is not None:
            scores["churn"] = neutral_churn(previous[0], day["prediction"], previous[1], neut)
        previous = (day["prediction"], neut)
        rows[date] = scores
        if len(rows) % 50 == 0:
            print(f"  scored {len(rows)} dates", flush=True)
    blas_limit.restore_original_limits()
    per_date = pd.DataFrame.from_dict(rows, orient="index").rename_axis(config.DATE_COL)

    score_cols = [c for c in ["corr", "ncorr", "bench_contrib", "bench_corr", "bench_ncorr"] if c in per_date]
    summary = pd.DataFrame({c: summarize(per_date[c]) for c in score_cols}).T
    weekly_churn = float(per_date["churn"].mean())
    extras = {
        "mean_weekly_neutral_churn": weekly_churn,
        "payout_retained_at_that_churn": neutral_churn_penalty(min(max(weekly_churn, 0.0), 2.0)),
        "mean_corr_with_benchmark": float(per_date["corr_with_bench"].mean()),
    }

    config.OUTPUT_DIR.mkdir(exist_ok=True)
    per_date.to_csv(config.OUTPUT_DIR / f"validation_{args.name}_per_date.csv")
    with open(config.OUTPUT_DIR / f"validation_{args.name}_summary.json", "w") as f:
        json.dump({"model": args.name, "embargo_cutoff": cutoff,
                   "scores": summary.to_dict(orient="index"), **extras}, f, indent=1)

    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 120):
        print(summary)
    for key, value in extras.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
