"""Score models on the validation data with Numerai's scoring definitions.

Per weekly date and per model it computes:
    corr            numerai_corr with the payout target (the classic CORR)
    ncorr           neutral correlation (NCORR), a payout score since round 1393
    bench_contrib   neutral contribution relative to the public benchmark model,
                    an offline stand-in for NMMC (the Meta Model itself is not public)
    bmc             benchmark model contribution without neutralization, the BMC
                    that Numerai's diagnostics report
    churn           neutral churn against the previous week's predictions
    corr_with_bench rank correlation with the benchmark's predictions
The benchmark model itself is scored as a reference under the name "benchmark".

Example:
    python -m numerai_baseline.validate --names train_all_jupiter_60 my_ensemble

ncorr, bmc and churn match Numerai's diagnostics for the same predictions (see diagnostics.py).
"""

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numerai_tools.scoring import (
    center,
    contribution_scores,
    correlation_contribution,
    gaussian,
    neutralize,
    numerai_corr,
    orthogonalize,
    tie_kept_rank,
)
from numerai_tools.signals import neutral_churn_penalty
from threadpoolctl import threadpool_limits

from . import config, data, model

BENCH = "benchmark"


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


def embargo_cutoff(members: list[model.Member]) -> str:
    """Last validation date to skip for these models.

    Weekly dates overlap with a 60-business-day target, so the validation dates whose
    target window still overlaps the last training date are left out.
    """
    last = pd.Timestamp(model.last_train_date(members))
    return (last + pd.offsets.BDay(config.TARGET_HORIZON_BDAYS)).strftime("%Y-%m-%d")


def load_validation(features: list[str], min_date: str, target: str = config.TARGET) -> tuple[pd.DataFrame, np.ndarray]:
    """Validation rows after `min_date` with the target and the benchmark's predictions."""
    data.download(data.VALIDATION_FILES)
    frame, matrix = data.load_matrix(
        "validation.parquet", features, [target], data_type="validation", min_date=min_date
    )
    benchmark = pd.read_parquet(
        config.data_path("validation_benchmark_models.parquet"),
        columns=[config.ID_COL, config.DATE_COL, config.BENCHMARK_MODEL],
    ).rename(columns={config.BENCHMARK_MODEL: BENCH})
    frame = frame.merge(benchmark, on=[config.ID_COL, config.DATE_COL], how="left", validate="one_to_one")
    return frame, matrix


def score(frame: pd.DataFrame, columns: list[str], target: str = config.TARGET) -> dict[str, pd.DataFrame]:
    """Per-date scores of the prediction `columns` in `frame`.

    `frame` needs numerai_ticker, date, the target, the BENCH column and the
    prediction columns. Rows without a benchmark prediction are dropped, so every
    score is computed on the same stocks. Returns {metric: DataFrame(date x column)}.

    All columns of a date are neutralized in one least-squares solve, which is
    what makes scoring many models at once cheap. The formulas follow
    numerai_tools.scoring.neutral_correlation / neutral_contribution and
    numerai_tools.signals.neutral_churn.
    """
    everything = columns + [BENCH]
    neutralizers = Neutralizers()
    out = {m: {} for m in ["corr", "ncorr", "bench_contrib", "bmc", "churn", "corr_with_bench"]}
    previous = None
    # The per-date regressions are small; multi-threaded BLAS only adds overhead
    # and stalls badly when other jobs share the machine.
    with threadpool_limits(limits=1):
        for date, day in frame.dropna(subset=[BENCH]).groupby(config.DATE_COL):
            day = day.set_index(config.ID_COL).sort_index()
            neut = neutralizers.load(date).reindex(day.index)
            assert not neut.isna().any().any(), f"stocks without neutralizers on {date}"
            targets = center(day[target])

            out["corr"][date] = numerai_corr(day[everything], day[target])
            neutral = neutralize(gaussian(tie_kept_rank(day[everything])), neut)
            out["ncorr"][date] = neutral.apply(lambda col: targets.corr(col))
            residual = orthogonalize(neutral[columns].to_numpy(), neutral[BENCH].to_numpy())
            out["bench_contrib"][date] = contribution_scores(residual, day[target], day[columns])
            out["bmc"][date] = correlation_contribution(day[columns], day[BENCH], day[target])
            out["corr_with_bench"][date] = day[columns].corrwith(day[BENCH], method="spearman")
            if previous is not None:
                common = neutral.index.intersection(previous.index)
                out["churn"][date] = 1 - neutral.loc[common, columns].corrwith(
                    previous.loc[common, columns], method="spearman"
                )
            previous = neutral
            if len(out["corr"]) % 100 == 0:
                print(f"  scored {len(out['corr'])} dates", flush=True)
    return {m: pd.DataFrame.from_dict(rows, orient="index").rename_axis(config.DATE_COL)
            for m, rows in out.items()}


def summarize(scores: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One row per model. `payout_proxy` applies the Classic payout weights
    (8 x NCORR + 32 x NMMC) with the benchmark contribution standing in for NMMC."""
    def sharpe(table):
        return table.mean() / table.std()  # sample standard deviation, as in Numerai's diagnostics

    def max_drawdown(table):
        cumulative = table.cumsum()
        return (cumulative.cummax() - cumulative).max()

    ncorr, contrib = scores["ncorr"], scores["bench_contrib"]
    summary = pd.DataFrame({
        "corr": scores["corr"].mean(),
        "ncorr": ncorr.mean(),
        "ncorr_sharpe": sharpe(ncorr),
        "ncorr_max_dd": max_drawdown(ncorr),
        "bench_contrib": contrib.mean(),
        "bench_contrib_sharpe": sharpe(contrib),
        "bmc": scores["bmc"].mean(),
        "payout_proxy": 8 * ncorr.mean() + 32 * contrib.mean(),
        "churn": scores["churn"].mean(),
        "corr_with_bench": scores["corr_with_bench"].mean(),
    })
    summary["payout_proxy"] = summary["payout_proxy"].fillna(8 * summary["ncorr"])  # the benchmark row
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--names", nargs="+", default=[config.VALIDATION_MODEL])
    parser.add_argument("--output", default="validation", help="file name stem in outputs/")
    args = parser.parse_args()

    models = {name: model.load(name) for name in args.names}
    for name, members in models.items():
        if model.trained_on_validation(members):
            raise SystemExit(f"{name} was trained on validation.parquet; its validation scores would be in-sample")
    all_members = [m for members in models.values() for m in members]
    features = model.feature_union(all_members)

    cutoff = embargo_cutoff(all_members)
    frame, matrix = load_validation(features, cutoff)
    for name, members in models.items():
        frame[name] = model.predict(members, matrix, features, frame[config.DATE_COL])
    del matrix
    print(f"scoring {len(frame):,} rows on {frame[config.DATE_COL].nunique()} dates "
          f"({frame[config.DATE_COL].min()} to {frame[config.DATE_COL].max()}), embargo cutoff {cutoff}")

    scores = score(frame, args.names)
    summary = summarize(scores)

    config.OUTPUT_DIR.mkdir(exist_ok=True)
    per_date = pd.concat(scores, axis=1)
    per_date.columns = [f"{metric}:{name}" for metric, name in per_date.columns]
    per_date.to_csv(config.OUTPUT_DIR / f"{args.output}_per_date.csv")
    summary.to_csv(config.OUTPUT_DIR / f"{args.output}_summary.csv")
    with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
        print(summary)
    worst = summary["churn"].drop(BENCH, errors="ignore").max()
    print(f"highest weekly neutral churn {worst:.3f} -> payout retained {neutral_churn_penalty(worst):.3f}")


if __name__ == "__main__":
    main()
