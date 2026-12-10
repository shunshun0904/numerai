"""Compare models scored by validate.py against a baseline, week by week.

Means over 389 weeks look more certain than they are: weekly scores of a 60-day
target overlap and are strongly autocorrelated. This prints the mean weekly
difference to the baseline with a Newey-West t-statistic (12 lags), the share of
weeks in which the model was better, and the difference in each half of the period.

Example:
    python -m numerai_baseline.validate --names train_all_jupiter_60_bag train_all_fr_jupiter_60 --output trial
    python -m numerai_baseline.compare --input trial --baseline train_all_jupiter_60_bag
"""

import argparse

import numpy as np
import pandas as pd

from . import config

METRICS = ["ncorr", "bench_contrib", "bmc", "churn"]


def newey_west_t(values: pd.Series, lags: int = 12) -> float:
    """t-statistic of the mean of an autocorrelated series (Bartlett kernel)."""
    x = values.dropna().to_numpy(dtype=np.float64)
    n = len(x)
    centered = x - x.mean()
    variance = centered @ centered / n
    for lag in range(1, min(lags, n - 1) + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (centered[lag:] @ centered[:-lag]) / n
    return float(x.mean() / np.sqrt(variance / n))


def compare(per_date: pd.DataFrame, baseline: str, names: list[str]) -> pd.DataFrame:
    """One row per (model, metric): the model's mean and its paired difference to the baseline."""
    middle = per_date.index[len(per_date) // 2]
    rows = []
    for name in names:
        for metric in METRICS:
            model, base = per_date[f"{metric}:{name}"], per_date[f"{metric}:{baseline}"]
            difference = (model - base).dropna()
            rows.append({
                "model": name,
                "metric": metric,
                "baseline": base.mean(),
                "value": model.mean(),
                "difference": difference.mean(),
                "t": newey_west_t(difference),
                "weeks_better": (difference > 0).mean() if metric != "churn" else (difference < 0).mean(),
                "first_half": difference[difference.index < middle].mean(),
                "second_half": difference[difference.index >= middle].mean(),
            })
    return pd.DataFrame(rows).set_index(["model", "metric"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default="validation", help="file name stem in outputs/ (validate.py --output)")
    parser.add_argument("--baseline", default=config.VALIDATION_MODEL)
    parser.add_argument("--names", nargs="+", help="models to compare (default: all others in the file)")
    args = parser.parse_args()

    per_date = pd.read_csv(config.OUTPUT_DIR / f"{args.input}_per_date.csv", index_col=0)
    scored = [c.split(":", 1)[1] for c in per_date.columns if c.startswith("ncorr:")]
    if args.baseline not in scored:
        raise SystemExit(f"{args.baseline} is not in {args.input}_per_date.csv; it has {scored}")
    names = args.names or [name for name in scored if name not in (args.baseline, "benchmark")]
    table = compare(per_date, args.baseline, names)
    with pd.option_context("display.float_format", "{:.5f}".format, "display.width", 200):
        print(f"{len(per_date)} weekly dates, baseline {args.baseline}")
        print(table)


if __name__ == "__main__":
    main()
