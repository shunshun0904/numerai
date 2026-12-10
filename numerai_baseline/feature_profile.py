"""Profile every feature using the v6 data alone (no outside data).

Numerai does not say what the 1,017 binned features are. This collects what the
dataset itself reveals about each of them (and about the 22 named float features,
which serve as anchors):

    coverage     first date with data, and how the five bins are spread over US,
                 Japanese and other stocks (every bin holds exactly a fifth of all
                 stocks, so missing data shows up only as an uneven spread)
    variants     the binned features come as three consecutive variants of one base
                 signal; how often all three sit in the middle bin together (stocks
                 without data are placed there)
    country      how much of the feature's variance lies between countries
    dynamics     correlation with the same stock's value 1 to 52 weeks earlier, and
                 how often the bin changes from one week to the next, date by date
                 (reporting seasons show up as bursts of changes; the float features
                 are cut into five bins for this)
    anchors      correlation with each named float feature
    neutralizers share of the feature's variance the 300 neutralizer columns explain
    past returns correlation with past returns rebuilt from the (binned) targets of
                 earlier dates: summary windows, each of the last 13 months
                 separately (signed and absolute) and each of the last 8 weeks
    price link   whether the feature's change over 4 and 13 weeks goes with or
                 against the stock's return over the same weeks
    targets      correlation with the targets, before and after neutralization
    structure    the correlation matrix of all features, raw and after neutralization

Bin counts and weekly changes use every weekly date; everything else every fourth.

Example:
    python -m numerai_baseline.feature_profile

Results are written to outputs/feature_profile/ and read by feature_map.py.
"""

import argparse
import collections
import json
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy import stats
from threadpoolctl import threadpool_limits

from . import config, data

FILES = ["train.parquet", "validation.parquet"]
OUTPUT_DIR = config.OUTPUT_DIR / "feature_profile"
REGIONS = ("all", "US", "JP")
LAGS = (1, 2, 4, 8, 13, 26, 39, 52)
# A 20-day target of the date 5 weeks back covers the 20 business days that end three
# days before today; the ones 9, 13, ... weeks back continue backwards without overlap.
RETURN_20_LAGS = tuple(range(5, 54, 4))
WEEKLY_LAGS = tuple(range(1, 9))
# Weeks back -> number of 20-day windows that cover (about) the same weeks.
DELTA_WINDOWS = {4: 1, 13: 3}
PROXIES = [
    "past_return_1m", "past_return_3m", "past_return_6m", "past_return_12m", "past_return_12m_skip_1m",
    "past_extreme_returns_12m", "past_residual_return_1w", "past_residual_return_prev_week",
    "past_residual_return_1m", "past_residual_return_3m",
]
LAG_PROFILE = (
    [f"return_month_{i + 1}" for i in range(len(RETURN_20_LAGS))]
    + [f"abs_return_month_{i + 1}" for i in range(len(RETURN_20_LAGS))]
    + [f"residual_return_week_{i}" for i in WEEKLY_LAGS]
)


@dataclass
class Day:
    date: str
    tickers: pd.Index
    countries: np.ndarray
    binned: np.ndarray   # int8 (stocks, binned features)
    floats: np.ndarray   # float32 (stocks, float features), NaN = missing
    float_bins: np.ndarray  # int8 (stocks, float features), the floats cut into five bins
    targets: np.ndarray  # float32 (stocks, targets), NaN = not matured


def quintiles(floats: np.ndarray) -> np.ndarray:
    """Each column cut into five equally filled bins, missing values in the middle one."""
    ranks = pd.DataFrame(floats).rank(method="first")
    bins = np.floor((ranks - 1) * 5 / ranks.count()).to_numpy()
    return np.where(np.isnan(bins), 2, bins).astype(np.int8)


def iter_days(filename: str, binned: list[str], floats: list[str], targets: list[str]):
    """Yield a Day for every date of a data file, in order, one row group at a time."""
    parquet = pq.ParquetFile(config.data_path(filename))
    columns = [config.ID_COL, config.DATE_COL, "feature_country"] + binned + floats + targets
    pending = None
    for group in range(parquet.metadata.num_row_groups):
        frame = parquet.read_row_group(group, columns=columns).to_pandas()
        block = {
            "dates": frame[config.DATE_COL].to_numpy(dtype=object),
            "tickers": frame[config.ID_COL].to_numpy(dtype=object),
            "countries": frame["feature_country"].to_numpy(dtype=object),
            "binned": frame[binned].to_numpy(dtype=np.int8),
            "floats": frame[floats].to_numpy(dtype=np.float32),
            "targets": frame[targets].to_numpy(dtype=np.float32),
        }
        del frame
        if pending is not None:  # a date can continue from the previous row group
            block = {key: np.concatenate([pending[key], value]) for key, value in block.items()}
        dates = block["dates"]
        starts = np.concatenate([[0], np.flatnonzero(dates[1:] != dates[:-1]) + 1, [len(dates)]])
        for start, stop in zip(starts[:-2], starts[1:-1]):
            yield Day(dates[start], pd.Index(block["tickers"][start:stop]), block["countries"][start:stop],
                      block["binned"][start:stop], block["floats"][start:stop],
                      quintiles(block["floats"][start:stop]), block["targets"][start:stop])
        pending = {key: value[starts[-2]:] for key, value in block.items()}
    yield Day(pending["dates"][0], pd.Index(pending["tickers"]), pending["countries"],
              pending["binned"], pending["floats"], quintiles(pending["floats"]), pending["targets"])


def base_signals(binned: list[str]) -> np.ndarray:
    """Column positions of the three variants of every base signal, shape (signals, 3).

    The binned features are named feature_<group>_<number>, numbered from 1 within a
    group, and numbers 1-3, 4-6, ... are three variants of the same base signal.
    """
    position = {name: i for i, name in enumerate(binned)}
    sizes = collections.Counter(name.split("_")[1] for name in binned)
    signals = []
    for group in sorted(sizes):
        assert sizes[group] % 3 == 0, f"{group} has {sizes[group]} features, not a multiple of three"
        for first in range(1, sizes[group] + 1, 3):
            signals.append([position[f"feature_{group}_{first + k}"] for k in range(3)])
    return np.array(signals)


def standardized(binned: np.ndarray, floats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """All features as columns with mean 0 and variance 1, plus which columns vary at all.

    Binned features keep their bin values; float features go through their Gaussianized
    rank, with missing values at the middle.
    """
    ranks = pd.DataFrame(floats).rank(method="average")
    gauss = stats.norm.ppf(((ranks - 0.5) / ranks.count()).to_numpy(dtype=np.float64))
    matrix = np.concatenate([binned.astype(np.float64), np.nan_to_num(gauss, nan=0.0)], axis=1)
    matrix -= matrix.mean(axis=0)
    spread = matrix.std(axis=0)
    valid = spread > 1e-9
    matrix[:, valid] /= spread[valid]
    matrix[:, ~valid] = 0.0
    return matrix, valid


def standardized_vector(values: np.ndarray) -> np.ndarray:
    values = values - values.mean()
    spread = values.std()
    return values / spread if spread > 1e-9 else np.zeros_like(values)


def lagged(history, lag: int, column: int, tickers: pd.Index) -> np.ndarray:
    """A target column of the date `lag` weeks back, for today's stocks (NaN if absent)."""
    out = np.full(len(tickers), np.nan)
    if len(history) >= lag:
        previous = history[-lag]
        position = previous.tickers.get_indexer(tickers)
        found = position >= 0
        out[found] = previous.targets[position[found], column]
    return out


def past_return_proxies(history, tickers: pd.Index, target_index: dict[str, int],
                        monthly: np.ndarray, weekly: np.ndarray) -> np.ndarray:
    """Past returns of today's stocks, rebuilt from the five-level targets of earlier dates.

    `monthly` holds the 20-day raw return of each of the last 13 months (most recent
    first), `weekly` the 4-day target of each of the last 8 weeks.
    """
    with np.errstate(invalid="ignore"):
        columns = {
            "past_return_1m": monthly[:, 0],
            "past_return_3m": monthly[:, :3].sum(axis=1),
            "past_return_6m": monthly[:, :6].sum(axis=1),
            "past_return_12m": monthly.sum(axis=1),
            "past_return_12m_skip_1m": monthly[:, 1:].sum(axis=1),
            "past_extreme_returns_12m": np.abs(monthly - 0.5).sum(axis=1),
            # The 4-day target of last week still includes one day after today.
            "past_residual_return_1w": weekly[:, 0],
            "past_residual_return_prev_week": weekly[:, 1],
            "past_residual_return_1m": lagged(history, 5, target_index["target_jupiter_20"], tickers),
            "past_residual_return_3m": lagged(history, 13, target_index["target_jupiter_60"], tickers),
        }
    return np.column_stack([columns[name] for name in PROXIES])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sample-every", type=int, default=4, help="use every n-th date for the heavier statistics")
    parser.add_argument("--max-dates", type=int, help="stop after this many dates (for a quick test)")
    parser.add_argument("--output", default="profile", help="name of the result file, without .npz")
    args = parser.parse_args()

    data.download(["features.json"] + FILES + [data.NEUTRALIZER_FILES[f] for f in FILES])
    binned = data.load_feature_names("all")
    floats = data.float_feature_names()
    features = binned + floats
    with open(config.data_path("features.json")) as f:
        metadata = json.load(f)
    targets = metadata["targets"]
    target_index = {name: i for i, name in enumerate(targets)}
    n_binned, n_features = len(binned), len(features)
    signals = base_signals(binned)

    all_dates = np.concatenate([
        np.sort(pd.read_parquet(config.data_path(f), columns=[config.DATE_COL])[config.DATE_COL].unique()) for f in FILES
    ])
    assert (np.sort(all_dates) == all_dates).all() and len(set(all_dates)) == len(all_dates)
    n_dates = len(all_dates) if args.max_dates is None else min(args.max_dates, len(all_dates))
    n_sampled = len(range(args.sample_every - 1, n_dates, args.sample_every))

    # Every date: how the values are spread over the bins, and how many bins changed since last week.
    bin_counts = np.zeros((n_dates, len(REGIONS), 5, n_binned), dtype=np.int32)
    float_present = np.zeros((n_dates, len(REGIONS), len(floats)), dtype=np.int32)
    stock_counts = np.zeros((n_dates, len(REGIONS)), dtype=np.int32)
    change_by_date = np.full((n_dates, 2, n_features), np.nan, dtype=np.float32)  # all stocks, US stocks
    # Sampled dates.
    corr_sum, corr_count = np.zeros((n_features, n_features)), np.zeros((n_features, n_features))
    resid_corr_sum, resid_corr_count = np.zeros((n_features, n_features)), np.zeros((n_features, n_features))
    r2_sum, country_sum, valid_count = np.zeros(n_features), np.zeros(n_features), np.zeros(n_features)
    autocorr_sum, autocorr_count = np.zeros((len(LAGS), n_features)), np.zeros((len(LAGS), n_features))
    delta_sum = np.zeros((len(DELTA_WINDOWS), n_features))
    delta_count = np.zeros((len(DELTA_WINDOWS), n_features))
    middle_together = np.full((n_sampled, len(REGIONS), len(signals)), np.nan, dtype=np.float32)
    target_corr = np.full((n_sampled, 2, n_features, len(targets)), np.nan, dtype=np.float32)  # raw, neutralized
    proxy_corr = np.full((n_sampled, n_features, len(PROXIES)), np.nan, dtype=np.float32)
    proxy_proxy_sum, proxy_proxy_count = np.zeros((len(PROXIES), len(PROXIES))), 0
    lag_profile_sum = np.zeros((n_features, len(LAG_PROFILE)))
    lag_profile_count = np.zeros((n_features, len(LAG_PROFILE)))
    sampled_dates = []

    history = collections.deque(maxlen=max(max(LAGS), max(RETURN_20_LAGS)))
    start, date_number = time.time(), 0
    with threadpool_limits(limits=2):
        for filename in FILES:
            neutralizers = data.Neutralizers(data.NEUTRALIZER_FILES[filename])
            for day in iter_days(filename, binned, floats, targets):
                if date_number >= n_dates:
                    break
                assert day.date == all_dates[date_number], f"dates out of order at {day.date}"
                region_rows = [slice(None), day.countries == "US", day.countries == "JP"]
                for which, rows in enumerate(region_rows):
                    for level in range(5):
                        bin_counts[date_number, which, level] = (day.binned[rows] == level).sum(axis=0)
                    float_present[date_number, which] = (~np.isnan(day.floats[rows])).sum(axis=0)
                    stock_counts[date_number, which] = len(day.tickers) if which == 0 else rows.sum()

                if history:
                    previous = history[-1]
                    position = previous.tickers.get_indexer(day.tickers)
                    found = position >= 0
                    changed = np.concatenate([day.binned[found] != previous.binned[position[found]],
                                              day.float_bins[found] != previous.float_bins[position[found]]], axis=1)
                    change_by_date[date_number, 0] = changed.mean(axis=0)
                    change_by_date[date_number, 1] = changed[region_rows[1][found]].mean(axis=0)

                if date_number % args.sample_every == args.sample_every - 1:
                    sample = len(sampled_dates)
                    sampled_dates.append(day.date)
                    matrix, valid = standardized(day.binned, day.floats)
                    n_stocks = len(matrix)
                    both = np.outer(valid, valid)
                    corr_sum += matrix.T @ matrix / n_stocks
                    corr_count += both
                    valid_count += valid

                    # Stocks whose three variants of a base signal all sit in the middle bin.
                    middle = day.binned == 2
                    together = middle[:, signals[:, 0]] & middle[:, signals[:, 1]] & middle[:, signals[:, 2]]
                    for which, rows in enumerate(region_rows):
                        middle_together[sample, which] = together[rows].mean(axis=0)

                    # Share of each feature's variance that lies between countries.
                    codes, _ = pd.factorize(day.countries)
                    sizes = np.bincount(codes)
                    country_totals = np.zeros((len(sizes), n_features))
                    np.add.at(country_totals, codes, matrix)
                    country_sum += (country_totals ** 2 / sizes[:, None]).sum(axis=0) / n_stocks

                    # What the neutralizers leave of each feature.
                    neutral = neutralizers.load(day.date).reindex(day.tickers).to_numpy(dtype=np.float64)
                    assert not np.isnan(neutral).any(), f"stocks without neutralizers on {day.date}"
                    q, _ = np.linalg.qr(np.column_stack([neutral, np.ones(n_stocks)]))
                    residual = matrix - q @ (q.T @ matrix)
                    left = residual.var(axis=0)
                    r2_sum += np.where(valid, 1 - left, 0.0)
                    residual_valid = valid & (left > 1e-6)
                    residual[:, residual_valid] /= np.sqrt(left[residual_valid])
                    residual[:, ~residual_valid] = 0.0
                    resid_corr_sum += residual.T @ residual / n_stocks
                    resid_corr_count += np.outer(residual_valid, residual_valid)

                    # Targets, where they have matured.
                    for t in range(len(targets)):
                        values = day.targets[:, t].astype(np.float64)
                        if np.isnan(values).any():
                            continue
                        z = standardized_vector(values)
                        target_corr[sample, 0, :, t] = np.where(valid, matrix.T @ z / n_stocks, np.nan)
                        target_corr[sample, 1, :, t] = np.where(residual_valid, residual.T @ z / n_stocks, np.nan)

                    # Past returns of today's stocks, rebuilt from earlier targets.
                    monthly = np.column_stack([lagged(history, lag, target_index["target_raw_return_20"], day.tickers)
                                               for lag in RETURN_20_LAGS])
                    weekly = np.column_stack([lagged(history, lag, target_index["target_eleven_4"], day.tickers)
                                              for lag in WEEKLY_LAGS])

                    # The same stock some weeks earlier.
                    for i, lag in enumerate(LAGS):
                        if len(history) < lag:
                            continue
                        previous = history[-lag]
                        position = previous.tickers.get_indexer(day.tickers)
                        found = position >= 0
                        now, now_valid = standardized(day.binned[found], day.floats[found])
                        then, then_valid = standardized(previous.binned[position[found]], previous.floats[position[found]])
                        ok = now_valid & then_valid
                        autocorr_sum[i] += np.where(ok, (now * then).mean(axis=0), 0.0)
                        autocorr_count[i] += ok
                        if lag in DELTA_WINDOWS:
                            # Does the feature's change over these weeks go with the return over them?
                            k = list(DELTA_WINDOWS).index(lag)
                            with np.errstate(invalid="ignore"):
                                past = monthly[found][:, :DELTA_WINDOWS[lag]].sum(axis=1)
                            known = ~np.isnan(past)
                            if known.sum() > 1000:
                                change = now[known] - then[known]
                                change -= change.mean(axis=0)
                                spread = change.std(axis=0)
                                moving = ok & (spread > 1e-9)
                                change[:, moving] /= spread[moving]
                                z = standardized_vector(past[known])
                                delta_sum[k] += np.where(moving, change.T @ z / known.sum(), 0.0)
                                delta_count[k] += moving

                    proxies = past_return_proxies(history, day.tickers, target_index, monthly, weekly)
                    known_all = ~np.isnan(proxies).any(axis=1)
                    if known_all.sum() > 1000:
                        z = np.column_stack([standardized_vector(proxies[known_all, p]) for p in range(len(PROXIES))])
                        proxy_proxy_sum += z.T @ z / known_all.sum()
                        proxy_proxy_count += 1
                    for p in range(len(PROXIES)):
                        known = ~np.isnan(proxies[:, p])
                        if known.sum() < 1000:
                            continue
                        subset, subset_valid = standardized(day.binned[known], day.floats[known])
                        z = standardized_vector(proxies[known, p])
                        proxy_corr[sample, :, p] = np.where(subset_valid, subset.T @ z / known.sum(), np.nan)

                    # Every month and week of the past year on its own, for stocks with the full history.
                    profile = np.column_stack([monthly - 0.5, np.abs(monthly - 0.5), weekly])
                    known = ~np.isnan(profile).any(axis=1)
                    if known.sum() > 1000:
                        subset, subset_valid = standardized(day.binned[known], day.floats[known])
                        z = np.column_stack([standardized_vector(profile[known, p]) for p in range(len(LAG_PROFILE))])
                        lag_profile_sum += np.where(subset_valid[:, None], subset.T @ z / known.sum(), 0.0)
                        lag_profile_count += subset_valid[:, None]

                    if len(sampled_dates) % 20 == 0:
                        print(f"  {day.date}: {len(sampled_dates)}/{n_sampled} sampled dates, "
                              f"{(time.time() - start) / 60:.1f} min", flush=True)
                history.append(day)
                date_number += 1

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"{args.output}.npz"
    with np.errstate(invalid="ignore", divide="ignore"):
        np.savez_compressed(
            path,
            features=np.array(features), binned=np.array(binned), floats=np.array(floats), targets=np.array(targets),
            proxies=np.array(PROXIES), lags=np.array(LAGS), regions=np.array(REGIONS),
            lag_profile_names=np.array(LAG_PROFILE), delta_lags=np.array(list(DELTA_WINDOWS)), signals=signals,
            dates=np.array(all_dates[:n_dates], dtype=str), sampled_dates=np.array(sampled_dates, dtype=str),
            bin_counts=bin_counts, float_present=float_present, stock_counts=stock_counts,
            change_by_date=change_by_date, middle_together=middle_together[: len(sampled_dates)],
            corr=corr_sum / corr_count, resid_corr=resid_corr_sum / resid_corr_count,
            r2_neutralizers=r2_sum / valid_count, country_share=country_sum / valid_count,
            autocorr=autocorr_sum / autocorr_count, delta_return=delta_sum / delta_count,
            target_corr=target_corr[: len(sampled_dates)], proxy_corr=proxy_corr[: len(sampled_dates)],
            proxy_proxy_corr=proxy_proxy_sum / max(proxy_proxy_count, 1),
            lag_profile=lag_profile_sum / lag_profile_count,
        )
    print(f"saved {path}: {date_number} dates, {len(sampled_dates)} sampled, {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()
