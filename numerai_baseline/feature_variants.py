"""Find out how the three variants of every base signal differ, from the v6 data alone.

The 1,017 binned features are 339 base signals in three variants each (numbers 1-3,
4-6, ... of a group). On every date each variant puts exactly a fifth of all stocks in
each bin, so each is a rank of the same raw value, taken inside different groups of
stocks. Two facts reveal the groups without knowing the raw value:

    balance     inside a group a variant is ranked in, every bin holds a fifth of the
                group's stocks
    agreement   two stocks that share the groups of two variants are never ordered
                oppositely by them, whatever the signal, because both variants are
                ranks of one raw value; stocks of different groups are, on some signals

Balance shows that the first variant is ranked inside three regions (US, Japan, all
other countries together: the single countries among the others are not balanced on
their own). Agreement between the first and second variant inside a region
splits its stocks into a few large groups, between the first and third into many small
ones, and between the second and third - over all stocks - into small groups that span
the regions. The tickers in those groups show what they are.

Only stocks with nearly complete data and several partners end up in a group, so the
groups are evidence of the structure, not a complete classification.

Example:
    python -m numerai_baseline.feature_variants --date 2024-06-07

Writes outputs/feature_map/variant_groups_<date>.csv (every stock with its groups) and
variant_summary_<date>.json.
"""

import argparse
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from . import config, data
from .feature_profile import base_signals

OUTPUT_DIR = config.OUTPUT_DIR / "feature_map"
REGIONS = ("US", "JP", "other")
BINS = 5
# Stocks without data sit in the middle bin and are not spread evenly over the regions,
# so regional balance is judged on signals where few stocks sit in the middle on all
# three variants.
COMPLETE_SHARE = 0.06
# A pair of stocks is compared only on signals where neither sits in the middle bin on
# all three variants (stocks without data are placed there).
MIN_COMPARED_SHARE = 0.68      # of the signals, for a pair to count
MIN_TYPICAL_COMPARED = 0.77    # of the signals, for a stock to seed a group
MIN_SHARED_PARTNERS = 0.4      # overlap of two stocks' never-disagreeing partners
MIN_GROUP_SIZE = 4
RELATIONS = {
    # name: (first variant, second variant, compare only inside a region)
    "sector_in_region": (0, 1, True),
    "industry_in_region": (0, 2, True),
    "industry_worldwide": (1, 2, False),
}


def load_day(date: str, filename: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Tickers, countries and the binned features of one date."""
    binned = data.load_feature_names("all")
    frame = pq.read_table(
        config.data_path(filename),
        columns=[config.ID_COL, "feature_country"] + binned,
        filters=[(config.DATE_COL, "=", date)],
    ).to_pandas()
    assert len(frame), f"{filename} has no rows for {date}"
    return (frame[config.ID_COL].to_numpy(dtype=object), frame["feature_country"].to_numpy(dtype=object),
            frame[binned].to_numpy(dtype=np.int8), binned)


def region_of(countries: np.ndarray) -> np.ndarray:
    return np.where(countries == "US", 0, np.where(countries == "JP", 1, 2))


def region_gap(bins: np.ndarray, region: np.ndarray) -> np.ndarray:
    """Per signal, the largest gap between a bin's share inside a region and a fifth."""
    gaps = []
    for r in range(len(REGIONS)):
        shares = np.stack([(bins[region == r] == level).mean(axis=0) for level in range(BINS)])
        gaps.append(np.abs(shares - 1 / BINS).max(axis=0))
    return np.max(gaps, axis=0)


def disagreements(first: np.ndarray, second: np.ndarray, usable: np.ndarray) -> np.ndarray:
    """For every pair of stocks, the number of signals on which two variants order them oppositely.

    `first` and `second` hold the bins of two variants, shape (stocks, signals); a signal
    counts for a pair only where `usable` is true for both stocks.
    """
    n_stocks, n_signals = first.shape
    states = BINS * BINS
    onehot = np.zeros((n_stocks, n_signals * states), dtype=np.float32)
    rows, cols = np.nonzero(usable)
    onehot[rows, cols * states + first[rows, cols].astype(np.int64) * BINS + second[rows, cols]] = 1
    a, b = np.divmod(np.arange(states), BINS)
    opposite = ((a[:, None] > a[None, :]) & (b[:, None] < b[None, :])).astype(np.float32)
    opposite += opposite.T
    mixed = (onehot.reshape(n_stocks, n_signals, states) @ opposite).reshape(n_stocks, -1)
    return np.rint(mixed @ onehot.T).astype(np.int32)


def find_groups(disagree: np.ndarray, compared: np.ndarray, allowed: np.ndarray, n_signals: int) -> np.ndarray:
    """Groups of stocks that never disagree with one another, largest first; -1 for stocks in none.

    Two stocks are linked when they never disagree and share a good part of their
    never-disagreeing partners (a chance pair does not); groups are the linked sets.
    """
    typical = np.median(compared, axis=1) >= MIN_TYPICAL_COMPARED * n_signals
    never = (disagree == 0) & (compared >= MIN_COMPARED_SHARE * n_signals) & allowed
    never &= typical[:, None] & typical[None, :]
    np.fill_diagonal(never, False)
    partners = never.astype(np.float32)
    np.fill_diagonal(partners, 1)
    shared = partners @ partners
    count = partners.sum(axis=1)
    linked = never & (shared > MIN_SHARED_PARTNERS * (count[:, None] + count[None, :] - shared))
    _, label = connected_components(csr_matrix(linked), directed=False)
    sizes = np.bincount(label)
    order = np.argsort(-sizes)
    group = np.full(len(label), -1)
    for new, old in enumerate(order[sizes[order] >= MIN_GROUP_SIZE]):
        group[label == old] = new
    return group


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--date", default="2024-06-07")
    parser.add_argument("--file", default="validation.parquet")
    args = parser.parse_args()

    data.download(["features.json", args.file])
    tickers, countries, binned, names = load_day(args.date, args.file)
    region = region_of(countries)
    signals = base_signals(names)
    has_data = (binned.std(axis=0) > 0)[signals].all(axis=1)   # a signal without data yet has one value
    variants = [binned[:, signals[has_data, k]] for k in range(3)]
    n_stocks, n_signals = variants[0].shape
    middle = BINS // 2
    usable = ~((variants[0] == middle) & (variants[1] == middle) & (variants[2] == middle))
    compared = np.rint(usable.astype(np.float32) @ usable.T.astype(np.float32)).astype(np.int32)
    same_region = region[:, None] == region[None, :]
    upper = np.triu_indices(n_stocks, 1)
    print(f"{args.date}: {n_stocks} stocks, {n_signals} base signals with data")

    complete = (~usable).mean(axis=0) <= COMPLETE_SHARE
    shuffled = np.random.default_rng(0).permutation(region)   # random "regions" of the same sizes
    summary = {"date": args.date, "stocks": int(n_stocks), "signals": int(n_signals), "regions": list(REGIONS),
               "stocks_per_region": np.bincount(region, minlength=len(REGIONS)).tolist(),
               "complete_signals": int(complete.sum()), "region_balance": {}}
    print(f"  largest gap between a bin's share and a fifth inside a region, median over the {complete.sum()} "
          f"signals with few missing values (random stocks in groups of the same sizes: "
          f"{np.median(region_gap(variants[0][:, complete], shuffled)):.4f})")
    for k in range(3):
        gap = np.median(region_gap(variants[k][:, complete], region))
        summary["region_balance"][f"variant_{k + 1}"] = float(gap)
        print(f"    variant {k + 1}: {gap:.4f}")
    summary["region_balance"]["random_regions"] = float(np.median(region_gap(variants[0][:, complete], shuffled)))

    # Ranked inside the other region as a whole, or inside each of its countries? A country
    # ranked on its own would be balanced, closer to a fifth than random stocks of the region.
    def bin_gap(rows: np.ndarray, k: int) -> float:
        shares = np.stack([(variants[k][rows][:, complete] == level).mean(axis=0) for level in range(BINS)])
        return float(np.median(np.abs(shares - 1 / BINS).max(axis=0)))

    rng = np.random.default_rng(1)
    others = np.flatnonzero(region == REGIONS.index("other"))
    country_names, country_counts = np.unique(countries[others], return_counts=True)
    summary["country_balance"] = []
    print("  the same inside single countries of the other region (random: as many random stocks of the region)")
    for country, count in sorted(zip(country_names, country_counts), key=lambda t: -t[1]):
        if count < 100:
            continue
        rows = np.flatnonzero(countries == country)
        random_gap = float(np.median([bin_gap(rng.choice(others, count, replace=False), 0) for _ in range(20)]))
        row = {"country": str(country), "stocks": int(count),
               **{f"variant_{k + 1}": bin_gap(rows, k) for k in range(3)}, "random_stocks": random_gap}
        summary["country_balance"].append(row)
        print(f"    {country} ({count} stocks): variant 1 {row['variant_1']:.4f}, 2 {row['variant_2']:.4f}, "
              f"3 {row['variant_3']:.4f}; random {random_gap:.4f}")

    groups = {}
    for name, (i, j, inside_region) in RELATIONS.items():
        disagree = disagreements(variants[i], variants[j], usable)
        allowed = same_region if inside_region else np.ones_like(same_region)
        group = groups[name] = find_groups(disagree, compared, allowed, n_signals)
        counted = allowed[upper] & (compared[upper] >= MIN_COMPARED_SHARE * n_signals)
        rate = disagree[upper] / np.maximum(compared[upper], 1)
        grouped = counted & (group[upper[0]] >= 0) & (group[upper[1]] >= 0)
        together = grouped & (group[upper[0]] == group[upper[1]])
        sizes = np.bincount(group[group >= 0])
        summary[name] = {
            "variants": [i + 1, j + 1],
            "inside_region": inside_region,
            "pairs_never_disagreeing": float((disagree[upper][counted] == 0).mean()),
            "disagreeing_signals_per_pair": float(disagree[upper][counted].mean()),
            "groups": int(len(sizes)),
            "stocks_in_groups": int(sizes.sum()),
            "group_sizes": sizes.tolist(),
            "groups_spanning_regions": int(sum(len(set(region[group == g])) > 1 for g in range(len(sizes)))),
            "disagreement_rate_inside_groups": float(rate[together].mean()),
            "disagreement_rate_between_groups": float(rate[grouped & ~together].mean()),
        }
        s = summary[name]
        print(f"  {name} (variants {i + 1} and {j + 1}): {s['pairs_never_disagreeing']:.1%} of pairs never disagree; "
              f"{s['groups']} groups holding {s['stocks_in_groups']} stocks, {s['groups_spanning_regions']} of them span "
              f"regions; share of signals disagreeing inside a group {s['disagreement_rate_inside_groups']:.2%}, "
              f"between groups {s['disagreement_rate_between_groups']:.2%}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame({config.ID_COL: tickers, "feature_country": countries, "region": np.array(REGIONS)[region]})
    for name, group in groups.items():
        frame[name] = group
    frame.to_csv(OUTPUT_DIR / f"variant_groups_{args.date}.csv", index=False)
    with open(OUTPUT_DIR / f"variant_summary_{args.date}.json", "w") as f:
        json.dump(summary, f, indent=2)
    for name, group in groups.items():
        print(f"\n{name}: largest groups")
        for g in range(min(12, group.max() + 1)):
            members = np.flatnonzero(group == g)
            per_region = np.bincount(region[members], minlength=len(REGIONS)).tolist()
            print(f"  {len(members):4d} stocks ({'/'.join(REGIONS)} {per_region}): {' '.join(tickers[members][:14])}")
    print(f"\nsaved {OUTPUT_DIR / f'variant_groups_{args.date}.csv'}")


if __name__ == "__main__":
    main()
