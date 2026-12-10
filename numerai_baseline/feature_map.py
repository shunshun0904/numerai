"""Sort the 339 base signals behind the binned features into families, from the v6 data alone.

Reads the profile that feature_profile.py writes and writes to outputs/feature_map/:

    signals.csv    one row per base signal: the evidence and the family it points to
    features.csv   one row per feature: its base signal, variant and family
    families.csv   how many signals of each feature group fall into each family
    checks.csv     the same rules applied to the 22 named features, whose names say
                   what they are, as a test of the rules
    region_gaps.csv  per date, how far the bins of each variant are from 20 % inside
                   the US, Japan and the other stocks (see `region_gaps`)

The evidence columns are measurements; the family is an inference from them. The rules
are deliberately simple, so the reason for every call can be read off its row:

    past returns  correlation with the return of each of the last 13 months (rebuilt
                  from the targets of earlier dates) gives the window of a price signal
                  and its shape: flat over the window, recent month left out, heaviest
                  on the latest month and fading (as a distance from a high or a low),
                  peaking later (smoothed, as TRIX), or recent minus older (as PPO)
    abs returns   correlation with the size of each month's move marks volatility
    anchors       correlation with the named size, liquidity, valuation and growth
                  features
    updates       bins of US stocks that change mostly in the weeks after quarter ends
                  (reporting seasons) mark values computed from company reports

Example:
    python -m numerai_baseline.feature_map
"""

import argparse

import numpy as np
import pandas as pd

from . import config, data
from .feature_profile import OUTPUT_DIR as PROFILE_DIR

OUTPUT_DIR = config.OUTPUT_DIR / "feature_map"
TARGET = "target_jupiter_60"
MONTHS = 13
FLAT = 0.8   # every month of a window carries at least this share of the largest loading
VALIDATION_START = "2019-01-01"

SIZE = ["adv_20d_factor", "market_cap_factor", "impact_cost_factor"]
VALUATION = ["book_to_price_factor", "earnings_yield_factor", "dividend_yield_factor", "value_factor"]

FAMILIES = {
    "size_liquidity": "規模・流動性",
    "volatility": "ボラティリティ・リスク",
    "momentum": "期間リターン（モメンタム）",
    "momentum_skip": "直近を除いた期間リターン",
    "multi_year": "1 年を超える期間のリターン",
    "decaying": "直近ほど重い価格指標（高値・安値からの距離型など）",
    "smoothed": "遅行・平滑化した価格指標（TRIX 型など）",
    "difference": "直近と過去の差（PPO・加速度型）",
    "profitability": "収益性（益利回り＋・簿価比−、ROE 型と整合）",
    "valuation": "バリュエーション（利回り・簿価比など）",
    "growth": "成長（growth_factor と連動）",
    "reported": "決算で更新される値（内容は未特定）",
    "unidentified": "未特定",
}
VARIANTS = {
    1: "地域内（米国・日本・その他）で順位づけ",
    2: "セクター程度のグループ内で順位づけ（推定）",
    3: "業種程度のグループ内で順位づけ（推定）",
}
# What the names of the named features say, for checking the rules.
EXPECTED = {
    "adv_20d_factor": "size_liquidity", "impact_cost_factor": "size_liquidity", "market_cap_factor": "size_liquidity",
    "volatility_factor": "volatility", "beta_factor": "volatility",
    "book_to_price_factor": "valuation", "earnings_yield_factor": "valuation", "dividend_yield_factor": "valuation",
    "value_factor": "valuation", "growth_factor": "growth",
    "momentum_12w_factor": "momentum", "momentum_26w_factor": "momentum", "momentum_52w_factor": "momentum",
    "momentum_52w_less_4w_factor": "momentum_skip",
}
PRICE_FAMILIES = ["momentum", "momentum_skip", "multi_year", "decaying", "smoothed", "difference"]
# Groups of mostly price-based signals, which have few missing values (a missing value
# sits in the middle bin and would unbalance the bins of a region by itself).
COMPLETE_GROUPS = ["agility", "dexterity", "endurance", "intelligence"]


def short(name: str) -> str:
    return name.removeprefix("feature_")


def region_gaps(z) -> pd.DataFrame:
    """Per date, how evenly each variant fills its five bins inside each region.

    A feature's gap in a region is the largest |share of the region's stocks in a bin
    - 0.2|; each column is the median gap over the features of one variant in
    COMPLETE_GROUPS. A variant ranked within the region has gaps near 0 there.
    """
    counts = z["bin_counts"].astype(float)  # dates x (all, US, JP) x bins x features
    stocks = z["stock_counts"].astype(float)  # dates x (all, US, JP)
    counts = np.concatenate([counts, counts[:, :1] - counts[:, 1:].sum(axis=1, keepdims=True)], axis=1)
    stocks = np.concatenate([stocks, stocks[:, :1] - stocks[:, 1:].sum(axis=1, keepdims=True)], axis=1)
    gap = np.abs(counts / np.maximum(stocks[:, :, None, None], 1) - 0.2).max(axis=2)  # dates x regions x features
    binned = [short(str(f)) for f in z["binned"]]
    complete = np.isin([f.split("_")[0] for f in binned], COMPLETE_GROUPS)
    varies = counts[:, 0].max(axis=1) < stocks[:, 0][:, None]  # dates x features
    variant = np.zeros(len(binned), dtype=int)
    for k in range(3):
        variant[z["signals"][:, k]] = k
    table = {"date": z["dates"].astype(str)}
    for r, region in ((1, "us"), (2, "jp"), (3, "other")):
        table[f"{region}_stocks"] = stocks[:, r].astype(int)
        for k in range(3):
            chosen = varies & complete & (variant == k)
            table[f"{region}_v{k + 1}"] = [np.median(gap[d, r, chosen[d]]) if chosen[d].any() else np.nan
                                           for d in range(len(gap))]
    return pd.DataFrame(table)


def newey_west_t(x: np.ndarray, lags: int = 3) -> float:
    x = x[~np.isnan(x)]
    if len(x) < 10:
        return np.nan
    e = x - x.mean()
    variance = e @ e / len(x)
    for lag in range(1, lags + 1):
        variance += 2 * (1 - lag / (lags + 1)) * (e[lag:] @ e[:-lag]) / len(x)
    return x.mean() / np.sqrt(variance / len(x))


def persistence_weeks(autocorr: np.ndarray, lags: np.ndarray) -> float:
    """Window W whose straight-line decay max(0, 1 - lag / W) best matches the autocorrelations."""
    windows = np.arange(2, 156.5, 0.5)
    fitted = np.maximum(0, 1 - lags[None, :] / windows[:, None])
    return float(windows[np.argmin(((fitted - autocorr[None, :]) ** 2).sum(axis=1))])


def update_profiles(z, present: np.ndarray, columns: int) -> tuple[np.ndarray, np.ndarray]:
    """Weekly bin changes of US stocks relative to their yearly level, by week of the quarter and of the year."""
    dates = pd.to_datetime(z["dates"].astype(str))
    changes = np.where(present[:, :columns], z["change_by_date"][:, 1, :columns], np.nan)
    level = pd.DataFrame(changes).rolling(53, center=True, min_periods=26).mean().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        relative = changes / level
    week = np.minimum((dates.dayofyear - 1) // 7, 51)
    with np.errstate(invalid="ignore"):
        quarter = np.stack([np.nanmean(relative[week % 13 == k], axis=0) for k in range(13)])
        year = np.stack([np.nanmean(relative[week == k], axis=0) for k in range(52)])
    return quarter, year


def update_ratios(quarter: np.ndarray, year: np.ndarray) -> tuple[float, int, float]:
    """How concentrated the changes are: top 4 / bottom 4 weeks of the quarter, peak week, top 8 / bottom 8 of the year."""
    q, y = np.sort(quarter), np.sort(year)
    return q[-4:].mean() / q[:4].mean(), int(np.argmax(quarter)), y[-8:].mean() / y[:8].mean()


def measure(z) -> tuple[pd.DataFrame, np.ndarray]:
    """Evidence for every feature (binned and named), one row each, and the feature's anchor correlations."""
    features = [str(f) for f in z["features"]]
    floats = [str(f) for f in z["floats"]]
    n_binned = len(z["binned"])
    lags = z["lags"].astype(float)
    dates = z["dates"].astype(str)
    sampled = z["sampled_dates"].astype(str)
    counts, stocks = z["bin_counts"], z["stock_counts"]
    present = np.concatenate([counts[:, 0].max(axis=1) < stocks[:, :1], z["float_present"][:, 0] > 0], axis=1)
    first = np.array([dates[np.argmax(present[:, j])] for j in range(len(features))])
    columns = z["change_by_date"].shape[2]
    quarter, year = update_profiles(z, present, columns)
    target = [str(t) for t in z["targets"]].index(TARGET)
    neutral_corr = z["target_corr"][:, 1, :, target]
    profile = z["lag_profile"]
    rows = []
    for j, name in enumerate(features):
        after = sampled >= first[j]
        corr = neutral_corr[after, j]
        train = sampled[after] < VALIDATION_START
        q_ratio, q_peak, y_ratio = update_ratios(quarter[:, j], year[:, j]) if j < columns else (np.nan, -1, np.nan)
        rows.append({
            "feature": short(name),
            "first_date": first[j],
            **{f"ac{int(lag)}": z["autocorr"][k, j] for k, lag in enumerate(lags)},
            "persistence_weeks": persistence_weeks(z["autocorr"][:, j], lags),
            **{f"m{k + 1}": profile[j, k] for k in range(MONTHS)},
            **{f"a{k + 1}": profile[j, MONTHS + k] for k in range(MONTHS)},
            "d4": z["delta_return"][0, j], "d13": z["delta_return"][1, j],
            "r2_neutralizers": z["r2_neutralizers"][j],
            "country_share": z["country_share"][j],
            "q_ratio": q_ratio, "q_peak_week": q_peak, "y_ratio": y_ratio,
            "target_corr": np.nanmean(corr), "target_t": newey_west_t(corr),
            "target_corr_train": np.nanmean(corr[train]), "target_corr_validation": np.nanmean(corr[~train]),
        })
    evidence = pd.DataFrame(rows).set_index("feature")
    anchors = z["corr"][:, n_binned:]
    return evidence, anchors


def classify(r: pd.Series, anchor: pd.Series) -> tuple[str, str, str]:
    """(family, detail, confidence) of one signal from its evidence and its correlations with the named features."""
    m = np.array([r[f"m{k + 1}"] for k in range(MONTHS)])
    a = np.array([r[f"a{k + 1}"] for k in range(MONTHS)])
    peak = np.abs(m).max()
    sign = np.sign(m[np.argmax(np.abs(m))])
    rel = m * sign / peak if peak > 0 else m
    vol = a.mean()
    size = anchor.reindex(SIZE).dropna()
    size_name = size.abs().idxmax() if len(size) else None
    reversed_ = "符号は逆向き。" if sign < 0 else ""

    size_corr = abs(size[size_name]) if size_name else 0.0
    if peak < 0.15 and (size_corr >= 0.6 or (size_corr >= 0.4 and vol < 0.15)):
        return "size_liquidity", f"{size_name} と {size[size_name]:+.2f}", "high" if size_corr >= 0.6 else "medium"
    risk = max(anchor.get("volatility_factor", np.nan), anchor.get("beta_factor", np.nan))
    if (vol >= 0.15 and vol >= 0.7 * peak) or (risk >= 0.5 and peak < 0.15):
        named = [f"{name} と {anchor[name]:+.2f}" for name in ("volatility_factor", "beta_factor") if name in anchor]
        detail = "、".join([f"値動きの大きさとの相関 {vol:+.2f}"] + named)
        recent = "。直近 1 か月の上昇とも連動" if m[0] >= 0.15 else ""
        return "volatility", detail + recent, "high" if vol >= 0.2 or risk >= 0.7 else "medium"
    value = anchor.reindex(VALUATION).dropna()
    value_name = value.abs().idxmax() if len(value) else None
    value_corr = abs(value[value_name]) if value_name else 0.0
    flat_all = (np.sign(m) == np.sign(m.mean())).all() and np.abs(m).min() >= 0.025 and np.abs(m.mean()) >= 0.035
    if peak >= 0.15:
        strong = np.flatnonzero(rel >= 0.5)
        first, last = strong[0] + 1, strong[-1] + 1
        if rel.min() <= -0.4:
            down = np.argmin(rel) + 1
            return "difference", f"{reversed_}直近 {first} か月が正、{down} か月前が負の荷重", "high" if peak >= 0.3 else "medium"
        if rel[0] >= 0.5:
            if (rel[:last] >= FLAT).all() or rel[5] < 0.25:
                # A window ending inside a month gives that month a partial loading.
                window = (f"約 {4 * (last + max(0.0, rel[last])):.0f} 週" if last < MONTHS else
                          "52 週以上（13 か月目まで一様。もっと長い可能性あり）")
                return "momentum", f"{reversed_}{window}のリターン", "high" if peak >= 0.3 else "medium"
            kind = ("高値からの距離型と整合" if vol <= -0.08 else
                    "安値からの距離型と整合" if vol >= 0.06 else "値動きの大きさとは中立")
            return "decaying", f"{reversed_}1 か月前が最大で徐々に減衰、{kind}", "medium"
        if rel[0] <= 0.35 and (rel[first - 1:last] >= FLAT).all():
            return ("momentum_skip", f"{reversed_}{4 * first - 3}〜{4 * last} 週前のリターン（直近 {4 * (first - 1)} 週を除く）",
                    "high" if peak >= 0.3 else "medium")
        return "smoothed", f"{reversed_}荷重の山は {np.argmax(rel) + 1} か月前", "medium"
    price_in_denominator = "。価格が上がると下がる（価格が分母と整合）" if r["d4"] <= -0.05 else ""
    if value_corr >= 0.5:
        return "valuation", f"{value_name} と {value[value_name]:+.2f}{price_in_denominator}", "high" if value_corr >= 0.6 else "medium"
    ey, bp = anchor.get("earnings_yield_factor", np.nan), anchor.get("book_to_price_factor", np.nan)
    if ey >= 0.15 and bp <= -0.15:
        return "profitability", f"earnings_yield と {ey:+.2f}、book_to_price と {bp:+.2f}", "medium"
    if flat_all:
        reversed_ = "符号は逆向き。" if m.mean() < 0 else ""
        return "multi_year", f"{reversed_}13 か月どの月にも同程度の荷重 {np.abs(m).mean():.2f}", "low"
    if value_corr >= 0.35:
        return "valuation", f"{value_name} と {value[value_name]:+.2f}{price_in_denominator}", "medium"
    growth = anchor.get("growth_factor", np.nan)
    if abs(growth) >= 0.3:
        return "growth", f"growth_factor と {growth:+.2f}", "medium"
    if r["q_ratio"] >= 1.8 or r["y_ratio"] >= 3.0:
        kind = ("水準型（1 年後も持続）" if r["ac52"] >= 0.6 else
                "変化型（前年比などと整合）" if r["ac52"] <= 0.25 else "中間")
        return "reported", f"四半期比 {r['q_ratio']:.1f}・年比 {r['y_ratio']:.1f}、{kind}", "low"
    return "unidentified", "", ""


def top_anchors(anchor: pd.Series, count: int = 3) -> str:
    order = anchor.abs().sort_values(ascending=False).index[:count]
    return ", ".join(f"{name} {anchor[name]:+.2f}" for name in order)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", default="profile", help="name of the profile in outputs/feature_profile/")
    args = parser.parse_args()

    z = np.load(PROFILE_DIR / f"{args.profile}.npz")
    evidence, anchor_corr = measure(z)
    floats = [short(str(f)) for f in z["floats"]]
    binned = [short(str(f)) for f in z["binned"]]
    signals = z["signals"]
    sets = {name: {short(f) for f in data.load_feature_names(name)} for name in ("small", "medium")}
    sampled = z["sampled_dates"].astype(str)
    middle = z["middle_together"]

    rows, feature_rows = [], []
    for s, idx in enumerate(signals):
        names = [binned[i] for i in idx]
        group = names[0].split("_")[0]
        number = int(names[0].rsplit("_", 1)[1])
        e = evidence.loc[names]
        r = e.mean(numeric_only=True)
        r["first_date"] = e["first_date"].iloc[0]
        anchor = pd.Series(anchor_corr[idx].mean(axis=0), index=floats)
        family, detail, confidence = classify(r, anchor)
        after = sampled >= r["first_date"]
        best = e["target_t"].abs().idxmax()
        rows.append({
            "signal": f"{group}_{number}-{number + 2}", "group": group, "features": " ".join(names),
            "family": family, "family_ja": FAMILIES[family], "detail": detail, "confidence": confidence,
            "first_date": r["first_date"], "in_medium": sum(n in sets["medium"] for n in names),
            "in_small": sum(n in sets["small"] for n in names),
            "top_anchors": top_anchors(anchor),
            "max_return_loading": float(np.abs([r[f"m{k + 1}"] for k in range(MONTHS)]).max()),
            "abs_return_loading": float(np.mean([r[f"a{k + 1}"] for k in range(MONTHS)])),
            **{f"m{k + 1}": r[f"m{k + 1}"] for k in range(MONTHS)},
            **{f"a{k + 1}": r[f"a{k + 1}"] for k in range(MONTHS)},
            "ac4": r["ac4"], "ac13": r["ac13"], "ac52": r["ac52"], "persistence_weeks": r["persistence_weeks"],
            "d4": r["d4"], "d13": r["d13"], "r2_neutralizers": r["r2_neutralizers"],
            "q_ratio": r["q_ratio"], "y_ratio": r["y_ratio"],
            "middle_shared": float(np.nanmean(middle[after, 0, s]) / 0.2),
            "variant_correlations": " ".join(f"{z['corr'][idx[a], idx[b]]:.2f}" for a, b in ((0, 1), (0, 2), (1, 2))),
            "target_corr": r["target_corr"], "target_t_best": e.loc[best, "target_t"], "target_t_best_feature": best,
            "target_corr_train": r["target_corr_train"], "target_corr_validation": r["target_corr_validation"],
        })
        for k, name in enumerate(names):
            feature_rows.append({
                "feature": name, "signal": rows[-1]["signal"], "group": group, "variant": k + 1,
                "ranked_within": VARIANTS[k + 1], "family": family, "family_ja": FAMILIES[family],
                "in_medium": name in sets["medium"], "in_small": name in sets["small"],
                "target_corr": evidence.loc[name, "target_corr"], "target_t": evidence.loc[name, "target_t"],
            })
    table = pd.DataFrame(rows)

    # The same rules on the named features, with each one's own column left out of its anchors.
    checks = []
    for j, name in enumerate(floats):
        r = evidence.loc[name]
        anchor = pd.Series(anchor_corr[len(binned) + j], index=floats).drop(name)
        family, detail, confidence = classify(r, anchor)
        expected = EXPECTED.get(name) or ("price" if name.split("_")[0] in ("rsi", "trix", "ppo") else None)
        checks.append({
            "feature": name, "expected": expected or "", "family": family, "family_ja": FAMILIES[family],
            "detail": detail,
            "match": "" if expected is None else bool(family == expected or (expected == "price" and family in PRICE_FAMILIES)),
            "top_anchors": top_anchors(anchor), "target_corr": r["target_corr"], "target_t": r["target_t"],
        })
        feature_rows.append({
            "feature": name, "signal": "", "group": "named", "variant": 0, "ranked_within": "名前付き（float）",
            "family": family, "family_ja": FAMILIES[family], "in_medium": name in sets["medium"],
            "in_small": name in sets["small"], "target_corr": r["target_corr"], "target_t": r["target_t"],
        })
    checks = pd.DataFrame(checks)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_DIR / "signals.csv", index=False)
    pd.DataFrame(feature_rows).to_csv(OUTPUT_DIR / "features.csv", index=False)
    families = pd.crosstab(table["family"], table["group"], margins=True, margins_name="total")
    families.to_csv(OUTPUT_DIR / "families.csv")
    checks.to_csv(OUTPUT_DIR / "checks.csv", index=False)
    gaps = region_gaps(z)
    gaps.to_csv(OUTPUT_DIR / "region_gaps.csv", index=False)

    pd.set_option("display.width", 220)
    yearly = gaps.assign(year=gaps["date"].str[:4]).groupby("year").median(numeric_only=True)
    print(yearly.filter(regex="_v").round(4).to_string(), "\n")
    print(families.to_string())
    judged = checks[checks["match"] != ""]
    print(f"\nnamed features: {int(judged['match'].sum())} of {len(judged)} land in the family their name implies")
    print(checks[["feature", "expected", "family", "detail", "top_anchors"]].to_string(index=False))
    print(f"\nsaved {OUTPUT_DIR}/signals.csv, features.csv, families.csv, checks.csv, region_gaps.csv")


if __name__ == "__main__":
    main()
