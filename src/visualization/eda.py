"""Exploratory data analysis figures for the data card / report (Person 1, section F).

Writes PNGs to reports/figures/eda/ and a summary to reports/eda_summary.json.
Usage:  python -m src.visualization.eda
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src.config import CFG  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
FIG = ROOT / "reports" / "figures" / "eda"
ASSETS = [a["name"] for a in CFG["assets"]]
# Categorical slots in fixed order (one per asset, never cycled).
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
ASSET_COLOR = dict(zip(ASSETS, SERIES))
SPLIT_COLOR = {"train": SERIES[0], "val": SERIES[1], "test": SERIES[2]}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
DIVERGING = LinearSegmentedColormap.from_list("div", ["#ec4647", "#e6e6e6", "#257de0"])

plt.rcParams.update({
    "figure.dpi": 130, "savefig.bbox": "tight", "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 1.6, "legend.frameon": False, "axes.titleweight": "bold", "axes.titlesize": 11,
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)


def build():
    panel = pd.read_parquet(PROC / "raw_aligned_market.parquet")
    s = pd.read_parquet(PROC / "samples.parquet")
    ev = pd.read_parquet(PROC / "events.parquet")
    sp = json.loads((PROC / "splits.json").read_text())
    summary = {}

    # 1. Gold price trend with split boundaries
    daily = panel["Gold_close"].dropna().resample("1D").last().dropna()
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(daily.index, daily, color=ASSET_COLOR["Gold"])
    for k, b in sp["boundaries_utc"].items():
        ax.axvline(pd.Timestamp(b), color=INK2, ls="--", lw=1)
        ax.text(pd.Timestamp(b), ax.get_ylim()[1], f" {k.replace('_', '/')}", va="top", color=INK2, fontsize=8)
    ax.set(title="Gold (XAU/USD) daily close, 2019-2025", ylabel="USD per oz")
    save(fig, "01_gold_price")

    # 2. Cross-asset correlation of 5-min log returns (train period, bars where all observed)
    b1 = pd.Timestamp(sp["boundaries_utc"]["train_val"])
    obs_all = pd.Series(np.logical_and.reduce([panel[f"{a}_observed"].to_numpy() for a in ASSETS]), index=panel.index)
    keep = obs_all & obs_all.shift(1, fill_value=False) & (panel.index < b1)   # this and previous bar observed
    rets = pd.DataFrame({a: np.log(panel[f"{a}_close"]).diff() for a in ASSETS})[keep]
    corr = rets.corr()
    summary["train_return_correlation"] = corr.round(3).to_dict()
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    im = ax.imshow(corr, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(5), ASSETS, rotation=30)
    ax.set_yticks(range(5), ASSETS)
    ax.grid(False)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color=INK, fontsize=9)
    fig.colorbar(im, fraction=0.046)
    ax.set_title("5-min return correlation (train period)")
    save(fig, "02_correlation_heatmap")

    # 3. Return and volatility distributions
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for a in ASSETS:
        r = rets[a].dropna() * 1e4
        axes[0].hist(r.clip(-40, 40), bins=160, histtype="step", color=ASSET_COLOR[a], label=a, density=True, lw=1.4)
        vol = rets[a].rolling(12).std().dropna() * 1e4
        axes[1].hist(vol.clip(0, 30), bins=120, histtype="step", color=ASSET_COLOR[a], label=a, density=True, lw=1.4)
    axes[0].set(title="5-min log returns (bp, clipped +-40)", yscale="log", xlabel="basis points")
    axes[1].set(title="1-hour rolling volatility of 5-min returns", xlabel="basis points")
    axes[1].legend()
    save(fig, "03_return_volatility_distributions")

    # 4. Missing-value analysis: observed share by New York hour (weekdays)
    et = panel.index.tz_convert("America/New_York")
    wk = et.dayofweek < 5
    fig, ax = plt.subplots(figsize=(10, 3.4))
    summary["observed_share_weekdays"] = {}
    for a in ASSETS:
        share = panel.loc[wk, f"{a}_observed"].groupby(et[wk].hour).mean()
        summary["observed_share_weekdays"][a] = round(float(panel.loc[wk, f"{a}_observed"].mean()), 4)
        ax.plot(share.index, share.values, marker="o", ms=4, color=ASSET_COLOR[a], label=a)
    ax.axvline(8.5, color=INK2, ls=":", lw=1)
    ax.text(8.6, 0.55, "08:30 ET\nreleases", color=INK2, fontsize=8)
    ax.set(title="Share of 5-min bars with trades, by New York hour (Mon-Fri)", xlabel="hour (ET)",
           ylabel="observed share", ylim=(0, 1.05), xticks=range(0, 24, 2))
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, "04_missing_by_hour")

    # 5. Event categories (all events vs sampled anchors)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    allc = ev.category.value_counts()
    anc = s[s.is_event].event_category.value_counts().reindex(allc.index, fill_value=0)
    y = np.arange(len(allc))
    ax.barh(y - 0.2, allc.values, 0.38, color=SERIES[0], label="all calendar events")
    ax.barh(y + 0.2, anc.values, 0.38, color=SERIES[1], label="event samples (anchors)")
    ax.set_yticks(y, allc.index)
    ax.invert_yaxis()
    ax.set(title="Event category distribution", xlabel="count")
    ax.legend()
    save(fig, "05_event_categories")
    summary["event_categories"] = allc.to_dict()

    # 6. FinBERT sentiment distribution
    fig, ax = plt.subplots(figsize=(7, 3.4))
    for i, k in enumerate(["positive", "neutral", "negative"]):
        ax.hist(ev[f"sent_{k}"], bins=40, histtype="step", lw=1.6, color=SERIES[i], label=k)
    ax.set(title="FinBERT sentiment probabilities over all events", xlabel="probability", ylabel="events")
    ax.legend()
    save(fig, "06_sentiment_distribution")
    dom = ev[["sent_positive", "sent_neutral", "sent_negative"]].idxmax(axis=1).str.replace("sent_", "")
    summary["dominant_sentiment"] = dom.value_counts().to_dict()

    # 7. Target class balance by split and sample type
    fig, ax = plt.subplots(figsize=(7, 3.4))
    groups = [(sp_, ie) for sp_ in ("train", "val", "test") for ie in (True, False)]
    up = [s[(s.split == a) & (s.is_event == b)].y.mean() for a, b in groups]
    ax.bar(range(6), up, color=[SPLIT_COLOR[a] for a, _ in groups], width=0.6)
    ax.axhline(0.5, color=INK2, ls="--", lw=1)
    ax.set_xticks(range(6), [f"{a}\n{'event' if b else 'non-event'}" for a, b in groups])
    for i, v in enumerate(up):
        ax.text(i, v + 0.01, f"{v:.1%}", ha="center", fontsize=8, color=INK)
    ax.set(title="Share of UP labels (gold higher after 60 min)", ylim=(0, 0.7))
    save(fig, "07_target_balance")

    # 8. Split statistics table (as figure + json)
    rows = []
    for k in ("train", "val", "test"):
        d = sp[k]
        rows.append([k, d["n_samples"], d["n_event"], d["n_non_event"], d["first_cutoff"][:10], d["last_cutoff"][:10], f"{d['frac_up']:.1%}"])
    fig, ax = plt.subplots(figsize=(8, 1.4))
    ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=["split", "samples", "events", "non-events", "from", "to", "UP"], loc="center")
    tb.scale(1, 1.4)
    save(fig, "08_split_table")
    summary["splits"] = {r[0]: dict(zip(["samples", "events", "non_events", "from", "to", "up"], r[1:])) for r in rows}

    # 9. Gold reaction around major releases: mean |cum. return| path, by category
    gold = panel["Gold_close"]
    g0 = panel.index[0]
    bar = pd.Timedelta(minutes=5)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    for i, cat in enumerate(["inflation", "labour", "monetary_policy", "growth"]):
        ss = s[s.is_event & (s.event_category == cat)]
        paths = []
        for c in ss.cutoff:
            p = ((c - g0) // bar)
            w = gold.iloc[p - 35: p + 13].to_numpy()          # window + horizon (for EDA only)
            if np.isnan(w[23]) or np.isnan(w).mean() > 0.1:
                continue
            paths.append(np.abs(np.log(w / w[23])) * 1e4)
        m = np.nanmean(paths, 0)
        ax.plot((np.arange(48) - 23) * 5, m, color=SERIES[i], label=f"{cat} (n={len(paths)})")
    nonev = s[~s.is_event].sample(min(1000, (~s.is_event).sum()), random_state=0)
    paths = []
    for c in nonev.cutoff:
        p = ((c - g0) // bar)
        w = gold.iloc[p - 35: p + 13].to_numpy()
        if not np.isnan(w[23]):
            paths.append(np.abs(np.log(w / w[23])) * 1e4)
    ax.plot((np.arange(48) - 23) * 5, np.nanmean(paths, 0), color=INK2, ls="--", label="non-event")
    ax.axvline(0, color=INK2, lw=1)
    ax.axvline(60, color=INK2, lw=1, ls=":")
    ax.text(1, ax.get_ylim()[1] * 0.95, "event", color=INK2, fontsize=8)
    ax.text(61, ax.get_ylim()[1] * 0.95, "cutoff", color=INK2, fontsize=8)
    ax.set(title="Gold: mean |move| from the pre-event price, by event type", xlabel="minutes from event",
           ylabel="basis points")
    ax.legend(fontsize=8)
    save(fig, "09_gold_reaction_by_category")

    # 10. Example reactions: largest gold moves on CPI / NFP / FOMC days
    big = s[s.is_event & s.event_name.str.contains("CPI \\(MoM\\)|Nonfarm Payrolls|Fed Interest Rate", regex=True)].copy()
    rc = []
    for c in big.cutoff:
        p = ((c - g0) // bar)
        rc.append(abs(np.log(gold.iloc[p] / gold.iloc[p - 12])))
    big["react"] = rc
    top = big.nlargest(6, "react")
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.2), sharex=True)
    for ax, r in zip(axes.flat, top.itertuples()):
        p = ((r.cutoff - g0) // bar)
        w = gold.iloc[p - 35: p + 13]
        t = (np.arange(len(w)) - 23) * 5
        ax.plot(t, w.to_numpy(), color=ASSET_COLOR["Gold"])
        ax.axvline(0, color=INK2, lw=1)
        ax.axvline(60, color=INK2, lw=1, ls=":")
        ax.axvspan(60, 120, color=GRID, alpha=0.6, lw=0)
        ax.set_title(f"{r.event_name[:28]}\n{r.tau.tz_convert('America/New_York'):%Y-%m-%d %H:%M} ET", fontsize=8.5)
    for ax in axes[1]:
        ax.set_xlabel("minutes from event")
    fig.suptitle("Largest gold reactions to CPI / payrolls / Fed decisions (shaded = forecast horizon)", fontsize=10)
    save(fig, "10_example_reactions")

    (ROOT / "reports" / "eda_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    print(f"EDA: {len(list(FIG.glob('*.png')))} figures in {FIG}")


if __name__ == "__main__":
    build()
