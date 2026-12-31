"""Paper-revision tables and figures 5.1 (flow), 5.3 (missingness), 5.5 (sample distribution).

Every number is read from the build outputs. Writes reports/tables/*.md and reports/figures/revision/*.png.
Usage:  python -m src.visualization.revision_tables
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.preprocessing.samples import ASSETS, BAR, PROC, ROOT, ns, pick_anchors
from src.visualization.eda import ASSET_COLOR, GRID, INK, INK2

TAB, FIG = ROOT / "reports" / "tables", ROOT / "reports" / "figures" / "revision"
SPLITS = ("train", "val", "test")


def table4(s):
    rows = {"Total samples": s.split, "Event samples": s[s.is_event].split, "Non-event samples": s[~s.is_event].split,
            "UP samples (y = 1)": s[s.y == 1].split, "DOWN samples (y = 0, includes ties)": s[s.y == 0].split,
            "Event samples, UP": s[s.is_event & (s.y == 1)].split, "Non-event samples, UP": s[~s.is_event & (s.y == 1)].split}
    for c in s[s.is_event].event_category.value_counts().index:
        rows[f"{c.replace('_', ' ').capitalize()} events"] = s[s.event_category == c].split
    L = ["# Table 4. Sample distribution", "", "| Parameter | Train | Validation | Test | Total |", "|---|---|---|---|---|"]
    for k, v in rows.items():
        n = v.value_counts().reindex(SPLITS, fill_value=0)
        L.append(f"| {k} | " + " | ".join(f"{x:,}" for x in n) + f" | {n.sum():,} |")
    g = s.groupby("split").cutoff.agg(["min", "max"])
    L.append("| Period (cutoffs) | " + " | ".join(f"{g.loc[k, 'min']:%Y-%m-%d} to {g.loc[k, 'max']:%Y-%m-%d}" for k in SPLITS) + " | |")
    L += ["", "Category = category of the anchor event. Generated from `samples.parquet` / `splits.json`."]
    (TAB / "table4_sample_distribution.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def flow(s, sj):
    b = sj["build_stats"]
    d = b["event_sample_drops"]
    per = json.loads((ROOT / "configs" / "data_config.json").read_text())["non_event"]["per_event"]
    n_ev, n_ne = int(s.is_event.sum()), int((~s.is_event).sum())
    dropped = d["outside_data_range"] + d["too_many_missing_bars"] + d["asset_missing_at_cutoff"] + d["gold_missing_at_target"]
    # every removal must add up, otherwise the figure would be wrong
    assert b["anchors_total"] - dropped - b["event_samples_purged"] == n_ev
    assert per * n_ev - b["non_event_matching"]["unmatched"] == n_ne
    fig, ax = plt.subplots(figsize=(10, 9.4))
    ax.set(xlim=(0, 10), ylim=(0, 10.2)); ax.axis("off")

    def box(x, y, w, h, title, body, dashed=False):
        ax.add_patch(plt.Rectangle((x, y), w, h, fc="white", ec=INK2, lw=1.2, ls="--" if dashed else "-"))
        ax.text(x + w / 2, y + h - 0.17, title, ha="center", va="top", fontsize=9.5, weight="bold", color=INK)
        ax.text(x + w / 2, y + h - 0.47, body, ha="center", va="top", fontsize=8.3, color=INK, linespacing=1.35)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.2))

    box(0.2, 8.9, 4.6, 1.2, "Market data, 2019-2025", "Gold, USD, S&P 500, Brent: HistData (1 min)\nUS T-Bond: Dukascopy (1 min, event days)")
    box(5.2, 8.9, 4.6, 1.2, "Economic calendar", f"{b['events_total']:,} timed US releases\nactual, forecast, previous")
    box(0.2, 7.1, 4.6, 1.2, "Market preprocessing", "UTC, 5-minute close-labelled bars,\nobservation masks, 12 features per asset")
    box(5.2, 7.1, 4.6, 1.2, "Event processing", "7 categories, surprise, FinBERT text encoding\nreleases within 60 min share one anchor")
    box(0.2, 4.9, 4.6, 1.5, "Non-event candidates", f"{b['non_event_candidates']:,} clean cutoffs, no event in [c-3h, c]\n"
        f"matched {per} per event on New York time slot\n{per * n_ev:,} planned, {b['non_event_matching']['unmatched']:,} without a match")
    box(5.2, 4.9, 4.6, 1.5, f"Event anchors: {b['anchors_total']:,}", f"removed: {d['too_many_missing_bars']} with >10% missing bars in an asset,\n"
        f"{d['asset_missing_at_cutoff']} asset missing at cutoff, {d['gold_missing_at_target']} gold missing at target,\n"
        f"{b['event_samples_purged']} purged at a split boundary")
    box(0.2, 3.5, 4.6, 0.8, f"Non-event samples: {n_ne:,}", "36 bars x 5 assets")
    box(5.2, 3.5, 4.6, 0.8, f"Event samples: {n_ev:,}", "24 pre-event + 12 reaction bars")
    box(0.9, 1.8, 8.2, 1.1, f"Chronological split with purging and 24 h embargo: {len(s):,} samples",
        "   ".join(f"{t} {sj[k]['n_samples']:,} ({sj[k]['n_event']:,} events)" for t, k in zip(("Train", "Validation", "Test"), SPLITS))
        + "\nscalers, PCA and surprise scale fitted on train only")
    box(2.4, 0.15, 5.2, 1.05, "Model input", "market, event, macro and reaction tensors\nto RC-DGNN and all baselines", dashed=True)
    for x in (2.5, 7.5):
        arrow(x, 8.9, x, 8.3); arrow(x, 7.1, x, 6.4); arrow(x, 4.9, x, 4.3); arrow(x, 3.5, x, 2.9)
    arrow(5.2, 5.65, 4.8, 5.65); arrow(4.8, 7.35, 5.2, 6.2); arrow(5, 1.8, 5, 1.2)
    fig.savefig(FIG / "data_pipeline_flow.png", dpi=200); plt.close(fig)


def missingness(s):
    panel = pd.read_parquet(PROC / "raw_aligned_market.parquet", columns=[f"{a}_observed" for a in ASSETS])
    panel.columns = ASSETS
    feats = pd.read_parquet(PROC / "market_features.parquet")
    names = json.loads((PROC / "feature_schema.json").read_text())["market_features"]
    ny = panel.index.tz_convert("America/New_York")
    wk = ny.dayofweek < 5
    ev = pick_anchors(pd.read_parquet(PROC / "events.parquet"))
    tau = ev[ev.event_id == ev.anchor_id].tau
    evday = np.isin(ny.date, tau.dt.tz_convert("America/New_York").dt.date.unique())
    pos = ((tau - panel.index[0]) // BAR).to_numpy().astype(np.int64)
    k = np.arange(-24, 37)
    keep = (pos + k[0] >= 0) & (pos + k[-1] < len(panel))
    around = 1 - panel.to_numpy()[pos[keep][:, None] + k].mean(0)
    spos = ((s.cutoff - panel.index[0]) // BAR).to_numpy().astype(np.int64)
    inside = 1 - panel.to_numpy()[spos[:, None] + np.arange(-35, 1)].mean((0, 1))
    pct = lambda v: " | ".join(f"{x:.1%}" for x in v)
    L = ["# Missing market observations", "", "Share of 5-minute bars with no quote. Weekends excluded.", "",
         "| Scope | " + " | ".join(ASSETS) + " |", "|---" * 6 + "|",
         f"| All weekday bars | {pct(1 - panel[wk].mean())} |",
         f"| Weekday bars on event days | {pct(1 - panel[wk & evday].mean())} |",
         f"| 60 min before a release (all {keep.sum():,} anchors) | {pct(around[(k > -12) & (k <= 0)].mean(0))} |",
         f"| 60 min after a release (all {keep.sum():,} anchors) | {pct(around[(k > 0) & (k <= 12)].mean(0))} |",
         f"| Inside the {len(s):,} final model windows | {pct(inside)} |", "",
         "Bonds were downloaded for event days only, so the first row overstates the gap that matters for the samples.", "",
         "## By year (weekdays, 08:00-15:00 New York, event days)", "", "| Year | " + " | ".join(ASSETS) + " |", "|---" * 6 + "|"]
    m = wk & evday & (ny.hour >= 8) & (ny.hour < 15)
    for y, g in (1 - panel[m].groupby(ny[m].year).mean()).iterrows():
        L.append(f"| {y} | {pct(g)} |")
    L += ["", "The 2023 gap comes from the vendor: HistData files for February to July 2023 have multi-hour holes in all four of its",
          "assets, and the vendor's own gap report lists them. It makes the 2023 event sample smaller than in other years.", "",
          "## By feature", "", "Share of observed bars where the feature is still undefined (indicator warm-up or missing earlier bars).", "",
          "| Feature | " + " | ".join(ASSETS) + " |", "|---" * 6 + "|"]
    for f in names:
        L.append(f"| `{f}` | " + pct([feats[f"{a}__{f}"][panel[a].to_numpy()].isna().mean() for a in ASSETS]) + " |")
    L += ["", "Figures: `reports/figures/revision/missing_by_hour.png`, `missing_around_events.png`.",
          "Leave-one-asset-out runs: `make_loaders(mask_assets=[\"Oil\"])`."]
    (TAB / "missingness.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))

    h = 1 - panel[wk & evday].groupby(ny[wk & evday].hour).mean()
    for data, x, xl, name in ((h, h.index, "New York hour, event days", "missing_by_hour"),
                              (pd.DataFrame(around, columns=ASSETS), k * 5, "Minutes from release", "missing_around_events")):
        fig, ax = plt.subplots(figsize=(8, 3.6))
        for a in ASSETS:
            ax.plot(x, data[a].to_numpy() * 100, color=ASSET_COLOR[a], lw=1.6, label=a)
        if name == "missing_around_events":
            ax.axvline(0, color=INK2, lw=1); ax.axvline(60, color=INK2, lw=1, ls=":")
        ax.set(xlabel=xl, ylabel="Missing bars (%)", ylim=(0, None))
        ax.legend(ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.14))
        fig.savefig(FIG / f"{name}.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    s = pd.read_parquet(PROC / "samples.parquet")
    table4(s)
    flow(s, json.loads((PROC / "splits.json").read_text()))
    missingness(s)
