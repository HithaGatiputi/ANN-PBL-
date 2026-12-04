"""Event / non-event sample construction, labels and chronological splits.

Implements DATA_CONTRACT.md sections 2-7:
  tau    = event time floored to the 5-min grid
  c      = tau + 60 min (prediction cutoff), h = c + 60 min (target time)
  window = 36 bars labelled tau-115 .. c  (24 pre-event + 12 reaction)
  y      = 1 if ln(P_h / P_c) > 0 on raw gold closes, else 0

Outputs (data/processed/):
  samples.parquet        one row per sample (event and matched non-event)
  event_windows.parquet  every event that falls inside a sample window, with its first bar
  splits.json            boundaries + sample_id lists per split
Usage:  python -m src.preprocessing.samples
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
from src.config import CFG  # noqa: E402
PROC = ROOT / "data" / "processed"
EVENTS = ROOT / "data" / "interim" / "events_clean.parquet"

BAR = pd.Timedelta(minutes=CFG["bar_minutes"])
PRE, POST = CFG["window"]["pre_bars"], CFG["window"]["post_bars"]
T = PRE + POST                                   # 36
H = CFG["window"]["horizon_minutes"] // CFG["bar_minutes"]  # 12 bars
SPAN_BEFORE_C = T * BAR                          # window data starts at c - 180 min
ASSETS = [a["name"] for a in CFG["assets"]]


# ---------------------------------------------------------------- helpers
def ns(x) -> np.ndarray:
    """tz-aware timestamps (Series / Index / Timestamp) -> int64 nanoseconds since epoch, UTC."""
    if isinstance(x, pd.Timestamp):
        return np.int64(x.as_unit("ns").value)
    return pd.DatetimeIndex(x).tz_convert("UTC").as_unit("ns").asi8   # pandas 3 may store us/s units


def load_panel():
    panel = pd.read_parquet(PROC / "raw_aligned_market.parquet")
    obs = np.stack([panel[f"{a}_observed"].to_numpy() for a in ASSETS], axis=1)  # [G, N]
    gold = panel["Gold_close"].to_numpy()
    return panel.index, obs, gold


def window_quality(grid, obs, c_pos: np.ndarray) -> pd.DataFrame:
    """Missing-bar checks for windows ending at grid positions c_pos (vectorised)."""
    G = len(grid)
    csum = np.vstack([np.zeros((1, obs.shape[1])), np.cumsum(obs, axis=0)])  # [G+1, N]
    ok_range = (c_pos - T + 1 >= 0) & (c_pos + H < G)
    cp = np.clip(c_pos, T - 1, G - H - 1)
    n_obs = csum[cp + 1] - csum[cp + 1 - T]                          # observed bars per asset
    miss_frac = 1 - n_obs / T
    obs_c = obs[cp]                                                   # every asset at c
    gold_h = obs[cp + H, 0]
    max_miss = CFG["missing"]["max_missing_frac"]
    q = pd.DataFrame({
        "in_range": ok_range,
        "assets_ok": (miss_frac <= max_miss).all(axis=1),
        "all_obs_at_c": obs_c.all(axis=1),
        "gold_obs_at_h": gold_h,
    })
    for i, a in enumerate(ASSETS):
        q[f"miss_{a}"] = miss_frac[:, i]
    q["valid"] = q.in_range & q.assets_ok & q.all_obs_at_c & q.gold_obs_at_h
    return q


def pick_anchors(ev: pd.DataFrame) -> pd.DataFrame:
    """First event of each cluster; later events within 60 min become secondary."""
    ev = ev.sort_values("timestamp_utc").copy()
    ev["tau"] = ev.timestamp_utc.dt.floor(BAR)
    anchor_of, cur, cur_tau = [], None, None
    for eid, tau in zip(ev.event_id, ev.tau):
        if cur is None or tau - cur_tau >= pd.Timedelta(minutes=60):
            cur, cur_tau = eid, tau
        anchor_of.append(cur)
    ev["anchor_id"] = anchor_of
    return ev


def assign_split(cutoff: pd.Series, b1, b2) -> np.ndarray:
    emb = pd.Timedelta(hours=CFG["split"]["embargo_hours"])
    start, end = cutoff - SPAN_BEFORE_C, cutoff + H * BAR
    split = np.where(cutoff < b1, "train", np.where(cutoff < b2, "val", "test")).astype(object)
    for b in (b1, b2):
        crosses = ((start < b) & (end >= b)).to_numpy()
        embargoed = ((cutoff >= b) & (cutoff < b + emb)).to_numpy()
        split[crosses | embargoed] = "drop"
    return split


def et_slot(ts: pd.Series):
    et = ts.dt.tz_convert("America/New_York")
    slot = et.dt.hour * 60 + (et.dt.minute // CFG["non_event"]["slot_minutes"]) * CFG["non_event"]["slot_minutes"]
    return et.dt.weekday.to_numpy(), slot.to_numpy()


# ---------------------------------------------------------------- main
def build():
    grid, obs, gold = load_panel()
    g0 = grid[0]
    pos_of = lambda ts: ((ts - g0) // BAR).astype(np.int64)  # noqa: E731  grid position of a label
    ev_all = pd.read_parquet(EVENTS)
    ev = pick_anchors(ev_all)
    stats = {"events_total": int(len(ev)), "anchors_total": int(ev.event_id.eq(ev.anchor_id).sum())}

    # ---- event samples
    anc = ev[ev.event_id == ev.anchor_id].copy()
    anc["cutoff"] = anc.tau + POST * BAR
    anc = anc[(anc.cutoff - SPAN_BEFORE_C >= grid[0]) & (anc.cutoff + H * BAR <= grid[-1])]
    q = window_quality(grid, obs, pos_of(anc.cutoff).to_numpy())
    q.index = anc.index
    drop_reasons = {
        "outside_data_range": int((~q.in_range).sum()),
        "too_many_missing_bars": int((q.in_range & ~q.assets_ok).sum()),
        "asset_missing_at_cutoff": int((q.in_range & q.assets_ok & ~q.all_obs_at_c).sum()),
        "gold_missing_at_target": int((q.in_range & q.assets_ok & q.all_obs_at_c & ~q.gold_obs_at_h).sum()),
    }
    worst = q.loc[q.in_range & ~q.assets_ok, [f"miss_{a}" for a in ASSETS]]
    drop_reasons["missing_by_asset"] = {a: int((worst[f"miss_{a}"] > CFG["missing"]["max_missing_frac"]).sum()) for a in ASSETS}
    stats["event_sample_drops"] = drop_reasons
    anc = anc[q.valid]

    # ---- split boundaries from event-sample cutoffs (end of UTC day at 70% / 85%)
    cs = anc.cutoff.sort_values().reset_index(drop=True)
    n = len(cs)
    if n < 100:
        raise SystemExit(f"only {n} valid event samples - market data incomplete? see stats: {drop_reasons}")
    b1 = cs.iloc[int(np.ceil(CFG["split"]["train"] * n)) - 1].normalize() + pd.Timedelta(days=1)
    b2 = cs.iloc[int(np.ceil((CFG["split"]["train"] + CFG["split"]["val"]) * n)) - 1].normalize() + pd.Timedelta(days=1)
    anc["split"] = assign_split(anc.cutoff, b1, b2)
    stats["event_samples_purged"] = int((anc.split == "drop").sum())
    anc = anc[anc.split != "drop"]

    # ---- non-event candidates: every grid cutoff with no event in [c - 3h, c]
    cand_c = pd.Series(grid[(grid.minute % 5 == 0)])
    qn = window_quality(grid, obs, pos_of(cand_c).to_numpy())
    cand = pd.DataFrame({"cutoff": cand_c})[qn.valid.to_numpy()]
    # Only UTC days that carry an event (the bond download covers exactly these days, see
    # src/data/dukascopy.py), so the sample set does not depend on how many extra days exist.
    t_ev = ev_all.timestamp_utc
    ev_days = set(t_ev.dt.date) | set((t_ev - pd.Timedelta(hours=4)).dt.date) | set((t_ev + pd.Timedelta(hours=2)).dt.date)
    cand = cand[cand.cutoff.dt.date.isin(ev_days)]
    et_times = np.sort(ns(ev_all.timestamp_utc))
    excl = pd.Timedelta(hours=CFG["non_event"]["exclusion_hours_before_cutoff"])
    lo = np.searchsorted(et_times, ns(cand.cutoff - excl), side="left")
    hi = np.searchsorted(et_times, ns(cand.cutoff), side="right")
    cand = cand[hi == lo]
    cand["split"] = assign_split(cand.cutoff, b1, b2)
    cand = cand[cand.split != "drop"].reset_index(drop=True)
    cand["wd"], cand["slot"] = et_slot(cand.cutoff)
    stats["non_event_candidates"] = int(len(cand))

    # ---- match 2 non-events per event: same split, ET weekday + 30-min slot, nearest date
    anc["wd"], anc["slot"] = et_slot(anc.cutoff)
    used = np.zeros(len(cand), bool)
    groups = {k: g.index.to_numpy() for k, g in cand.groupby(["split", "wd", "slot"])}
    groups_any_day = {k: g.index.to_numpy() for k, g in cand.groupby(["split", "slot"])}
    cand_t = ns(cand.cutoff) // 60_000_000_000          # minutes
    rows, levels = [], {"weekday_and_slot": 0, "slot_only": 0, "unmatched": 0}
    per = CFG["non_event"]["per_event"]
    for r in anc.sort_values("cutoff").itertuples():
        t = ns(r.cutoff) // 60_000_000_000
        got = []
        for level, pool in (("weekday_and_slot", groups.get((r.split, r.wd, r.slot))),
                            ("slot_only", groups_any_day.get((r.split, r.slot)))):
            if pool is None or len(got) == per:
                continue
            free = pool[~used[pool]]
            if len(free) == 0:
                continue
            order = free[np.lexsort((cand_t[free], np.abs(cand_t[free] - t)))]
            for j in order[: per - len(got)]:
                used[j] = True
                got.append(j)
                levels[level] += 1
                rows.append({"cand": j, "matched_event_id": r.event_id, "match_level": level,
                             "match_days": abs(int(cand_t[j] - t)) / 1440})
        levels["unmatched"] += per - len(got)
    stats["non_event_matching"] = levels
    ne = cand.loc[[r["cand"] for r in rows], ["cutoff", "split"]].reset_index(drop=True)
    ne = pd.concat([ne, pd.DataFrame(rows).drop(columns="cand")], axis=1)

    # ---- assemble samples
    ev_s = pd.DataFrame({
        "is_event": True, "event_id": anc.event_id.values, "tau": anc.tau.values,
        "cutoff": anc.cutoff.values, "split": anc.split.values, "event_category": anc.category.values,
        "event_name": anc.event.values, "matched_event_id": None, "match_level": None, "match_days": np.nan,
    })
    ne_s = pd.DataFrame({
        "is_event": False, "event_id": None, "tau": ne.cutoff - POST * BAR, "cutoff": ne.cutoff,
        "split": ne.split, "event_category": "none", "event_name": "", "matched_event_id": ne.matched_event_id,
        "match_level": ne.match_level, "match_days": ne.match_days,
    })
    s = pd.concat([ev_s, ne_s], ignore_index=True)
    for col in ("tau", "cutoff"):
        s[col] = pd.to_datetime(s[col], utc=True)
    s["target_time"] = s.cutoff + H * BAR
    s["window_start"] = s.cutoff - (T - 1) * BAR       # first bar label in the window
    s["bar_time_max"] = s.cutoff                      # last input bar label
    s = s.sort_values(["cutoff", "is_event"], ascending=[True, False]).reset_index(drop=True)
    s.insert(0, "sample_id", [f"{'E' if e else 'N'}{i:06d}" for i, e in enumerate(s.is_event)])

    # ---- labels from raw gold closes
    pc, ph = gold[pos_of(s.cutoff)], gold[pos_of(s.target_time)]
    s["gold_close_c"], s["gold_close_h"] = pc, ph
    s["r"] = np.log(ph / pc)
    tie_rate = float((s.r == 0).mean())
    stats["tie_rate"] = tie_rate
    if tie_rate >= 0.01:
        stats["ties_dropped"] = int((s.r == 0).sum())
        s = s[s.r != 0].reset_index(drop=True)
    s["y"] = (s.r > 0).astype(np.int8)

    # ---- events inside each window (anchor, secondary after tau, earlier ones in the pre-window)
    ev_first_label = ev_all.timestamp_utc.dt.floor(BAR) + BAR  # first bar containing the release
    ev_lab = ns(ev_first_label)
    order = np.argsort(ev_lab)
    ev_lab_sorted = ev_lab[order]
    win = []
    for r in s.itertuples():
        lo_ = np.searchsorted(ev_lab_sorted, ns(r.window_start), side="left")
        hi_ = np.searchsorted(ev_lab_sorted, ns(r.cutoff), side="right")
        for k in order[lo_:hi_]:
            fb = int((ev_first_label.iloc[k] - r.window_start) // BAR)
            eid = ev_all.event_id.iloc[k]
            role = "anchor" if eid == r.event_id else ("pre_window" if fb < PRE else "secondary")
            win.append({"sample_id": r.sample_id, "event_id": eid, "first_bar": fb, "role": role})
    ew = pd.DataFrame(win, columns=["sample_id", "event_id", "first_bar", "role"])
    fb = ew.groupby("sample_id").first_bar.min()
    s["first_event_bar"] = s.sample_id.map(fb).fillna(T).astype(int)   # T = no event in window
    s["n_window_events"] = s.sample_id.map(ew.groupby("sample_id").size()).fillna(0).astype(int)
    s["secondary_event_ids"] = s.sample_id.map(
        ew[ew.role == "secondary"].groupby("sample_id").event_id.agg(lambda x: ",".join(x))).fillna("")
    s["idx"] = np.arange(len(s))

    _validate(s, ew, b1, b2)

    s.to_parquet(PROC / "samples.parquet", index=False)
    ew.to_parquet(PROC / "event_windows.parquet", index=False)
    splits = {
        "boundaries_utc": {"train_val": str(b1), "val_test": str(b2)},
        "embargo_hours": CFG["split"]["embargo_hours"],
        "rule": "boundaries at end of UTC day where 70%/85% of valid event-sample cutoffs lie before; "
                "samples whose [c-180min, c+60min] span crosses a boundary or whose c is within 24h after one are dropped",
    }
    for sp in ("train", "val", "test"):
        part = s[s.split == sp]
        splits[sp] = {
            "n_samples": int(len(part)), "n_event": int(part.is_event.sum()), "n_non_event": int((~part.is_event).sum()),
            "first_cutoff": str(part.cutoff.min()), "last_cutoff": str(part.cutoff.max()),
            "frac_up": round(float(part.y.mean()), 4),
            "sample_ids": part.sample_id.tolist(),
        }
    splits["build_stats"] = stats
    (PROC / "splits.json").write_text(json.dumps(splits, indent=1, default=str))
    print(json.dumps({k: v for k, v in splits.items() if k not in ("train", "val", "test")}, indent=1, default=str))
    for sp in ("train", "val", "test"):
        print(sp, {k: v for k, v in splits[sp].items() if k != "sample_ids"})
    return s


def _validate(s, ew, b1, b2):
    assert s.sample_id.is_unique
    assert (s.bar_time_max <= s.cutoff).all()
    assert (s.target_time - s.cutoff == H * BAR).all()
    assert ((s.window_start + (T - 1) * BAR) == s.cutoff).all()
    order = ["train", "val", "test"]
    g = s.groupby("split").cutoff.agg(["min", "max"]).reindex(order)
    assert (g["max"].to_numpy()[:-1] < g["min"].to_numpy()[1:]).all(), "splits overlap in time"
    span_end = s.target_time
    span_start = s.cutoff - SPAN_BEFORE_C
    for b in (b1, b2):
        assert not ((span_start < b) & (span_end >= b)).any(), "a sample crosses a split boundary"
    ev = s[s.is_event]
    assert (ev.first_event_bar <= PRE).all()
    anchors = ew[ew.role == "anchor"]
    assert len(anchors) == len(ev) and (anchors.first_bar == PRE).all(), "anchor must enter at bar 24 (label tau+5)"
    assert (s[~s.is_event].n_window_events == 0).all(), "non-event window contains an event"
    assert ((s.r > 0) == (s.y == 1)).all()
    assert s.r.notna().all()


if __name__ == "__main__":
    build()
