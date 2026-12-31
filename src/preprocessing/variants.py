"""Dataset variants for the revision experiments. The frozen main dataset is never modified.

  fold1..fold3        expanding-window walk-forward splits (test years 2023, 2024, 2025)
  window15..window90  reaction window of 15/30/45/60/90 min, each with its own cutoff tau+W and
                      its own label window [cutoff, cutoff+60 min]; T = 24 + W/5 bars.
                      All five hold the SAME samples, so results are directly comparable.

Every variant refits scaler, PCA, surprise std and macro scaling on its own training split and is
written to data/processed/variants/<name>/ in the same file format as the main dataset, including
reaction_features.npz (Person 2's signature code applied unchanged).

Usage:  python -m src.preprocessing.variants [folds] [windows]     (default: folds windows)
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pandas as pd

from src.config import CFG
from src.data.fred import macro_pit
from src.preprocessing import build_tensors as bt
from src.preprocessing.samples import ASSETS, BAR, PRE, PROC, assign_split, ns
from src.reaction.signature import _fill_asset

VAR = PROC / "variants"
FOLDS = {"fold1": 2022, "fold2": 2023, "fold3": 2024}        # validation year; test = next year
WINDOWS = [15, 30, 45, 60, 90]
HB = 12                                                      # label horizon in bars (60 min)


def reaction(raw, obs, is_event):
    """Person 2's per-asset signature for any window length (k is still divided by 12 bars)."""
    vals = np.zeros((*raw.shape, 7), np.float32)
    mask = np.zeros(vals.shape, bool)
    for i in np.flatnonzero(is_event):
        for a in range(raw.shape[2]):
            p = raw[i, :, a].astype(np.float64)
            lp = np.where(obs[i, :, a] & np.isfinite(p) & (p > 0), np.log(np.where(p > 0, p, 1.0)), np.nan)
            _fill_asset(lp, vals[i, :, a], mask[i, :, a])
    return vals, mask


def scaled_macro_pit(s):
    m = macro_pit(s.cutoff).to_numpy()
    tr = (s.split == "train").to_numpy()
    return ((m - m[tr].mean(0)) / m[tr].std(0)).astype(np.float32)


def split_json(s, note):
    out = {"rule": note}
    for k in ("train", "val", "test"):
        g = s[s.split == k]
        out[k] = {"n_samples": len(g), "n_event": int(g.is_event.sum()), "n_non_event": int((~g.is_event).sum()),
                  "first_cutoff": str(g.cutoff.min()), "last_cutoff": str(g.cutoff.max()),
                  "frac_up": round(float(g.y.mean()), 4), "sample_ids": g.sample_id.tolist()}
    return out


def write(name, s, ew, feats, panel, fnames, T, note):
    s = s.reset_index(drop=True)
    s["idx"] = np.arange(len(s))
    g = s.groupby("split").cutoff.agg(["min", "max"]).reindex(["train", "val", "test"])
    assert (g["max"].to_numpy()[:-1] < g["min"].to_numpy()[1:]).all()
    ew = ew[ew.sample_id.isin(s.sample_id)]
    arrays, fitted = bt.compute(s, ew, feats, panel, fnames, T)
    d = VAR / name
    d.mkdir(parents=True, exist_ok=True)
    bt.save(d, arrays, fitted)
    rx, rm = reaction(arrays["raw_close"], arrays["bar_observed"], s.is_event.to_numpy())
    np.savez_compressed(d / "reaction_features.npz", X_reaction=rx, reaction_mask=rm, sample_id=arrays["sample_id"])
    np.savez_compressed(d / "macro_pit.npz", X_macro=scaled_macro_pit(s), sample_id=arrays["sample_id"])
    s.to_parquet(d / "samples.parquet", index=False)
    ew.to_parquet(d / "event_windows.parquet", index=False)
    sj = split_json(s, note)
    (d / "splits.json").write_text(json.dumps(sj, indent=1))
    print(f"{name:9s} T={T}", {k: (sj[k]["n_samples"], sj[k]["n_event"], sj[k]["frac_up"]) for k in ("train", "val", "test")})


def folds(s, ew, feats, panel, fnames):
    for name, vy in FOLDS.items():
        b1, b2, end = (pd.Timestamp(f"{y}-01-01", tz="UTC") for y in (vy, vy + 1, vy + 2))
        f = s.copy()
        f["split"] = assign_split(f.cutoff, b1, b2)
        f = f[(f.split != "drop") & (f.target_time < end)]
        write(name, f, ew, feats, panel, fnames, 36,
              f"train 2019-{vy - 1}, val {vy}, test {vy + 1}; purge and 24 h embargo as in the main split")


def window_events(s, ev, T):
    """Every event visible inside each sample window, with its first visible bar."""
    label = ev.timestamp_utc.dt.floor("5min") + BAR
    o = np.argsort(ns(label), kind="stable")
    lab, ids = ns(label)[o], ev.event_id.to_numpy()[o]
    ws, c = ns(s.window_start), ns(s.cutoff)
    lo, hi = np.searchsorted(lab, ws, "left"), np.searchsorted(lab, c, "right")
    rows = []
    for i, (sid, eid) in enumerate(zip(s.sample_id, s.event_id)):
        for k in range(lo[i], hi[i]):
            fb = int((lab[k] - ws[i]) // BAR.value)
            rows.append((sid, ids[k], fb, "anchor" if ids[k] == eid else "pre_window" if fb < PRE else "secondary"))
    return pd.DataFrame(rows, columns=["sample_id", "event_id", "first_bar", "role"])


def windows(s, ew, feats, panel, fnames):
    ev = pd.read_parquet(PROC / "events.parquet")
    obs = np.stack([panel[f"{a}_observed"].to_numpy() for a in ASSETS], 1)
    gold, G = panel["Gold_close"].to_numpy(), len(panel)
    built, ok = {}, np.ones(len(s), bool)
    for w in WINDOWS:
        T = PRE + w // 5
        v = s.copy()
        v["cutoff"] = v.tau + pd.Timedelta(minutes=w)
        v["bar_time_max"], v["target_time"] = v.cutoff, v.cutoff + HB * BAR
        v["window_start"] = v.cutoff - (T - 1) * BAR
        c = ((v.cutoff - panel.index[0]) // BAR).to_numpy().astype(np.int64)
        inside = c + HB < G
        c = np.minimum(c, G - HB - 1)
        miss = 1 - obs[c[:, None] + np.arange(-T + 1, 1)].mean(1)
        good = inside & (miss <= CFG["missing"]["max_missing_frac"]).all(1) & obs[c].all(1) & obs[c + HB, 0]
        e = window_events(v, ev, T)
        n = v.sample_id.map(e.groupby("sample_id").size()).fillna(0).to_numpy()
        good &= v.is_event.to_numpy() | (n == 0)             # a longer window must not make a non-event eventful
        v["gold_close_c"], v["gold_close_h"] = gold[c], gold[c + HB]
        v["r"] = np.log(v.gold_close_h / v.gold_close_c)
        v["y"] = (v.r > 0).astype(np.int8)
        v["first_event_bar"] = v.sample_id.map(e.groupby("sample_id").first_bar.min()).fillna(T).astype(int)
        v["n_window_events"] = n.astype(int)
        v["secondary_event_ids"] = v.sample_id.map(
            e[e.role == "secondary"].groupby("sample_id").event_id.agg(",".join)).fillna("")
        built[w], ok = (v, e, T), ok & good
    print(f"windows: {ok.sum()} of {len(s)} samples valid for every window length")
    for w, (v, e, T) in built.items():
        write(f"window{w}", v[ok], e, feats, panel, fnames, T,
              f"main split; reaction window {w} min, cutoff tau+{w}, label [cutoff, cutoff+60 min]; common sample set")


if __name__ == "__main__":
    s, ew, feats, panel, schema = bt.load_inputs()
    for step in sys.argv[1:] or ["folds", "windows"]:
        {"folds": folds, "windows": windows}[step](s, ew, feats, panel, schema["market_features"])
    np.savez_compressed(PROC / "macro_pit.npz", X_macro=scaled_macro_pit(s), sample_id=s.sample_id.to_numpy().astype(str))
