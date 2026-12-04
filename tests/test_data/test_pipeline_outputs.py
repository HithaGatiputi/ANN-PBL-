"""Contract checks on the built dataset (DATA_CONTRACT.md section 12).

Run after the pipeline:  .venv/bin/python -m pytest tests/test_data -q
"""
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
PROC = ROOT / "data" / "processed"
BAR = pd.Timedelta(minutes=5)

pytestmark = pytest.mark.skipif(not (PROC / "tensors.npz").exists(), reason="pipeline not built yet")


@pytest.fixture(scope="module")
def d():
    t = np.load(PROC / "tensors.npz")
    return {
        "t": {k: t[k] for k in t.files},
        "s": pd.read_parquet(PROC / "samples.parquet"),
        "ew": pd.read_parquet(PROC / "event_windows.parquet"),
        "ev": pd.read_parquet(PROC / "events.parquet"),
        "sp": json.loads((PROC / "splits.json").read_text()),
        "schema": json.loads((PROC / "feature_schema.json").read_text()),
        "panel": pd.read_parquet(PROC / "raw_aligned_market.parquet"),
    }


def test_shapes(d):
    t, sc = d["t"], d["schema"]
    S = len(d["s"])
    assert t["X_market"].shape == (S, 36, 5, sc["F"])
    assert t["bar_observed"].shape == (S, 36, 5) and t["bar_observed"].dtype == bool
    assert t["X_event"].shape == (S, 36, sc["E"])
    assert t["event_mask"].shape == (S, 36) and t["event_mask"].dtype == bool
    assert t["y"].dtype == np.float32 and t["X_market"].dtype == np.float32
    assert (t["sample_id"] == d["s"].sample_id.to_numpy()).all()


def test_asset_order(d):
    assert d["schema"]["asset_order"] == ["Gold", "USD", "Bonds", "Equities", "Oil"]


def test_no_input_after_cutoff(d):
    s = d["s"]
    assert (s.bar_time_max <= s.cutoff).all()
    assert ((s.window_start + 35 * BAR) == s.cutoff).all()


def test_raw_close_matches_panel_and_stops_at_cutoff(d):
    s, panel, rc = d["s"], d["panel"], d["t"]["raw_close"]
    rng = np.random.default_rng(0)
    for i in rng.choice(len(s), size=min(200, len(s)), replace=False):
        r = s.iloc[i]
        win = panel.loc[r.window_start: r.cutoff, "Gold_close"].to_numpy()
        assert len(win) == 36
        ok = ~np.isnan(win)
        assert np.allclose(rc[i, ok, 0], win[ok])
        assert rc[i, -1, 0] == pytest.approx(r.gold_close_c)


def test_events_only_from_their_own_bar(d):
    s, em = d["s"], d["t"]["event_mask"]
    for i, r in enumerate(s.itertuples()):
        assert not em[i, : r.first_event_bar].any()
        if r.is_event:
            assert em[i, 24:].all() and r.first_event_bar <= 24
        else:
            assert not em[i].any()


def test_event_first_bar_is_after_release(d):
    ew = d["ew"].merge(d["s"][["sample_id", "window_start"]], on="sample_id")
    ew = ew.merge(d["ev"][["event_id", "timestamp_utc"]], on="event_id")
    label = ew.window_start + ew.first_bar * BAR      # first bar label where the event is visible
    assert (label - BAR <= ew.timestamp_utc).all()    # the bar's interval contains the release
    assert (ew.timestamp_utc < label).all()           # never visible before it happened


def test_non_event_windows_are_clean(d):
    s, ev = d["s"], d["ev"]
    times = np.sort(ev.timestamp_utc.to_numpy())
    ne = s[~s.is_event]
    lo = np.searchsorted(times, (ne.cutoff - pd.Timedelta(hours=3)).to_numpy())
    hi = np.searchsorted(times, ne.cutoff.to_numpy(), side="right")
    assert (lo == hi).all()


def test_splits_chronological_disjoint_and_purged(d):
    s, sp = d["s"], d["sp"]
    g = s.groupby("split").cutoff.agg(["min", "max"]).reindex(["train", "val", "test"])
    assert (g["max"].to_numpy()[:-1] < g["min"].to_numpy()[1:]).all()
    ids = [set(sp[k]["sample_ids"]) for k in ("train", "val", "test")]
    assert not (ids[0] & ids[1]) and not (ids[1] & ids[2]) and not (ids[0] & ids[2])
    assert set().union(*ids) == set(s.sample_id)
    for b in sp["boundaries_utc"].values():
        b = pd.Timestamp(b)
        assert not ((s.cutoff - 36 * BAR < b) & (s.target_time >= b)).any()
        assert not ((s.cutoff >= b) & (s.cutoff < b + pd.Timedelta(hours=24))).any()


def test_labels(d):
    s = d["s"]
    assert np.allclose(s.r, np.log(s.gold_close_h / s.gold_close_c))
    assert ((s.r > 0) == (s.y == 1)).all()
    assert (d["t"]["y"] == s.y.to_numpy()).all()


def test_scaler_and_pca_fit_on_train_only(d):
    s = d["s"]
    t = d["t"]
    tr = (s.split == "train").to_numpy()
    obs = t["bar_observed"][tr]
    x = t["X_market"][tr][obs]                         # [rows, F]
    assert np.abs(x.mean(0)).max() < 0.15            # ~0 mean on train (clipping/zeros shift slightly)
    with open(PROC / "pca.pkl", "rb") as f:
        pca = pickle.load(f)
    assert pca.n_components_ == 32


def test_enough_events_per_split(d):
    for k in ("train", "val", "test"):
        assert d["sp"][k]["n_event"] >= 80, f"{k} has only {d['sp'][k]['n_event']} events"


def test_finite(d):
    for k in ("X_market", "X_event", "X_macro", "y"):
        assert np.isfinite(d["t"][k]).all(), k
