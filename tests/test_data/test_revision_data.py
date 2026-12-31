"""Checks for the revision datasets: folds, reaction windows, extra labels, strict macro, loader options."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.dataset import PROC, EventDataset
from src.data.fred import macro_pit

ROOT = Path(__file__).resolve().parents[2]
VAR = PROC / "variants"
FOLDS = {"fold1": 2022, "fold2": 2023, "fold3": 2024}
WINDOWS = {f"window{w}": w for w in (15, 30, 45, 60, 90)}
NAMES = [*FOLDS, *WINDOWS]
pytestmark = pytest.mark.skipif(not (VAR / "fold1" / "tensors.npz").exists(), reason="run src.preprocessing.variants first")


@pytest.fixture(scope="module", params=NAMES)
def v(request):
    d = VAR / request.param
    t = np.load(d / "tensors.npz")
    return dict(name=request.param, dir=d, s=pd.read_parquet(d / "samples.parquet"), t={k: t[k] for k in t.files},
                r=np.load(d / "reaction_features.npz"), panel=pd.read_parquet(PROC / "raw_aligned_market.parquet", columns=["Gold_close"]))


def test_variant_integrity(v):
    s, t = v["s"], v["t"]
    T = t["X_market"].shape[1]
    assert (t["sample_id"] == s.sample_id).all() and (v["r"]["sample_id"] == s.sample_id).all()
    assert (s.bar_time_max <= s.cutoff).all() and (s.target_time == s.cutoff + pd.Timedelta(minutes=60)).all()
    assert (s.cutoff - s.window_start == (T - 1) * pd.Timedelta(minutes=5)).all()
    assert not t["event_mask"][:, :24][s.is_event & (s.first_event_bar >= 24)].any()
    assert not t["event_mask"][~s.is_event].any() and not v["r"]["reaction_mask"][~s.is_event].any()
    assert not v["r"]["reaction_mask"][:, :24].any()
    assert np.isfinite(t["X_market"]).all() and np.isfinite(t["X_macro"]).all()
    span = pd.Timedelta(minutes=60)
    g = [s[s.split == k] for k in ("train", "val", "test")]
    assert all(len(x) for x in g)
    assert (g[0].cutoff + span).max() < g[1].window_start.min() and (g[1].cutoff + span).max() < g[2].window_start.min()


def test_variant_labels_and_train_only_scaling(v):
    s, t = v["s"], v["t"]
    r = np.log(v["panel"].Gold_close.reindex(s.target_time).to_numpy() / v["panel"].Gold_close.reindex(s.cutoff).to_numpy())
    assert ((r > 0) == (s.y == 1)).all()
    assert (t["y"] == s.y).all()
    x = t["X_market"][(s.split == "train").to_numpy()][:, :, 0]
    x = x[t["bar_observed"][(s.split == "train").to_numpy()][:, :, 0]]
    assert abs(x.mean(0)).max() < 0.05


def test_fold_years():
    for name, y in FOLDS.items():
        g = pd.read_parquet(VAR / name / "samples.parquet").groupby("split").cutoff.agg(["min", "max"])
        assert g.loc["train", "max"].year < y and {g.loc["val", "min"].year, g.loc["val", "max"].year} == {y}
        assert {g.loc["test", "min"].year, g.loc["test", "max"].year} == {y + 1}


def test_windows_share_samples_and_w60_equals_main():
    ids = [pd.read_parquet(VAR / n / "samples.parquet").sample_id.tolist() for n in WINDOWS]
    assert all(i == ids[0] for i in ids)
    main, w = np.load(PROC / "tensors.npz"), np.load(VAR / "window60" / "tensors.npz")
    p = pd.Index(main["sample_id"]).get_indexer(w["sample_id"])
    for k in ("raw_close", "bar_observed", "event_mask", "y"):
        assert np.array_equal(main[k][p], w[k], equal_nan=k == "raw_close"), k
    a, b = np.load(PROC / "reaction_features.npz"), np.load(VAR / "window60" / "reaction_features.npz")
    q = pd.Index(a["sample_id"]).get_indexer(b["sample_id"])
    assert np.array_equal(a["X_reaction"][q], b["X_reaction"]) and np.array_equal(a["reaction_mask"][q], b["reaction_mask"])


def test_extra_labels():
    o = pd.read_parquet(PROC / "labels_extra.parquet")
    s = pd.read_parquet(PROC / "samples.parquet")
    assert (o.sample_id == s.sample_id).all() and (o.y_h60 == s.y).all()
    n = {o[f"y_common_h{h}"].notna().sum() for h in (15, 30, 60, 120, 240)}
    assert len(n) == 1
    assert o.y_nz050.notna().sum() < o.y_nz025.notna().sum() < o.y_nz010.notna().sum()


def test_macro_pit_known_value():
    # DGS10 for Thu 2024-03-07 is usable only from Fri 2024-03-08 18:00 New York (23:00 UTC)
    d = pd.read_csv(ROOT / "data/raw/fred/fred_daily.csv", parse_dates=["date"]).set_index("date").DGS10
    c = pd.Series(pd.to_datetime(["2024-03-08 22:55", "2024-03-08 23:00"], utc=True))
    assert macro_pit(c).DGS10.tolist() == [d["2024-03-06"], d["2024-03-07"]]


def test_loader_options():
    full = EventDataset("val")
    lab = EventDataset("val", label="y_nz050")
    assert len(lab) < len(full) and len(lab) == len(lab.sample_id) == len(lab.meta) and np.isfinite(float(lab[0]["y"]))
    assert not np.array_equal(EventDataset("val", macro="pit")[0]["X_macro"], full[0]["X_macro"])
    m = EventDataset("val", mask_assets=["Oil"])[0]
    assert not m["bar_observed"][:, 4].any() and (m["X_market"][:, 4] == 0).all() and m["bar_observed"][:, 0].any()


def test_registry_labels_exist():
    e = json.loads((ROOT / "configs/experiments.json").read_text())
    cols = pd.read_parquet(PROC / "labels_extra.parquet").columns
    data = [r["data"] for g in e.values() if isinstance(g, dict) for r in g.values() if isinstance(r, dict) and "data" in r]
    assert data and all(d.get("label", "y_h60") in cols for d in data)
    assert all(d["variant"] in NAMES for d in data if "variant" in d)
