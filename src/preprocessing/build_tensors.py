"""Turn samples into model-ready tensors (DATA_CONTRACT.md sections 3, 4.3, 8, 10).

Everything learned from data (feature scaler, FinBERT PCA, surprise std) is fitted on
TRAIN samples only and saved, then applied to all splits.

Outputs (data/processed/):
  tensors.npz   X_market [S,36,5,F] f32, bar_observed [S,36,5] bool, X_event [S,36,E] f32,
                event_mask [S,36] bool, X_macro [S,M] f32, raw_close [S,36,5] f32
                (raw closes, forward-filled at most 1 bar, NaN otherwise), y [S] f32, sample_id [S]
  scaler.pkl    per-asset StandardScaler for market features
  pca.pkl       PCA(32) on FinBERT embeddings of training events
  feature_schema.json (updated with E, K, M and layout)
Usage:  python -m src.preprocessing.build_tensors
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.data.events import CATEGORIES
from src.data.fred import SERIES as MACRO, macro_asof

ROOT = Path(__file__).resolve().parents[2]
from src.config import CFG  # noqa: E402
PROC = ROOT / "data" / "processed"
ASSETS = [a["name"] for a in CFG["assets"]]
T = CFG["window"]["pre_bars"] + CFG["window"]["post_bars"]
BAR = pd.Timedelta(minutes=CFG["bar_minutes"])
CLIP = 10.0          # scaled features are clipped to +-10 std (COVID-era outliers)
RATE_EVENTS = {"Fed Interest Rate Decision"}   # surprise in percentage points, not z-score


def window_index(grid: pd.DatetimeIndex, s: pd.DataFrame, T: int = T) -> np.ndarray:
    start = ((s.window_start - grid[0]) // BAR).to_numpy().astype(np.int64)
    return start[:, None] + np.arange(T)[None, :]          # [S, T]


def compute(s: pd.DataFrame, ew: pd.DataFrame, feats: pd.DataFrame, panel: pd.DataFrame, fnames: list, T: int = T):
    """Tensors for samples `s` (columns split, window_start, cutoff, first_event_bar, y) and their events `ew`.

    All fitted preprocessing uses rows with split == "train" of the given `s` only, so walk-forward
    folds and window variants are each fitted on their own training period.
    Returns (arrays, fitted) without writing anything.
    """
    F, N, S = len(fnames), len(ASSETS), len(s)
    assert (feats.index == panel.index).all()
    idx = window_index(panel.index, s, T)
    train = (s.split == "train").to_numpy()

    # ---- market features + observation mask
    obs = np.stack([panel[f"{a}_observed"].to_numpy() for a in ASSETS], 1)[idx]          # [S,T,N]
    X = np.stack([feats[[f"{a}__{f}" for f in fnames]].to_numpy() for a in ASSETS], 1)[idx]  # [S,T,N,F]
    scalers = {}
    for j, a in enumerate(ASSETS):
        rows = X[train][:, :, j, :][obs[train][:, :, j]]
        rows = rows[np.isfinite(rows).all(1)]
        scalers[a] = StandardScaler().fit(rows)
        flat = X[:, :, j, :].reshape(-1, F)
        X[:, :, j, :] = scalers[a].transform(flat).reshape(S, T, F)
    X = np.clip(np.nan_to_num(X, nan=0.0), -CLIP, CLIP)
    X[~obs] = 0.0                                            # unobserved bar -> neutral value, mask says so

    # ---- raw closes for reaction signatures (forward-fill at most one bar, inside the window)
    raw = np.stack([panel[f"{a}_close"].to_numpy() for a in ASSETS], 1)[idx]               # [S,T,N]
    filled = raw.copy()
    gap1 = np.isnan(raw[:, 1:]) & ~np.isnan(raw[:, :-1])
    filled[:, 1:][gap1] = raw[:, :-1][gap1]

    # ---- macro (value dated strictly before the cutoff's New York date)
    macro = macro_asof(s.cutoff).to_numpy()
    mmu, msd = np.nanmean(macro[train], 0), np.nanstd(macro[train], 0)
    X_macro = np.nan_to_num((macro - mmu) / msd, nan=0.0)

    # ---- event features
    ev = pd.read_parquet(PROC / "events.parquet").set_index("event_id")
    emb = np.load(PROC / "event_embeddings.npy")
    ew = ew.copy()
    split_of = s.set_index("sample_id").split
    ew["split"] = ew.sample_id.map(split_of)
    train_ev = ev.loc[ew[ew.split == "train"].event_id.unique()]
    pca = PCA(n_components=CFG["nlp"]["pca_dims"], random_state=CFG["seed"]).fit(emb[train_ev.emb_row])
    z_emb = pca.transform(emb).astype(np.float32)                                         # all events

    sd = train_ev[train_ev.surprise_available].groupby("event_base").surprise_raw.std()
    surprise = np.zeros(len(ev), np.float32)
    s_avail = np.zeros(len(ev), bool)
    for i, (base, raw_s, ok) in enumerate(zip(ev.event_base, ev.surprise_raw, ev.surprise_available)):
        if not ok:
            continue
        if base in RATE_EVENTS:
            surprise[i], s_avail[i] = raw_s, True
        elif base in sd.index and sd[base] > 0:
            surprise[i], s_avail[i] = np.clip(raw_s / sd[base], -5, 5), True
    cat = np.zeros((len(ev), len(CATEGORIES)), np.float32)
    cat[np.arange(len(ev)), [CATEGORIES.index(c) for c in ev.category]] = 1
    sent = ev[["sent_positive", "sent_neutral", "sent_negative"]].to_numpy(np.float32)
    row_of = {e: i for i, e in enumerate(ev.index)}

    E = z_emb.shape[1] + 3 + len(CATEGORIES) + 2
    X_event = np.zeros((S, T, E), np.float32)
    event_mask = np.zeros((S, T), bool)
    sid_pos = {sid: i for i, sid in enumerate(s.sample_id)}
    for sid, g in ew.groupby("sample_id"):
        i = sid_pos[sid]
        rows = np.array([row_of[e] for e in g.event_id])
        fb = g.first_bar.to_numpy()
        for t in range(fb.min(), T):
            act = rows[fb <= t]
            av = act[s_avail[act]]
            X_event[i, t] = np.concatenate([
                z_emb[act].mean(0), sent[act].mean(0), cat[act].max(0),
                [surprise[av].mean() if len(av) else 0.0, float(len(av) > 0)],
            ])
            event_mask[i, t] = True

    y = s.y.to_numpy(np.float32)
    _validate(s, X, obs, X_event, event_mask, y, T)
    arrays = dict(X_market=X.astype(np.float32), bar_observed=obs, X_event=X_event, event_mask=event_mask,
                  X_macro=X_macro.astype(np.float32), raw_close=filled.astype(np.float32), y=y,
                  sample_id=s.sample_id.to_numpy().astype(str))
    scaler = {"per_asset": scalers, "clip": CLIP, "feature_order": fnames, "asset_order": ASSETS,
              "macro_mean": mmu, "macro_std": msd, "macro_order": MACRO}
    return arrays, {"scaler": scaler, "pca": pca}


def save(out_dir: Path, arrays: dict, fitted: dict) -> None:
    np.savez_compressed(out_dir / "tensors.npz", **arrays)
    for name in ("scaler", "pca"):
        with open(out_dir / f"{name}.pkl", "wb") as f:
            pickle.dump(fitted[name], f)


def load_inputs():
    schema = json.loads((PROC / "feature_schema.json").read_text())
    return (pd.read_parquet(PROC / "samples.parquet"), pd.read_parquet(PROC / "event_windows.parquet"),
            pd.read_parquet(PROC / "market_features.parquet"), pd.read_parquet(PROC / "raw_aligned_market.parquet"),
            schema)


def build():
    s, ew, feats, panel, schema = load_inputs()
    arrays, fitted = compute(s, ew, feats, panel, schema["market_features"])
    save(PROC, arrays, fitted)
    X, X_event, X_macro, pca = arrays["X_market"], arrays["X_event"], arrays["X_macro"], fitted["pca"]
    N, E, P = X.shape[2], X_event.shape[2], pca.n_components_

    schema.update({
        "T": T, "N": N, "E": E, "K": len(CATEGORIES), "M": len(MACRO),
        "event_vector_layout": {
            "finbert_pca": [0, P],
            "sentiment_pos_neu_neg": [P, P + 3],
            "category_multi_hot": [P + 3, P + 3 + len(CATEGORIES)],
            "surprise": E - 2, "surprise_available": E - 1,
        },
        "categories": CATEGORIES,
        "macro_features": MACRO,
        "pca_explained_variance": float(pca.explained_variance_ratio_.sum()),
        "surprise_rule": "z = (actual-forecast)/train-std per event type, clipped to +-5; "
                         "Fed rate decision in percentage points; 0 with flag 0 when unavailable",
        "scaling": f"per-asset StandardScaler fit on observed train-window bars, clipped to +-{CLIP}; unobserved bars = 0",
        "tensor_shapes": {"X_market": list(X.shape), "X_event": list(X_event.shape), "X_macro": list(X_macro.shape)},
    })
    (PROC / "feature_schema.json").write_text(json.dumps(schema, indent=2))
    print(f"tensors: X_market {X.shape}, X_event {X_event.shape}, X_macro {X_macro.shape}, "
          f"PCA var {pca.explained_variance_ratio_.sum():.3f}")


def _validate(s, X, obs, X_event, event_mask, y, T=T):
    assert np.isfinite(X).all() and np.isfinite(X_event).all()
    for i, fb in enumerate(s.first_event_bar.to_numpy()):
        assert not event_mask[i, :fb].any(), "event visible before its first bar"
        assert (event_mask[i, fb:].all() if fb < T else not event_mask[i].any())
    assert not X_event[~event_mask].any(), "event features on a bar without events"
    assert obs.mean() > 0.9
    assert set(np.unique(y)) <= {0.0, 1.0}


if __name__ == "__main__":
    build()
