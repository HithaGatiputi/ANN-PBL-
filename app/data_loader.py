"""Cached data, model, and artifact loaders for the RC-DGNN Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.data.dataset import PROC, REACTION_FILE, ROOT
from src.evaluation.comparative import (
    ARTIFACTS_DIR,
    MODEL_DISPLAY_NAMES,
    compute_pairwise_significance,
    discover_ablation_artifacts,
    discover_model_artifacts,
    evaluate_model_suite,
)
from src.evaluation.error_analysis import analyze_model_errors
from src.evaluation.metrics import load_samples_metadata
from src.models import RCDGNN, RCDGNNConfig

ASSETS = ["Gold", "USD", "Bonds", "Equities", "Oil"]
REACTION_FEATURE_NAMES = [
    "Latency",
    "Direction",
    "Magnitude",
    "Volatility Δ",
    "Time to Peak",
    "Persistence",
    "Decay",
]


@st.cache_data(show_spinner=False)
def load_samples_and_events() -> tuple[pd.DataFrame, pd.DataFrame]:
    samples = load_samples_metadata(PROC, ARTIFACTS_DIR)
    events_path = PROC / "events.parquet"
    events = pd.read_parquet(events_path) if events_path.exists() else pd.DataFrame()
    return samples, events


@st.cache_data(show_spinner=False)
def has_full_tensors() -> bool:
    return (PROC / "tensors.npz").exists() and (PROC / "samples.parquet").exists()


@st.cache_data(show_spinner=False)
def load_splits() -> dict[str, Any]:
    return json.loads((PROC / "splits.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def load_rc_dgnn_model() -> RCDGNN | None:
    ckpt_path = ARTIFACTS_DIR / "rc_dgnn" / "best_model.pt"
    if not ckpt_path.exists():
        return None
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model = RCDGNN(RCDGNNConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@st.cache_data(show_spinner=False)
def load_sample_tensors_by_id(sample_id: str) -> dict[str, Any]:
    """Load tensors for a single sample_id from tensors.npz and reaction_features.npz."""
    samples, _ = load_samples_and_events()
    row = samples.loc[samples["sample_id"] == sample_id]
    if row.empty:
        raise KeyError(f"Unknown sample_id: {sample_id}")

    tensors_path = PROC / "tensors.npz"
    if tensors_path.exists() and "idx" in row.columns:
        idx = int(row["idx"].iloc[0])
        t = np.load(tensors_path, allow_pickle=False)
        out: dict[str, Any] = {
            "X_market": t["X_market"][idx],
            "bar_observed": t["bar_observed"][idx],
            "X_event": t["X_event"][idx],
            "event_mask": t["event_mask"][idx],
            "X_macro": t["X_macro"][idx],
            "raw_close": t["raw_close"][idx],
            "y": float(t["y"][idx]),
            "has_market_tensors": True,
        }
    else:
        out = {
            "X_market": np.zeros((36, 5, 12), dtype=np.float32),
            "bar_observed": np.zeros((36, 5), dtype=bool),
            "X_event": np.zeros((36, 44), dtype=np.float32),
            "event_mask": np.zeros((36,), dtype=bool),
            "X_macro": np.zeros((4,), dtype=np.float32),
            "raw_close": np.full((36, 5), np.nan, dtype=np.float32),
            "y": float(row["y"].iloc[0]) if "y" in row.columns else 0.0,
            "has_market_tensors": False,
        }

    if REACTION_FILE.exists():
        r = np.load(REACTION_FILE, allow_pickle=False)
        rpos = pd.Index(r["sample_id"]).get_indexer([sample_id])[0]
        if rpos >= 0:
            out["X_reaction"] = r["X_reaction"][rpos].astype(np.float32)
            out["reaction_mask"] = r["reaction_mask"][rpos].astype(bool)
        else:
            out["X_reaction"] = np.zeros((36, 5, 7), dtype=np.float32)
            out["reaction_mask"] = np.zeros((36, 5, 7), dtype=bool)
    else:
        out["X_reaction"] = np.zeros((36, 5, 7), dtype=np.float32)
        out["reaction_mask"] = np.zeros((36, 5, 7), dtype=bool)

    return out


def infer_sample_with_graph(sample_id: str) -> tuple[float, np.ndarray | None]:
    """Run RC-DGNN inference on one sample and return (p_up, adjacency [36, 5, 5])."""
    npz_path = ARTIFACTS_DIR / "rc_dgnn" / "graph_weights" / "selected_test_events.npz"
    tensors = load_sample_tensors_by_id(sample_id)

    if not tensors.get("has_market_tensors", False):
        p_up = 0.5
        pred_csv = ARTIFACTS_DIR / "rc_dgnn" / "test_predictions.csv"
        if pred_csv.exists():
            preds = pd.read_csv(pred_csv)
            m = preds.loc[preds["sample_id"] == sample_id, "y_prob"]
            if not m.empty:
                p_up = float(m.iloc[0])
        if npz_path.exists():
            gw = np.load(npz_path, allow_pickle=False)
            if "sample_id" in gw and "adjacency" in gw:
                matches = np.where(gw["sample_id"] == sample_id)[0]
                if len(matches) > 0:
                    return p_up, gw["adjacency"][int(matches[0])]
            elif sample_id in gw:
                return p_up, gw[sample_id]
        return p_up, None

    model = load_rc_dgnn_model()
    if model is None:
        if npz_path.exists():
            gw = np.load(npz_path, allow_pickle=False)
            if sample_id in gw:
                return 0.5, gw[sample_id]
        return 0.5, None

    batch = {
        k: torch.from_numpy(np.asarray(v)).unsqueeze(0)
        for k, v in tensors.items()
        if k in ("X_market", "X_event", "event_mask", "X_macro", "X_reaction", "reaction_mask")
    }
    with torch.inference_mode():
        logits, adj = model(batch, return_graph=True)
        p_up = float(logits.sigmoid().item())
        return p_up, adj.squeeze(0).cpu().numpy()


@st.cache_data(show_spinner=False)
def load_comparative_tables(event_only: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    samples, _ = load_samples_and_events()
    model_dirs = discover_model_artifacts(ARTIFACTS_DIR)
    abl_dirs = discover_ablation_artifacts(ARTIFACTS_DIR)

    comp = evaluate_model_suite(model_dirs, samples, event_only=event_only, n_bootstrap=300)
    abl = evaluate_model_suite(abl_dirs, samples, event_only=event_only, n_bootstrap=300)
    sig = compute_pairwise_significance(model_dirs, samples, n_bootstrap=300)
    return comp, abl, sig


@st.cache_data(show_spinner=False)
def load_error_analysis(model_name: str = "rc_dgnn") -> dict[str, Any]:
    samples, _ = load_samples_and_events()
    model_dirs = discover_model_artifacts(ARTIFACTS_DIR)
    if model_name not in model_dirs:
        return {}
    mdir = model_dirs[model_name]
    return analyze_model_errors(
        pred_csv=mdir / "test_predictions.csv",
        samples_meta=samples,
        history_csv=mdir / "training_history.csv",
    )


def get_available_models() -> dict[str, Path]:
    return discover_model_artifacts(ARTIFACTS_DIR)


def get_display_name(model_name: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)
