"""Cached data, model, and artifact loaders for the RC-DGNN Streamlit dashboard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st
import torch

from src.data.dataset import EventDataset, PROC, REACTION_FILE
from src.evaluation.comparative import (
    ARTIFACTS_DIR,
    EVAL_DIR,
    MODEL_DISPLAY_NAMES,
    discover_model_artifacts,
)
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


@st.cache_resource(show_spinner=False)
def load_test_dataset():
    """Load through the shared loader and maintain a single test-ID index."""
    if not has_full_tensors() or not REACTION_FILE.is_file():
        return None
    dataset = EventDataset("test")
    return dataset, {sid: i for i, sid in enumerate(dataset.sample_id)}


def load_sample_tensors_by_id(sample_id: str) -> dict[str, Any]:
    cached = load_test_dataset()
    if cached is None:
        raise FileNotFoundError("Historical inference requires tensors, sample metadata and reaction features")
    dataset, indices = cached
    return dataset[indices[sample_id]]


@st.cache_data(show_spinner=False, max_entries=64)
def infer_sample_with_graph(sample_id: str, remove_reaction: bool = False) -> tuple[float, np.ndarray]:
    """Run the saved full checkpoint on a known test sample."""
    model = load_rc_dgnn_model()
    if model is None:
        raise FileNotFoundError("The full RC-DGNN checkpoint is missing")
    tensors = load_sample_tensors_by_id(sample_id)
    keys = ("X_market", "X_event", "event_mask", "X_macro", "X_reaction", "reaction_mask")
    batch = {key: tensors[key].unsqueeze(0) for key in keys}
    if remove_reaction:
        for key in ("X_reaction", "reaction_mask"):
            batch[key] = torch.zeros_like(batch[key])
    with torch.inference_mode():
        logits, adjacency = model(batch, return_graph=True)
        probability = float(logits.sigmoid().item())
        graph = adjacency[0].numpy()
    if not np.isfinite(probability) or not np.isfinite(graph).all():
        raise ValueError(f"Non-finite checkpoint output for {sample_id}")
    return probability, graph


@st.cache_data(show_spinner=False)
def load_comparative_tables(event_only: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    paths = (
        "model_comparison_events_only.csv" if event_only else "model_comparison.csv",
        "ablation_comparison.csv",
        "statistical_tests.csv",
    )
    return tuple(
        pd.read_csv(EVAL_DIR / name) if (EVAL_DIR / name).is_file() else pd.DataFrame()
        for name in paths
    )


@st.cache_data(show_spinner=False)
def load_error_analysis(model_name: str = "rc_dgnn") -> dict[str, Any]:
    folder = EVAL_DIR / "error_analysis" / model_name
    if not (folder / "summary.json").is_file():
        return {}
    result = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    for key in ("by_event_category", "top_failures", "top_correct"):
        if (folder / f"{key}.csv").is_file():
            result[key] = pd.read_csv(folder / f"{key}.csv")
    return result


def get_available_models() -> dict[str, Path]:
    return discover_model_artifacts(ARTIFACTS_DIR)


def get_display_name(model_name: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model_name, model_name)
