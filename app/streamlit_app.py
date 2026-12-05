"""AurumGraph historical forecasting and evaluation dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from app import charts
from app.data_loader import (
    ASSETS, REACTION_FEATURE_NAMES, get_available_models, get_display_name,
    has_full_tensors, infer_sample_with_graph, load_comparative_tables,
    load_error_analysis, load_sample_tensors_by_id, load_samples_and_events, load_splits,
)
from src.evaluation.metrics import compute_classification_metrics, compute_classification_report, load_predictions_with_meta

ARTIFACTS = ROOT / "artifacts"
MINUTES = np.arange(-115, 65, 5)
PAGES = ("Overview", "Interactive Forecasting", "Market Reaction Signature",
         "Dynamic Financial Graph", "Model Performance", "Ablation Study", "Error Analysis")
FEATURE_GUIDE = (
    "First observed abnormal bar / 12. Threshold is three baseline volatility scales.",
    "Sign of log displacement from the last observed pre-event close.",
    "Absolute log displacement / baseline volatility scale, capped at 10.",
    "Log post/pre volatility ratio, clipped to +/-10. Each estimate needs two adjacent returns.",
    "First bar reaching the largest absolute displacement observed so far / 12, after detection.",
    "Consecutive observed abnormal bars of the same sign / 12, available after detection.",
    "One minus current absolute displacement / observed peak, available after that peak.",
)


def show(fig) -> None:
    st.pyplot(fig)
    plt.close(fig)


def time_label(value) -> str:
    return f"{value:%Y-%m-%d %H:%M UTC}" if pd.notna(value) else "Unavailable"


def choose_event(samples):
    if not has_full_tensors() or not (ROOT / "data/processed/reaction_features.npz").is_file():
        st.info("Place the finalized tensors, sample metadata and reaction archive in data/processed/ to explore events.")
        return None
    ids = load_splits()["test"]["sample_ids"]
    test = samples[samples["sample_id"].isin(ids) & samples["is_event"]].sort_values("tau", ascending=False)
    if test.empty:
        st.info("There are no eligible test events.")
        return None
    category = st.sidebar.selectbox("Event category", ["All"] + sorted(test["event_category"].dropna().unique()))
    if category != "All":
        test = test[test["event_category"].eq(category)]
    dates = test["tau"].dt.date
    selected = st.sidebar.date_input("UTC date range", (dates.min(), dates.max()), key=f"dates_{category}")
    if len(selected) != 2:
        st.info("Select both dates to list matching events.")
        return None
    test = test.loc[dates.between(*selected)].set_index("sample_id")
    if test.empty:
        st.info("No test events match these filters.")
        return None
    options = list(test.index)
    previous = st.session_state.get("selected_event")
    sid = st.sidebar.selectbox(
        "Historical test sample", options, index=options.index(previous) if previous in options else 0,
        format_func=lambda key: f"{test.at[key, 'tau']:%Y-%m-%d} | {test.at[key, 'event_name']} ({key})",
    )
    st.session_state.selected_event = sid
    return sid, test.loc[sid]


def overview():
    st.header("Event-driven gold forecasting")
    st.write("Observe the first hour after an economic release and estimate whether gold will rise during the following hour.")
    splits = load_splits()
    cols = st.columns(4)
    cols[0].metric("Historical samples", f"{sum(len(splits[k]['sample_ids']) for k in ('train','val','test')):,}")
    cols[1].metric("Markets", len(ASSETS))
    cols[2].metric("Reaction window", "60 min")
    cols[3].metric("Forecast horizon", "60 min")
    config = json.loads((ROOT / "configs/data_config.json").read_text())
    st.caption(f"{config['start_date']} to {config['end_date']} | Five-minute bars | {', '.join(ASSETS)}")
    st.subheader("How the forecast is made")
    st.info("Economic event → Market Reaction Signature → Dynamic Graph → Weighted GAT → LSTM → Gold UP/DOWN")
    st.write("The edge generator learns a separate graph for each bar, conditioning asset relationships on the observed reaction and available event information. A weighted attention network passes messages between assets before the LSTM forecasts direction.")
    path = ARTIFACTS / "rc_dgnn/test_metrics.json"
    if path.is_file():
        result = json.loads(path.read_text())
        st.subheader(f"Held-out performance · {result['n_samples']:,} samples")
        for col, (key, label) in zip(st.columns(4), (("macro_f1", "Macro F1"), ("accuracy", "Accuracy"), ("roc_auc", "ROC-AUC"), ("brier_score", "Brier score"))):
            col.metric(label, f"{result[key]:.4f}")


def forecasting(sid, row, tensors, events):
    st.subheader(row["event_name"])
    match = events.loc[events["event_id"].eq(row["event_id"])] if "event_id" in events else events
    event = match.iloc[0] if not match.empty else {}
    st.caption(f"Release {time_label(event.get('timestamp_utc', row['tau']))} · {row['event_category']} · Sample {sid}")
    if pd.notna(event.get("text")):
        st.write(event["text"])
    for col, key in zip(st.columns(3), ("actual", "forecast", "previous")):
        value = event.get(f"{key}_text")
        if pd.isna(value) or not str(value).strip():
            value = event.get(key)
        col.metric(key.title(), str(value) if pd.notna(value) else "Unavailable")
    st.write("**FinBERT sentiment**")
    for col, key in zip(st.columns(3), ("positive", "neutral", "negative")):
        value = event.get(f"sent_{key}")
        col.metric(key.title(), f"{value:.1%}" if pd.notna(value) else "Unavailable")
    if (ARTIFACTS / "rc_dgnn/best_model.pt").is_file():
        p_up, _ = infer_sample_with_graph(sid)
        for col, label, value in zip(st.columns(3), ("P(UP)", "P(DOWN)", "Predicted direction"),
                                     (f"{p_up:.1%}", f"{1-p_up:.1%}", "UP" if p_up >= 0.5 else "DOWN")):
            col.metric(label, value)
    else:
        st.info("The saved RC-DGNN checkpoint is required for a forecast.")
        p_up = None
    st.caption(f"Prediction cutoff {time_label(row['cutoff'])}. The chart ends at this cutoff.")
    show(charts.fig_asset_movements(np.where(tensors["bar_observed"], tensors["raw_close"], np.nan)))
    if st.checkbox("Reveal observed outcome", key=f"reveal_{sid}"):
        actual = int(row["y"])
        st.write(f"**Observed {'UP' if actual else 'DOWN'}** at {time_label(row['target_time'])}. "
                 f"Gold close moved from {row['gold_close_c']:,.2f} to {row['gold_close_h']:,.2f} "
                 f"({np.expm1(row['r']):+.3%}).")
        if p_up is not None:
            st.write("Prediction was correct." if (p_up >= 0.5) == actual else "Prediction was incorrect.")
    st.caption("Historical demonstration using held-out samples.")


def reaction(tensors):
    values = tensors["X_reaction"].numpy()
    mask = tensors["reaction_mask"].numpy()
    if not mask.any():
        st.info("No observed reaction features are available for this sample.")
        return
    show(charts.fig_reaction_signature_heatmap(values, mask))
    st.caption("Gray cells are unavailable. Fractions, signs, volatility ratios, and normalized magnitudes use different scales.")
    feature = st.selectbox("Feature over time", REACTION_FEATURE_NAMES)
    i = REACTION_FEATURE_NAMES.index(feature)
    st.write(FEATURE_GUIDE[i])
    evolution = pd.DataFrame(np.where(mask[:, :, i], values[:, :, i], np.nan), index=MINUTES, columns=ASSETS)
    evolution.index.name = "Minutes from anchor grid"
    st.line_chart(evolution.loc[5:])
    with st.expander("Availability mask and feature definitions"):
        st.dataframe(pd.DataFrame(mask[-1], index=ASSETS, columns=REACTION_FEATURE_NAMES))
        for name, definition in zip(REACTION_FEATURE_NAMES, FEATURE_GUIDE):
            st.write(f"**{name}** · {definition}")
        st.caption("The pre-event scale is the sample standard deviation of adjacent observed log returns, floored at 1e-6.")


def graph(sid):
    if not (ARTIFACTS / "rc_dgnn/best_model.pt").is_file():
        st.info("Graph generation requires the saved RC-DGNN checkpoint.")
        return
    _, adj = infer_sample_with_graph(sid)
    st.caption("Edges are learned predictive relationships. The heatmaps show adjacency priors before head-specific GAT attention.")
    show(charts.fig_dynamic_graph_comparison(adj))
    minute = st.select_slider("Minutes from anchor grid", options=list(MINUTES), value=30)
    bar = np.flatnonzero(MINUTES == minute)[0]
    show(charts.fig_graph_snapshot(adj[bar], f"Graph at {minute:+d} min"))
    sender, receiver = st.columns(2)
    s = ASSETS.index(sender.selectbox("Sender", ASSETS, index=1))
    r = ASSETS.index(receiver.selectbox("Receiver", ASSETS))
    lines = {"Learned weight": adj[:, r, s]}
    if st.checkbox("Compare with reaction inputs masked"):
        _, masked = infer_sample_with_graph(sid, remove_reaction=True)
        lines["Reaction inputs masked"] = masked[:, r, s]
        st.caption("Sensitivity demonstration using the same checkpoint, market inputs, and event context.")
        show(charts.fig_graph_snapshot(masked[bar], f"Reaction inputs masked at {minute:+d} min"))
    st.line_chart(pd.DataFrame(lines, index=pd.Index(MINUTES, name="Minutes from anchor grid")))


def performance(samples):
    event_only = st.toggle("Event samples only")
    comparison, _, _ = load_comparative_tables(event_only)
    dirs = get_available_models()
    if comparison.empty or not dirs:
        st.info("Run python -m src.evaluation.comparative to generate comparison artifacts.")
        return
    comparison = comparison.sort_values("macro_f1", ascending=False)
    columns = ["display_name", "n_samples", "accuracy", "precision", "recall", "macro_f1", "roc_auc", "brier_score"]
    st.dataframe(comparison[columns], hide_index=True)
    metric = st.selectbox("Comparison metric", ["macro_f1", "accuracy", "roc_auc", "brier_score"])
    show(charts.fig_score_bar(comparison, metric))
    name = st.selectbox("Confusion matrix and class metrics", list(dirs), index=list(dirs).index("rc_dgnn") if "rc_dgnn" in dirs else 0, format_func=get_display_name)
    predictions = load_predictions_with_meta(dirs[name] / "test_predictions.csv", samples)
    if event_only:
        predictions = predictions.loc[predictions["is_event"]]
    y, p = predictions["y_true"], predictions["y_prob"]
    left, right = st.columns(2)
    with left:
        show(charts.fig_confusion(compute_classification_metrics(y, p)["confusion_matrix"]))
    with right:
        report = compute_classification_report(y, p, as_dict=True)
        st.dataframe(pd.DataFrame({key: report[key] for key in ("DOWN (0)", "UP (1)")}).T)
    left, right = st.columns(2)
    with left:
        show(charts.fig_roc_overlay(dirs, samples, event_only))
    with right:
        show(charts.fig_calibration_overlay(dirs, samples, event_only))
    if any((path / "training_history.csv").is_file() for path in dirs.values()):
        show(charts.fig_loss_curves(dirs))


def ablations():
    path = ARTIFACTS / "rc_dgnn/ablation_results.csv"
    if not path.is_file():
        st.info("Ablation results are unavailable.")
        return
    frame = pd.read_csv(path)
    frame["display_name"] = frame["model_name"].map(get_display_name)
    st.dataframe(frame[["display_name", "best_epoch", "val_macro_f1", "test_macro_f1", "test_roc_auc"]], hide_index=True)
    show(charts.fig_ablation_bar(frame.rename(columns={"test_macro_f1": "macro_f1", "test_roc_auc": "roc_auc", "test_accuracy": "accuracy"})))
    st.markdown("""
- **No reaction:** remove the reaction branch entirely.
- **Static graph:** learn one shared adjacency while retaining node reaction features.
- **No FinBERT PCA:** remove text embeddings and retain sentiment, category and surprise.
- **Reaction node-only:** retain node reaction features and omit them from edge generation.
""")
    st.caption("Macro F1 evaluates decisions at 0.5. ROC-AUC evaluates ranking across thresholds.")


def errors(samples):
    err = load_error_analysis()
    if not err:
        st.info("Regenerate evaluation artifacts to view error analysis.")
        return
    for col, (key, count) in zip(st.columns(4), err["counts"].items()):
        col.metric({"TP":"Correct UP", "TN":"Correct DOWN", "FP":"False UP", "FN":"Missed UP"}[key], count)
    rows = [{"Group": key, **metrics} for group in ("event_vs_nonevent", "by_volatility")
            for key, metrics in err[group].items()]
    if rows:
        st.dataframe(pd.DataFrame(rows)[["Group", "n_samples", "accuracy", "precision", "recall", "macro_f1", "roc_auc", "brier_score"]], hide_index=True)
        st.caption("Volatility groups use the median cutoff Gold vol_12 feature on test samples. Small groups give unstable estimates.")
    by_category = err.get("by_event_category")
    if by_category is not None and not by_category.empty:
        show(charts.fig_category_performance(by_category))
        st.dataframe(by_category[["event_category", "n_samples", "macro_f1", "roc_auc"]], hide_index=True)
    st.subheader("Representative predictions")
    for key, label in (("top_failures", "High-confidence errors"), ("top_correct", "High-confidence correct predictions")):
        if key in err:
            st.write(label)
            st.dataframe(err[key], hide_index=True)
    overfit = err["overfitting"]
    if overfit:
        st.write(f"At the selected epoch {overfit['best_epoch']}, training loss was {overfit['train_loss_at_best']:.3f} and validation loss was {overfit['val_loss_at_best']:.3f}. "
                 f"By the final epoch, those values were {overfit['final_train_loss']:.3f} and {overfit['final_val_loss']:.3f}.")
    st.subheader("Dataset insights")
    if {"split", "y"}.issubset(samples) and (ROOT / "data/processed/samples.parquet").is_file():
        labels = samples["y"].map({0: "DOWN", 1: "UP"})
        st.bar_chart(pd.crosstab(samples["split"], labels))
    eda = ROOT / "reports/figures/eda/07_target_balance.png"
    if eda.is_file():
        with st.expander("Original dataset class balance"):
            st.image(str(eda))
    st.caption("Held-out results cover the historical period and selected markets. Distribution shifts, missing trades, and coincident releases can change the relationship between signals and outcomes.")


def main():
    st.set_page_config(page_title="AurumGraph | Gold Intelligence", layout="wide")
    st.sidebar.title("AurumGraph")
    st.sidebar.caption("Event-Driven Gold Intelligence")
    page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
    st.title(page)
    if page == "Overview":
        overview()
        return
    if page == "Ablation Study":
        ablations()
        return
    samples, events = load_samples_and_events()
    if page == "Model Performance":
        performance(samples)
    elif page == "Error Analysis":
        errors(samples)
    else:
        selection = choose_event(samples)
        if selection is None:
            return
        sid, row = selection
        if page == "Dynamic Financial Graph":
            st.subheader(row["event_name"])
            graph(sid)
        else:
            tensors = load_sample_tensors_by_id(sid)
            if page == "Interactive Forecasting":
                forecasting(sid, row, tensors, events)
            else:
                st.subheader(row["event_name"])
                reaction(tensors)


if __name__ == "__main__":
    main()
