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
from app.theme import DASHBOARD_CSS, TEAL
from app.data_loader import (
    ASSETS, REACTION_FEATURE_NAMES, get_available_models, get_display_name,
    has_full_tensors, infer_sample_with_graph, load_comparative_tables,
    load_error_analysis, load_sample_tensors_by_id, load_samples_and_events, load_splits,
)
from src.evaluation.metrics import compute_classification_metrics, compute_classification_report, load_predictions_with_meta

ARTIFACTS = ROOT / "artifacts"
MINUTES = np.arange(-115, 65, 5)
PAGES = ("Overview", "Gold Forecasting", "Market Reaction Signature",
         "Dynamic Financial Graph", "Model Evaluation")
METRICS = {"accuracy": "Accuracy", "macro_f1": "Macro F1", "roc_auc": "ROC-AUC", "brier_score": "Brier score"}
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


def readable(value):
    return str(value).replace("_", " ").replace("nonevent", "non-event").capitalize()


def choose_event(samples):
    if not has_full_tensors() or not (ROOT / "data/processed/reaction_features.npz").is_file():
        st.info("Place the finalized tensors, sample metadata and reaction archive in data/processed/ to explore events.")
        return None
    ids = load_splits()["test"]["sample_ids"]
    test = samples[samples["sample_id"].isin(ids) & samples["is_event"]].sort_values("tau", ascending=False)
    if test.empty:
        st.info("There are no eligible test events.")
        return None
    category = st.sidebar.selectbox("Event category", ["All"] + sorted(test["event_category"].dropna().unique()), format_func=readable)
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
    st.write("Estimate whether gold will rise in the hour after the prediction cutoff, using the market's first hour of response to an economic release.")
    st.caption("Research proof of concept for historical forecasting, using held-out economic calendar events.")
    splits = load_splits()
    config = json.loads((ROOT / "configs/data_config.json").read_text())
    counts = [len(splits[key]["sample_ids"]) for key in ("train", "val", "test")]
    cols = st.columns(3)
    cols[0].metric("Historical samples", f"{sum(counts):,}", border=True)
    cols[1].metric("Financial assets", len(ASSETS), border=True)
    cols[2].metric("Historical coverage", f"{config['start_date'][:4]} to {config['end_date'][:4]}", border=True)
    st.caption(f"Train {counts[0]:,}  |  Validation {counts[1]:,}  |  Test {counts[2]:,}  |  Five-minute bars  |  {', '.join(ASSETS)}")
    st.subheader("Forecast timeline")
    show(charts.fig_timeline())
    st.subheader("How RC-DGNN works")
    show(charts.fig_architecture())
    st.write("The **Market Reaction Signature** summarizes observed cross-market responses. The **reaction-conditioned graph** uses those signals and event context to adjust how information moves between assets at each bar.")


def forecasting(sid, row, tensors, events):
    match = events.loc[events["event_id"].eq(row["event_id"])] if "event_id" in events else events
    event = match.iloc[0] if not match.empty else {}
    st.subheader(row["event_name"])
    st.caption(f"{readable(row['event_category'])} | Released {time_label(event.get('timestamp_utc', row['tau']))}")
    left, right = st.columns([1.12, 1])
    p_up = None
    with left.container(border=True, key="forecast-card"):
        st.markdown("**RC-DGNN gold direction forecast**")
        if (ARTIFACTS / "rc_dgnn/best_model.pt").is_file():
            p_up, _ = infer_sample_with_graph(sid)
            direction = "UP" if p_up >= 0.5 else "DOWN"
            with st.container(key=f"direction-{direction.lower()}"):
                st.metric("Predicted direction", direction, label_visibility="collapsed")
            st.progress(p_up, text=f"UP {p_up:.1%}  |  DOWN {1 - p_up:.1%}")
            if abs(p_up - 0.5) < 0.05:
                st.caption("Weak directional signal. The UP probability is within five percentage points of 50%.")
            st.caption("Checkpoint probabilities express model scores. Calibration on held-out data is shown in Model Evaluation.")
        else:
            st.info("The saved RC-DGNN checkpoint is required for a forecast.")
    with right.container(border=True, key="calendar-card"):
        st.markdown("**Economic calendar release**")
        calendar = []
        for label, key in (("Actual", "actual"), ("Calendar forecast", "forecast"), ("Previous", "previous")):
            value = event.get(f"{key}_text")
            if pd.isna(value) or not str(value).strip():
                value = event.get(key)
            calendar.append(f"**{label}** {value if pd.notna(value) else 'Unavailable'}")
        st.write("  |  ".join(calendar))
        # The event text often repeats every calendar value. Keep only its opening description.
        description = event.get("text")
        if pd.notna(description) and (description := str(description).split(". Actual:", 1)[0].strip()):
            if description.rstrip(".").casefold() != str(row["event_name"]).rstrip(".").casefold():
                st.caption(description)
        sentiment = [(name, event.get(f"sent_{name}")) for name in ("positive", "neutral", "negative")]
        available = [f"{name} {value:.0%}" for name, value in sentiment if pd.notna(value)]
        if available:
            st.caption("FinBERT sentiment  |  " + " / ".join(available))

    show(charts.fig_timeline())
    st.caption(f"Prediction cutoff {time_label(row['cutoff'])} | Outcome time {time_label(row['target_time'])}")
    st.subheader("Prices available at the cutoff")
    show(charts.fig_asset_movements(np.where(tensors["bar_observed"], tensors["raw_close"], np.nan)))
    if st.checkbox("Reveal observed outcome", key=f"reveal_{sid}"):
        actual = int(row["y"])
        result = f"Observed {'UP' if actual else 'DOWN'} ({np.expm1(row['r']):+.3%})"
        if p_up is not None:
            result += " | Correct prediction" if (p_up >= 0.5) == actual else " | Incorrect prediction"
        st.info(result)
        st.caption(f"Gold close moved from {row['gold_close_c']:,.2f} to {row['gold_close_h']:,.2f} by {time_label(row['target_time'])}.")


def reaction(tensors):
    values = tensors["X_reaction"].numpy()
    mask = tensors["reaction_mask"].numpy()
    if not mask.any():
        st.info("No observed reaction features are available for this sample.")
        return
    st.caption("Signature at the prediction cutoff. Colors use a separate scale for each feature.")
    show(charts.fig_reaction_signature_heatmap(values, mask))
    cutoff, available = values[-1], mask[-1]
    observations = []
    for index, phrase in ((0, "First abnormal response"), (2, "Largest normalized displacement")):
        if available[:, index].any():
            displayed = np.where(available[:, index], cutoff[:, index], np.nan)
            extreme = np.nanmin(displayed) if index == 0 else np.nanmax(displayed)
            assets = ", ".join(np.asarray(ASSETS)[np.isclose(displayed, extreme)])
            unit = f"{extreme * 60:.0f} min" if index == 0 else f"{extreme:.2f} baseline scales"
            observations.append(f"**{phrase}** {assets} ({unit})")
    direction = cutoff[available[:, 1], 1]
    if direction.size:
        observations.append(f"**Observed directions** {(direction > 0).sum()} up, {(direction < 0).sum()} down, {(direction == 0).sum()} flat")
    if observations:
        st.write("  ".join(f"- {line}\n" for line in observations))

    with st.expander("Feature definitions and availability"):
        for name, unit, definition in zip(REACTION_FEATURE_NAMES, charts.REACTION_UNITS, FEATURE_GUIDE):
            st.write(f"**{name} ({unit})** {definition}")
        st.caption("Baseline volatility uses adjacent observed pre-event log returns and is floored at 1e-6. N/A cells are masked.")
        st.dataframe(pd.DataFrame(np.where(available, "Available", "N/A"), index=ASSETS, columns=REACTION_FEATURE_NAMES))
    with st.expander("Feature over time"):
        feature = st.selectbox("Reaction feature", REACTION_FEATURE_NAMES)
        index = REACTION_FEATURE_NAMES.index(feature)
        series = np.where(mask[:, :, index], values[:, :, index], np.nan)
        if index in (0, 4):
            series *= 60
        evolution = pd.DataFrame(series, index=MINUTES, columns=ASSETS)
        evolution.index.name = "Minutes from release grid"
        y_label = "Direction (-1 down, 0 flat, +1 up)" if index == 1 else f"{feature} ({charts.REACTION_UNITS[index].lower()})"
        st.line_chart(evolution.loc[5:], y_label=y_label, color=list(charts.ASSET_COLORS.values()))


def graph(sid, row):
    if not (ARTIFACTS / "rc_dgnn/best_model.pt").is_file():
        st.info("Graph generation requires the saved RC-DGNN checkpoint.")
        return
    _, adj = infer_sample_with_graph(sid)
    left, right, toggle = st.columns([1, 1, 1.5], vertical_alignment="bottom")
    s = ASSETS.index(left.selectbox("Sender", ASSETS, index=1))
    r = ASSETS.index(right.selectbox("Receiver", ASSETS))
    compare = toggle.toggle("Compare with reaction inputs masked")
    pair = (r, s)
    pre, post = adj[23], adj[35]
    st.caption(f"Bar 23 closes at the release grid ({time_label(row['tau'])}), before the first reaction bar. Bar 35 is the prediction cutoff ({time_label(row['cutoff'])}).")
    show(charts.fig_dynamic_graph_comparison(
        adj, pair, "Pre-reaction | 0 min", "Reaction-conditioned | +60 min"
    ))

    delta = post - pre
    edges = [(i, j) for i, j in np.ndindex(delta.shape) if i != j]
    largest = sorted(edges, key=lambda edge: abs(delta[edge]), reverse=True)[:5]
    changes = pd.DataFrame([
        {"Sender": ASSETS[j], "Receiver": ASSETS[i], "Pre": pre[i, j], "Cutoff": post[i, j], "Change": delta[i, j]}
        for i, j in largest
    ])
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown(f"**{ASSETS[s]} to {ASSETS[r]}**")
        minute = st.select_slider("Snapshot time in minutes from release grid", options=list(MINUTES), value=60)
        bar = int(np.flatnonzero(MINUTES == minute)[0])
        lines = {"Observed reaction": adj[:, r, s]}
        if compare:
            _, masked = infer_sample_with_graph(sid, remove_reaction=True)
            lines["Reaction inputs masked"] = masked[:, r, s]
        st.line_chart(pd.DataFrame(lines, index=pd.Index(MINUTES, name="Minutes from release grid")),
                      y_label="Adjacency weight", color=[charts.GOLD_HEX, TEAL][:len(lines)])
        summary = f"Selected weight at {minute:+d} min: {adj[bar, r, s]:.3f}"
        if compare:
            summary += f" | Reaction masked: {masked[bar, r, s]:.3f}"
        st.caption(summary)
    with right:
        st.markdown("**Five largest cross-asset weight changes**")
        st.dataframe(changes, hide_index=True, column_config={
            key: st.column_config.NumberColumn(format="%.3f") for key in ("Pre", "Cutoff", "Change")
        })
    if minute not in (0, 60):
        show(charts.fig_graph_snapshot(adj[bar], f"Graph at {minute:+d} min", pair))
    if compare:
        st.caption("Reaction masking is a sensitivity check with the same checkpoint and other inputs.")
    st.caption("Arrows show sender to receiver. These weights describe learned predictive relationships before the GAT computes head-specific attention. They cannot establish causality.")


def metric_table(frame, labels, decimals=4):
    display = frame[list(labels)].rename(columns=labels)
    fmt = f"%.{decimals}f"
    config = {name: st.column_config.NumberColumn(format=fmt)
              for name in display.select_dtypes(include="number") if name not in {"Samples", "Epoch"}}
    st.dataframe(display, hide_index=True, column_config=config)


def performance(samples):
    event_only = st.toggle("Economic events only")
    comparison, _, _ = load_comparative_tables(event_only)
    overall, _, _ = load_comparative_tables(False)
    dirs = get_available_models()
    if comparison.empty or not dirs:
        st.info("Run python -m src.evaluation.comparative to generate comparison artifacts.")
        return
    comparison = comparison.sort_values("macro_f1", ascending=False)
    proposed = comparison.loc[comparison["model_name"].eq("rc_dgnn")]
    if not proposed.empty:
        st.markdown("**RC-DGNN on the selected test subset**")
        for col, (key, label) in zip(st.columns(4), METRICS.items()):
            col.metric(label, f"{proposed.iloc[0][key]:.4f}", border=True)
    labels = {"display_name": "Model", "n_samples": "Samples", **METRICS, "precision": "Precision (UP)", "recall": "Recall (UP)"}
    metric_table(comparison, labels)
    metric = st.selectbox("Compare by", list(METRICS), index=1, format_func=METRICS.get)
    left, right = st.columns([1.45, 1])
    with left:
        show(charts.fig_score_bar(comparison, metric))

    if "rc_dgnn" in dirs:
        predictions = load_predictions_with_meta(dirs["rc_dgnn"] / "test_predictions.csv", samples)
        if event_only:
            predictions = predictions.loc[predictions["is_event"]]
        y, p = predictions["y_true"], predictions["y_prob"]
        with right:
            st.markdown("**RC-DGNN confusion matrix**")
            show(charts.fig_confusion(compute_classification_metrics(y, p)["confusion_matrix"]))

    ablations()
    error = load_error_analysis()
    st.subheader("Key findings and limitations")
    if not overall.empty:
        leader = overall.loc[overall["macro_f1"].idxmax()]
        st.write(f"**{leader['display_name']}** achieved the highest overall test macro F1 ({leader['macro_f1']:.4f}).")
        full = overall.loc[overall["model_name"].eq("rc_dgnn")]
        if not full.empty:
            st.write(f"RC-DGNN did not consistently outperform the baselines. Its overall ROC-AUC of {full.iloc[0]['roc_auc']:.4f} indicates weak discrimination on this test set.")
    overfit = error.get("overfitting")
    if overfit:
        st.write(f"Training loss finished at {overfit['final_train_loss']:.3f} while validation loss rose from "
                 f"{overfit['val_loss_at_best']:.3f} at the selected epoch to {overfit['final_val_loss']:.3f}, a sign of overfitting.")

    with st.expander("ROC, probability calibration and training history"):
        first, second = st.columns(2)
        with first:
            show(charts.fig_roc_overlay(dirs, samples, event_only))
        with second:
            show(charts.fig_calibration_overlay(dirs, samples, event_only))
        if any((path / "training_history.csv").is_file() for path in dirs.values()):
            show(charts.fig_loss_curves(dirs))
    with st.expander("RC-DGNN class and subgroup results"):
        if "rc_dgnn" in dirs:
            report = compute_classification_report(y, p, as_dict=True)
            by_class = pd.DataFrame({key: report[key] for key in ("DOWN (0)", "UP (1)")}).T
            by_class.index.name = "Class"
            metric_table(by_class.reset_index(), {"Class": "Class", "precision": "Precision", "recall": "Recall",
                                                 "f1-score": "F1", "support": "Samples"})
        groups = [{"group": readable(key), **scores}
                  for group in ("event_vs_nonevent", "by_volatility") for key, scores in error.get(group, {}).items()]
        if groups:
            st.markdown("**Overall test subgroups**")
            metric_table(pd.DataFrame(groups), {"group": "Subgroup", "n_samples": "Samples",
                                               "macro_f1": "Macro F1", "roc_auc": "ROC-AUC"})
        categories = error.get("by_event_category")
        if categories is not None and not categories.empty:
            st.markdown("**Economic calendar categories**")
            categories = categories.assign(event_category=categories["event_category"].map(readable))
            metric_table(categories, {"event_category": "Category", "n_samples": "Samples",
                                      "macro_f1": "Macro F1", "roc_auc": "ROC-AUC"})
            st.caption("Category estimates with few test observations are unstable. Use the sample counts when comparing groups.")


def ablations():
    path = ARTIFACTS / "rc_dgnn/ablation_results.csv"
    if not path.is_file():
        st.info("Ablation results are unavailable.")
        return
    st.subheader("Architecture ablations")
    frame = pd.read_csv(path)
    names = {"rc_dgnn": "Full RC-DGNN", "without_reaction_conditioning": "No reaction features",
             "static_graph": "Static graph", "without_event_embeddings": "No FinBERT embeddings",
             "reaction_node_features_only": "Reaction at nodes only"}
    frame["display_name"] = frame["model_name"].map(names).fillna(frame["model_name"])
    full = frame.loc[frame["model_name"].eq("rc_dgnn"), "test_macro_f1"].iloc[0]
    gap = full - frame.set_index("model_name")["test_macro_f1"]
    frame["absolute_gap"] = frame["model_name"].map(gap.abs())
    left, right = st.columns([1.2, 1])
    with left:
        metric_table(frame, {"display_name": "Variant", "val_macro_f1": "Validation F1",
                             "test_macro_f1": "Test F1", "test_roc_auc": "Test ROC-AUC",
                             "absolute_gap": "Absolute F1 gap"})
    with right:
        show(charts.fig_ablation_bar(frame.rename(columns={"test_macro_f1": "macro_f1", "test_roc_auc": "roc_auc"})))
    st.caption(f"Full-model test macro F1 exceeded no reaction features by {gap['without_reaction_conditioning']:.4f} "
               f"and a static graph by {gap['static_graph']:.4f}. This ablation comparison is descriptive. "
               "The reported gaps alone do not establish statistical significance.")


def main():
    st.set_page_config(page_title="AurumGraph | Gold Intelligence", layout="wide")
    st.html(DASHBOARD_CSS)
    st.sidebar.title("AurumGraph")
    st.sidebar.caption("Event-Driven Gold Intelligence")
    page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")
    st.title(page)
    if page == "Overview":
        overview()
        return
    samples, events = load_samples_and_events()
    if page == "Model Evaluation":
        performance(samples)
        return
    selection = choose_event(samples)
    if selection is None:
        return
    sid, row = selection
    if page == "Dynamic Financial Graph":
        st.subheader(row["event_name"])
        graph(sid, row)
    else:
        tensors = load_sample_tensors_by_id(sid)
        if page == "Gold Forecasting":
            forecasting(sid, row, tensors, events)
        else:
            st.subheader(row["event_name"])
            reaction(tensors)


if __name__ == "__main__":
    main()
