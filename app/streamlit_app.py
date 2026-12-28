"""RC-DGNN Interactive Quantitative Dashboard (Person 3 Deliverable).

Run from repository root:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st

from app.charts import (
    fig_ablation_bar,
    fig_asset_movements,
    fig_calibration_overlay,
    fig_category_performance,
    fig_dynamic_graph_comparison,
    fig_loss_curves,
    fig_model_comparison_bar,
    fig_reaction_signature_heatmap,
    fig_roc_overlay,
)
from app.data_loader import (
    get_available_models,
    get_display_name,
    infer_sample_with_graph,
    load_comparative_tables,
    load_error_analysis,
    load_sample_tensors_by_id,
    load_samples_and_events,
    load_splits,
)
from src.evaluation.metrics import compute_classification_metrics

st.set_page_config(
    page_title="RC-DGNN | Event-Driven Gold Forecasting",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .stApp {
        background-color: #0E1117;
        color: #E6EDF3;
    }
    .hero-banner {
        background: linear-gradient(135deg, #161B22 0%, #1F2937 65%, #2D220B 100%);
        border: 1px solid #30363D;
        border-left: 5px solid #F59E0B;
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1.2rem;
    }
    .hero-title {
        font-size: 1.65rem;
        font-weight: 700;
        color: #F9FAFB;
        margin: 0;
    }
    .hero-sub {
        font-size: 0.95rem;
        color: #9CA3AF;
        margin-top: 0.35rem;
    }
    .metric-card {
        background: #161B22;
        border: 1px solid #30363D;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        text-align: left;
    }
    .metric-label {
        font-size: 0.78rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #8B949E;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 1.45rem;
        font-weight: 700;
        color: #F9FAFB;
    }
    .badge-up {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.18);
        color: #34D399;
        border: 1px solid #10B981;
        font-weight: 600;
        font-size: 0.82rem;
    }
    .badge-down {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        background: rgba(239, 68, 68, 0.18);
        color: #F87171;
        border: 1px solid #EF4444;
        font-weight: 600;
        font-size: 0.82rem;
    }
    .badge-neutral {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        background: rgba(245, 158, 11, 0.16);
        color: #FBBF24;
        border: 1px solid #F59E0B;
        font-weight: 600;
        font-size: 0.82rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def _metric_card(label: str, value: str, sub: str = "") -> str:
    sub_html = f"<div style='font-size:0.78rem;color:#8B949E;margin-top:2px'>{sub}</div>" if sub else ""
    return (
        f"<div class='metric-card'>"
        f"<div class='metric-label'>{label}</div>"
        f"<div class='metric-value'>{value}</div>"
        f"{sub_html}</div>"
    )


def main() -> None:
    samples, events = load_samples_and_events()
    splits = load_splits()
    model_dirs = get_available_models()

    # Hero Banner
    st.markdown(
        """
        <div class="hero-banner">
            <div class="hero-title">🪙 RC-DGNN: Reaction-Conditioned Dynamic Graph Neural Network</div>
            <div class="hero-sub">
                Event-Driven 60-Minute Gold Direction Forecasting &bull; 5-Asset Cross-Market Graph (Gold, USD, Bonds, Equities, Oil) &bull; FinBERT + Market Reaction Signatures
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Sidebar Overview
    with st.sidebar:
        st.header("System Status")
        st.caption(f"**Dataset Splits** (Chronological, Purged & Embargoed)")
        c1, c2, c3 = st.columns(3)
        c1.metric("Train", len(splits["train"]["sample_ids"]))
        c2.metric("Val", len(splits["val"]["sample_ids"]))
        c3.metric("Test", len(splits["test"]["sample_ids"]))

        st.divider()
        st.caption("**Available Evaluated Models**")
        for m in model_dirs:
            icon = "⭐" if m == "rc_dgnn" else "•"
            st.write(f"{icon} {get_display_name(m)}")

        if len(model_dirs) <= 1:
            st.info(
                "Only `rc_dgnn` artifacts found. Run `python -m src.baselines.train_baselines` "
                "to populate all 6 baseline comparisons."
            )

    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Event Explorer & Dynamic Graph",
        "📊 Model Comparison & Significance",
        "🧪 Ablation & Training Dynamics",
        "🩺 Error Analysis & Regimes",
    ])

    # ------------------------------------------------------------------
    # TAB 1: EVENT EXPLORER & LIVE RC-DGNN INFERENCE
    # ------------------------------------------------------------------
    with tab1:
        test_events = samples[(samples["split"] == "test") & (samples["is_event"] == True)].copy()
        if "cutoff" in test_events.columns:
            test_events = test_events.sort_values("cutoff", ascending=False)
        else:
            # Put events with rich metadata (from selected_test_events.csv) first
            test_events["_has_name"] = test_events["event_name"].astype(str).str.len() > 0
            test_events = test_events.sort_values(["_has_name", "sample_id"], ascending=[False, True])

        col_f1, col_f2 = st.columns([1, 2])
        cat_vals = [c for c in test_events["event_category"].dropna().unique().tolist() if str(c).strip()]
        categories = ["All Categories"] + sorted(cat_vals)
        sel_cat = col_f1.selectbox("Filter by Event Category", categories)
        if sel_cat != "All Categories":
            filtered = test_events[test_events["event_category"] == sel_cat]
        else:
            filtered = test_events

        options = filtered["sample_id"].tolist()
        label_map = {
            row["sample_id"]: (
                f"{row['tau']} | [{row['event_category']}] {row['event_name']} ({row['sample_id']})"
                if str(row.get("event_name", "")).strip()
                else f"Test Event {row['sample_id']}"
            )
            for _, row in filtered.iterrows()
        }
        sel_sample = col_f2.selectbox("Select Historical Test Event", options, format_func=lambda s: label_map.get(s, s))

        if sel_sample:
            s_row = filtered[filtered["sample_id"] == sel_sample].iloc[0]
            tensors = load_sample_tensors_by_id(sel_sample)
            p_up, adj_seq = infer_sample_with_graph(sel_sample)
            p_down = 1.0 - p_up
            pred_dir = "UP" if p_up >= 0.5 else "DOWN"
            actual_dir = "UP" if int(s_row["y"]) == 1 else "DOWN"
            is_correct = pred_dir == actual_dir

            # Event metadata + FinBERT sentiment from X_event[cutoff] (dims 32:35 = pos, neu, neg)
            ev_vec = tensors["X_event"][-1]
            sent_pos, sent_neu, sent_neg = float(ev_vec[32]), float(ev_vec[33]), float(ev_vec[34])
            surprise_val = float(ev_vec[42])
            surprise_avail = bool(ev_vec[43] > 0.5)

            # Event Description & Sentiment Card
            ev_detail = ""
            if not events.empty and "event_id" in events.columns and s_row.get("event_id"):
                m_ev = events[events["event_id"] == s_row["event_id"]]
                if not m_ev.empty:
                    for cand in ("headline", "title", "description", "event_name"):
                        if cand in m_ev.columns and pd.notna(m_ev[cand].iloc[0]):
                            ev_detail = str(m_ev[cand].iloc[0])
                            break

            ev_title = str(s_row.get("event_name", "")).strip() or f"Test Event {sel_sample}"
            ev_cat = str(s_row.get("event_category", "")).strip() or "macro_event"
            st.markdown(
                f"### {ev_title} "
                f"<span class='badge-neutral'>{ev_cat}</span>",
                unsafe_allow_html=True,
            )
            if ev_detail and ev_detail != ev_title:
                st.caption(ev_detail)

            cutoff_str = str(s_row["cutoff"])[:16] + " UTC" if "cutoff" in s_row and pd.notna(s_row["cutoff"]) else f"Tau: {str(s_row.get('tau', 'N/A'))[:16]}"
            ret_str = f"Gold 60m log-ret: {s_row['r']:+.4%}" if "r" in s_row and pd.notna(s_row["r"]) else "Gold 60m direction"
            close_str = (
                f"Gold close c→h: {s_row['gold_close_c']:.2f} → {s_row['gold_close_h']:.2f}"
                if "gold_close_c" in s_row and pd.notna(s_row["gold_close_c"])
                else f"Sample: {sel_sample}"
            )

            k1, k2, k3, k4, k5 = st.columns(5)
            k1.markdown(_metric_card("Predicted P(UP)", f"{p_up:.1%}", f"P(DOWN): {p_down:.1%}"), unsafe_allow_html=True)
            pred_badge = "<span class='badge-up'>▲ UP</span>" if pred_dir == "UP" else "<span class='badge-down'>▼ DOWN</span>"
            act_badge = "<span class='badge-up'>▲ UP</span>" if actual_dir == "UP" else "<span class='badge-down'>▼ DOWN</span>"
            k2.markdown(_metric_card("Model Prediction", pred_badge, cutoff_str), unsafe_allow_html=True)
            k3.markdown(_metric_card("Actual Outcome", act_badge, ret_str), unsafe_allow_html=True)
            res_txt = "✅ Correct" if is_correct else "❌ Incorrect"
            k4.markdown(_metric_card("Evaluation", res_txt, close_str), unsafe_allow_html=True)
            surp_txt = f"{surprise_val:+.2f}σ" if surprise_avail else "N/A"
            k5.markdown(_metric_card("FinBERT Sentiment", f"+{sent_pos:.2f} / -{sent_neg:.2f}", f"Neutral: {sent_neu:.2f} | Surprise: {surp_txt}"), unsafe_allow_html=True)

            st.markdown("#### 1. Cross-Asset Price Movements (Pre-Event → Early Reaction Window)")
            if tensors.get("has_market_tensors", False):
                st.pyplot(fig_asset_movements(tensors["raw_close"]), use_container_width=True)
            else:
                st.info("Raw price trajectories require `data/processed/tensors.npz` (not present in this lightweight checkout).")

            st.markdown("#### 2. Market Reaction Signature (5 Assets × 7 Features at Cutoff)")
            st.pyplot(fig_reaction_signature_heatmap(tensors["X_reaction"], tensors["reaction_mask"]), use_container_width=True)

            st.markdown("#### 3. Dynamic Graph Before (t = τ) vs After Reaction Conditioning (t = c)")
            if adj_seq is not None:
                st.pyplot(fig_dynamic_graph_comparison(adj_seq), use_container_width=True)
            else:
                st.info("Pre-exported graph weights are available for the selected events (top of dropdown); full-dataset inference requires `tensors.npz`.")

    # ------------------------------------------------------------------
    # TAB 2: MODEL COMPARISON & SIGNIFICANCE
    # ------------------------------------------------------------------
    with tab2:
        eval_scope = st.radio(
            "Evaluation Subset",
            ["All Test Samples (Events + Matched Non-Events)", "Event-Only Test Samples"],
            horizontal=True,
        )
        event_only = eval_scope.startswith("Event-Only")
        comp_df, _, sig_df = load_comparative_tables(event_only=event_only)

        if comp_df.empty:
            st.warning("No model test predictions found.")
        else:
            st.markdown("#### Comparative Performance Table")
            disp = comp_df.copy()
            disp["Macro F1 (95% CI)"] = disp.apply(
                lambda r: f"{r['macro_f1']:.4f} [{r['macro_f1_ci_low']:.3f}, {r['macro_f1_ci_high']:.3f}]", axis=1
            )
            disp["ROC-AUC (95% CI)"] = disp.apply(
                lambda r: f"{r['roc_auc']:.4f} [{r['roc_auc_ci_low']:.3f}, {r['roc_auc_ci_high']:.3f}]", axis=1
            )
            show_cols = [
                "display_name", "n_samples", "accuracy", "precision", "recall",
                "Macro F1 (95% CI)", "ROC-AUC (95% CI)", "brier_score", "n_parameters",
            ]
            st.dataframe(disp[show_cols], use_container_width=True, hide_index=True)

            st.pyplot(fig_model_comparison_bar(comp_df), use_container_width=True)

            c_roc, c_cal = st.columns(2)
            with c_roc:
                st.pyplot(fig_roc_overlay(model_dirs, samples), use_container_width=True)
            with c_cal:
                st.pyplot(fig_calibration_overlay(model_dirs, samples), use_container_width=True)

            if not sig_df.empty:
                st.markdown("#### Paired Bootstrap & McNemar Significance Tests (vs RC-DGNN)")
                st.dataframe(sig_df, use_container_width=True, hide_index=True)

    # ------------------------------------------------------------------
    # TAB 3: ABLATION & TRAINING DYNAMICS
    # ------------------------------------------------------------------
    with tab3:
        _, abl_df, _ = load_comparative_tables(event_only=False)
        if not abl_df.empty:
            st.markdown("#### RC-DGNN Ablation Study (Test Split)")
            st.dataframe(
                abl_df[["display_name", "accuracy", "precision", "recall", "macro_f1", "roc_auc", "brier_score"]],
                use_container_width=True,
                hide_index=True,
            )
            st.pyplot(fig_ablation_bar(abl_df), use_container_width=True)
        else:
            st.info("No ablation artifacts found under `artifacts/rc_dgnn/ablations/`.")

        st.markdown("#### Training & Validation Loss Curves (Overfitting Diagnostics)")
        st.pyplot(fig_loss_curves(model_dirs), use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 4: ERROR ANALYSIS & REGIMES
    # ------------------------------------------------------------------
    with tab4:
        sel_err_model = st.selectbox(
            "Select Model for Error Analysis",
            list(model_dirs.keys()),
            index=list(model_dirs.keys()).index("rc_dgnn") if "rc_dgnn" in model_dirs else 0,
            format_func=get_display_name,
        )
        err = load_error_analysis(sel_err_model)
        if not err:
            st.warning("Error analysis unavailable for the selected model.")
        else:
            cnt = err["counts"]
            e1, e2, e3, e4 = st.columns(4)
            e1.markdown(_metric_card("True Positives (UP)", str(cnt["TP"])), unsafe_allow_html=True)
            e2.markdown(_metric_card("True Negatives (DOWN)", str(cnt["TN"])), unsafe_allow_html=True)
            e3.markdown(_metric_card("False Positives", str(cnt["FP"])), unsafe_allow_html=True)
            e4.markdown(_metric_card("False Negatives", str(cnt["FN"])), unsafe_allow_html=True)

            st.markdown("#### Event vs Non-Event & Volatility Regimes")
            regime_rows = []
            for label, d in err.get("event_vs_nonevent", {}).items():
                regime_rows.append({"Regime": f"Sample: {label}", **d})
            for label, d in err.get("by_volatility", {}).items():
                regime_rows.append({"Regime": f"Volatility: {label}", **d})
            for label, d in err.get("by_move_size", {}).items():
                regime_rows.append({"Regime": f"Move Size: {label}", **d})
            if regime_rows:
                rdf = pd.DataFrame(regime_rows)[
                    ["Regime", "n_samples", "accuracy", "precision", "recall", "macro_f1", "roc_auc", "brier_score"]
                ]
                st.dataframe(rdf, use_container_width=True, hide_index=True)

            cat_df = err.get("by_event_category", pd.DataFrame())
            if isinstance(cat_df, pd.DataFrame) and not cat_df.empty:
                st.pyplot(fig_category_performance(cat_df), use_container_width=True)

            failures = err.get("top_failures", pd.DataFrame())
            if isinstance(failures, pd.DataFrame) and not failures.empty:
                st.markdown("#### Highest-Confidence Failure Cases")
                st.dataframe(failures, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
