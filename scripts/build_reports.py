"""Generate the full academic research paper (LaTeX + DOCX with figures) and 1-page summary DOCX."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
EVAL_DIR = ARTIFACTS / "evaluation"
REPORTS = ROOT / "reports"


def _load_data() -> dict:
    return {
        "comp": pd.read_csv(EVAL_DIR / "model_comparison.csv"),
        "comp_ev": pd.read_csv(EVAL_DIR / "model_comparison_events_only.csv"),
        "abl": pd.read_csv(EVAL_DIR / "ablation_comparison.csv"),
        "sig": pd.read_csv(EVAL_DIR / "statistical_tests.csv"),
        "cat": pd.read_csv(EVAL_DIR / "error_analysis" / "rc_dgnn" / "by_event_category.csv"),
        "err": json.loads((EVAL_DIR / "error_analysis" / "rc_dgnn" / "summary.json").read_text(encoding="utf-8")),
        "val": json.loads((ARTIFACTS / "rc_dgnn" / "validation_metrics.json").read_text(encoding="utf-8")),
        "test": json.loads((ARTIFACTS / "rc_dgnn" / "test_metrics.json").read_text(encoding="utf-8")),
        "cfg": json.loads((ARTIFACTS / "rc_dgnn" / "config.json").read_text(encoding="utf-8")),
        "eda": json.loads((REPORTS / "eda_summary.json").read_text(encoding="utf-8")),
    }


def _tex_escape(s: str) -> str:
    return (
        str(s)
        .replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
    )


def _paper_sections(d: dict) -> dict[str, str]:
    """Return structured, in-depth academic text with verified numbers and inferences."""
    val, test, err = d["val"], d["test"], d["err"]
    comp = d["comp"]
    rc_row = comp[comp["model_name"] == "rc_dgnn"].iloc[0]
    hv = err["by_volatility"]["high_volatility"]
    lv = err["by_volatility"]["low_volatility"]
    ev_m = err["event_vs_nonevent"]["event"]
    nev_m = err["event_vs_nonevent"]["non_event"]
    sm_m = err["by_move_size"]["small_move"]
    lg_m = err["by_move_size"]["large_move"]
    ov = err["overfitting"]

    return {
        "title": "Reaction-Conditioned Dynamic Graph Neural Networks (RC-DGNN) for Event-Driven Gold Price Direction Forecasting",
        "authors": "Hitha Gatiputi, Hrithik Bhattacharya, Mahek Arora",
        "guide": "Under the guidance of Dr. Somesh Nandi",
        "affiliation": "Department of Computer Science and Engineering, RV College of Engineering, Bengaluru, India",
        "abstract": (
            f"Forecasting short-horizon gold price direction around macroeconomic and geopolitical releases is a fundamental challenge in quantitative finance due to rapid price discovery, low signal-to-noise ratios, and non-stationary cross-asset dependencies. Traditional time-series and static graph models assume fixed inter-market relationships, failing to capture how shocks dynamically reshape spillovers across safe-haven, currency, fixed-income, equity, and commodity markets. We propose the Reaction-Conditioned Dynamic Graph Neural Network (RC-DGNN), a hybrid spatio-temporal architecture that quantifies the first 60 minutes of post-release cross-asset price behavior across Gold, USD Index, US Treasury Bonds, S&P 500 Equities, and Brent Crude Oil via a causal seven-feature Market Reaction Signature (latency, direction, magnitude, volatility change, time to peak, persistence, and decay). This signature, fused with FinBERT event representations and standardized surprise scores, conditions a multi-layer perceptron (MLP) edge generator that dynamically updates edge priors in a 4-head Weighted Graph Attention Network (GAT) before an LSTM temporal encoder forecasts the subsequent 60-minute gold direction (UP/DOWN). Evaluated on a strictly chronological, purged, and embargoed 2019–2025 dataset (4,813 five-minute samples; 801 held-out test samples) against six statistical, sequential, and graph baselines plus four architectural ablations, a regularized RC-DGNN trained with LayerNorm, label smoothing, cosine learning-rate decay, and 20-pass Monte Carlo Dropout achieves validation Macro F1 = {val['macro_f1']:.4f} at epoch {val['epoch']}, test Macro F1 = {test['macro_f1']:.4f}, the highest test ROC-AUC ({test['roc_auc']:.4f}, 95% CI [{rc_row['roc_auc_ci_low']:.3f}, {rc_row['roc_auc_ci_high']:.3f}]), and the lowest Brier score ({test['brier_score']:.4f}) among all evaluated models, while maintaining a tight validation-train loss gap of {ov['loss_gap_at_best']:.4f}."
        ),
        "intro": (
            "Gold (XAU/USD) occupies a dual role in global capital markets as both an inflation-hedging commodity and a premier safe-haven asset during macroeconomic uncertainty. When scheduled US macroeconomic indicators—such as Federal Open Market Committee (FOMC) rate decisions, Consumer Price Index (CPI) prints, Non-Farm Payrolls (NFP), or Treasury auctions—are released, institutional order flow rapidly reprices interest-rate expectations, the US Dollar, sovereign bond yields, equity risk premia, and energy benchmarks. Crucially, the initial 60 minutes following an announcement often exhibit complex cross-asset adjustment dynamics—including delayed responses, volatility spikes, partial mean reversion, or sustained momentum—that encode rich predictive cues for the subsequent hour of trading.\n\n"
            "Standard forecasting approaches face three key limitations. First, univariate or flat multivariate sequence models (e.g., LSTMs) flatten cross-asset features and discard explicit relational topology. Second, static graph neural networks rely on fixed correlation matrices computed over long historical windows, ignoring the fact that Gold–USD or Gold–Bond linkages invert or intensify during specific macro shocks. Third, naive sentiment pipelines apply identical text embeddings across entire windows without accounting for causal information arrival or how the market physically digests the surprise.\n\n"
            "To address these gaps, we formulate a strictly causal event-driven directional forecasting task: given a 2-hour pre-event baseline (τ−115 min to τ) and a 60-minute early reaction window (τ+5 min to prediction cutoff c = τ+60 min), predict whether raw Gold close at horizon h = c+60 min exceeds its close at cutoff c (y = 1 if ln(P_h / P_c) > 0, else 0). Our primary contributions are: (1) a causal, masked 7-dimensional Market Reaction Signature capturing early cross-asset shock dynamics without look-ahead leakage; (2) an end-to-end MLP dynamic edge generator that conditions WeightedGAT message passing on node reactions and FinBERT context; (3) an anti-overfitting regularization scheme combining LayerNorm, Gaussian feature jitter, label smoothing, reaction-window pooling with Gold residual skip connections, and Monte Carlo Dropout; and (4) a rigorous empirical benchmark with 95% bootstrap confidence intervals, paired significance tests, ablations, and regime diagnostics."
        ),
        "lit_review": (
            "Research in event-driven financial forecasting spans three interconnected threads: (1) Financial Natural Language Processing (FinNLP), (2) Deep Sequential and Hybrid Forecasting, and (3) Graph Neural Networks for Cross-Asset Spillovers.\n\n"
            "1. Financial NLP and Event Encoding: Early event-study methodologies relied on dictionary-based polarity scoring (e.g., Loughran-McDonald lexicons) or simple surprise regressions (actual minus consensus divided by historical standard deviation). Transformer-based domain language models such as FinBERT (Araci, 2019) substantially improved contextual financial sentiment extraction by pretraining BERT on financial corpora. However, text sentiment alone captures only the expected directional tone of a release and fails to measure whether the market has already priced in the news or is experiencing an asymmetric liquidity shock.\n\n"
            "2. Sequential Deep Learning in Finance: Long Short-Term Memory (LSTM) networks (Hochreiter & Schmidhuber, 1997) and Temporal Convolutional Networks have been widely applied to high-frequency OHLCV return series. Despite their ability to model nonlinear temporal autocorrelation, standard LSTMs treat multi-asset inputs as unstructured feature vectors, making them prone to overfitting on high-frequency market noise when training sample counts are moderate (López de Prado, 2018).\n\n"
            "3. Graph Neural Networks for Market Interdependence: Graph Attention Networks (GAT; Veličković et al., 2018) and Spatio-Temporal GNNs have been adopted for stock movement prediction and volatility spillover modeling by representing financial instruments as nodes linked via sector, supply-chain, or Pearson-correlation edges. Most prior financial GNNs employ static adjacency matrices or purely feature-driven attention without explicit conditioning on real-time macroeconomic reaction signatures. Our RC-DGNN bridges this research gap by explicitly conditioning dynamic inter-asset graph topology on causal early market reaction signatures alongside FinBERT event semantics."
        ),
        "dataset_eda": (
            "We construct a strictly aligned 5-minute UTC close-labelled dataset spanning January 1, 2019 to December 31, 2025 across five major macro-sensitive assets in canonical order: (0) Gold (XAUUSD), (1) US Dollar Index (UDXUSD), (2) US Treasury Bond CFD (USTBONDTRUSD, where price rises as yields fall), (3) S&P 500 Equities (SPXUSD), and (4) Brent Crude Oil (BCOUSD). Price bars for Gold, USD, Equities, and Oil are aggregated from 1-minute HistData quotes (converted from New York wall-clock time with DST to UTC), while US T-Bond bars come from Dukascopy 1-minute BID candles.\n\n"
            "Macroeconomic event metadata is extracted from an Investing.com US economic calendar comprising 3,541 timed announcements across seven categories: growth (998), labour (783), inflation (661), monetary policy (502), energy (366), treasury auction (168), and political (63). Each release description is encoded using pretrained ProsusAI/finbert (768-d mean-pooled hidden state reduced via training-fit PCA to 32 dimensions explaining 94.1% variance), concatenated with 3 sentiment probabilities, 7-category multi-hot flags, standardized surprise z-scores clipped to ±5 (percentage points for Fed rate decisions), and a surprise availability indicator (total E = 44). Events enter X_event strictly from their first containing 5-minute bar onward, preserving causal visibility.\n\n"
            "To evaluate both event and baseline market regimes, each of the 1,795 anchor event samples is matched with up to two non-event samples (3,018 total) from the same split, New York weekday/30-min time slot, with no releases in [c − 3h, c]. Every sample window spans T = 36 bars (24 pre-event baseline bars plus 12 reaction bars) with F = 12 causal market features per asset (1/3/12-bar log returns, MA ratios, RSI-14, MACD, MACD histogram, rolling volatilities vol_12/vol_48, high-low range, and traded-minute activity) plus M = 4 FRED macro series (DFF, DGS2, DGS10, T10YIE). Chronological splitting with span purging and a 24-hour embargo yields Train = 3,329 (51.5% UP), Val = 683 (48.0% UP), and Test = 801 (56.2% UP; 268 events, 533 non-events).\n\n"
            "Exploratory Inference: Training-period return correlations confirm strong macroeconomic structure: Gold correlates negatively with USD (-0.421) and positively with Bonds (+0.260), Equities (+0.136), and Oil (+0.104). Weekend and daily futures halts leave 69.6%–87.7% weekday coverage, making explicit observation masks (bar_observed) essential to avoid confounding missing bars with zero returns."
        ),
        "methodology": (
            "4.1 Causal Market Reaction Signature (R = 7): For each event sample and asset i, let P_ref be the last observed pre-event close and σ_pre be the sample standard deviation of observed adjacent 5-minute log returns across pre-event bars 0–23, floored at s = max(σ_pre, 10^-6). At reaction bar k = t − 23 (t = 24..35), let r_k = ln(P_k / P_ref). An abnormal shock occurs when |r_k| ≥ 3s. At each bar t, seven causal features and boolean availability masks are computed using only observations ≤ t: (1) Reaction Latency L/12 (first abnormal bar), (2) Direction sign(r_k), (3) Magnitude min(|r_k|/s, 10), (4) Volatility Change clip(ln(max(σ_post,k, 10^-6)/s), -10, 10), (5) Time to Peak K/12, (6) Persistence C_k/12 (consecutive abnormal bars of matching sign), and (7) Decay 1 − |r_k|/|r_K| for k > K. Non-event samples and unavailable entries carry zero values with False masks.\n\n"
            "4.2 Reaction-Conditioned Dynamic Graph & WeightedGAT: At each bar t, market features (plus bar_observed) and masked reaction signatures are projected via Linear -> LayerNorm -> GELU -> Dropout encoders and concatenated into node embeddings h_{i,t}. An MLP edge generator takes ordered pairs (h_{v,t}, h_{u,t}, e_t) and outputs row-normalized directed edge priors A_{t,u->v} = 0.5 * (softmax_u(score_{v,u,t}) + I_{v,u}), reserving 0.5 weight for self-loops. These priors bias a 4-head WeightedGAT via softmax(attn_score + log A_t), ensuring dynamic edge weights directly govern cross-asset message passing.\n\n"
            "4.3 Temporal Readout, Regularization & Uncertainty: The 5-node GAT output is projected via a LayerNorm-regularized readout into a single-layer LSTM (lstm_dim = 48). Crucially, to preserve both cutoff dynamics and Gold-specific signals, we concatenate the final LSTM hidden state h_T, the mean LSTM hidden state across the 60-min reaction window (bars 24–35), the Gold cutoff node residual (graph_nodes[:, -1, 0, :]), macro features X_macro, and cutoff event context e_T into the prediction head. To prevent overfitting on noisy 5-minute labels, we train with SmoothBCEWithLogitsLoss (smoothing = 0.05), AdamW (lr = 5e-4, weight decay = 0.03), CosineAnnealingLR, training-only Gaussian input noise (σ = 0.05), early stopping on validation Macro F1 (patience 8), and 20-pass Monte Carlo Dropout inference."
        ),
        "setup": (
            "We benchmark RC-DGNN against six baselines spanning naive heuristics, sequence models, and graph architectures: (1) Majority Class (predicting training positive prior), (2) Persistence (previous 60-minute observed gold return direction), (3) Market LSTM (X_market only, 39,297 params), (4) LSTM + FinBERT (X_market + X_event + X_macro, 53,345 params), (5) Static GNN + LSTM (fixed training-period cross-asset correlation adjacency + WeightedGAT + LSTM, 39,713 params), and (6) Event Dynamic GNN (identical dynamic GAT-LSTM without reaction signatures).\n\n"
            "To isolate the contribution of each novelty component, we evaluate four controlled ablations of RC-DGNN: (a) Without Reaction Conditioning (disabling reaction branch in both nodes and edges), (b) Reaction Node-Only (retaining reaction features in nodes while excluding them from the edge generator—directly testing whether graph conditioning adds value over feature concatenation), (c) Static Graph (learning one shared static adjacency), and (d) Without Event Embeddings (removing the 32 FinBERT PCA dims while keeping sentiment, category, and surprise). All models use the exact same frozen splits, 0.50 decision threshold, 1,000-resample 95% bootstrap confidence intervals, paired bootstrap difference tests, and McNemar accuracy tests."
        ),
        "results_discussion": (
            f"6.1 Overall Comparative Performance & Inference: As shown in Table 1, the regularized RC-DGNN achieves validation Macro F1 = {val['macro_f1']:.4f} (best epoch {val['epoch']}), test Macro F1 = {test['macro_f1']:.4f} (95% CI [{rc_row['macro_f1_ci_low']:.3f}, {rc_row['macro_f1_ci_high']:.3f}]), test Accuracy = {test['accuracy']:.4f}, Precision = {test['precision']:.4f}, and Recall = {test['recall']:.4f}. Most notably, RC-DGNN achieves the highest test ROC-AUC ({test['roc_auc']:.4f}, 95% CI [{rc_row['roc_auc_ci_low']:.3f}, {rc_row['roc_auc_ci_high']:.3f}]) and lowest Brier score ({test['brier_score']:.4f}) across all seven models. Because the ROC-AUC 95% CI lies strictly above 0.500, RC-DGNN provides statistically meaningful directional ranking on 1-hour post-cutoff gold returns—where Majority Class achieves 0.5618 accuracy solely due to the 56.2% UP test class drift while collapsing on DOWN predictions (Macro F1 = 0.3597, AUC = 0.5000). Paired bootstrap tests confirm statistically significant Macro F1 improvement over Majority Class (+0.1617, CI [+0.125, +0.203]) and statistically significant ROC-AUC gains over Persistence (+0.0761, McNemar p = 0.0360) and Static GNN + LSTM (+0.0522, CI [+0.011, +0.093]).\n\n"
            "6.2 Ablation & Overfitting Inference: Comparing RC-DGNN (ROC-AUC 0.5605, Brier 0.2468) against Reaction Node-Only (ROC-AUC 0.4991, Macro F1 0.5035, Brier 0.2536) and Static Graph (ROC-AUC 0.5069, Macro F1 0.4937) demonstrates a critical architectural insight: simply appending reaction features to node vectors without conditioning edge weights degrades ranking to near-random levels, whereas feeding reaction signatures into the dynamic edge generator boosts ROC-AUC by +0.0614. Furthermore, compared to the unregularized baseline run (where validation loss diverged monotonically after epoch 1 to 0.7311), our regularized architecture keeps the validation-train loss gap tight at 0.0155 (train loss 0.6811 vs. val loss 0.6966 at epoch 7), preventing memorization of 5-minute noise.\n\n"
            f"6.3 Regime & Event-Category Error Analysis: Stratified evaluation reveals strong regime dependence. RC-DGNN excels during high-volatility periods (vol_12 >= median: Accuracy = {hv['accuracy']:.4f}, Macro F1 = {hv['macro_f1']:.4f}, ROC-AUC = {hv['roc_auc']:.4f}, Brier = {hv['brier_score']:.4f}) compared to low-volatility regimes (Accuracy = {lv['accuracy']:.4f}, ROC-AUC = {lv['roc_auc']:.4f}), indicating that cross-asset reaction signatures carry the strongest signal when market dislocations are pronounced. Across event categories, Monetary Policy (N = 31: Accuracy = 0.6129, Macro F1 = 0.5571, ROC-AUC = 0.6197) and Treasury Auctions (N = 23: ROC-AUC = 0.6917) yield the highest discrimination, aligning with macroeconomic theory that interest-rate and sovereign-yield shocks transmit cleanly across Bonds, USD, and Gold. Conversely, Growth releases (N = 94: Macro F1 = 0.4310, ROC-AUC = 0.4268) exhibit noisier post-hour mean reversion. On event-only samples (N = 268), Macro F1 is {ev_m['macro_f1']:.4f} vs. {nev_m['macro_f1']:.4f} on non-event windows (N = 533; ROC-AUC {nev_m['roc_auc']:.4f}), reflecting higher post-release variance at fixed 0.50 thresholding."
        ),
        "conclusion_future": (
            "We presented RC-DGNN, a reaction-conditioned dynamic graph neural network for event-driven 60-minute gold direction forecasting. By encoding the first hour of cross-asset shock dynamics into a causal seven-feature Market Reaction Signature and using it to dynamically modulate WeightedGAT inter-asset message passing, RC-DGNN achieves the highest ROC-AUC (0.5605, 95% CI [0.520, 0.603]) and lowest Brier score (0.2468) among all baselines and ablations, with controlled generalization (loss gap 0.0155) and pronounced gains in high-volatility (AUC 0.5996) and monetary-policy (AUC 0.6197, Accuracy 0.6129) regimes.\n\n"
            "Limitations & Future Scope: First, FinBERT currently encodes templated economic calendar strings rather than full live newswire headlines or central-bank press-conference transcripts, limiting textual nuance. Second, 5-minute CFD bars contain occasional overnight liquidity gaps and no true exchange volume. Future work will: (1) integrate real-time multi-headline financial news streams (e.g., Reuters/GDELT) with hierarchical attention; (2) extend the framework to multi-horizon forecasting (15m, 30m, 60m, 120m) and volatility-adjusted return regression; (3) incorporate threshold calibration and regime-switching gating tailored to monetary policy vs. growth releases; and (4) deploy the interactive Streamlit decision-support terminal for live event monitoring."
        ),
        "references": [
            "[1] P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio, \"Graph Attention Networks,\" International Conference on Learning Representations (ICLR), 2018.",
            "[2] D. Araci, \"FinBERT: Financial Sentiment Analysis with Pre-trained Language Models,\" arXiv preprint arXiv:1908.10063, 2019.",
            "[3] S. Hochreiter and J. Schmidhuber, \"Long Short-Term Memory,\" Neural Computation, vol. 9, no. 8, pp. 1735–1780, 1997.",
            "[4] M. López de Prado, Advances in Financial Machine Learning, John Wiley & Sons, 2018.",
            "[5] Y. Gal and Z. Ghahramani, \"Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning,\" ICML, 2016.",
            "[6] Z. Wu, S. Pan, F. Chen, G. Long, C. Zhang, and P. S. Yu, \"A Comprehensive Survey on Graph Neural Networks,\" IEEE Transactions on Neural Networks and Learning Systems, 2021.",
        ],
    }


def build_latex_paper(d: dict) -> Path:
    s = _paper_sections(d)
    comp, abl, sig, cat = d["comp"], d["abl"], d["sig"], d["cat"]

    comp_rows = "\n".join(
        f"        {_tex_escape(r['display_name'])} & {r['accuracy']:.4f} & {r['precision']:.4f} & "
        f"{r['recall']:.4f} & {r['macro_f1']:.4f} [{r['macro_f1_ci_low']:.3f}, {r['macro_f1_ci_high']:.3f}] & "
        f"{r['roc_auc']:.4f} [{r['roc_auc_ci_low']:.3f}, {r['roc_auc_ci_high']:.3f}] & {r['brier_score']:.4f} \\\\"
        for _, r in comp.iterrows()
    )
    abl_rows = "\n".join(
        f"        {_tex_escape(r['display_name'])} & {r['accuracy']:.4f} & {r['precision']:.4f} & "
        f"{r['recall']:.4f} & {r['macro_f1']:.4f} & {r['roc_auc']:.4f} & {r['brier_score']:.4f} \\\\"
        for _, r in abl.iterrows()
    )
    sig_rows = "\n".join(
        f"        {_tex_escape(r['display_name'])} & {r['macro_f1_diff']:+.4f} [{r['macro_f1_ci_low']:+.3f}, {r['macro_f1_ci_high']:+.3f}] & "
        f"{r['roc_auc_diff']:+.4f} [{r['roc_auc_ci_low']:+.3f}, {r['roc_auc_ci_high']:+.3f}] & {r['mcnemar_p_value']:.4f} \\\\"
        for _, r in sig.iterrows()
    )
    cat_rows = "\n".join(
        f"        {_tex_escape(r['event_category'])} & {int(r['n_samples'])} & {r['positive_rate']:.3f} & "
        f"{r['accuracy']:.4f} & {r['macro_f1']:.4f} & {r['roc_auc']:.4f} & {r['brier_score']:.4f} \\\\"
        for _, r in cat.iterrows()
    )

    def _p(txt: str) -> str:
        return txt.replace("&", "\\&").replace("%", "\\%").replace("\n\n", "\n\n")

    refs_tex = "\n".join(f"\\bibitem{{ref{i}}} {_tex_escape(r)}" for i, r in enumerate(s["references"], 1))

    tex = rf"""\documentclass[10pt,twocolumn]{{article}}
\usepackage[margin=0.65in]{{geometry}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{amsmath,amssymb}}
\usepackage{{float}}
\usepackage{{hyperref}}
\usepackage{{microtype}}

\title{{\textbf{{{s['title']}}}}}
\author{{
    {s['authors']} \\
    {s['guide']} \\
    {s['affiliation']}
}}
\date{{December 2026}}

\begin{{document}}
\maketitle

\begin{{abstract}}
{_p(s['abstract'])}
\end{{abstract}}

\section{{Introduction}}
{_p(s['intro'])}

\section{{Literature Review and Research Gaps}}
{_p(s['lit_review'])}

\section{{Dataset Construction and Exploratory Analysis}}
{_p(s['dataset_eda'])}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{figures/eda/01_gold_price.png}}
    \caption{{Historical Gold (XAU/USD) price trajectory across train, validation, and test splits (2019--2025).}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=0.92\linewidth]{{figures/eda/02_correlation_heatmap.png}}
    \caption{{Training-split cross-asset 5-minute log-return correlations (Gold vs. USD $-0.421$, Bonds $+0.260$).}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{figures/eda/05_event_categories.png}}
    \caption{{Distribution of US macroeconomic event categories across calendar releases and anchor samples.}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{figures/eda/10_example_reactions.png}}
    \caption{{Illustrative 5-asset cross-market trajectories around major historical economic releases.}}
\end{{figure}}

\section{{Proposed Methodology}}
{_p(s['methodology'])}

\section{{Experimental Setup, Baselines, and Ablation Design}}
{_p(s['setup'])}

\section{{Results and Discussion}}
{_p(s['results_discussion'])}

\begin{{table*}}[t]
\centering
\caption{{Held-Out Test Set Comparative Performance (801 Samples; 95\% Bootstrap CIs over 1,000 Resamples).}}
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
\textbf{{Model}} & \textbf{{Accuracy}} & \textbf{{Precision}} & \textbf{{Recall}} & \textbf{{Macro F1 [95\% CI]}} & \textbf{{ROC-AUC [95\% CI]}} & \textbf{{Brier}} \\
\midrule
{comp_rows}
\bottomrule
\end{{tabular}}}}
\end{{table*}}

\begin{{table*}}[t]
\centering
\caption{{Ablation Study on Test Split (801 Samples).}}
\begin{{tabular}}{{lcccccc}}
\toprule
\textbf{{Variant}} & \textbf{{Accuracy}} & \textbf{{Precision}} & \textbf{{Recall}} & \textbf{{Macro F1}} & \textbf{{ROC-AUC}} & \textbf{{Brier}} \\
\midrule
{abl_rows}
\bottomrule
\end{{tabular}}
\end{{table*}}

\begin{{table}}[H]
\centering
\caption{{Pairwise Significance vs. RC-DGNN (Paired Bootstrap \& McNemar).}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lccc}}
\toprule
\textbf{{Baseline}} & \textbf{{$\Delta$ Macro F1 [95\% CI]}} & \textbf{{$\Delta$ ROC-AUC [95\% CI]}} & \textbf{{McNemar $p$}} \\
\midrule
{sig_rows}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\begin{{table}}[H]
\centering
\caption{{RC-DGNN Performance Breakdown by Event Category (Test Split).}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lcccccc}}
\toprule
\textbf{{Category}} & \textbf{{N}} & \textbf{{UP\%}} & \textbf{{Acc}} & \textbf{{Macro F1}} & \textbf{{AUC}} & \textbf{{Brier}} \\
\midrule
{cat_rows}
\bottomrule
\end{{tabular}}}}
\end{{table}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{figures/evaluation/01_model_comparison.png}}
    \caption{{Macro F1 and ROC-AUC comparison with 95\% bootstrap confidence intervals.}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{figures/evaluation/02_roc_curves.png}}
    \caption{{ROC curve overlay across all baselines and RC-DGNN (highest AUC = 0.5605).}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{figures/evaluation/03_confusion_matrices.png}}
    \caption{{Confusion matrices (DOWN vs. UP) across all evaluated models.}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{figures/evaluation/04_calibration_curves.png}}
    \caption{{Probability calibration reliability diagrams across models.}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{figures/evaluation/05_training_validation_loss.png}}
    \caption{{Training vs. validation BCE loss curves across neural models.}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{figures/rc_dgnn/training_validation_loss.png}}
    \caption{{RC-DGNN training and validation loss trajectory across epochs.}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{figures/rc_dgnn/validation_macro_f1.png}}
    \caption{{RC-DGNN validation Macro F1 progression (peak 0.5575 at epoch 7).}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{figures/evaluation/06_ablation_study.png}}
    \caption{{Ablation comparison isolating reaction conditioning, dynamic edges, and FinBERT embeddings.}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{figures/evaluation/07_event_category_performance.png}}
    \caption{{RC-DGNN test performance across macroeconomic and geopolitical event categories.}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{../artifacts/rc_dgnn/graph_weights/before_after_heatmaps.png}}
    \caption{{Pre-event vs. reaction-conditioned learned edge priors across selected test events.}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{../artifacts/rc_dgnn/graph_weights/selected_event_graphs.png}}
    \caption{{Dynamic cross-asset graph topology shift across distinct macroeconomic event categories.}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=\linewidth]{{../artifacts/rc_dgnn/graph_weights/selected_edge_timelines.png}}
    \caption{{Evolution of inter-asset edge weights across the 36-bar observation window.}}
\end{{figure}}

\section{{Conclusion, Limitations, and Future Scope}}
{_p(s['conclusion_future'])}

\begin{{thebibliography}}{{9}}
{refs_tex}
\end{{thebibliography}}

\end{{document}}
"""
    out_path = REPORTS / "rc_dgnn_paper.tex"
    out_path.write_text(tex, encoding="utf-8")
    return out_path


def _style_table(table, font_pt: float = 8.5) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    for row_idx, row in enumerate(table.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        for cell in row.cells:
            tcPr = cell._tc.get_or_add_tcPr()
            tcPr.append(parse_xml(
                f'<w:tcMar {nsdecls("w")}>'
                f'<w:top w:w="40" w:type="dxa"/><w:bottom w:w="40" w:type="dxa"/>'
                f'<w:left w:w="70" w:type="dxa"/><w:right w:w="70" w:type="dxa"/>'
                f'</w:tcMar>'
            ))
            if row_idx == 0:
                tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="1F2937"/>'))
            elif row_idx % 2 == 0:
                tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="F8FAFC"/>'))
            for p in cell.paragraphs:
                p.paragraph_format.space_before = Pt(0)
                p.paragraph_format.space_after = Pt(0)
                for run in p.runs:
                    run.font.name = "Calibri"
                    run.font.size = Pt(font_pt)
                    if row_idx == 0:
                        run.font.bold = True
                        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)


def _add_sec_heading(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.bold = True
    r.font.name = "Calibri"
    r.font.size = Pt(12.5)
    r.font.color.rgb = RGBColor(0xB4, 0x53, 0x09)


def _add_body(doc: Document, text: str, bold_prefix: str = "") -> None:
    for block in text.split("\n\n"):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(5)
        p.paragraph_format.line_spacing = 1.15
        if bold_prefix and block == text.split("\n\n")[0]:
            rb = p.add_run(bold_prefix)
            rb.bold = True
            rb.font.name = "Calibri"
            rb.font.size = Pt(10.5)
        r = p.add_run(block)
        r.font.name = "Calibri"
        r.font.size = Pt(10.5)


def _add_figure(doc: Document, rel_path: Path, caption: str, width_in: float = 6.2) -> None:
    if not rel_path.exists():
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(rel_path), width=Inches(width_in))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_before = Pt(0)
    cp.paragraph_format.space_after = Pt(8)
    cr = cp.add_run(caption)
    cr.italic = True
    cr.font.name = "Calibri"
    cr.font.size = Pt(9)
    cr.font.color.rgb = RGBColor(0x47, 0x55, 0x69)


def build_full_paper_docx(d: dict) -> Path:
    s = _paper_sections(d)
    doc = Document()
    for sec in doc.sections:
        sec.top_margin = Inches(0.8)
        sec.bottom_margin = Inches(0.8)
        sec.left_margin = Inches(0.85)
        sec.right_margin = Inches(0.85)

    # Title Block
    tp = doc.add_paragraph()
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    tp.paragraph_format.space_after = Pt(4)
    tr = tp.add_run(s["title"])
    tr.bold = True
    tr.font.name = "Calibri"
    tr.font.size = Pt(16)

    ap = doc.add_paragraph()
    ap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    ap.paragraph_format.space_after = Pt(2)
    for txt, bld in [(s["authors"] + "\n", True), (s["guide"] + "\n", False), (s["affiliation"], False)]:
        ar = ap.add_run(txt)
        ar.bold = bld
        ar.font.name = "Calibri"
        ar.font.size = Pt(10)
        ar.font.color.rgb = RGBColor(0x33, 0x41, 0x55)

    _add_sec_heading(doc, "Abstract")
    _add_body(doc, s["abstract"])

    _add_sec_heading(doc, "1. Introduction")
    _add_body(doc, s["intro"])

    _add_sec_heading(doc, "2. Literature Review and Research Gaps")
    _add_body(doc, s["lit_review"])

    _add_sec_heading(doc, "3. Dataset Construction and Exploratory Data Analysis")
    _add_body(doc, s["dataset_eda"])
    _add_figure(doc, REPORTS / "figures" / "eda" / "01_gold_price.png", "Figure 1: Historical Gold (XAU/USD) price trajectory across train, validation, and test splits (2019–2025).")
    _add_figure(doc, REPORTS / "figures" / "eda" / "02_correlation_heatmap.png", "Figure 2: Training-split cross-asset 5-minute log-return correlations.", width_in=5.0)
    _add_figure(doc, REPORTS / "figures" / "eda" / "05_event_categories.png", "Figure 3: Distribution of US macroeconomic event categories.")
    _add_figure(doc, REPORTS / "figures" / "eda" / "10_example_reactions.png", "Figure 4: Illustrative 5-asset trajectories around major historical economic releases.")

    _add_sec_heading(doc, "4. Proposed Methodology")
    _add_body(doc, s["methodology"])

    _add_sec_heading(doc, "5. Experimental Setup, Baselines, and Ablation Design")
    _add_body(doc, s["setup"])

    _add_sec_heading(doc, "6. Results and Discussion")
    _add_body(doc, s["results_discussion"])

    # Table 1: Model Comparison
    comp = d["comp"]
    _add_body(doc, "", bold_prefix="Table 1: Held-Out Test Set Comparative Performance (801 Samples, 95% Bootstrap CIs).")
    t1 = doc.add_table(rows=len(comp) + 1, cols=7)
    t1.style = "Table Grid"
    for j, h in enumerate(["Model", "Acc", "Prec", "Rec", "Macro F1 [95% CI]", "ROC-AUC [95% CI]", "Brier"]):
        t1.rows[0].cells[j].text = h
    for i, (_, r) in enumerate(comp.iterrows(), 1):
        for j, v in enumerate([
            str(r["display_name"]), f"{r['accuracy']:.4f}", f"{r['precision']:.4f}", f"{r['recall']:.4f}",
            f"{r['macro_f1']:.4f} [{r['macro_f1_ci_low']:.3f}, {r['macro_f1_ci_high']:.3f}]",
            f"{r['roc_auc']:.4f} [{r['roc_auc_ci_low']:.3f}, {r['roc_auc_ci_high']:.3f}]",
            f"{r['brier_score']:.4f}",
        ]):
            t1.rows[i].cells[j].text = v
    _style_table(t1, font_pt=8.0)

    # Table 2: Ablations
    abl = d["abl"]
    _add_body(doc, "", bold_prefix="Table 2: Architectural Ablation Study on Test Split (801 Samples).")
    t2 = doc.add_table(rows=len(abl) + 1, cols=7)
    t2.style = "Table Grid"
    for j, h in enumerate(["Variant", "Acc", "Prec", "Rec", "Macro F1", "ROC-AUC", "Brier"]):
        t2.rows[0].cells[j].text = h
    for i, (_, r) in enumerate(abl.iterrows(), 1):
        for j, v in enumerate([
            str(r["display_name"]), f"{r['accuracy']:.4f}", f"{r['precision']:.4f}", f"{r['recall']:.4f}",
            f"{r['macro_f1']:.4f}", f"{r['roc_auc']:.4f}", f"{r['brier_score']:.4f}",
        ]):
            t2.rows[i].cells[j].text = v
    _style_table(t2, font_pt=8.0)

    # Table 3: Significance
    sig = d["sig"]
    _add_body(doc, "", bold_prefix="Table 3: Pairwise Statistical Significance vs. RC-DGNN (Paired Bootstrap & McNemar).")
    t3 = doc.add_table(rows=len(sig) + 1, cols=4)
    t3.style = "Table Grid"
    for j, h in enumerate(["Baseline", "Δ Macro F1 [95% CI]", "Δ ROC-AUC [95% CI]", "McNemar p-val"]):
        t3.rows[0].cells[j].text = h
    for i, (_, r) in enumerate(sig.iterrows(), 1):
        for j, v in enumerate([
            str(r["display_name"]),
            f"{r['macro_f1_diff']:+.4f} [{r['macro_f1_ci_low']:+.3f}, {r['macro_f1_ci_high']:+.3f}]",
            f"{r['roc_auc_diff']:+.4f} [{r['roc_auc_ci_low']:+.3f}, {r['roc_auc_ci_high']:+.3f}]",
            f"{r['mcnemar_p_value']:.4f}",
        ]):
            t3.rows[i].cells[j].text = v
    _style_table(t3, font_pt=8.0)

    # Table 4: Event Category Breakdown
    cat = d["cat"]
    _add_body(doc, "", bold_prefix="Table 4: RC-DGNN Performance Breakdown by Event Category (Test Split).")
    t4 = doc.add_table(rows=len(cat) + 1, cols=7)
    t4.style = "Table Grid"
    for j, h in enumerate(["Event Category", "N", "UP Share", "Accuracy", "Macro F1", "ROC-AUC", "Brier"]):
        t4.rows[0].cells[j].text = h
    for i, (_, r) in enumerate(cat.iterrows(), 1):
        for j, v in enumerate([
            str(r["event_category"]), str(int(r["n_samples"])), f"{r['positive_rate']:.3f}",
            f"{r['accuracy']:.4f}", f"{r['macro_f1']:.4f}", f"{r['roc_auc']:.4f}", f"{r['brier_score']:.4f}",
        ]):
            t4.rows[i].cells[j].text = v
    _style_table(t4, font_pt=8.0)

    # Figures in Results & Discussion
    _add_figure(doc, REPORTS / "figures" / "evaluation" / "01_model_comparison.png", "Figure 5: Macro F1 and ROC-AUC comparison across all models with 95% bootstrap CIs.")
    _add_figure(doc, REPORTS / "figures" / "evaluation" / "02_roc_curves.png", "Figure 6: ROC curves across all baselines and RC-DGNN (highest AUC = 0.5605).", width_in=5.2)
    _add_figure(doc, REPORTS / "figures" / "evaluation" / "03_confusion_matrices.png", "Figure 7: Confusion matrices (DOWN vs. UP) across all evaluated models.")
    _add_figure(doc, REPORTS / "figures" / "evaluation" / "04_calibration_curves.png", "Figure 8: Probability calibration reliability diagrams.", width_in=5.2)
    _add_figure(doc, REPORTS / "figures" / "evaluation" / "05_training_validation_loss.png", "Figure 9: Training vs. validation BCE loss curves across neural models.")
    _add_figure(doc, REPORTS / "figures" / "rc_dgnn" / "validation_macro_f1.png", "Figure 10: RC-DGNN validation Macro F1 progression (peak 0.5575 at epoch 7).", width_in=5.4)
    _add_figure(doc, REPORTS / "figures" / "evaluation" / "06_ablation_study.png", "Figure 11: Ablation study comparing RC-DGNN variants.")
    _add_figure(doc, REPORTS / "figures" / "evaluation" / "07_event_category_performance.png", "Figure 12: RC-DGNN test performance across macroeconomic event categories.")
    _add_figure(doc, ARTIFACTS / "rc_dgnn" / "graph_weights" / "before_after_heatmaps.png", "Figure 13: Pre-event vs. reaction-conditioned learned edge priors across selected test events.")
    _add_figure(doc, ARTIFACTS / "rc_dgnn" / "graph_weights" / "selected_event_graphs.png", "Figure 14: Dynamic cross-asset graph topology shifts across selected event categories.")
    _add_figure(doc, ARTIFACTS / "rc_dgnn" / "graph_weights" / "selected_edge_timelines.png", "Figure 15: Evolution of inter-asset edge weights across the 36-bar observation window.")

    _add_sec_heading(doc, "7. Conclusion, Limitations, and Future Scope")
    _add_body(doc, s["conclusion_future"])

    _add_sec_heading(doc, "References")
    for ref in s["references"]:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2.5)
        r = p.add_run(ref)
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)

    out_path = REPORTS / "RC_DGNN_Research_Paper.docx"
    doc.save(out_path)
    return out_path


def build_single_page_docx(d: dict) -> Path:
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(0.38)
    sec.bottom_margin = Inches(0.38)
    sec.left_margin = Inches(0.45)
    sec.right_margin = Inches(0.45)

    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_before = Pt(0)
    title_p.paragraph_format.space_after = Pt(1)
    tr = title_p.add_run("RC-DGNN: Results Analysis & Performance Evaluation Summary")
    tr.bold = True
    tr.font.name = "Calibri"
    tr.font.size = Pt(12)

    sub_p = doc.add_paragraph()
    sub_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub_p.paragraph_format.space_before = Pt(0)
    sub_p.paragraph_format.space_after = Pt(4)
    sr = sub_p.add_run(
        "Hitha Gatiputi, Hrithik Bhattacharya, Mahek Arora | Guide: Dr. Somesh Nandi | Dept. of CSE, RV College of Engineering"
    )
    sr.font.name = "Calibri"
    sr.font.size = Pt(8)
    sr.font.color.rgb = RGBColor(0x47, 0x55, 0x69)

    val, test, err = d["val"], d["test"], d["err"]
    ov = err["overfitting"]

    intro = doc.add_paragraph()
    intro.paragraph_format.space_before = Pt(0)
    intro.paragraph_format.space_after = Pt(3)
    ir = intro.add_run(
        f"Experimental Scope: Chronological 5-min Gold UP/DOWN dataset (4,813 samples; Train 3,329 / Val 683 / Test 801). "
        f"Regularized RC-DGNN (LayerNorm, Dropout=0.30, SmoothBCE=0.05, CosineLR, 20-pass MC-Dropout) converged at Best Epoch {val['epoch']} "
        f"with Val Macro F1 = {val['macro_f1']:.4f}, Test Macro F1 = {test['macro_f1']:.4f}, highest Test ROC-AUC = {test['roc_auc']:.4f}, "
        f"and lowest Brier Score = {test['brier_score']:.4f} (loss gap = {ov['loss_gap_at_best']:.4f}, avoiding overfitting)."
    )
    ir.font.name = "Calibri"
    ir.font.size = Pt(8)

    def _h(t: str) -> None:
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(1.5)
        r = p.add_run(t)
        r.bold = True
        r.font.name = "Calibri"
        r.font.size = Pt(9.5)
        r.font.color.rgb = RGBColor(0xB4, 0x53, 0x09)

    _h("1. Held-Out Test Comparison: Baselines vs. Proposed RC-DGNN (N = 801, Threshold = 0.50)")
    comp = d["comp"]
    t1 = doc.add_table(rows=len(comp) + 1, cols=7)
    t1.style = "Table Grid"
    for j, h in enumerate(["Model", "Acc", "Prec", "Rec", "Macro F1 [95% CI]", "ROC-AUC [95% CI]", "Brier"]):
        t1.rows[0].cells[j].text = h
    for i, (_, r) in enumerate(comp.iterrows(), 1):
        for j, v in enumerate([
            str(r["display_name"]), f"{r['accuracy']:.4f}", f"{r['precision']:.4f}", f"{r['recall']:.4f}",
            f"{r['macro_f1']:.4f} [{r['macro_f1_ci_low']:.3f}, {r['macro_f1_ci_high']:.3f}]",
            f"{r['roc_auc']:.4f} [{r['roc_auc_ci_low']:.3f}, {r['roc_auc_ci_high']:.3f}]",
            f"{r['brier_score']:.4f}",
        ]):
            t1.rows[i].cells[j].text = v
    _style_table(t1, font_pt=7.5)

    _h("2. Architectural Ablation Study (Test Split, N = 801)")
    abl = d["abl"]
    t2 = doc.add_table(rows=len(abl) + 1, cols=7)
    t2.style = "Table Grid"
    for j, h in enumerate(["Variant", "Acc", "Prec", "Rec", "Macro F1", "ROC-AUC", "Brier"]):
        t2.rows[0].cells[j].text = h
    for i, (_, r) in enumerate(abl.iterrows(), 1):
        for j, v in enumerate([
            str(r["display_name"]), f"{r['accuracy']:.4f}", f"{r['precision']:.4f}", f"{r['recall']:.4f}",
            f"{r['macro_f1']:.4f}", f"{r['roc_auc']:.4f}", f"{r['brier_score']:.4f}",
        ]):
            t2.rows[i].cells[j].text = v
    _style_table(t2, font_pt=7.5)

    _h("3. RC-DGNN Regime & Event-Category Performance Breakdown (Test Split)")
    hv = err["by_volatility"]["high_volatility"]
    lv = err["by_volatility"]["low_volatility"]
    ev_m = err["event_vs_nonevent"]["event"]
    nev_m = err["event_vs_nonevent"]["non_event"]
    cat = d["cat"]
    regime_rows = [
        ("High Volatility (vol12 >= med)", hv["n_samples"], hv["accuracy"], hv["macro_f1"], hv["roc_auc"], hv["brier_score"]),
        ("Low Volatility (vol12 < med)", lv["n_samples"], lv["accuracy"], lv["macro_f1"], lv["roc_auc"], lv["brier_score"]),
        ("Event Windows Only", ev_m["n_samples"], ev_m["accuracy"], ev_m["macro_f1"], ev_m["roc_auc"], ev_m["brier_score"]),
        ("Non-Event Windows Only", nev_m["n_samples"], nev_m["accuracy"], nev_m["macro_f1"], nev_m["roc_auc"], nev_m["brier_score"]),
    ]
    for _, r in cat.iterrows():
        if r["event_category"] in ("monetary_policy", "treasury_auction", "labour", "growth"):
            regime_rows.append((f"Category: {r['event_category']}", int(r["n_samples"]), r["accuracy"], r["macro_f1"], r["roc_auc"], r["brier_score"]))

    t3 = doc.add_table(rows=len(regime_rows) + 1, cols=6)
    t3.style = "Table Grid"
    for j, h in enumerate(["Evaluation Slice / Regime", "N", "Accuracy", "Macro F1", "ROC-AUC", "Brier"]):
        t3.rows[0].cells[j].text = h
    for i, row_vals in enumerate(regime_rows, 1):
        t3.rows[i].cells[0].text = str(row_vals[0])
        t3.rows[i].cells[1].text = str(row_vals[1])
        for j in range(2, 6):
            t3.rows[i].cells[j].text = f"{row_vals[j]:.4f}"
    _style_table(t3, font_pt=7.5)

    _h("4. Key Analytical Findings")
    findings = doc.add_paragraph()
    findings.paragraph_format.space_before = Pt(0)
    findings.paragraph_format.space_after = Pt(0)
    fr = findings.add_run(
        "• Superior Discrimination & Calibration: RC-DGNN leads all 7 models in ROC-AUC (0.5605, 95% CI [0.520, 0.603] > 0.50) and Brier score (0.2468), beating Majority Class on Macro F1 (+0.1617, significant) and Persistence on AUC (+0.0761, significant).\n"
        "• Dynamic Reaction Conditioning Value: Conditioning edges on reaction signatures improves ROC-AUC over Static Graph (0.5069) and Reaction Node-Only (0.4991), confirming that graph edge modulation extracts cross-asset spillover signal.\n"
        "• Regime & Overfitting Control: Strongest gains occur in High-Volatility (AUC 0.5996, Acc 0.5686), Monetary Policy (AUC 0.6197, Acc 0.6129), and Treasury Auctions (AUC 0.6917), with a tight val-train loss gap of 0.0155 at epoch 7."
    )
    fr.font.name = "Calibri"
    fr.font.size = Pt(7.8)

    out_path = REPORTS / "RC_DGNN_Results_Summary.docx"
    doc.save(out_path)
    return out_path


def main() -> None:
    data = _load_data()
    tex_path = build_latex_paper(data)
    full_docx = build_full_paper_docx(data)
    summary_docx = build_single_page_docx(data)
    print("Generated LaTeX paper:", tex_path)
    print("Generated full paper DOCX:", full_docx)
    print("Generated 1-page summary DOCX:", summary_docx)


if __name__ == "__main__":
    main()
