"""Every registered run. Written to configs/experiments_registered.json before training.

Fixed in advance: model selection by validation ROC-AUC; strict point-in-time macro inputs; five seeds;
decision threshold 0.5; test predictions used only for the final report.
"""
from __future__ import annotations

import json

from src.data.dataset import ROOT

SEEDS = [42, 43, 44, 45, 46]
OLD = ["market_lstm", "market_event_lstm", "static_gnn_lstm", "event_dynamic_gnn"]
NEW = ["gru", "tcn", "transformer", "itransformer", "gatv2_lstm", "mtgnn"]
NEURAL = ["rc_dgnn", *OLD, *NEW]
TREES = ["logistic", "random_forest", "xgboost", "lightgbm"]
TUNE = [dict(lr=lr, dropout=d) for lr in (3e-4, 1e-3) for d in (0.2, 0.4)]
TRAIN = dict(weight_decay=0.03, label_smoothing=0.05, batch_size=64, max_epochs=40, patience=8, clip=1.0,
             schedule="cosine to 0.1 lr", selection="validation ROC-AUC")
FEATURES = ["latency", "direction", "magnitude", "volatility_change", "time_to_peak", "persistence", "decay"]
GROUPS = {"B_dir_mag": [1, 2], "C_mag_vol": [2, 3], "D_lat_peak": [0, 4], "E_pers_decay": [5, 6], "F_dir_mag_pers": [1, 2, 5]}
RULES = ["2sigma", "2.5sigma", "3.5sigma", "4sigma", "p95", "p99", "mad3"]
CAT, SUR, FIN = list(range(35, 42)), [42, 43], list(range(35))
NOMACRO = {"zero_macro": True}


def specs() -> list[dict]:
    """One dict per configuration: exp, name, model, data (loader arguments), edit (input edits), arch (switches)."""
    out = []

    def add(exp, name, model="rc_dgnn", data=None, edit=None, arch=None, **kw):
        out.append({"exp": exp, "name": name, "model": model, "data": data or {}, "edit": edit or {}, "arch": arch or {}, **kw})

    for m in NEURAL + TREES:
        add("main", m, m)
        for f in ("fold1", "fold2", "fold3"):
            add(f, m, m, {"variant": f})
    add("macro", "macro_original_rule", data={"macro": "default"})
    for r in RULES:
        add("threshold", r, edit={"rule": r})
    for w in (15, 30, 45, 60, 90):
        for m in ("rc_dgnn", "xgboost"):
            add("window", f"{m}_w{w}", m, {"variant": f"window{w}"})
    for i, f in enumerate(FEATURES):
        add("feature", f"without_{f}", edit={"reaction_keep": [j for j in range(7) if j != i]})
    for k, v in GROUPS.items():
        add("feature_group", k, edit={"reaction_keep": v})
    no_r = {"use_reaction": False, "condition_edges_on_reaction": False}
    add("feature_group", "G_none", arch=no_r)
    for k, a, e in [("static_graph", {"dynamic_graph": False}, {}), ("dynamic_without_reaction", no_r, {}),
                    ("reaction_nodes_only", {"condition_edges_on_reaction": False}, {}),
                    ("reaction_edges_only", {"reaction_in_nodes": False}, {}),
                    ("no_event_embeddings", {"use_event_embeddings": False}, {}), ("no_macro", {}, NOMACRO),
                    ("no_gold_residual", {"gold_residual": False}, {}), ("no_reaction_pooling", {"reaction_pool": False}, {}),
                    ("ordinary_gat", {"plain_gat": True}, {}), ("fixed_correlation_graph", {"graph": "abs_corr"}, {})]:
        add("architecture", k, arch=a, edit=e)
    for g in ("pearson", "mutual_info", "full", "rolling_corr"):
        add("graph_type", g, arch={"graph": g})
    for h in (15, 30, 60, 120, 240):
        for m in ("rc_dgnn", "market_lstm", "xgboost"):
            add("horizon", f"{m}_h{h}", m, {"label": f"y_common_h{h}"})
    for z in ("010", "025", "050"):
        add("neutral_zone", f"nz{z}", data={"label": f"y_nz{z}"})
    add("regression", "r_norm", data={"label": "r_norm"}, task="regression")
    add("multitask", "direction_vol_absret", task="multitask")
    A = ["Gold", "USD", "Bonds", "Equities", "Oil"]
    for i in range(1, 5):
        add("asset_add", "+".join(A[:i]), data={"mask_assets": A[i:]})
    for a in A[1:]:
        add("asset_drop", f"without_{a}", data={"mask_assets": [a]})
    no_e = {"use_event_context": False}
    for k, a, e in [("J1_market", {**no_r, **no_e}, {}), ("J2_category", no_r, {"event_keep": CAT}),
                    ("J3_surprise", no_r, {"event_keep": SUR}), ("J4_finbert", no_r, {"event_keep": FIN}),
                    ("J5_reaction", no_e, {}), ("J6_category_surprise", no_r, {"event_keep": CAT + SUR}),
                    ("J7_reaction_event", {}, {})]:
        add("information", k, arch=a, edit={**e, **NOMACRO})
    for v in (0.25, 0.75):                                      # added after the first 684 runs; 0.5 is the main model
        add("self_loop", f"self_loop_{v:.2f}", arch={"self_loop": v}, added_later=True)
    return out


if __name__ == "__main__":
    s = specs()
    (ROOT / "configs" / "experiments_registered.json").write_text(json.dumps(
        {"seeds": SEEDS, "training": TRAIN, "tuning_grid": TUNE, "primary_comparison": "RC-DGNN versus each baseline, main split, "
         "difference in ROC-AUC, bootstrap clustered by New York trading day, Holm correction", "runs": s}, indent=1))
    n = sum(1 if x["model"] == "logistic" else len(SEEDS) for x in s)
    print(len(s), "configurations,", n, "training runs")
