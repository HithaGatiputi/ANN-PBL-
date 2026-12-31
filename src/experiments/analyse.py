"""Result tables: comparison, walk-forward, event analysis, ablations, sensitivity, calibration, selective prediction.

Usage:  python -m src.experiments.analyse      -> reports/tables/experiments/*.md, reports/figures/experiments/*.png
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import spearmanr

from src.data.dataset import ROOT
from src.experiments.registry import NEURAL, TREES, specs
from src.experiments.run import load
from src.experiments.stats import (boot, ci, cluster_weights, ece, holm, md, point, prob, pval, runs, samples, scores)
from src.visualization import eda  # noqa: F401  (house plot style)

TAB, FIG = ROOT / "reports" / "tables" / "experiments", ROOT / "reports" / "figures" / "experiments"
MODELS = ["rc_dgnn"] + [m for m in NEURAL + TREES if m != "rc_dgnn"]
SPEC = {(s["exp"], s["name"]): s for s in specs()}
pm = lambda v, d=3: f"{np.mean(v):.{d}f} ± {np.std(v, ddof=1):.{d}f}" if len(v) > 1 else f"{v[0]:.{d}f}"
iv = lambda c, d=3: f"[{c[0]:.{d}f}, {c[1]:.{d}f}]"
N_NOTE = "Mean ± standard deviation over training seeds. Intervals: 95% bootstrap over New York trading days (2,000 resamples)."


def out(name, title, *parts):
    (TAB / f"{name}.md").write_text(f"# {title}\n\n" + "\n\n".join(parts) + "\n")


def naive(exp):
    """Majority-class and persistence probabilities on the test split of a configuration."""
    d = load(SPEC[(exp, "rc_dgnn")])
    (tr, _), (te, _) = d["train"], d["test"]
    r = np.log(te["raw_close"][:, -1, 0] / te["raw_close"][:, 23, 0])
    return {"majority": np.full((1, len(te["y"])), tr["y"].mean()), "persistence": expit(100 * np.nan_to_num(r))[None]}


def main_table():
    ref = runs("main", "rc_dgnn")
    y, ids = ref["test_y"], ref["test_id"]
    P = {m: prob(runs("main", m)["test_z"]) for m in MODELS} | naive("main")
    W, WB = cluster_weights(ids), cluster_weights(ids, "block")
    rows, cmp = [], []
    for m, p in P.items():
        s = [scores(y, q) for q in p]
        info = runs("main", m)["info"] if m in MODELS else None
        rows.append({"Model": m, **{k: pm([x[k] for x in s]) for k in s[0]}, "AUC 95% CI": iv(ci(boot("AUC", y, p, W))),
                     "Parameters": f"{info[0]['params']:,}" if info and info[0]["params"] else "-",
                     "Train s": f"{np.mean([i['seconds'] for i in info]):.0f}" if info else "-",
                     "ms/sample": f"{np.mean([i['infer_ms_per_sample'] for i in info]):.3f}" if info else "-"})
        if m != "rc_dgnn":
            r = {"Baseline": m}
            for k in ("AUC", "Macro F1", "Brier"):
                d = boot(k, y, P["rc_dgnn"], W) - boot(k, y, p, W)
                r[f"Δ {k}"], r[f"{k} CI"], r[f"{k} p"] = point(k, y, P["rc_dgnn"]) - point(k, y, p), iv(ci(d)), pval(d)
            r["block p"] = pval(boot("AUC", y, P["rc_dgnn"], WB) - boot("AUC", y, p, WB))
            cmp.append(r)
    for k in ("AUC", "Macro F1", "Brier"):
        for r, a in zip(cmp, holm([r[f"{k} p"] for r in cmp])):
            r[f"{k} Holm p"] = f"{a:.3f}"
            r[f"Δ {k}"] = f"{r[f'Δ {k}']:+.3f}"; r[f"{k} p"] = f"{r[f'{k} p']:.3f}"
    for r in cmp:
        r["block p"] = f"{r['block p']:.3f}"
    out("model_comparison", "Model comparison, main test split (n = %d)" % len(y), N_NOTE, md(rows),
        "## RC-DGNN minus each baseline", "Positive ΔAUC and ΔMacro F1, and negative ΔBrier, favour RC-DGNN. Holm correction is applied within each metric "
        "over all baselines. `block p`: ΔAUC with 5-day moving blocks.", md(cmp, ["Baseline", "Δ AUC", "AUC CI", "AUC p", "AUC Holm p", "block p",
        "Δ Macro F1", "Macro F1 CI", "Macro F1 Holm p", "Δ Brier", "Brier CI", "Brier Holm p"]))
    return P


def folds():
    rows, agg = [], []
    names = MODELS + ["majority", "persistence"]
    per = {m: {} for m in names}
    for f in ("fold1", "fold2", "fold3"):
        nv, y = naive(f), runs(f, "rc_dgnn")["test_y"]
        for m in names:
            p = nv[m] if m in nv else prob(runs(f, m)["test_z"])
            s = [scores(y, q) for q in p]
            per[m][f] = {k: np.mean([x[k] for x in s]) for k in s[0]}
            rows.append({"Fold": f"{f} (test {2022 + int(f[-1])}, n={len(y)})", "Model": m, **{k: pm([x[k] for x in s]) for k in s[0] if k != "NLL"}})
    for m in names:
        agg.append({"Model": m, **{k: pm([per[m][f][k] for f in per[m]]) for k in ("AUC", "PR-AUC", "Macro F1", "Bal. acc.", "Brier", "ECE", "MCC")},
                    "AUC 2023 / 2024 / 2025": " / ".join(f"{per[m][f]['AUC']:.3f}" for f in per[m])})
    agg.sort(key=lambda r: -float(r["AUC"].split()[0]))
    d = {m: [per["rc_dgnn"][f]["AUC"] - per[m][f]["AUC"] for f in per[m]] for m in names if m != "rc_dgnn"}
    out("walk_forward", "Walk-forward evaluation", "Mean ± standard deviation across the three test years, each averaged over seeds. Sorted by AUC.", md(agg),
        "## Folds in which RC-DGNN has the higher AUC", md([{"Baseline": m, "Folds won": f"{sum(x > 0 for x in v)} of 3", "ΔAUC by fold": " / ".join(f"{x:+.3f}" for x in v)} for m, v in d.items()]),
        "## Every fold (± over seeds)", md(rows))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    top = ["rc_dgnn"] + [r["Model"] for r in agg if r["Model"] != "rc_dgnn"][:5]
    for i, m in enumerate(top):
        ax.plot([2023, 2024, 2025], [per[m][f]["AUC"] for f in per[m]], marker="o", lw=2.4 if i == 0 else 1.4, color=eda.SERIES[i % len(eda.SERIES)] if i < len(eda.SERIES) else eda.INK2, label=m)
    ax.axhline(0.5, color=eda.INK2, ls="--", lw=1); ax.set(xticks=[2023, 2024, 2025], xlabel="Test year", ylabel="ROC-AUC")
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, 0.5)); fig.savefig(FIG / "walk_forward_auc.png", dpi=200); plt.close(fig)


def events(P):
    ref = runs("main", "rc_dgnn")
    y, m = ref["test_y"], samples().loc[ref["test_id"]]
    W, ev, cat = cluster_weights(ref["test_id"]), m.is_event.to_numpy(), m.event_category.to_numpy()
    rows, dist = [], []
    for k, p in P.items():
        a, b = boot("AUC", y[ev], p[:, ev], W[:, ev]), boot("AUC", y[~ev], p[:, ~ev], W[:, ~ev])
        rows.append({"Model": k, "Event AUC": f"{point('AUC', y[ev], p[:, ev]):.3f} {iv(ci(a))}", "Non-event AUC": f"{point('AUC', y[~ev], p[:, ~ev]):.3f} {iv(ci(b))}",
                     "Overall AUC": f"{point('AUC', y, p):.3f}", "Event minus non-event": iv(ci(a - b)),
                     "Event macro F1": f"{point('Macro F1', y[ev], p[:, ev]):.3f}", "Non-event macro F1": f"{point('Macro F1', y[~ev], p[:, ~ev]):.3f}"})
    p = P["rc_dgnn"]
    for c in [*m[ev].event_category.value_counts().index, "none"]:
        i = cat == c
        with np.errstate(all="ignore"):
            d = boot("AUC", y[i], p[:, i], W[:, i])
        few = i.sum() < 30
        dist.append({"Category": c + (" (descriptive only)" if few else ""), "n": int(i.sum()), "UP share": f"{y[i].mean():.1%}", "AUC": f"{point('AUC', y[i], p[:, i]):.3f} {iv(ci(d))}",
                     "Macro F1": f"{point('Macro F1', y[i], p[:, i]):.3f}", "Brier": f"{point('Brier', y[i], p[:, i]):.3f}"})
    out("event_vs_non_event", "Event and non-event performance", f"Test split: {ev.sum()} event and {(~ev).sum()} non-event samples. {N_NOTE}", md(rows),
        "## RC-DGNN by event category", "Categories with fewer than 30 test samples are descriptive only; none of these comparisons is a confirmatory test.", md(dist))


TITLES = {"feature": ("ablation_features", "Single reaction-feature ablation"), "feature_group": ("ablation_feature_groups", "Reaction-feature groups"),
          "architecture": ("ablation_architecture", "Architecture ablation"), "graph_type": ("graph_types", "Graph structures"),
          "threshold": ("reaction_thresholds", "Reaction threshold sensitivity"), "asset_add": ("assets_added", "Asset universe, added one at a time"),
          "asset_drop": ("assets_removed", "Leave-one-asset-out"), "information": ("information_sources", "Surprise versus observed reaction"),
          "macro": ("macro_timing", "Macro timing rule"), "multitask": ("multitask", "Multi-task training"),
          "self_loop": ("self_loop_share", "Self-loop share")}


def paired():
    """Every single-change experiment against the full model on the same test samples."""
    ref = runs("main", "rc_dgnn")
    y, full = ref["test_y"], prob(ref["test_z"])
    W = cluster_weights(ref["test_id"])
    base = {k: boot(k, y, full, W) for k in ("AUC", "Brier")}
    allr = []
    for exp, (f, title) in TITLES.items():
        rows = [{"Variant": "**full RC-DGNN**", **{k: pm([scores(y, q)[k] for q in full]) for k in ("AUC", "Macro F1", "Brier")}, "ΔAUC (variant - full)": "", "95% CI": "", "p": 1.0, "ΔBrier": ""}]
        names = [s["name"] for s in specs() if s["exp"] == exp]
        for n in names:
            r = runs(exp, n)
            assert (r["test_id"] == ref["test_id"]).all()
            p = prob(r["test_z"])
            d = boot("AUC", y, p, W) - base["AUC"]
            rows.append({"Variant": n, **{k: pm([scores(y, q)[k] for q in p]) for k in ("AUC", "Macro F1", "Brier")},
                         "ΔAUC (variant - full)": f"{point('AUC', y, p) - point('AUC', y, full):+.3f}", "95% CI": iv(ci(d)), "p": pval(d),
                         "ΔBrier": f"{point('Brier', y, p) - point('Brier', y, full):+.4f}"})
        h = holm([r["p"] for r in rows[1:]])
        for r, a in zip(rows[1:], h):
            r["Holm p"], r["p"] = f"{a:.3f}", f"{r['p']:.3f}"
        rows[0]["Holm p"] = rows[0]["p"] = ""
        extra = threshold_counts() if exp == "threshold" else ""
        out(f, title, N_NOTE + " Holm correction within this table.", md(rows), *([extra] if extra else []))
        allr += [(exp, *[r[k] for k in ("Variant", "AUC", "ΔAUC (variant - full)", "95% CI", "Holm p")]) for r in rows[1:]]
    return allr


def threshold_counts():
    rows = []
    for name in ["3sigma"] + [s["name"] for s in specs() if s["exp"] == "threshold"]:
        s = SPEC[("main", "rc_dgnn")] if name == "3sigma" else SPEC[("threshold", name)]
        a, ids = load(s)["test"]
        ev = samples().loc[ids].is_event.to_numpy()
        hit = a["reaction_mask"][ev][:, -1, :, 0]                  # latency exists = an abnormal reaction was detected
        rows.append({"Rule": name, "Abnormal reactions (test events)": int(hit.sum()), "Assets reacting per event": f"{hit.sum(1).mean():.2f}", "Events with none": f"{(hit.sum(1) == 0).mean():.1%}"})
    return "## Detected reactions\n\nPercentile and MAD rules use the event's own two-hour pre-window of 5-minute returns.\n\n" + md(rows)


def unpaired():
    """Configurations whose label or sample set differs: no paired test against the main result."""
    for exp, f, title, note in [("window", "reaction_windows", "Reaction window length", "All windows share one sample set; each has its own cutoff and its own 60-minute label."),
                                ("horizon", "horizons", "Prediction horizon", "All horizons share one sample set and cutoff; only the label changes."),
                                ("neutral_zone", "neutral_zone", "Neutral-zone labels", "Trained and evaluated only on samples outside the neutral zone, so sample sets differ.")]:
        rows = []
        for s in [s for s in specs() if s["exp"] == exp]:
            r = runs(exp, s["name"])
            y, p = r["test_y"], prob(r["test_z"])
            rows.append({"Configuration": s["name"], "n test": len(y), "UP share": f"{y.mean():.1%}", **{k: pm([scores(y, q)[k] for q in p]) for k in ("AUC", "Macro F1", "Brier")},
                         "AUC 95% CI": iv(ci(boot("AUC", y, p, cluster_weights(r["test_id"]))))})
        out(f, title, note + " " + N_NOTE, md(rows))
    r = runs("regression", "r_norm")
    y, rows = r["test_y"], []
    tr = load(SPEC[("regression", "r_norm")])["train"][0]["y"].mean()
    f = lambda z: {"MAE": np.abs(z - y).mean(), "RMSE": np.sqrt(((z - y) ** 2).mean()), "Directional accuracy": ((z > 0) == (y > 0)).mean(),
                   "Spearman": spearmanr(z, y)[0] if np.ptp(z) else 0.0, "Out-of-sample R²": 1 - ((z - y) ** 2).sum() / ((y - tr) ** 2).sum()}
    s = [f(z) for z in r["test_z"]]
    out("regression", "Volatility-normalised return regression", "R² is measured against the training mean.", md([{"Model": "RC-DGNN regression", **{k: pm([x[k] for x in s]) for k in s[0]}},
        {"Model": "training mean", **{k: f"{v:.3f}" for k, v in f(np.full(len(y), tr)).items()}}]))


def calibration():
    from src.experiments.graphs import mc_logits
    r = runs("main", "rc_dgnn")
    vy, y, W = r["val_y"], r["test_y"], cluster_weights(r["test_id"])
    from sklearn.isotonic import IsotonicRegression
    nll = lambda z, t: np.mean(np.logaddexp(0, z) - t * z)
    P = {k: [] for k in ("none", "temperature", "platt", "isotonic", "mc_dropout")}
    mc = mc_logits()
    for i, (vz, z) in enumerate(zip(r["val_z"], r["test_z"])):
        T = np.exp(minimize_scalar(lambda t: nll(vz / np.exp(t), vy), bounds=(-3, 5), method="bounded").x)
        a, b = minimize(lambda w: nll(w[0] * vz + w[1], vy), [1.0, 0.0]).x
        P["none"].append(expit(z)); P["temperature"].append(expit(z / T)); P["platt"].append(expit(a * z + b))
        P["isotonic"].append(np.clip(IsotonicRegression(out_of_bounds="clip").fit(vz, vy).predict(z), 0.01, 0.99)); P["mc_dropout"].append(mc[i])
    base, rows = y.mean() * (1 - y.mean()), []
    tr = load(SPEC[("main", "rc_dgnn")])["train"][0]["y"].mean()
    clim = np.mean((tr - y) ** 2)
    for k, p in P.items():
        p = np.stack(p); e = []
        for q in p:
            s, l = scores(y, q), logit(np.clip(q, 1e-4, 1 - 1e-4))
            sl, ic = minimize(lambda w: nll(w[0] * l + w[1], y), [1.0, 0.0]).x
            e.append({"Brier": s["Brier"], "Brier skill": 1 - s["Brier"] / clim, "NLL": s["NLL"], "ECE 10 bins": s["ECE"], "ECE 15 bins": ece(y, q, 15),
                      "Adaptive ECE": ece(y, q, 10, True), "Slope": sl, "Intercept": ic, "AUC": s["AUC"]})
        rows.append({"Method": k, **{c: pm([x[c] for x in e]) for c in e[0]}, "Brier 95% CI": iv(ci(boot("Brier", y, p, W)))})
    out("calibration", "Calibration of RC-DGNN", f"Calibrators are fitted on validation predictions only. Brier skill is relative to always predicting the training UP share ({tr:.3f}; Brier {clim:.4f}). "
        "Slope 1 and intercept 0 are ideal. Isotonic output is clipped to [0.01, 0.99].", md(rows))
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for i, k in enumerate(("none", "platt", "mc_dropout")):
        q = np.mean(P[k], 0); e = np.quantile(q, np.linspace(0, 1, 9)); b = np.clip(np.searchsorted(e, q, side="right") - 1, 0, 7)
        u = [j for j in range(8) if (b == j).any()]
        ax.plot([q[b == j].mean() for j in u], [y[b == j].mean() for j in u], marker="o", color=eda.SERIES[i], label=k)
    ax.plot([0.3, 0.75], [0.3, 0.75], color=eda.INK2, ls="--", lw=1); ax.set(xlabel="Predicted P(UP)", ylabel="Observed UP share"); ax.legend(frameon=False)
    fig.savefig(FIG / "reliability.png", dpi=200); plt.close(fig)

    sel, curves = [], {}
    for name in ("rc_dgnn", "xgboost", "market_lstm"):
        p = prob(runs("main", name)["test_z"]); err, au = [], []
        cov = np.arange(20, len(y) + 1)
        for q in p:
            o = np.argsort(-np.abs(q - 0.5), kind="stable"); w = ((q >= 0.5) != (y > 0.5))[o]
            err.append(np.cumsum(w)[cov - 1] / cov)
            au.append([scores(y[o[:int(c * len(y))]], q[o[:int(c * len(y))]])["AUC"] for c in (1, .9, .8, .7, .6)])
        err, au = np.array(err), np.array(au); curves[name] = err.mean(0)
        sel.append({"Model": name, **{f"{int(c * 100)}%: error / AUC": f"{err[:, int(c * len(y)) - 20].mean():.3f} / {au[:, j].mean():.3f}" for j, c in enumerate((1, .9, .8, .7, .6))}, "AURC": pm(err.mean(1))})
    out("selective_prediction", "Selective prediction", "Samples are kept in order of |P(UP) - 0.5|. A useful confidence score makes error fall as coverage falls. AURC: area under the risk-coverage curve, lower is better.", md(sel))
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for i, (k, v) in enumerate(curves.items()):
        ax.plot(cov / len(y) * 100, v, color=eda.SERIES[i], label=k)
    ax.set(xlabel="Coverage (%)", ylabel="Error rate", ylim=(0.3, 0.65)); ax.legend(frameon=False); fig.savefig(FIG / "risk_coverage.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    P = main_table(); folds(); events(P); paired(); unpaired(); calibration()
    print("written to", TAB)
