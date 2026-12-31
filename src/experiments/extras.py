"""Later additions to the revision: multi-event check, computational cost, three figures.

    python -m src.experiments.extras overlap    # effect of several releases close together
    python -m src.experiments.extras cost       # time per epoch, inference, memory (run on an idle machine)
    python -m src.experiments.extras figures    # walk-forward protocol, feature heatmap, horizons
Writes reports/tables/experiments/*.md and reports/figures/experiments/*.png. Trains no reported model.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import threading
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from src.data.dataset import PROC
from src.experiments.analyse import FIG, MODELS, SPEC, iv, naive, out
from src.experiments.registry import FEATURES, NEURAL, SEEDS, TRAIN
from src.experiments.run import auc, load, params_for
from src.experiments.stats import boot, ci, cluster_weights, holm, md, point, prob, pval, runs, samples
from src.visualization import eda

NAMES = {"rc_dgnn": "RC-DGNN", "xgboost": "XGBoost", "market_lstm": "Market LSTM"}


# ---- several releases close together ------------------------------------------------------------
def overlap_flags(s=None):
    """Per sample, the number of calendar releases in each part of the window (5-minute bars, tau = anchor bar).

    same_bar: other releases in the anchor's bar; later: after that bar, before the cutoff; earlier: in the
    two-hour pre-window; target: from the cutoff to the target time, so never visible to the model.
    """
    s = samples() if s is None else s
    b = np.sort(pd.read_parquet(PROC / "events.parquet").timestamp_utc.dt.floor("5min").dt.as_unit("ns").astype("int64").to_numpy())
    t = {k: s[k].dt.as_unit("ns").astype("int64").to_numpy() for k in ("window_start", "tau", "cutoff", "target_time")}
    bar = 5 * 60 * 10**9
    n = lambda lo, hi: np.searchsorted(b, hi, "left") - np.searchsorted(b, lo, "left")          # lo <= release < hi
    f = pd.DataFrame({"same_bar": n(t["tau"], t["tau"] + bar) - s.is_event.to_numpy().astype(int),
                      "later": n(t["tau"] + bar, t["cutoff"]), "earlier": n(t["window_start"] - bar, t["tau"]),
                      "target": n(t["cutoff"], t["target_time"])}, index=s.index)
    f["single_event"] = s.is_event.to_numpy() & (f[["same_bar", "later", "earlier", "target"]].sum(axis=1) == 0).to_numpy()
    return f


def overlap():
    s, f = samples(), overlap_flags()
    f.reset_index().to_parquet(PROC / "event_overlap.parquet", index=False)
    e = s.is_event.to_numpy()
    masks = {"All event samples": e, "Single event, nothing else in any window": f.single_event.to_numpy(),
             "At least one other release (any part)": e & ~f.single_event.to_numpy(),
             "Other release in the same 5-minute bar": e & (f.same_bar > 0).to_numpy(), "Later release before the cutoff": e & (f.later > 0).to_numpy(),
             "Earlier release in the two-hour pre-window": e & (f.earlier > 0).to_numpy(), "Release during the predicted hour": e & (f.target > 0).to_numpy()}
    masks |= {"All non-event samples": ~e, "Non-event, release during the predicted hour": ~e & (f.target > 0).to_numpy(),
              "Non-event, no release during the predicted hour": ~e & (f.target == 0).to_numpy()}
    split = s.split.to_numpy()
    counts = [{"Samples": k, **{c.capitalize(): f"{(m & (split == c)).sum():,}" for c in ("train", "val", "test")}} for k, m in masks.items()]

    ref = runs("main", "rc_dgnn")
    y, ids = ref["test_y"], ref["test_id"]
    W, pos = cluster_weights(ids), s.index.get_indexer(ids)
    P = {m: prob(runs("main", m)["test_z"]) for m in MODELS} | naive("main")
    M = {k: m[pos] for k, m in masks.items()}
    a = lambda p, i: boot("AUC", y[i], p[:, i], W[:, i])
    with np.errstate(all="ignore"):
        rows = [{"Test samples": k, "n": int(i.sum()), "UP share": f"{y[i].mean():.1%}",
                 **{NAMES[m] + " AUC": f"{point('AUC', y[i], P[m][:, i]):.3f} {iv(ci(a(P[m], i)))}" for m in NAMES}} for k, i in M.items()]
        single, multi = M["Single event, nothing else in any window"], M["At least one other release (any part)"]
        diff = [{"Model": m, "Single event": f"{point('AUC', y[single], p[:, single]):.3f}", "With other releases": f"{point('AUC', y[multi], p[:, multi]):.3f}",
                 "Difference 95% CI": iv(ci(d)), "p": pval(d)} for m, p in P.items() if m != "majority" for d in [a(p, single) - a(p, multi)]]
        vs = []
        for m, p in P.items():
            if m != "rc_dgnn":
                d = a(P["rc_dgnn"], single) - a(p, single)
                vs.append({"Baseline": m, "ΔAUC": f"{point('AUC', y[single], P['rc_dgnn'][:, single]) - point('AUC', y[single], p[:, single]):+.3f}", "95% CI": iv(ci(d)), "p": pval(d)})
    for t in (diff, vs):
        for r, h in zip(t, holm([r["p"] for r in t])):
            r["p"], r["Holm p"] = f"{r['p']:.3f}", f"{h:.3f}"
    out("multi_event", "Samples with several releases close together",
        "The saved predictions are scored on subsets; nothing was retrained. This is an exploratory check added after the main results. "
        "Intervals: 95% bootstrap over New York trading days. The categories overlap, except single versus other. Only calendar releases are counted, so unscheduled news is not covered. "
        "Releases in the predicted hour are never model inputs. Flags per sample: `data/processed/event_overlap.parquet`.",
        "## Sample counts", md(counts), "## AUC by subset, main test split", md(rows), "## Single event minus samples with other releases", "Holm correction within the table.", md(diff),
        "## RC-DGNN minus each baseline, single-event samples only", "Positive favours RC-DGNN. Holm correction within the table.", md(vs))
    return counts, rows


# ---- computational cost ---------------------------------------------------------------------------
def measure(model):
    """Runs in its own process: single-thread training and inference on real batches, with memory sampled throughout."""
    import os

    import torch
    from torch import nn

    from src.experiments.run import build, predict, tensors
    torch.set_num_threads(1); torch.manual_seed(0)
    rss = lambda: int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) / 1024
    spec = SPEC[("main", model)]
    data = load(spec)
    a, te = data["train"][0], tensors(data["test"][0], spec)
    hp, b, y = params_for(spec), tensors(a, spec), torch.from_numpy(a["y"].astype(np.float32))
    m = build(spec, hp, a)
    opt = torch.optim.AdamW(m.parameters(), lr=hp["lr"], weight_decay=TRAIN["weight_decay"])
    base, peak, stop = rss(), [0.0], threading.Event()

    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], rss()); time.sleep(0.05)
    th = threading.Thread(target=watch); th.start()
    m.train(); t = []
    for idx in torch.randperm(len(y)).split(TRAIN["batch_size"])[:13]:
        t0 = time.perf_counter()
        loss = nn.functional.binary_cross_entropy_with_logits(m({k: v[idx] for k, v in b.items()}), y[idx])
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_(m.parameters(), TRAIN["clip"]); opt.step()
        t.append(time.perf_counter() - t0)
    inf = []
    for _ in range(3):
        t0 = time.perf_counter(); predict(m, te); inf.append(1000 * (time.perf_counter() - t0) / len(te["X_market"]))
    stop.set(); th.join()
    print(json.dumps({"params": sum(p.numel() for p in m.parameters()), "epoch_s": float(np.median(t[3:])) * len(y) / TRAIN["batch_size"],
                      "infer_ms": float(np.median(inf)), "extra_mb": max(peak[0] - base, 0), "peak_mb": peak[0]}))


def cost():
    cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip() if sys.platform == "darwin" else platform.processor()
    call = lambda m: json.loads(subprocess.check_output([sys.executable, "-W", "ignore", "-m", "src.experiments.extras", "measure", m], text=True).splitlines()[-1])
    R = {m: [] for m in NEURAL}
    for _ in range(3):                                            # interleaved, so a busy spell does not hit one model only
        for m in NEURAL:
            R[m].append(call(m))
    rows = []
    for m, q in R.items():
        v = lambda k: [x[k] for x in q]
        rows.append({"Model": m, "Parameters": f"{q[0]['params']:,}", "Training s/epoch, fastest (range)": f"{min(v('epoch_s')):.1f} ({min(v('epoch_s')):.1f} to {max(v('epoch_s')):.1f})",
                     "Mean epochs run": f"{np.mean([i['epochs'] for i in runs('main', m)['info']]):.0f}",
                     "Inference ms/sample, fastest (range)": f"{min(v('infer_ms')):.3f} ({min(v('infer_ms')):.3f} to {max(v('infer_ms')):.3f})",
                     "Extra memory, MB (range)": f"{min(v('extra_mb')):.0f} to {max(v('extra_mb')):.0f}", "Process peak, MB": f"{max(v('peak_mb')):.0f}"})
    out("computational_cost", "Computational cost of the neural models",
        f"Hardware: {cpu}, CPU only, one thread, no GPU. Each model is measured in its own process, one at a time, in three interleaved rounds. Other desktop apps were open, so the fastest round is the best estimate and the range shows the disturbance. Time per epoch is the median time of 10 training batches (after 3 warm-up batches) "
        f"scaled to the {len(load(SPEC[('main', 'rc_dgnn')])['train'][0]['y']):,} training samples, batch size {TRAIN['batch_size']}, without validation. Inference is the median of 3 passes over the test set, batch size 256. "
        "Extra memory is the peak during training and inference above the level with data and model loaded; the process peak also includes Python, PyTorch and the dataset. Memory is approximate, sampled about every 0.05 s.", md(rows))


# ---- figures --------------------------------------------------------------------------------------
def protocol():
    fig, ax = plt.subplots(figsize=(8.4, 2.9))
    for i, f in enumerate(("fold1", "fold2", "fold3")):
        s = pd.read_parquet(PROC / "variants" / f / "samples.parquet")
        for sp in ("train", "val", "test"):
            c = s[s.split == sp].cutoff
            a, b = c.min(), c.max()
            ax.barh(2 - i, (b - a).total_seconds() / 86400, left=mdates.date2num(a), height=0.56, color=eda.SPLIT_COLOR[sp], label={"train": "Training", "val": "Validation", "test": "Test"}[sp] if i == 0 else None)
            ax.text(mdates.date2num(a + (b - a) / 2), 2 - i, f"n = {len(c):,}", ha="center", va="center", fontsize=9, color=eda.INK)
    ax.xaxis_date(); ax.xaxis.set_major_locator(mdates.YearLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set(yticks=[2, 1, 0], yticklabels=["Fold 1", "Fold 2", "Fold 3"], xlabel="Prediction cutoff date"); ax.grid(axis="y", visible=False); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(FIG / "walk_forward_protocol.png", dpi=200); plt.close(fig)


def heatmap():
    full = runs("main", "rc_dgnn")
    y = full["test_y"]
    base = np.array([auc(y, z) for z in full["test_z"]])
    D = np.stack([[auc(y, z) for z in runs("feature", f"without_{f}")["test_z"]] - base for f in FEATURES])
    D = np.c_[D, D.mean(1)]
    lim = np.abs(D).max()
    cm = LinearSegmentedColormap.from_list("d", [eda.SERIES[1], "#efefef", eda.SERIES[0]])
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    im = ax.imshow(D, cmap=cm, vmin=-lim, vmax=lim, aspect="auto")
    for i, j in np.ndindex(D.shape):
        ax.text(j, i, "0.000" if abs(D[i, j]) < 5e-4 else f"{D[i, j]:+.3f}", ha="center", va="center", fontsize=9, color=eda.INK, fontweight="bold" if j == 5 else None)
    ax.axvline(4.5, color="white", lw=5); ax.grid(False)
    ax.set(xticks=range(6), xticklabels=[*(f"Seed {s}" for s in SEEDS), "Mean"], yticks=range(7), yticklabels=[f.replace("_", " ").capitalize() for f in FEATURES], ylabel="Feature removed")
    ax.tick_params(length=0); ax.spines[:].set_visible(False)
    cb = fig.colorbar(im, ax=ax, pad=0.02); cb.outline.set_visible(False); cb.set_label("AUC change after removal")
    fig.savefig(FIG / "feature_ablation_heatmap.png", dpi=200); plt.close(fig)


def horizons():
    H = [15, 30, 60, 120, 240]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    for k, (m, name) in enumerate(NAMES.items()):
        v, lo, hi = [], [], []
        for h in H:
            r = runs("horizon", f"{m}_h{h}"); p = prob(r["test_z"])
            c = ci(boot("AUC", r["test_y"], p, cluster_weights(r["test_id"])))
            v.append(point("AUC", r["test_y"], p)); lo.append(v[-1] - c[0]); hi.append(c[1] - v[-1])
        ax.errorbar(np.arange(5) + (k - 1) * 0.16, v, yerr=[lo, hi], fmt="os^"[k], ms=8, lw=2, color=eda.SERIES[k], label=name)
    ax.axhline(0.5, color=eda.INK2, ls="--", lw=1); ax.text(4.52, 0.5, "chance", color=eda.INK2, fontsize=9, ha="left", va="center")
    ax.set(xticks=range(5), xticklabels=H, xlim=(-0.5, 4.5), xlabel="Prediction horizon (minutes)", ylabel="ROC-AUC, 95% interval"); ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.savefig(FIG / "horizon_auc.png", dpi=200); plt.close(fig)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "measure":
        measure(sys.argv[2])
    else:
        {"overlap": overlap, "cost": cost, "figures": lambda: (protocol(), heatmap(), horizons())}[cmd]()
