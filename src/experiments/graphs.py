"""Learned-graph analysis and inference-time perturbations of the trained RC-DGNN (main split, all seeds).

Usage:  python -m src.experiments.graphs
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.special import expit

from src.data.dataset import ASSETS, ROOT
from src.experiments.registry import SEEDS, specs
from src.experiments.run import OUT, auc, build, fixed_graph, load, params_for, predict, rolling_graph, tensors
from src.experiments.stats import ci, md, runs, samples
from src.visualization import eda

TAB, FIG = ROOT / "reports" / "tables" / "experiments", ROOT / "reports" / "figures" / "experiments"
MAIN = next(s for s in specs() if s["exp"] == "main" and s["name"] == "rc_dgnn")
OFF = ~np.eye(5, dtype=bool)
K = 20


def models():
    data = load(MAIN)
    for s in SEEDS:
        m = build(MAIN, params_for(MAIN), data["train"][0])
        m.load_state_dict(torch.load(OUT / "main" / "rc_dgnn" / f"s{s}.pt", weights_only=True))
        yield s, m.eval()


def mc_logits(passes=20):
    """Mean MC-dropout probability per seed on the test split."""
    b, out = tensors(load(MAIN)["test"][0], MAIN), []
    for s, m in models():
        torch.manual_seed(s)
        for x in m.modules():
            if isinstance(x, torch.nn.Dropout):
                x.train()
        with torch.inference_mode():
            out.append(np.mean([m(b).sigmoid().numpy() for _ in range(passes)], 0))
    return np.stack(out)


def entropy(a):
    return -(a * np.log(a)).sum(-1).mean(-1)                    # mean over receivers


def heat(ax, m, title, cmap="Blues", fmt="{:.3f}", **kw):
    ax.imshow(np.where(OFF, m, np.nan), cmap=cmap, **kw)
    for i in range(5):
        for j in range(5):
            if i != j:
                ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=6.5, color=eda.INK)
    ax.set_xticks(range(5), ASSETS, rotation=45, fontsize=7); ax.set_yticks(range(5), ASSETS, fontsize=7); ax.set_title(title, fontsize=8.5); ax.grid(False)


def main():
    TAB.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
    data = load(MAIN)
    te, ids = data["test"]
    y, b, meta = te["y"], tensors(te, MAIN), samples().loc[ids]
    assert np.allclose([predict(m, b) for _, m in models()], runs("main", "rc_dgnn")["test_z"], atol=1e-4)
    with torch.inference_mode():
        A = np.stack([m(b, return_graph=True)[1].numpy() for _, m in models()])     # [seed, sample, bar, recv, send]
    ev, cat = meta.is_event.to_numpy(), meta.event_category.to_numpy()

    import pandas as pd
    from src.data.dataset import PROC
    lab = pd.read_parquet(PROC / "labels_extra.parquet").set_index("sample_id")
    hi = lab.loc[ids].sigma_past.to_numpy() > lab[lab.split == "train"].sigma_past.median()
    off = A[..., OFF]
    H = entropy(A)
    step = np.abs(np.diff(A, axis=2)).sum((-1, -2))
    row = lambda n, i: {"Subset": n, "n": int(i.sum()), "Mean off-diagonal": f"{off[:, i].mean():.4f}", "SD": f"{off[:, i].std(1).mean():.4f}", "Min": f"{off[:, i].min():.4f}", "Max": f"{off[:, i].max():.4f}",
                        "Mean diagonal": f"{A[:, i][..., ~OFF].mean():.4f}", "Entropy": f"{H[:, i].mean():.4f}", "Change per bar": f"{step[:, i].mean():.4f}"}
    rows = [row("all", np.ones(len(ids), bool)), row("event", ev), row("non-event", ~ev), row("high volatility", hi), row("low volatility", ~hi)]
    rows += [row(c, cat == c) for c in meta[ev].event_category.value_counts().index]
    M = A.mean((1, 2))                                                              # per seed mean graph
    cors = [np.corrcoef(M[i][OFF], M[j][OFF])[0, 1] for i in range(len(M)) for j in range(i)]
    tr = data["train"][0]
    learned, roll = M.mean(0), rolling_graph(te)
    share = lambda g: np.where(OFF, g, 0) / np.where(OFF, g, 0).sum(-1, keepdims=True)   # each sender's share of the incoming cross-asset weight
    L, sim = share(learned), []
    for k, g in [(k, fixed_graph(k, tr)) for k in ("pearson", "abs_corr", "mutual_info", "full")] + [("rolling_corr (mean)", roll.mean((0, 1)))]:
        q = share(g)
        sim.append({"Conventional graph": k, "Correlation with learned edges": "undefined (constant)" if k == "full" else f"{np.corrcoef(q[OFF], L[OFF])[0, 1]:+.2f}",
                    "Mean abs. difference in sender share": f"{np.abs(q - L)[OFF].mean():.3f}"})

    # perturbations
    rng, st = np.random.default_rng(0), torch.from_numpy(fixed_graph("abs_corr", tr))
    evi = np.flatnonzero(ev)

    def shuffled(keys):
        c, p = dict(b), np.arange(len(ids)); p[evi] = rng.permutation(evi)
        for k in keys:
            c[k] = b[k][p]
        return c

    def rand_edges(a):
        g = torch.from_numpy(rng.dirichlet(np.ones(4), size=a.shape[:-1])).float() * a.masked_fill(torch.eye(5, dtype=bool), 0).sum(-1, keepdim=True)
        o = torch.diag_embed(torch.diagonal(a, dim1=-2, dim2=-1)).clone(); o[..., torch.from_numpy(OFF)] = g.flatten(-2); return o

    def cut(i, j):
        def f(a):
            a = a.clone(); w = a[..., i, j].clone(); a[..., i, j] = 1e-9; a[..., i, i] += w; return a
        return f

    def run(m, batch, hook=None):
        with torch.inference_mode():
            return expit(m(batch, adjacency_hook=hook).numpy())

    res, ms = {}, [m for _, m in models()]
    base = [run(m, b) for m in ms]
    f = lambda p, q, i: (auc(y[i], p[i]) - auc(y[i], q[i]), np.mean((p[i] - y[i]) ** 2) - np.mean((q[i] - y[i]) ** 2), np.abs(p[i] - q[i]).mean())
    every = np.ones(len(y), bool)
    tests = {"shuffle reaction signatures across events": (lambda: shuffled(["X_reaction", "reaction_mask"]), None, K, ev),
             "shuffle event vectors across events": (lambda: shuffled(["X_event", "event_mask"]), None, K, ev),
             "randomise off-diagonal edges": (lambda: b, rand_edges, K, every),
             "replace edges by static correlation": (lambda: b, lambda a: st.expand_as(a), 1, every)}
    tests |= {f"cut {ASSETS[j]} → {ASSETS[i]}": (lambda: b, cut(i, j), 1, every) for i in range(5) for j in range(5) if i != j}
    for name, (mk, hook, k, sub) in tests.items():
        res[name] = np.array([[f(run(m, c, hook), q, sub) for m, q in zip(ms, base)] for c in (mk() for _ in range(k))])   # [k, seed, 3]
    prow = []
    for n, r in res.items():
        flat = r.mean(1) if len(r) > 1 else r[0]                                    # repeats, or seeds when deterministic
        prow.append({"Perturbation": n, "ΔAUC": f"{r[..., 0].mean():+.4f}", "95% range": "[{:+.4f}, {:+.4f}]".format(*ci(flat[:, 0])),
                     "ΔBrier": f"{r[..., 1].mean():+.5f}", "Mean |Δ probability|": f"{r[..., 2].mean():.4f}"})
    (TAB / "graph_analysis.md").write_text("\n\n".join([
        "# Learned graph analysis", "Test split, all bars, five seeds. Edge weights are A[receiver, sender]; rows sum to 1 and the self-loop is at least 0.5 by construction. "
        "They are learned predictive associations, not causal economic links.", md(rows),
        f"Maximum possible entropy given the 0.5 self-loop floor is {entropy(np.where(OFF, .1, .6)[None])[0]:.4f} (uniform senders).",
        f"**Stability across seeds:** correlation between the mean graphs of two seeds is {np.mean(cors):+.2f} on average (range {min(cors):+.2f} to {max(cors):+.2f}).",
        "## Learned edges versus conventional graphs", "Compared as each sender's share of the incoming cross-asset weight; 0.25 is uniform.", md(sim),
        "## Inference-time perturbations", f"Negative ΔAUC or positive ΔBrier means the perturbation hurt. Shuffling and randomising are repeated {K} times and the range covers repeats (averaged over seeds); "
        "the deterministic perturbations show the range over seeds. Event shuffles are scored on event samples only.", md(prow)]) + "\n")

    cats = [c for c in meta[ev].event_category.value_counts().index if (cat == c).sum() >= 20] + ["none"]
    fig, axs = plt.subplots(2, 4, figsize=(12, 6.2))
    v = dict(vmin=off.mean((0, 1, 2)).min() * 0.95, vmax=off.mean((0, 1, 2)).max() * 1.05)
    for ax, c in zip(axs.flat, cats):
        heat(ax, A[:, cat == c][:, :, 24:].mean((0, 1, 2)), f"{c.replace('_', ' ')} (n={(cat == c).sum()})", **v)
    for ax in axs.flat[len(cats):]:
        ax.axis("off")
    fig.suptitle("Mean edge weight in the reaction window (rows receive, columns send)", fontsize=10); fig.tight_layout(); fig.savefig(FIG / "edges_by_category.png", dpi=200); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6))
    heat(axs[0], A.std((1, 2)).mean(0), "Edge variability (SD)", "Oranges"); heat(axs[1], A[:, hi].mean((0, 1, 2)), "High volatility", **v); heat(axs[2], A[:, ~hi].mean((0, 1, 2)), "Low volatility", **v)
    fig.tight_layout(); fig.savefig(FIG / "edge_variability_regimes.png", dpi=200); plt.close(fig)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.4)); t = (np.arange(36) - 23) * 5
    axs[0].hist(off.ravel(), bins=80, color=eda.SERIES[0]); axs[0].set(xlabel="Off-diagonal edge weight", ylabel="Count")
    axs[1].plot(t, H[:, ev].mean((0, 1)), color=eda.SERIES[0], label="event"); axs[1].plot(t, H[:, ~ev].mean((0, 1)), color=eda.SERIES[1], label="non-event"); axs[1].axvline(0, color=eda.INK2, lw=1)
    axs[1].set(xlabel="Minutes from release", ylabel="Graph entropy"); axs[1].legend(frameon=False)
    for n, i in enumerate(evi[np.linspace(0, len(evi) - 1, 3).astype(int)]):
        axs[2].plot(t, A[0, i, :, 0, 1], color=eda.SERIES[n], label=f"{meta.event_name.iloc[i].split(' (')[0].strip()} {meta.day.iloc[i]}")
    axs[2].axvline(0, color=eda.INK2, lw=1); axs[2].set(xlabel="Minutes from release", ylabel="USD → Gold weight"); axs[2].legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    fig.tight_layout(); fig.savefig(FIG / "edge_dynamics.png", dpi=200); plt.close(fig)
    print("graph analysis written")


if __name__ == "__main__":
    main()
