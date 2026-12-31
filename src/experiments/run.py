"""Train registered experiments. Resumable: finished runs are skipped.

    python -m src.experiments.run tune            # validation-only tuning, main split, seed 42
    python -m src.experiments.run all [workers]   # every registered run
Writes artifacts/experiments/<exp>/<name>/s<seed>.npz (val/test predictions) and .json (summary).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import rankdata, spearmanr  # noqa: E402
from torch import nn  # noqa: E402

from src.data.dataset import PROC, ROOT, EventDataset  # noqa: E402
from src.experiments.registry import NEURAL, SEEDS, TRAIN, TREES, TUNE, specs  # noqa: E402

OUT = ROOT / "artifacts" / "experiments"
KEYS = ("X_market", "bar_observed", "X_event", "event_mask", "X_macro", "X_reaction", "reaction_mask")
RC = dict(market_dim=32, reaction_dim=12, event_dim=32, graph_dim=32, gat_heads=4, lstm_dim=48)   # teammates' tuned sizes
X_ARGS = ("reaction_in_nodes", "gold_residual", "reaction_pool", "plain_gat", "self_loop")


def auc(y, p):
    y = np.asarray(y) > 0.5
    n1, n0 = y.sum(), (~y).sum()
    return float((rankdata(p)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@lru_cache(maxsize=2)
def _load(key: str):
    kw = json.loads(key)
    variant = kw.pop("variant", None)
    kw.setdefault("macro", "pit")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ds = {s: EventDataset(s, PROC / "variants" / variant if variant else PROC, **kw) for s in ("train", "val", "test")}
    return {s: ({k: d.arr[k][d.pos] for k in (*KEYS, "raw_close", "y")}, d.sample_id) for s, d in ds.items()}


def rule_file(rule):
    p = PROC / "reaction_rules" / f"{rule}.npz"
    if not p.exists():
        from src.reaction.signature import generate_reaction_signatures
        import pandas as pd
        t = np.load(PROC / "tensors.npz")
        ev = pd.read_parquet(PROC / "samples.parquet").is_event.to_numpy()
        x, m = generate_reaction_signatures(t["raw_close"], t["bar_observed"], ev, rule)
        p.parent.mkdir(exist_ok=True)
        np.savez_compressed(p, X_reaction=x, reaction_mask=m, sample_id=t["sample_id"])
    return p


def load(spec):
    """Per split: (arrays, sample_ids), with the input edits of the spec applied to copies."""
    data = {}
    for s, (a, ids) in _load(json.dumps(spec["data"], sort_keys=True)).items():
        a, e = dict(a), spec["edit"]
        if "rule" in e:
            r = np.load(rule_file(e["rule"]))
            q = {k: i for i, k in enumerate(r["sample_id"])}
            q = [q[i] for i in ids]
            a["X_reaction"], a["reaction_mask"] = r["X_reaction"][q], r["reaction_mask"][q]
        if "reaction_keep" in e:
            m = a["reaction_mask"].copy()
            m[..., [i for i in range(7) if i not in e["reaction_keep"]]] = False
            a["reaction_mask"], a["X_reaction"] = m, a["X_reaction"] * m
        if "event_keep" in e:
            x = np.zeros_like(a["X_event"])
            x[..., e["event_keep"]] = a["X_event"][..., e["event_keep"]]
            a["X_event"] = x
        if e.get("zero_macro"):
            a["X_macro"] = np.zeros_like(a["X_macro"])
        data[s] = (a, ids)
    return data


def norm_adj(w):
    """Row-normalise off-diagonal weights to 0.5 and give the self-loop 0.5, as in the edge generator."""
    n = w.shape[-1]
    off = np.clip(np.nan_to_num(w), 0, None) * (1 - np.eye(n)) + 1e-4 * (1 - np.eye(n))
    return (0.5 * off / off.sum(-1, keepdims=True) + 0.5 * np.eye(n)).astype(np.float32)


def fixed_graph(kind, a):
    r, ok = a["X_market"][..., 0].reshape(-1, 5), a["bar_observed"].reshape(-1, 5).all(1)
    r = r[ok]
    if kind == "full":
        return norm_adj(np.ones((5, 5)))
    if kind == "mutual_info":
        from sklearn.feature_selection import mutual_info_regression
        r = r[np.random.default_rng(0).choice(len(r), 8000, replace=False)]
        return norm_adj(np.stack([mutual_info_regression(r, r[:, j], random_state=0) for j in range(5)]))
    c = np.corrcoef(r, rowvar=False)
    return norm_adj(np.abs(c) if kind == "abs_corr" else c)       # pearson keeps positive correlations only


def rolling_graph(a, w=12):
    """Absolute correlation of the last 12 one-bar returns, available at each bar."""
    r = a["X_market"][..., 0]
    out = np.zeros((*r.shape, 5), np.float32)
    for t in range(r.shape[1]):
        z = r[:, max(0, t - w + 1): t + 1]
        z = z - z.mean(1, keepdims=True)
        c = np.einsum("bti,btj->bij", z, z)
        sd = np.sqrt(np.einsum("bii->bi", c)) + 1e-8
        out[:, t] = norm_adj(np.abs(c / sd[:, :, None] / sd[:, None, :]))
    return out


def build(spec, hp, a):
    from dataclasses import replace

    from src.baselines.models import BaselineConfig, MarketEventLSTM, MarketLSTM, StaticGNNLSTM, build_event_dynamic_gnn
    from src.experiments.models import NEW, RCDGNNX
    from src.models import RCDGNNConfig
    m, d, arch = spec["model"], hp["dropout"], dict(spec["arch"])
    if m == "rc_dgnn":
        g = arch.pop("graph", None)
        adj = torch.from_numpy(fixed_graph(g, a)) if g and g != "rolling_corr" else None
        extra = {k: arch.pop(k) for k in X_ARGS if k in arch}
        cfg = replace(RCDGNNConfig.regularized(**RC, dropout=d), **arch)
        return RCDGNNX(cfg, adjacency=adj, n_out=3 if spec.get("task") == "multitask" else 1, **extra)
    if m in NEW:
        return NEW[m](a["X_market"].shape[1], d)
    bc = BaselineConfig(dropout=d)
    if m == "static_gnn_lstm":
        return StaticGNNLSTM(torch.from_numpy(fixed_graph("abs_corr", a)), bc)
    if m == "event_dynamic_gnn":
        return build_event_dynamic_gnn(dropout=d)
    return {"market_lstm": MarketLSTM, "market_event_lstm": MarketEventLSTM}[m](bc)


def tensors(a, spec):
    b = {k: torch.from_numpy(np.ascontiguousarray(a[k])) for k in KEYS}
    if spec["arch"].get("graph") == "rolling_corr":
        b["adjacency"] = torch.from_numpy(rolling_graph(a))
    return b


@torch.inference_mode()
def predict(model, b, bs=256):
    model.eval()
    n = len(b["X_market"])
    return torch.cat([model({k: v[i:i + bs] for k, v in b.items()}) for i in range(0, n, bs)]).numpy()


def aux_targets(ids, stats=None):
    """Standardised log realised volatility and log absolute return for multi-task training."""
    import pandas as pd
    o = pd.read_parquet(PROC / "labels_extra.parquet").set_index("sample_id").loc[ids]
    z = np.log(np.stack([o.rv_60.to_numpy(), o.abs_r.to_numpy()], 1) + 1e-6)
    stats = stats or (np.nanmean(z, 0), np.nanstd(z, 0))
    return np.nan_to_num((z - stats[0]) / stats[1]).astype(np.float32), stats


def train_neural(spec, seed, hp, want_test=True):
    torch.set_num_threads(1)
    data, task = load(spec), spec.get("task", "binary")
    (tr, tr_ids), (va, va_ids), (te, te_ids) = data["train"], data["val"], data["test"]
    torch.manual_seed(seed); np.random.seed(seed)
    model = build(spec, hp, tr)
    b, vb = tensors(tr, spec), tensors(va, spec)
    y = torch.from_numpy(tr["y"].astype(np.float32))
    if task == "multitask":
        aux, _ = aux_targets(tr_ids)
        aux = torch.from_numpy(aux)
    opt = torch.optim.AdamW(model.parameters(), lr=hp["lr"], weight_decay=TRAIN["weight_decay"])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, TRAIN["max_epochs"], hp["lr"] * 0.1)
    gen, best, state, hist, bs, t0 = torch.Generator().manual_seed(seed), -9.0, None, [], TRAIN["batch_size"], time.time()
    first = (lambda z: z[:, 0]) if task == "multitask" else (lambda z: z)
    for ep in range(1, TRAIN["max_epochs"] + 1):
        model.train()
        tot = 0.0
        for idx in torch.randperm(len(y), generator=gen).split(bs):
            z, t = model({k: v[idx] for k, v in b.items()}), y[idx]
            if task == "regression":
                loss = nn.functional.huber_loss(z, t)
            else:
                loss = nn.functional.binary_cross_entropy_with_logits(first(z), t * (1 - TRAIN["label_smoothing"]) + 0.5 * TRAIN["label_smoothing"])
                if task == "multitask":
                    loss = loss + 0.25 * nn.functional.mse_loss(z[:, 1:], aux[idx])
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), TRAIN["clip"]); opt.step()
            tot += loss.item() * len(idx)
        sch.step()
        vz = first(predict(model, vb))
        if task == "regression":
            score, vl = float(spearmanr(vz, va["y"])[0]), float(np.mean((vz - va["y"]) ** 2))
        else:
            score = auc(va["y"], vz)
            vl = float(nn.functional.binary_cross_entropy_with_logits(torch.from_numpy(vz.copy()), torch.from_numpy(va["y"].astype(np.float32))))
        if not np.isfinite(score):
            score = -1.0
        hist.append((ep, tot / len(y), vl, score))
        if score > best:
            best, best_ep, state = score, ep, {k: v.clone() for k, v in model.state_dict().items()}
        elif ep - best_ep >= TRAIN["patience"]:
            break
    model.load_state_dict(state)
    info = {"val_score": best, "best_epoch": best_ep, "epochs": ep, "seconds": time.time() - t0, "hp": hp,
            "params": sum(p.numel() for p in model.parameters()), "history": hist}
    if not want_test:
        return info, None, None
    t = tensors(te, spec)
    out = {"val_z": predict(model, vb), "val_y": va["y"], "val_id": np.array(va_ids), "test_y": te["y"], "test_id": np.array(te_ids)}
    t1 = time.perf_counter()
    out["test_z"] = predict(model, t)
    info["infer_ms_per_sample"] = 1000 * (time.perf_counter() - t1) / len(te_ids)
    return info, out, state


def params_for(spec):
    f = OUT / "tuning" / f"{spec['model']}.json"
    return json.loads(f.read_text())["best"]


def job(spec, seed):
    d = OUT / spec["exp"] / spec["name"]
    if (d / f"s{seed}.json").exists():
        return None
    info, out, state = train_neural(spec, seed, params_for(spec))
    d.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(d / f"s{seed}.npz", **out)
    if spec["exp"] == "main" and spec["model"] == "rc_dgnn":
        torch.save(state, d / f"s{seed}.pt")
    (d / f"s{seed}.json").write_text(json.dumps(info))
    return f"{spec['exp']}/{spec['name']} s{seed} val {info['val_score']:.3f} {info['seconds']:.0f}s"


def tune_job(model, i):
    info, _, _ = train_neural({"model": model, "data": {}, "edit": {}, "arch": {}}, SEEDS[0], TUNE[i], want_test=False)
    return model, i, info["val_score"], info["seconds"]


def pool(tasks, workers):
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        fs = [ex.submit(*t) for t in tasks]
        for n, f in enumerate(as_completed(fs), 1):
            r = f.result()
            if r is not None:
                print(f"[{n}/{len(fs)} {(time.time() - t0) / 60:.1f}m] {r}", flush=True)
            yield r


def main():
    cmd, workers = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6
    if cmd == "tune":
        res = {}
        for m, i, v, _ in pool([(tune_job, m, i) for m in NEURAL for i in range(len(TUNE))], workers):
            res.setdefault(m, {})[i] = v
        (OUT / "tuning").mkdir(parents=True, exist_ok=True)
        for m, v in res.items():
            (OUT / "tuning" / f"{m}.json").write_text(json.dumps({"grid": TUNE, "val_auc": [v[i] for i in range(len(TUNE))],
                                                                  "best": TUNE[max(v, key=v.get)]}, indent=1))
    else:
        S = [s for s in specs() if s["model"] not in TREES]
        for r in {s["edit"]["rule"] for s in S if "rule" in s["edit"]}:
            rule_file(r)
        list(pool([(job, s, k) for s in S for k in SEEDS if not (OUT / s["exp"] / s["name"] / f"s{k}.json").exists()], workers))


if __name__ == "__main__":
    main()
