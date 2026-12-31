"""Logistic Regression, Random Forest, XGBoost and LightGBM on tabular summaries of the same inputs as RC-DGNN.

Hyperparameters are chosen on validation ROC-AUC of the same configuration (12 settings per model at most).
Usage:  python -m src.experiments.trees
macOS needs an OpenMP runtime; if Homebrew's libomp is absent, the copy bundled with PyTorch is used.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
import time

if sys.platform == "darwin" and "DYLD_LIBRARY_PATH" not in os.environ:
    import importlib.util
    lib = os.path.join(os.path.dirname(importlib.util.find_spec("torch").origin), "lib")
    os.environ["DYLD_LIBRARY_PATH"] = lib
    os.execv(sys.executable, [sys.executable, "-W", "ignore", "-m", "src.experiments.trees", *sys.argv[1:]])

import numpy as np  # noqa: E402

from src.experiments.registry import SEEDS, TREES, specs  # noqa: E402
from src.experiments.run import OUT, auc, load  # noqa: E402


def table(a):
    x, r = a["X_market"], a["X_reaction"] * a["reaction_mask"]
    n = len(x)
    parts = [x[:, -1], x[:, 23], x[:, 24:].mean(1), x[:, 24:].std(1), r[:, -1], a["reaction_mask"][:, -1],
             a["bar_observed"].mean(1), a["X_event"][:, -1], a["X_macro"]]
    return np.concatenate([p.reshape(n, -1).astype(np.float32) for p in parts], 1)


def grid(name):
    g = {"logistic": dict(C=[1e-4, 1e-3, 1e-2, 1e-1, 1.0]),
         "random_forest": dict(max_depth=[4, 8, None], min_samples_leaf=[10, 40]),
         "xgboost": dict(max_depth=[2, 4, 6], learning_rate=[0.02, 0.1], n_estimators=[100, 300]),
         "lightgbm": dict(num_leaves=[4, 15, 31], learning_rate=[0.02, 0.1], n_estimators=[100, 300])}[name]
    return [dict(zip(g, v)) for v in itertools.product(*g.values())]


def make(name, hp, seed):
    if name == "logistic":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **hp))
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(300, max_features="sqrt", n_jobs=2, random_state=seed, **hp)
    if name == "xgboost":
        from xgboost import XGBClassifier
        return XGBClassifier(subsample=0.8, colsample_bytree=0.5, reg_lambda=5, n_jobs=2, random_state=seed, **hp)
    from lightgbm import LGBMClassifier
    return LGBMClassifier(subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5, min_child_samples=40,
                          n_jobs=2, random_state=seed, verbose=-1, **hp)


def main():
    for s in [s for s in specs() if s["model"] in TREES]:
        d = OUT / s["exp"] / s["name"]
        seeds = SEEDS[:1] if s["model"] == "logistic" else SEEDS
        if (d / f"s{seeds[-1]}.json").exists():
            continue
        data = load(s)
        X = {k: table(a) for k, (a, _) in data.items()}
        y = {k: (a["y"] > 0.5).astype(int) for k, (a, _) in data.items()}
        G = grid(s["model"])
        val = [auc(y["val"], make(s["model"], h, SEEDS[0]).fit(X["train"], y["train"]).predict_proba(X["val"])[:, 1]) for h in G]
        best = G[int(np.argmax(val))]
        d.mkdir(parents=True, exist_ok=True)
        for k in seeds:
            t0 = time.time()
            m = make(s["model"], best, k).fit(X["train"], y["train"])
            secs, t1 = time.time() - t0, time.perf_counter()
            pt = m.predict_proba(X["test"])[:, 1]
            ms = 1000 * (time.perf_counter() - t1) / len(pt)
            pv = m.predict_proba(X["val"])[:, 1]
            z = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
            np.savez_compressed(d / f"s{k}.npz", val_z=z(pv), val_y=y["val"], val_id=np.array(data["val"][1]),
                                test_z=z(pt), test_y=y["test"], test_id=np.array(data["test"][1]))
            (d / f"s{k}.json").write_text(json.dumps({"val_score": auc(y["val"], pv), "hp": best, "seconds": secs,
                                                      "params": None, "infer_ms_per_sample": ms, "tuning_val_auc": val}))
        print(s["exp"], s["name"], best, f"val {max(val):.3f}", flush=True)


if __name__ == "__main__":
    main()
