"""Ablations on HaGRIDv2 (subject-independent):

  1. feature groups of the original 86-d vector (XGBoost)
  2. learning curve: hands per class in training (XGBoost, MLP, Transformer)
  3. landmark augmentation on / off (MLP and Transformer)

    python scripts/run_ablation.py --parts features learning augmentation

Evaluation uses a fixed, class-balanced 1,000-hands-per-class subset of the test users
(34,000 hands) to keep CPU time bounded; the main comparison uses the full test split.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from voxwear.data import load_hagrid  # noqa: E402
from voxwear.features import normalize_landmarks  # noqa: E402
from voxwear.metrics import classification_metrics  # noqa: E402
from voxwear.models import predict_proba_torch  # noqa: E402
from voxwear.train import train_neural, train_tree, tree_features, tree_proba  # noqa: E402

GROUPS = {"coords(63)": slice(0, 63), "distances(15)": slice(63, 78), "angles(5)": slice(78, 83),
          "palm_normal(3)": slice(83, 86)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", nargs="+", default=["features", "learning", "augmentation"])
    ap.add_argument("--out", default="results/ablation")
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=15)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.n_jobs)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "metrics.json")
    R = json.load(open(path)) if os.path.exists(path) else {}
    tr_all = set(np.unique(load_hagrid(split="train").user))
    te = load_hagrid(split="test", per_class=1000, seed=3)
    te = te.subset(~np.isin(te.user, list(tr_all)))
    va = load_hagrid(split="val", per_class=500, seed=3)
    C = len(te.classes)
    Fte, Fva = tree_features(te.lm), tree_features(va.lm)

    def save():
        json.dump(R, open(path, "w"), indent=2)

    def score(p):
        m = classification_metrics(p, te.y, C)
        return {"accuracy": m["accuracy"], "macro_f1": m["macro_f1"]}

    if "features" in a.parts:
        R.setdefault("features", {})
        tr = load_hagrid(split="train", per_class=2000, seed=0)
        Ftr = tree_features(tr.lm)
        combos = {"all 86": list(GROUPS), "coords only": ["coords(63)"],
                  "geometry only (no coords)": ["distances(15)", "angles(5)", "palm_normal(3)"],
                  "coords + distances": ["coords(63)", "distances(15)"],
                  "all - palm_normal": ["coords(63)", "distances(15)", "angles(5)"],
                  "all - angles": ["coords(63)", "distances(15)", "palm_normal(3)"]}
        for name, gs in combos.items():
            if name in R["features"]:
                continue
            cols = np.concatenate([np.arange(86)[GROUPS[g]] for g in gs])
            t0 = time.time()
            model, _ = train_tree("xgboost", Ftr[:, cols], tr.y, Fva[:, cols], va.y, C, a.n_jobs)
            R["features"][name] = {**score(tree_proba(model, Fte[:, cols], C)), "n_features": int(len(cols)),
                                   "time_s": time.time() - t0}
            print("features", name, R["features"][name], flush=True)
            save()

    if "learning" in a.parts:
        R.setdefault("learning", {})
        for n in [100, 300, 1000, 3000, 6000]:
            tr = load_hagrid(split="train", per_class=n, seed=0)
            for m in ["xgboost", "mlp", "transformer"]:
                key = f"{m}@{n}"
                if key in R["learning"] or (m == "transformer" and n > 3000):
                    continue
                t0 = time.time()
                if m == "xgboost":
                    model, _ = train_tree(m, tree_features(tr.lm), tr.y, Fva, va.y, C, a.n_jobs)
                    p = tree_proba(model, Fte, C)
                else:
                    model, _, _ = train_neural(m, tr.lm, tr.y, va.lm, va.y, C, epochs=a.epochs,
                                               batch=min(512, max(64, len(tr) // 50)), log=lambda s: None)
                    p = predict_proba_torch(model, normalize_landmarks(te.lm))
                R["learning"][key] = {**score(p), "train_hands": len(tr), "time_s": time.time() - t0}
                print("learning", key, R["learning"][key], flush=True)
                save()

    if "augmentation" in a.parts:
        R.setdefault("augmentation", {})
        tr = load_hagrid(split="train", per_class=1000, seed=0)
        for m in ["mlp", "transformer"]:
            for aug in [True, False]:
                key = f"{m}@1000_{'aug' if aug else 'noaug'}"
                if key in R["augmentation"]:
                    continue
                model, _, _ = train_neural(m, tr.lm, tr.y, va.lm, va.y, C, epochs=a.epochs, batch=256,
                                           augment=aug, log=lambda s: None)
                R["augmentation"][key] = score(predict_proba_torch(model, normalize_landmarks(te.lm)))
                print("augmentation", key, R["augmentation"][key], flush=True)
                save()

    # ------------------------------------------------------------------ figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    if "features" in R:
        ks = list(R["features"])
        ax[0].barh(range(len(ks)), [R["features"][k]["accuracy"] for k in ks], color="#3b6ea8")
        ax[0].set_yticks(range(len(ks)), ks, fontsize=7)
        lo = min(R["features"][k]["accuracy"] for k in ks)
        ax[0].set_xlim(max(0, lo - 0.03), 1)
        for i, k in enumerate(ks):
            ax[0].text(R["features"][k]["accuracy"], i, f" {R['features'][k]['accuracy']:.3f}", va="center", fontsize=7)
        ax[0].set_title("XGBoost feature-group ablation (2k hands/class)")
        ax[0].set_xlabel("accuracy (unseen users)")
    if "learning" in R:
        for m, c in [("xgboost", "#e39b39"), ("mlp", "#5a9e6f"), ("transformer", "#3b6ea8")]:
            pts = sorted((v["train_hands"], v["accuracy"]) for k, v in R["learning"].items() if k.startswith(m + "@"))
            if pts:
                ax[1].plot(*zip(*pts), "o-", color=c, label=m)
        ax[1].set_xscale("log")
        ax[1].set_xlabel("training hands (34 classes)")
        ax[1].set_ylabel("accuracy (unseen users)")
        ax[1].set_title("Learning curve")
        ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "fig_ablation.png"))


if __name__ == "__main__":
    main()
