"""Train + evaluate VoxWear gesture classifiers on HaGRIDv2 landmarks (subject-disjoint split).

    python scripts/train_gesture.py --models xgboost lightgbm transformer
    python scripts/train_gesture.py --models all --train-per-class 6000
    python scripts/train_gesture.py --data custom --custom-dir dataset   # your own FPV recordings

Outputs
    models/gesture_<model>.{joblib,pt}         trained model bundles (labels + temperature)
    results/gesture/<model>/metrics.json       test / val metrics, timings, sizes
    results/gesture/<model>/classification_report.txt
    runs/gesture/probs_<model>.npz             test-set probabilities (for analysis scripts)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from sklearn.metrics import classification_report  # noqa: E402

from voxwear.data import load_hagrid, synthetic_landmarks  # noqa: E402
from voxwear.features import normalize_landmarks  # noqa: E402
from voxwear.models import count_params, predict_proba_torch  # noqa: E402
from voxwear.train import (NEURAL, TREE_MODELS, evaluate_and_package, file_size_mb,  # noqa: E402
                           save_json, save_neural, save_tree, train_neural, train_tree, tree_features,
                           tree_proba)


def load_custom(directory):
    """Recordings from scripts/collect_dataset.py (metadata.csv with landmark JSON), split by session."""
    import pandas as pd
    from voxwear.data import LandmarkSet
    meta = pd.read_csv(os.path.join(directory, "metadata.csv"))
    classes = sorted(meta["gesture"].unique())
    lm = np.array([np.array(json.loads(s))[:, :2] for s in meta["landmarks"]], np.float32)
    y = meta["gesture"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    sess = meta["session"].astype("category").cat.codes.to_numpy() if "session" in meta else np.arange(len(y)) % 5
    full = LandmarkSet(lm, y, sess, classes, {})
    parts = {}
    for name, cond in [("train", sess % 5 < 3), ("val", sess % 5 == 3), ("test", sess % 5 == 4)]:
        parts[name] = LandmarkSet(lm[cond], y[cond], sess[cond], classes, {})
    return parts["train"], parts["val"], parts["test"], full.classes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["hagrid", "synthetic", "custom"], default="hagrid")
    ap.add_argument("--custom-dir", default="dataset")
    ap.add_argument("--models", nargs="+", default=["all"])
    ap.add_argument("--train-per-class", type=int, default=6000)
    ap.add_argument("--val-per-class", type=int, default=1000)
    ap.add_argument("--test-per-class", type=int, default=0, help="0 = full test split")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--n-jobs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--results", default="results/gesture")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--runs", default="runs/gesture")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(a.n_jobs)
    names = TREE_MODELS + NEURAL if a.models == ["all"] else a.models

    if a.data == "hagrid":
        tr = load_hagrid(split="train", per_class=a.train_per_class, seed=a.seed)
        va = load_hagrid(split="val", per_class=a.val_per_class, seed=a.seed)
        te = load_hagrid(split="test", per_class=a.test_per_class or None, seed=a.seed)
        classes = tr.classes
        # HaGRID's official split shares 2 users (12 test hands) with train: drop them so the
        # evaluation is strictly subject-independent.
        all_train_users = set(np.unique(load_hagrid(split="train").user))
        va, te = va.subset(~np.isin(va.user, list(all_train_users))), te.subset(~np.isin(te.user, list(all_train_users)))
        assert not (set(tr.user) & set(te.user)) and not (set(tr.user) & set(va.user)), "user leak!"
    elif a.data == "synthetic":
        s = synthetic_landmarks(n_per_class=300)
        idx = np.random.default_rng(0).permutation(len(s))
        from voxwear.data import LandmarkSet
        cut = lambda i: LandmarkSet(s.lm[i], s.y[i], s.user[i], s.classes, {})  # noqa: E731
        tr, va, te = cut(idx[: len(idx) * 6 // 10]), cut(idx[len(idx) * 6 // 10: len(idx) * 8 // 10]), cut(idx[len(idx) * 8 // 10:])
        classes = s.classes
    else:
        tr, va, te, classes = load_custom(a.custom_dir)
    C = len(classes)
    print(f"data={a.data}  classes={C}  train={len(tr):,} (users {len(set(tr.user)):,})  "
          f"val={len(va):,}  test={len(te):,} (users {len(set(te.user)):,})", flush=True)

    tag = f"_{a.tag}" if a.tag else ""
    feats = {}
    for name in names:
        print(f"\n=== {name} ===", flush=True)
        out_dir = os.path.join(a.results, name + tag)
        if name in TREE_MODELS:
            if not feats:
                t0 = time.time()
                feats = {k: tree_features(s.lm) for k, s in [("tr", tr), ("va", va), ("te", te)]}
                print(f"86-d features in {time.time() - t0:.1f}s", flush=True)
            model, tt = train_tree(name, feats["tr"], tr.y, feats["va"], va.y, C, a.n_jobs, a.seed)
            pv, pt = tree_proba(model, feats["va"], C), tree_proba(model, feats["te"], C)
            path = os.path.join(a.models_dir, f"gesture_{name}{tag}.joblib")
            res = evaluate_and_package(name, pv, va.y, pt, te.y, C, tt, {"input": "86-d features"})
            os.makedirs(a.models_dir, exist_ok=True)
            save_tree(model, classes, res["temperature"], path)
            if name == "xgboost":
                res["best_iteration"] = int(getattr(model, "best_iteration", -1))
        else:
            model, tt, hist = train_neural(name, tr.lm, tr.y, va.lm, va.y, C, epochs=a.epochs, seed=a.seed,
                                           log=lambda s: print(s, flush=True))
            pv = predict_proba_torch(model, normalize_landmarks(va.lm))
            pt = predict_proba_torch(model, normalize_landmarks(te.lm))
            path = os.path.join(a.models_dir, f"gesture_{name}{tag}.pt")
            res = evaluate_and_package(name, pv, va.y, pt, te.y, C, tt,
                                       {"input": "21x2 normalised landmarks", "history": hist,
                                        "n_params": count_params(model)})
            os.makedirs(a.models_dir, exist_ok=True)
            save_neural(model, name, classes, res["temperature"], path)
        res["model_file"] = path
        res["model_size_mb"] = file_size_mb(path)
        res["data"] = {"dataset": a.data, "train": len(tr), "val": len(va), "test": len(te),
                       "train_per_class": a.train_per_class, "classes": C}
        save_json(res, os.path.join(out_dir, "metrics.json"))
        with open(os.path.join(out_dir, "classification_report.txt"), "w") as f:
            f.write(classification_report(te.y, pt.argmax(1), labels=list(range(C)), target_names=classes,
                                          digits=4, zero_division=0))
        os.makedirs(a.runs, exist_ok=True)
        np.savez_compressed(os.path.join(a.runs, f"probs_{name}{tag}.npz"), probs=pt.astype(np.float16),
                            y=te.y, user=te.user)
        m = res["test"]
        print(f"[{name}] TEST acc {m['accuracy']:.4f}  macro-F1 {m['macro_f1']:.4f}  top3 "
              f"{m['top3_accuracy']:.4f}  ECE {m['ece']:.4f}  train {tt:.0f}s  size {res['model_size_mb']:.2f} MB",
              flush=True)


if __name__ == "__main__":
    main()
