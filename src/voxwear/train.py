"""Training of every gesture classifier on the subject-disjoint HaGRID splits."""
import json
import os
import time

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import minimize_scalar
from sklearn.metrics import f1_score

from .features import augment_landmarks, landmark_features_batch, normalize_landmarks
from .metrics import classification_metrics
from .models import build_neural, count_params, predict_proba_torch

TREE_MODELS = ["majority", "logreg", "random_forest", "xgboost", "lightgbm"]
NEURAL = ["mlp", "gcn", "transformer"]


# --------------------------------------------------------------------------- calibration
def fit_temperature(probs_val: np.ndarray, y_val: np.ndarray) -> float:
    """Post-hoc temperature scaling: minimise val NLL of softmax(log p / T)."""
    logp = np.log(np.clip(probs_val, 1e-12, 1))

    def nll(T):
        z = logp / T
        z = z - z.max(1, keepdims=True)
        lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -lp[np.arange(len(y_val)), y_val].mean()

    return float(minimize_scalar(nll, bounds=(0.05, 10), method="bounded").x)


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    z = np.log(np.clip(probs, 1e-12, 1)) / T
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return (e / e.sum(1, keepdims=True)).astype(np.float32)


# --------------------------------------------------------------------------- tree models
def make_tree_model(name: str, n_classes: int, n_jobs: int = 4, seed: int = 0):
    if name == "majority":
        from sklearn.dummy import DummyClassifier
        return DummyClassifier(strategy="prior")
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=300))
    if name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(n_estimators=150, max_depth=22, min_samples_leaf=2,
                                      n_jobs=n_jobs, random_state=seed)
    if name == "xgboost":
        from xgboost import XGBClassifier
        # the original VoxWear settings (depth 6, lr 0.1, subsample 0.9, colsample 0.8)
        # with more rounds + early stopping on the validation users
        return XGBClassifier(n_estimators=1500, max_depth=6, learning_rate=0.1, subsample=0.9,
                             colsample_bytree=0.8, tree_method="hist", eval_metric="mlogloss",
                             early_stopping_rounds=50, n_jobs=n_jobs, random_state=seed)
    if name == "lightgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=1500, num_leaves=63, learning_rate=0.08, subsample=0.9,
                              subsample_freq=1, colsample_bytree=0.8, min_child_samples=20,
                              n_jobs=n_jobs, random_state=seed, verbose=-1)
    raise ValueError(name)


def train_tree(name, Xtr, ytr, Xva, yva, n_classes, n_jobs=4, seed=0):
    model = make_tree_model(name, n_classes, n_jobs, seed)
    t0 = time.time()
    if name == "xgboost":
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=100)
    elif name == "lightgbm":
        from lightgbm import early_stopping, log_evaluation
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], callbacks=[early_stopping(50, verbose=False),
                                                                 log_evaluation(100)])
    else:
        model.fit(Xtr, ytr)
    return model, time.time() - t0


def tree_proba(model, X, n_classes):
    p = model.predict_proba(X)
    if p.shape[1] != n_classes:                       # DummyClassifier on missing classes
        full = np.zeros((len(X), n_classes), np.float32)
        full[:, model.classes_] = p
        p = full
    return p.astype(np.float32)


# --------------------------------------------------------------------------- neural models
def train_neural(name, Ltr, ytr, Lva, yva, n_classes, epochs=30, batch=512, lr=2e-3,
                 weight_decay=0.05, label_smoothing=0.1, patience=6, seed=0, log=print,
                 augment: bool = True):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build_neural(name, n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    steps = epochs * int(np.ceil(len(ytr) / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    Xva = normalize_landmarks(Lva)
    best, best_state, bad, history = -1, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(ytr))
        tot, n = 0.0, 0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            xb = torch.from_numpy(normalize_landmarks(augment_landmarks(Ltr[b], rng) if augment else Ltr[b]))
            yb = torch.from_numpy(ytr[b])
            loss = F.cross_entropy(model(xb), yb, label_smoothing=label_smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
            n += len(b)
        pv = predict_proba_torch(model, Xva)
        f1 = f1_score(yva, pv.argmax(1), average="macro")
        acc = float((pv.argmax(1) == yva).mean())
        history.append({"epoch": ep + 1, "train_loss": tot / n, "val_acc": acc, "val_macro_f1": f1,
                        "time_s": time.time() - t0})
        log(f"  [{name}] epoch {ep + 1:02d} loss {tot / n:.4f}  val acc {acc:.4f}  "
            f"val F1 {f1:.4f}  ({time.time() - t0:.0f}s)")
        if f1 > best:
            best, bad = f1, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                log(f"  [{name}] early stop at epoch {ep + 1}")
                break
    model.load_state_dict(best_state)
    return model, time.time() - t0, history


def file_size_mb(path):
    return os.path.getsize(path) / 2 ** 20


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


def evaluate_and_package(name, probs_val, yva, probs_test, yte, n_classes, train_time, extra=None):
    T = fit_temperature(probs_val, yva)
    m = classification_metrics(probs_test, yte, n_classes)
    m_cal = classification_metrics(apply_temperature(probs_test, T), yte, n_classes)
    res = {"model": name, "train_time_s": train_time, "temperature": T, "test": m,
           "test_calibrated": {"ece": m_cal["ece"], "nll": m_cal["nll"],
                               "at_threshold_0.7": m_cal["at_threshold_0.7"]},
           "val": classification_metrics(probs_val, yva, n_classes)}
    res.update(extra or {})
    return res


def save_tree(model, classes, T, path):
    joblib.dump({"kind": "tree", "model": model, "labels": classes, "temperature": T,
                 "features": "voxwear86_2d"}, path, compress=3)


def save_neural(model, name, classes, T, path):
    torch.save({"kind": "neural", "arch": name, "state_dict": model.state_dict(), "labels": classes,
                "temperature": T, "n_params": count_params(model)}, path)


def tree_features(L):
    return landmark_features_batch(L, use_z=False)
