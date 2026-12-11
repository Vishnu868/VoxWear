"""First-person dynamic gestures on EgoNRG: person-disjoint cross-validation of baselines and sequence models.

    python scripts/preprocess_egonrg.py            # videos -> data/processed/egonrg_landmarks.npz
    python scripts/train_egonrg.py                 # -> results/egonrg/, models/egonrg_<best>.pt

Protocol: the 32 participants are split into 4 person-disjoint folds (8 people each, class mix balanced
with StratifiedGroupKFold because participants recorded different gesture subsets). Each fold is tested by models trained on the
other 24 people (4 of them held out for early stopping), so every video is scored by a model that never saw that
person. Reported: pooled accuracy / macro-F1 over all videos (with a 95 % Wilson interval) and the fold mean ± std.

Models
  majority                       chance baseline
  pooled_logreg / pooled_xgb     time-order-free statistics of the per-frame features
  hagrid_transfer_logreg         pooled statistics + the HaGRID Landmark Transformer's 34 gesture probabilities
                                 per frame (mean and max over time): does the HaGRID hand-shape vocabulary help?
  seq_gru / seq_transformer      sequence models over 32 resampled frames (src/voxwear/sequence.py)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from voxwear.sequence import (SeqGRU, SeqTransformer, augment_sequence, frame_features, pooled_features,  # noqa
                              resample)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return float(c - h), float(c + h)


def macro_f1(y, p, C):
    f = []
    for c in range(C):
        tp = np.sum((p == c) & (y == c))
        fp, fn = np.sum((p == c) & (y != c)), np.sum((p != c) & (y == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def load(path, steps):
    z = np.load(path, allow_pickle=False)
    off = z["offsets"]
    seqs, hag_lm, hag_idx = [], [], []
    for v in range(len(off) - 1):
        a, b = off[v], off[v + 1]
        lm, valid, handed, score = z["lm"][a:b], z["valid"][a:b], z["handed"][a:b], z["score"][a:b]
        seqs.append(resample(frame_features(lm, valid, handed, score), steps))
        # most confident hand of each frame, for the HaGRID classifier
        for t in range(b - a):
            if valid[t].any():
                j = int(np.argmax(np.where(valid[t], score[t], -1)))
                hag_lm.append(lm[t, j, :, :2])
                hag_idx.append((v, t, b - a))
    meta = {k: z[k] for k in ["label", "participant", "env", "people", "cover", "view", "n_frames", "video_file"]}
    meta["classes"] = [str(c) for c in z["classes"]]
    meta["frame_has_hand"] = np.array([z["valid"][off[v]:off[v + 1]].any(1).mean() for v in range(len(off) - 1)])
    return np.stack(seqs).astype(np.float32), meta, np.array(hag_lm, np.float32), hag_idx


def hagrid_transfer_features(n_videos, hag_lm, hag_idx, model_path):
    from voxwear.gesture import GesturePredictor
    pred = GesturePredictor(model_path)
    probs = pred.predict_proba(hag_lm) if len(hag_lm) else np.zeros((0, 34), np.float32)
    K = probs.shape[1] if len(probs) else 34
    mean, mx, cnt = np.zeros((n_videos, K)), np.zeros((n_videos, K)), np.zeros(n_videos)
    for (v, _, _), p in zip(hag_idx, probs):
        mean[v] += p
        mx[v] = np.maximum(mx[v], p)
        cnt[v] += 1
    mean /= np.maximum(cnt, 1)[:, None]
    return np.concatenate([mean, mx], 1).astype(np.float32), pred.classes if hasattr(pred, "classes") else None


def make_folds(participants, labels, k, seed):
    """Person-disjoint folds with class mixes as even as possible (participants recorded different gesture
    subsets, so a plain split by person can leave a gesture out of a test fold entirely)."""
    from sklearn.model_selection import StratifiedGroupKFold
    skf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    return [set(np.unique(participants[te]).tolist()) for _, te in skf.split(labels, labels, participants)]


def train_seq(kind, Xtr, ytr, Xva, yva, C, steps, epochs, seed, log=print):
    import torch
    import torch.nn.functional as F
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = SeqGRU(C) if kind == "seq_gru" else SeqTransformer(C, steps=steps)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.05)
    batch = 32
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=epochs * int(np.ceil(len(Xtr) / batch)),
                                                pct_start=0.1)
    best, best_state, wait, Xv = -1.0, None, 0, torch.from_numpy(Xva)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(len(Xtr))
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            xb = torch.from_numpy(np.stack([augment_sequence(Xtr[j], rng) for j in idx]))
            loss = F.cross_entropy(model(xb), torch.from_numpy(ytr[idx]).long(), label_smoothing=0.1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            acc = float((model(Xv).argmax(1).numpy() == yva).mean())
        if acc > best:
            best, best_state, wait = acc, {k: v.clone() for k, v in model.state_dict().items()}, 0
        else:
            wait += 1
            if wait >= 25:
                break
    model.load_state_dict(best_state)
    model.eval()
    log(f"    {kind}: best val acc {best:.3f} after {ep + 1} epochs")
    return model, best


def predict_seq(model, X):
    import torch
    with torch.no_grad():
        z = model(torch.from_numpy(X)).numpy()
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/egonrg_landmarks.npz")
    ap.add_argument("--hagrid-model", default="models/gesture_transformer.pt")
    ap.add_argument("--steps", type=int, default=32)
    ap.add_argument("--folds", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/egonrg")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(4)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from xgboost import XGBClassifier

    os.makedirs(a.out, exist_ok=True)
    X, meta, hag_lm, hag_idx = load(a.data, a.steps)
    y, people, classes = meta["label"].astype(int), meta["participant"], meta["classes"]
    C, N = len(classes), len(y)
    P = pooled_features(X)
    H, _ = hagrid_transfer_features(N, hag_lm, hag_idx, a.hagrid_model)
    PH = np.concatenate([P, H], 1)
    print(f"{N} videos, {len(set(people.tolist()))} people, {C} classes; "
          f"frames with a detected hand: {meta['frame_has_hand'].mean():.3f}", flush=True)

    folds = make_folds(people, y, a.folds, a.seed)
    names = ["majority", "pooled_logreg", "pooled_xgb", "hagrid_transfer_logreg", "seq_gru", "seq_transformer"]
    proba = {m: np.zeros((N, C), np.float32) for m in names}
    fold_acc = {m: [] for m in names}
    times = {m: 0.0 for m in names}
    for f, test_people in enumerate(folds):
        te = np.isin(people, list(test_people))
        tr_people = sorted(set(people[~te].tolist()))
        val_people = set(np.random.default_rng(a.seed + f).choice(tr_people, 4, replace=False).tolist())
        va = ~te & np.isin(people, list(val_people))
        trn = ~te & ~va
        print(f"fold {f}: test people {sorted(test_people)} ({te.sum()} videos)", flush=True)
        for m in names:
            t0 = time.time()
            if m == "majority":
                p = np.zeros((te.sum(), C))
                p[:, np.bincount(y[~te], minlength=C).argmax()] = 1
            elif m in ("pooled_logreg", "hagrid_transfer_logreg"):
                F_ = P if m == "pooled_logreg" else PH
                clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))
                clf.fit(F_[~te], y[~te])
                p = clf.predict_proba(F_[te])
            elif m == "pooled_xgb":
                clf = XGBClassifier(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9,
                                    colsample_bytree=0.5, tree_method="hist", n_jobs=4,
                                    early_stopping_rounds=40, eval_metric="mlogloss")
                clf.fit(P[trn], y[trn], eval_set=[(P[va], y[va])], verbose=False)
                p = clf.predict_proba(P[te])
            else:
                model, _ = train_seq(m, X[trn], y[trn], X[va], y[va], C, a.steps, a.epochs, a.seed + f)
                p = predict_seq(model, X[te])
            times[m] += time.time() - t0
            proba[m][te] = p
            fold_acc[m].append(float((p.argmax(1) == y[te]).mean()))
            print(f"  {m:24s} acc {fold_acc[m][-1]:.3f}", flush=True)

    res = {"_data": {"dataset": "EgoNRG (Regal et al., 2025), left-front head-mounted camera, CC0",
                     "videos": int(N), "participants": int(len(set(people.tolist()))), "classes": classes,
                     "chance": 1 / C, "folds": a.folds, "protocol": "participant-disjoint, class-stratified 4-fold CV (StratifiedGroupKFold)",
                     "frames_with_hand": float(meta["frame_has_hand"].mean()),
                     "mean_frames_per_video": float(meta["n_frames"].mean())}}
    for m in names:
        pred = proba[m].argmax(1)
        k = int((pred == y).sum())
        res[m] = {"accuracy": k / N, "ci95": wilson(k, N), "macro_f1": macro_f1(y, pred, C),
                  "fold_mean": float(np.mean(fold_acc[m])), "fold_std": float(np.std(fold_acc[m])),
                  "folds": fold_acc[m], "time_s": times[m]}
    best = max([m for m in names if m != "majority"], key=lambda m: res[m]["fold_mean"])
    res["best"] = best
    pb = proba[best].argmax(1)
    cond = {}
    for key in ["env", "people", "cover"]:
        cond[key] = {str(v): {"n": int((meta[key] == v).sum()), "accuracy": float((pb == y)[meta[key] == v].mean()),
                              "frames_with_hand": float(meta["frame_has_hand"][meta[key] == v].mean())}
                     for v in sorted(set(meta[key].tolist()))}
    res["by_condition_best"] = cond
    res["per_class_accuracy_best"] = {c: float((pb == y)[y == i].mean()) for i, c in enumerate(classes)}
    cm = np.zeros((C, C), int)
    for t, p in zip(y, pb):
        cm[t, p] += 1
    res["confusion_best"] = cm.tolist()
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    np.savez_compressed(os.path.join(a.out, "cv_predictions.npz"), y=y, participant=people,
                        **{f"proba_{m}": proba[m] for m in names})

    # final deployable model: best sequence model on all people (4 held out for early stopping)
    seq_best = max(["seq_gru", "seq_transformer"], key=lambda m: res[m]["fold_mean"])
    all_people = sorted(set(people.tolist()))
    vp = set(np.random.default_rng(a.seed + 99).choice(all_people, 4, replace=False).tolist())
    va = np.isin(people, list(vp))
    model, _ = train_seq(seq_best, X[~va], y[~va], X[va], y[va], C, a.steps, a.epochs, a.seed + 99)
    torch.save({"kind": seq_best, "state_dict": model.state_dict(), "classes": classes, "steps": a.steps,
                "cv_accuracy": res[seq_best]["accuracy"]}, f"models/egonrg_{seq_best}.pt")

    # summary + figures
    pretty = {"majority": "Majority (chance)", "pooled_logreg": "Pooled stats + logistic reg.",
              "pooled_xgb": "Pooled stats + XGBoost", "hagrid_transfer_logreg": "Pooled + HaGRID-model probs + LR",
              "seq_gru": "Sequence BiGRU", "seq_transformer": "Sequence Transformer"}
    lines = [f"EgoNRG first-person gestures: {N} videos, {res['_data']['participants']} people, {C} classes "
             f"(chance {1 / C:.1%}); participant-disjoint {a.folds}-fold CV.", "",
             "| Model | Accuracy (95 % CI) | Macro-F1 | Fold mean ± std |", "|---|---|---|---|"]
    for m in names:
        r = res[m]
        lines.append(f"| {pretty[m]}{' **(best)**' if m == best else ''} | {r['accuracy']:.3f} "
                     f"({r['ci95'][0]:.3f}–{r['ci95'][1]:.3f}) | {r['macro_f1']:.3f} | "
                     f"{r['fold_mean']:.3f} ± {r['fold_std']:.3f} |")
    open(os.path.join(a.out, "summary.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"width_ratios": [1, 1.15]})
    acc = [res[m]["accuracy"] for m in names]
    err = np.array([[res[m]["accuracy"] - res[m]["ci95"][0], res[m]["ci95"][1] - res[m]["accuracy"]] for m in names]).T
    ax[0].barh(range(len(names)), acc, xerr=err, color=["#9aa5b1"] + ["#3b6ea8"] * 4 + ["#2e7d4f"])
    ax[0].set_yticks(range(len(names)), [pretty[m] for m in names], fontsize=8)
    ax[0].axvline(1 / C, ls="--", c="gray", lw=1)
    ax[0].set_xlim(0, 1)
    ax[0].set_xlabel("accuracy on unseen people (95 % CI)")
    ax[0].set_title("EgoNRG, first-person, 12 gestures")
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    ax[1].imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax[1].set_xticks(range(C), classes, rotation=60, fontsize=7, ha="right")
    ax[1].set_yticks(range(C), classes, fontsize=7)
    for i in range(C):
        for j in range(C):
            if cmn[i, j] >= 0.1:
                ax[1].text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=6,
                           color="white" if cmn[i, j] > 0.5 else "black")
    ax[1].set_title(f"Confusion ({pretty[best]})")
    ax[1].set_xlabel("predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "fig_egonrg.png"), dpi=150)


if __name__ == "__main__":
    main()
