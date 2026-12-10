"""Analysis + figures for the gesture models (run after scripts/train_gesture.py).

    python scripts/analyze_gesture.py

Produces in results/gesture/:
  summary.md / summary.json         model comparison table (test split, unseen users)
  fig_model_comparison.png          accuracy / macro-F1 per model
  fig_confusion_<best>.png          normalised confusion matrix of the best model
  fig_per_class_f1.png              per-class F1: best model vs original XGBoost
  fig_reliability.png               calibration before / after temperature scaling
  fig_threshold_tradeoff.png        coverage vs selective accuracy (0.7 threshold marked)
  fig_training_curves.png           neural-model validation curves
  fairness.json + fig_fairness.png  accuracy by gender / race / age group
  robustness.json + fig_robustness.png   landmark jitter / rotation / missing-finger stress test
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from voxwear.data import load_hagrid  # noqa: E402
from voxwear.metrics import reliability_curve, selective_metrics  # noqa: E402
from voxwear.train import apply_temperature  # noqa: E402

PRETTY = {"majority": "Majority (chance)", "logreg": "Logistic regression", "random_forest": "Random forest",
          "xgboost": "XGBoost (original)", "lightgbm": "LightGBM", "mlp": "MLP", "gcn": "Hand-graph GCN",
          "transformer": "Landmark Transformer"}
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def load_results(res_dir):
    out = {}
    for f in sorted(glob.glob(os.path.join(res_dir, "*", "metrics.json"))):
        name = os.path.basename(os.path.dirname(f))
        if name in PRETTY:
            out[name] = json.load(open(f))
    return out


def test_set_with_meta():
    te = load_hagrid(split="test")
    tr_users = set(np.unique(load_hagrid(split="train").user))
    return te.subset(~np.isin(te.user, list(tr_users)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results/gesture")
    ap.add_argument("--runs", default="runs/gesture")
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--robust-n", type=int, default=20000)
    a = ap.parse_args()
    R = load_results(a.results)
    order = [m for m in PRETTY if m in R]
    best = max((m for m in order if m != "majority"), key=lambda m: R[m]["val"]["macro_f1"])
    print("best on validation macro-F1:", best)

    # ------------------------------------------------------------- table
    rows = []
    for m in order:
        t, c = R[m]["test"], R[m]["test_calibrated"]
        rows.append({"model": m, "name": PRETTY[m], "accuracy": t["accuracy"], "macro_f1": t["macro_f1"],
                     "balanced_accuracy": t["balanced_accuracy"], "top3": t["top3_accuracy"], "ece": t["ece"],
                     "ece_calibrated": c["ece"], "coverage@0.7": c["at_threshold_0.7"]["coverage"],
                     "sel_acc@0.7": c["at_threshold_0.7"]["selective_accuracy"],
                     "train_time_s": R[m]["train_time_s"], "size_mb": R[m]["model_size_mb"],
                     "params": R[m].get("n_params")})
    json.dump({"best_by_val": best, "rows": rows, "test_n": R[best]["test"]["n"]},
              open(os.path.join(a.results, "summary.json"), "w"), indent=2)
    with open(os.path.join(a.results, "summary.md"), "w") as f:
        f.write(f"Test split: {R[best]['test']['n']:,} hands from users never seen in training "
                f"(34 classes, chance = {1 / 34:.1%}).\n\n")
        f.write("| Model | Acc | Macro-F1 | Bal. acc | Top-3 | ECE (raw→cal.) | Coverage@0.7 | Acc@0.7 | Train (s) | Size (MB) |\n")
        f.write("|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f.write(f"| {r['name']}{' **(best)**' if r['model'] == best else ''} | {r['accuracy']:.4f} | "
                    f"{r['macro_f1']:.4f} | {r['balanced_accuracy']:.4f} | {r['top3']:.4f} | "
                    f"{r['ece']:.3f}→{r['ece_calibrated']:.3f} | {r['coverage@0.7']:.3f} | "
                    f"{r['sel_acc@0.7']:.4f} | {r['train_time_s']:.0f} | {r['size_mb']:.2f} |\n")
    print(open(os.path.join(a.results, "summary.md")).read())

    # ------------------------------------------------------------- comparison figure
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    x = np.arange(len(order))
    acc = [R[m]["test"]["accuracy"] for m in order]
    f1 = [R[m]["test"]["macro_f1"] for m in order]
    ax.bar(x - 0.2, acc, 0.4, label="Accuracy", color="#3b6ea8")
    ax.bar(x + 0.2, f1, 0.4, label="Macro-F1", color="#e39b39")
    for i, v in enumerate(acc):
        ax.text(i - 0.2, v + 0.01, f"{v:.3f}", ha="center", fontsize=6.5, rotation=90)
    ax.set_xticks(x, [PRETTY[m].replace(" (", "\n(") for m in order], fontsize=7)
    ax.set_ylim(0, 1.12)
    ax.axhline(1 / 34, color="gray", ls=":", lw=1)
    ax.set_ylabel("score on unseen users")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("HaGRIDv2 gesture recognition - 34 classes, subject-independent test")
    plt.tight_layout()
    plt.savefig(os.path.join(a.results, "fig_model_comparison.png"))
    plt.close()

    # ------------------------------------------------------------- confusion + per-class
    P = {m: np.load(os.path.join(a.runs, f"probs_{m}.npz")) for m in order}
    y = P[best]["y"].astype(int)
    classes = json.load(open(os.path.join(a.results, best, "metrics.json")))
    from sklearn.metrics import confusion_matrix, f1_score
    d = np.load("data/processed/hagrid_landmarks.npz")
    names = [str(c) for c in d["classes"]]
    pb = P[best]["probs"].astype(np.float32)
    cm = confusion_matrix(y, pb.argmax(1), labels=range(len(names)), normalize="true")
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=6)
    ax.set_yticks(range(len(names)), names, fontsize=6)
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j] >= 0.02:
                ax.text(j, i, f"{cm[i, j]:.2f}"[1:] if cm[i, j] < 1 else "1", ha="center", va="center",
                        fontsize=4.5, color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"Confusion matrix (row-normalised) - {PRETTY[best]}")
    plt.colorbar(im, fraction=0.04)
    plt.tight_layout()
    plt.savefig(os.path.join(a.results, f"fig_confusion_{best}.png"))
    plt.close()
    off = cm.copy()
    np.fill_diagonal(off, 0)
    top_conf = sorted(((off[i, j], names[i], names[j]) for i in range(len(names)) for j in range(len(names))),
                      reverse=True)[:8]
    ref = "xgboost" if "xgboost" in P else order[1]
    f1b = f1_score(y, pb.argmax(1), average=None, labels=range(len(names)))
    f1r = f1_score(P[ref]["y"], P[ref]["probs"].astype(np.float32).argmax(1), average=None, labels=range(len(names)))
    o = np.argsort(f1b)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.barh(np.arange(len(names)) + 0.2, f1b[o], 0.4, label=PRETTY[best], color="#3b6ea8")
    ax.barh(np.arange(len(names)) - 0.2, f1r[o], 0.4, label=PRETTY[ref], color="#e39b39")
    ax.set_yticks(range(len(names)), [names[i] for i in o], fontsize=7)
    ax.set_xlim(min(0.6, f1b.min() - 0.05), 1)
    ax.set_xlabel("F1 on unseen users")
    ax.legend(fontsize=8)
    ax.set_title("Per-class F1")
    plt.tight_layout()
    plt.savefig(os.path.join(a.results, "fig_per_class_f1.png"))
    plt.close()

    # ------------------------------------------------------------- calibration + threshold
    T = R[best]["temperature"]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for lbl, pp in [("raw", pb), (f"temperature-scaled (T={T:.2f})", apply_temperature(pb, T))]:
        rc = np.array(reliability_curve(pp, y))
        ax[0].plot(rc[:, 0], rc[:, 1], "o-", ms=3, label=lbl)
    ax[0].plot([0, 1], [0, 1], "k:", lw=1)
    ax[0].set_xlabel("confidence")
    ax[0].set_ylabel("accuracy")
    ax[0].set_title(f"Reliability - {PRETTY[best]}")
    ax[0].legend(fontsize=7)
    ths = np.linspace(0, 0.99, 50)
    for m in [m for m in ["transformer", "gcn", "mlp", "lightgbm", "xgboost", "logreg"] if m in P]:
        pp = apply_temperature(P[m]["probs"].astype(np.float32), R[m]["temperature"])
        sm = [selective_metrics(pp, P[m]["y"], t) for t in ths]
        ax[1].plot([s["coverage"] for s in sm], [s["selective_accuracy"] for s in sm], label=PRETTY[m], lw=1.3)
        s7 = selective_metrics(pp, P[m]["y"], 0.7)
        ax[1].plot(s7["coverage"], s7["selective_accuracy"], "k.", ms=5)
    ax[1].set_xlabel("coverage (fraction of hands accepted)")
    ax[1].set_ylabel("accuracy on accepted")
    ax[1].set_title("Confidence threshold trade-off (dots: 0.7)")
    ax[1].legend(fontsize=6.5)
    plt.tight_layout()
    plt.savefig(os.path.join(a.results, "fig_reliability.png"))
    plt.close()

    # ------------------------------------------------------------- training curves
    neural = [m for m in ["mlp", "gcn", "transformer"] if m in R and R[m].get("history")]
    if neural:
        fig, ax = plt.subplots(1, 2, figsize=(9, 3.2))
        for m in neural:
            h = R[m]["history"]
            ax[0].plot([e["epoch"] for e in h], [e["train_loss"] for e in h], label=PRETTY[m])
            ax[1].plot([e["epoch"] for e in h], [e["val_macro_f1"] for e in h], label=PRETTY[m])
        ax[0].set_title("training loss (label-smoothed CE)")
        ax[1].set_title("validation macro-F1 (unseen users)")
        for x_ in ax:
            x_.set_xlabel("epoch")
            x_.legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(os.path.join(a.results, "fig_training_curves.png"))
        plt.close()

    # ------------------------------------------------------------- fairness
    te = test_set_with_meta()
    assert len(te) == len(y) and (te.y == y).all(), "test set order mismatch"
    correct = pb.argmax(1) == y
    fair = {}
    gn, rn = te.meta["gender_names"], te.meta["race_names"]
    for key, vals, nm in [("gender", te.meta["gender"], gn), ("race", te.meta["race"], rn)]:
        fair[key] = {}
        for v in np.unique(vals):
            msk = vals == v
            if msk.sum() >= 200:
                fair[key][str(nm[v])] = {"n": int(msk.sum()), "accuracy": float(correct[msk].mean())}
    age = te.meta["age"]
    fair["age"] = {}
    for lo, hi in [(0, 25), (25, 35), (35, 45), (45, 60), (60, 120)]:
        msk = (age >= lo) & (age < hi)
        if msk.sum() >= 200:
            fair["age"][f"{lo}-{hi}"] = {"n": int(msk.sum()), "accuracy": float(correct[msk].mean())}
    # per-user accuracy spread
    ua = [correct[te.user == u].mean() for u in np.unique(te.user) if (te.user == u).sum() >= 20]
    fair["per_user"] = {"users_with_20+_hands": len(ua), "mean": float(np.mean(ua)), "p10": float(np.percentile(ua, 10)),
                        "p50": float(np.percentile(ua, 50)), "min": float(np.min(ua))}
    fair["model"] = best
    json.dump(fair, open(os.path.join(a.results, "fairness.json"), "w"), indent=2)
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.9), gridspec_kw={"width_ratios": [2, 4, 5]})
    for i, key in enumerate(["gender", "race", "age"]):
        ks = list(fair[key])
        ax[i].bar(range(len(ks)), [fair[key][k]["accuracy"] for k in ks], color="#3b6ea8")
        ax[i].set_xticks(range(len(ks)), ks, fontsize=7, rotation=20)
        lo_ = min(fair[key][k]["accuracy"] for k in ks)
        ax[i].set_ylim(max(0, lo_ - 0.05), 1)
        ax[i].set_title(f"by {key} (auto-annotated)", fontsize=8)
    ax[0].set_ylabel("accuracy")
    plt.tight_layout()
    plt.savefig(os.path.join(a.results, "fig_fairness.png"))
    plt.close()

    # ------------------------------------------------------------- robustness stress test
    from voxwear.gesture import GesturePredictor
    rng = np.random.default_rng(0)
    idx = rng.choice(len(te), min(a.robust_n, len(te)), replace=False)
    L, yy = te.lm[idx], te.y[idx]
    scale = np.linalg.norm(L[:, 9] - L[:, 0], axis=-1)[:, None, None]

    def jitter(s):
        return L + rng.normal(0, s, L.shape) * scale

    def rotate(deg):
        th = np.deg2rad(deg)
        Rm = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        return (L - L[:, :1]) @ Rm.T + L[:, :1]

    def drop_finger(f):                         # occluded finger collapsed onto its MCP joint
        Z = L.copy()
        mcp = [1, 5, 9, 13, 17][f]
        Z[:, mcp + 1: mcp + 4] = Z[:, mcp: mcp + 1]
        return Z

    tests = {"clean": L, **{f"jitter_{s}": jitter(s) for s in [0.02, 0.05, 0.1]},
             **{f"rotate_{d}deg": rotate(d) for d in [15, 30, 45]},
             "occlude_index": drop_finger(1), "occlude_thumb": drop_finger(0)}
    rob = {}
    for m in [m for m in ["xgboost", "lightgbm", "mlp", "gcn", "transformer"] if m in R]:
        pred = GesturePredictor(R[m]["model_file"])
        rob[m] = {k: float((pred.predict_proba(v).argmax(1) == yy).mean()) for k, v in tests.items()}
        print("robustness", m, rob[m], flush=True)
    json.dump({"n": len(idx), "results": rob, "note": "jitter sigma is relative to wrist-middle-MCP length"},
              open(os.path.join(a.results, "robustness.json"), "w"), indent=2)
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    ks = list(tests)
    w = 0.8 / max(1, len(rob))
    for i, (m, r) in enumerate(rob.items()):
        ax.bar(np.arange(len(ks)) + i * w - 0.4 + w / 2, [r[k] for k in ks], w, label=PRETTY[m])
    ax.set_xticks(range(len(ks)), [k.replace("_", "\n") for k in ks], fontsize=7)
    ax.set_ylabel("accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=7, ncol=3)
    ax.set_title("Robustness to landmark noise, rotation and finger occlusion (unseen users)")
    plt.tight_layout()
    plt.savefig(os.path.join(a.results, "fig_robustness.png"))
    plt.close()
    json.dump({"best": best, "top_confusions": [(float(v), t, p) for v, t, p in top_conf]},
              open(os.path.join(a.results, "top_confusions.json"), "w"), indent=2)
    del classes


if __name__ == "__main__":
    main()
