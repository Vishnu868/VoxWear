"""Score the trained HaGRID gesture model on your own first-person recordings (scripts/collect_dataset.py).

    python scripts/eval_fpv.py --data dataset --model models/gesture_transformer.pt

No training happens here: the model never saw these people or this camera, so this is the real-world test.
Gestures must be recorded under HaGRID names (palm, like, fist, grip, ...); other names are listed and skipped.

Reports (results/fpv/): hand-detection rate per person (from sessions.csv), accuracy, macro-F1, how often the
0.7 confidence threshold lets VoxWear speak and how accurate it is then, per-gesture / per-person accuracy, the
most common confusions, and a confusion-matrix figure.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--model", default="models/gesture_transformer.pt")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--out", default="results/fpv")
    a = ap.parse_args()

    import pandas as pd
    from voxwear.gesture import GesturePredictor

    meta = pd.read_csv(os.path.join(a.data, "metadata.csv"))
    if "person" not in meta:
        meta["person"] = meta["session"].astype(str).str.split("_").str[0]
    pred = GesturePredictor(a.model)
    classes = list(pred.labels)
    unknown = sorted(set(meta["gesture"]) - set(classes))
    if unknown:
        print("skipped (not a HaGRID gesture name):", unknown)
    meta = meta[meta["gesture"].isin(classes)].reset_index(drop=True)
    if meta.empty:
        sys.exit("no recordings with HaGRID gesture names found")

    lm = np.array([np.array(json.loads(s), np.float32)[:, :2] for s in meta["landmarks"]])
    p = pred.predict_proba(lm)
    y = meta["gesture"].map({c: i for i, c in enumerate(classes)}).to_numpy()
    yhat, conf = p.argmax(1), p.max(1)
    ok = yhat == y
    spoke = conf >= a.threshold
    present = sorted(set(y.tolist()))
    f1 = []
    for c in present:
        tp = np.sum((yhat == c) & (y == c))
        fp, fn = np.sum((yhat == c) & (y != c)), np.sum((yhat != c) & (y == c))
        f1.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))

    res = {"_data": {"recordings": int(len(y)), "people": int(meta["person"].nunique()),
                     "gestures": [classes[c] for c in present], "model": a.model,
                     "chance_over_recorded_gestures": 1 / len(present)},
           "accuracy": float(ok.mean()), "macro_f1_recorded_gestures": float(np.mean(f1)),
           f"speaks_at_{a.threshold}": float(spoke.mean()),
           f"accuracy_when_speaking_{a.threshold}": float(ok[spoke].mean()) if spoke.any() else None,
           "per_gesture": {classes[c]: {"n": int((y == c).sum()), "accuracy": float(ok[y == c].mean())} for c in present},
           "per_person": {str(k): {"n": int(v.sum()), "accuracy": float(ok[v.to_numpy()].mean())}
                          for k, v in ((k, meta["person"] == k) for k in sorted(meta["person"].unique()))}}
    sess_path = os.path.join(a.data, "sessions.csv")
    if os.path.exists(sess_path):
        ss = pd.read_csv(sess_path)
        tot = ss["saved"] + ss["no_hand_attempts"]
        res["hand_detection_rate"] = float(ss["saved"].sum() / max(tot.sum(), 1))
        res["hand_detection_rate_per_person"] = {str(k): float(g["saved"].sum() / max((g["saved"] + g["no_hand_attempts"]).sum(), 1))
                                                 for k, g in ss.groupby("person")}
    pairs = {}
    for t, q in zip(y[~ok], yhat[~ok]):
        pairs[(classes[t], classes[q])] = pairs.get((classes[t], classes[q]), 0) + 1
    res["top_confusions"] = [[t, q, n] for (t, q), n in sorted(pairs.items(), key=lambda kv: -kv[1])[:10]]

    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    print(f"{res['_data']['recordings']} recordings, {res['_data']['people']} people, {len(present)} gestures "
          f"(chance {1 / len(present):.1%})")
    if "hand_detection_rate" in res:
        print(f"hand found by MediaPipe: {res['hand_detection_rate']:.1%} of capture attempts")
    print(f"accuracy {res['accuracy']:.1%} | macro-F1 {res['macro_f1_recorded_gestures']:.3f} | VoxWear speaks on "
          f"{res[f'speaks_at_{a.threshold}']:.1%} of hands, then correct "
          f"{(res[f'accuracy_when_speaking_{a.threshold}'] or 0):.1%}")
    for g, v in res["per_gesture"].items():
        print(f"  {g:16s} n={v['n']:4d}  acc {v['accuracy']:.1%}")
    if res["top_confusions"]:
        print("most common mistakes:", ", ".join(f"{t}->{q} ({n})" for t, q, n in res["top_confusions"][:5]))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [classes[c] for c in present]
    cm = np.zeros((len(present), len(classes)))
    for t, q in zip(y, yhat):
        cm[present.index(t), q] += 1
    used = sorted(set(present) | set(yhat.tolist()))
    cm = cm[:, used] / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1 + 0.45 * len(used), 1 + 0.45 * len(present)))
    ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(used)), [classes[c] for c in used], rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(len(present)), names, fontsize=8)
    for i in range(len(present)):
        for j in range(len(used)):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("predicted")
    ax.set_title(f"Your first-person recordings: accuracy {res['accuracy']:.1%}")
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "fig_confusion.png"), dpi=150)


if __name__ == "__main__":
    main()
