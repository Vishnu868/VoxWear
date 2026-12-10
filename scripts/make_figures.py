"""Report / guide figures that do not depend on a trained model.

    python scripts/make_figures.py      -> docs/figures/*.png
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

from voxwear.features import FINGER_JOINTS, HAND_EDGES, landmark_features  # noqa: E402

OUT = "docs/figures"
plt.rcParams.update({"figure.dpi": 140, "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def box(ax, x, y, w, h, text, fc, fs=8):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.03", fc=fc, ec="#333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=10, color="#333", lw=0.9))


def architecture():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.4)
    ax.axis("off")
    C_in, C_p, C_m, C_ag, C_out = "#dbe9f6", "#fde9c9", "#d9ead3", "#eadcf2", "#f4cccc"
    box(ax, 0.1, 4.2, 1.5, 0.8, "FPV camera\n30 fps", C_in)
    box(ax, 0.1, 1.0, 1.5, 0.8, "Microphone\n16 kHz", C_in)
    box(ax, 2.0, 4.2, 1.7, 0.8, "Night mode\n(denoise + gain,\nauto when dark)", C_p, 7)
    box(ax, 4.0, 4.2, 1.7, 0.8, "MediaPipe Tasks\nHandLandmarker\n21 landmarks", C_p, 7)
    box(ax, 6.0, 4.2, 1.8, 0.8, "Landmark Transformer\n(or XGBoost on\n86-d features)", C_m, 7)
    box(ax, 8.1, 4.2, 1.8, 0.8, "Calibrated conf. ≥ 0.7\n+ 5-frame smoothing\n+ debounce → intent", C_m, 7)
    box(ax, 4.0, 2.7, 1.7, 0.8, "YOLO26n\nscene description\n(every 5 s)", C_p, 7)
    box(ax, 2.0, 1.0, 1.7, 0.8, "Energy VAD\n3 s buffers", C_p, 7)
    box(ax, 4.0, 1.0, 1.7, 0.8, "Whisper base.en\nspeech → text", C_m, 7)
    box(ax, 6.2, 1.9, 2.0, 1.5, "Agentic core\nmemory (10 turns)\nintent + scene reasoning\nsafety · brevity\noffline | Ollama | API", C_ag, 7)
    box(ax, 8.5, 2.6, 1.4, 0.7, "TTS\n(speaks for user)", C_out, 7)
    box(ax, 8.5, 1.6, 1.4, 0.7, "Display\n(text for user)", C_out, 7)
    for a, b in [((1.6, 4.6), (2.0, 4.6)), ((3.7, 4.6), (4.0, 4.6)), ((5.7, 4.6), (6.0, 4.6)),
                 ((7.8, 4.6), (8.1, 4.6)), ((9.0, 4.2), (7.6, 3.4)), ((3.0, 4.2), (4.4, 3.5)),
                 ((5.7, 3.1), (6.2, 2.9)), ((1.6, 1.4), (2.0, 1.4)), ((3.7, 1.4), (4.0, 1.4)),
                 ((5.7, 1.4), (6.4, 1.9)), ((8.2, 2.9), (8.5, 2.95)), ((8.2, 2.2), (8.5, 1.95))]:
        arrow(ax, a, b)
    ax.text(5, 5.25, "VoxWear runtime: gesture → speech and speech → text, with scene context", ha="center",
            fontsize=10, weight="bold")
    ax.text(0.1, 0.3, "Threads: main (video) · gesture · speech · agent · TTS · environment.   "
            "Agent states: IDLE → PROCESSING → RESPONDING → IDLE", fontsize=7.5, color="#444")
    plt.savefig(f"{OUT}/architecture.png", bbox_inches="tight")
    plt.close()


def features_figure(lm):
    pts = lm - lm[0]
    pts = pts / np.linalg.norm(pts[9])
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
    for i, j in HAND_EDGES:
        ax[0].plot(pts[[i, j], 0], -pts[[i, j], 1], color="#888", lw=1.5)
    ax[0].scatter(pts[:, 0], -pts[:, 1], s=18, c="#3b6ea8", zorder=3)
    for k, p in enumerate(pts):
        ax[0].text(p[0] + 0.03, -p[1] + 0.03, str(k), fontsize=6)
    for a, b, c in FINGER_JOINTS[1:2]:
        ax[0].plot(pts[[a, b, c], 0], -pts[[a, b, c], 1], color="#e39b39", lw=2.5, label="bend angle (index)")
    ax[0].plot([pts[4, 0], pts[8, 0]], [-pts[4, 1], -pts[8, 1]], "--", color="#c0392b", lw=1.2, label="tip distance (thumb-index)")
    ax[0].set_aspect("equal")
    ax[0].set_title("21 MediaPipe landmarks (wrist-centred, scaled)")
    ax[0].legend(fontsize=7, loc="lower left")
    f = landmark_features(lm)
    groups = [("coords 63", 0, 63, "#3b6ea8"), ("distances 15", 63, 78, "#c0392b"), ("angles 5", 78, 83, "#e39b39"),
              ("palm normal 3", 83, 86, "#5a9e6f")]
    for name, s, e, col in groups:
        ax[1].bar(np.arange(s, e), f[s:e], color=col, label=name, width=0.9)
    ax[1].set_title("The 86-d VoxWear feature vector of this hand")
    ax[1].set_xlabel("feature index")
    ax[1].legend(fontsize=7, ncol=2)
    plt.tight_layout()
    plt.savefig(f"{OUT}/features.png")
    plt.close()


def dataset_figures():
    d = np.load("data/processed/hagrid_landmarks.npz")
    classes = [str(c) for c in d["classes"]]
    split, label, user = d["split"], d["label"], d["user"]
    stats = {"hands": int(len(label)), "users": int(len(np.unique(user))), "images": int(len(d["image_ids"])),
             "classes": classes}
    for s, nm in enumerate(["train", "val", "test"]):
        stats[nm] = {"hands": int((split == s).sum()), "users": int(len(np.unique(user[split == s])))}
    json.dump(stats, open(f"{OUT}/dataset_stats.json", "w"), indent=2)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4), gridspec_kw={"width_ratios": [3, 1.2]})
    counts = np.array([[(label[split == s] == c).sum() for c in range(len(classes))] for s in range(3)])
    o = np.argsort(-counts.sum(0))
    bottom = np.zeros(len(classes))
    for s, (nm, col) in enumerate([("train", "#3b6ea8"), ("val", "#e39b39"), ("test", "#5a9e6f")]):
        ax[0].bar(range(len(classes)), counts[s, o], bottom=bottom, color=col, label=nm)
        bottom += counts[s, o]
    ax[0].set_xticks(range(len(classes)), [classes[i] for i in o], rotation=90, fontsize=7)
    ax[0].set_ylabel("hands with landmarks")
    ax[0].set_title(f"HaGRIDv2: {stats['hands']:,} hands, {stats['users']:,} people, 34 classes")
    ax[0].legend()
    gn = [str(x) for x in d["gender_names"]]
    gcount = [(d["gender"] == i).sum() for i in range(len(gn))]
    ax[1].pie(gcount, labels=gn, autopct="%1.0f%%", textprops={"fontsize": 7})
    ax[1].set_title("gender (auto-annotated)")
    plt.tight_layout()
    plt.savefig(f"{OUT}/dataset_overview.png")
    plt.close()
    # mean skeleton per class
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(4, 9, figsize=(13, 6.2))
    for k, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if k >= len(classes):
            continue
        idx = np.flatnonzero((label == k) & (split == 0))
        lm = d["lm"][rng.choice(idx)]
        p = lm - lm[0]
        p = p / np.linalg.norm(p[9])
        for i, j in HAND_EDGES:
            ax.plot(p[[i, j], 0], -p[[i, j], 1], color="#3b6ea8", lw=1.3)
        ax.scatter(p[:, 0], -p[:, 1], s=4, c="#c0392b")
        ax.set_aspect("equal")
        ax.set_title(classes[k], fontsize=7)
    plt.suptitle("One real training hand per class (HaGRID landmarks)", fontsize=10)
    plt.tight_layout()
    plt.savefig(f"{OUT}/class_skeletons.png")
    plt.close()
    return d["lm"][np.flatnonzero((label == classes.index("palm")) & (split == 0))[0]]


def main():
    os.makedirs(OUT, exist_ok=True)
    architecture()
    palm = dataset_figures()
    features_figure(palm)
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
