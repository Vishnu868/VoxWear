"""HaGRIDv2 landmark dataset loading, subject-disjoint splits and a synthetic sanity-check set."""
import os
from dataclasses import dataclass

import numpy as np

DEFAULT_NPZ = "data/processed/hagrid_landmarks.npz"
SPLIT_NAMES = {0: "train", 1: "val", 2: "test"}


@dataclass
class LandmarkSet:
    lm: np.ndarray          # (N, 21, 2)
    y: np.ndarray           # (N,)
    user: np.ndarray        # (N,)
    classes: list
    meta: dict              # age / gender / race arrays (may be empty)

    def __len__(self):
        return len(self.y)

    def subset(self, mask) -> "LandmarkSet":
        meta = {k: (v[mask] if isinstance(v, np.ndarray) else v) for k, v in self.meta.items()}
        return LandmarkSet(self.lm[mask], self.y[mask], self.user[mask], self.classes, meta)


def load_hagrid(path: str = DEFAULT_NPZ, split: str = "train", per_class: int | None = None,
                seed: int = 0) -> LandmarkSet:
    """Load one official HaGRID split (train/val/test are disjoint in `user_id`).

    per_class caps the number of hands per class (uniform random, seeded) for CPU budgets.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} missing - run scripts/download_data.py --hagrid and "
                                f"scripts/preprocess_hagrid.py first")
    d = np.load(path, allow_pickle=False)
    code = {v: k for k, v in SPLIT_NAMES.items()}[split]
    idx = np.flatnonzero(d["split"] == code)
    y_all = d["label"][idx]
    if per_class:
        rng = np.random.default_rng(seed)
        keep = []
        for c in np.unique(y_all):
            ci = idx[y_all == c]
            keep.append(ci if len(ci) <= per_class else rng.choice(ci, per_class, replace=False))
        idx = np.sort(np.concatenate(keep))
    meta = {"age": d["age"][idx], "gender": d["gender"][idx], "race": d["race"][idx],
            "gender_names": list(d["gender_names"]), "race_names": list(d["race_names"])}
    return LandmarkSet(lm=d["lm"][idx], y=d["label"][idx].astype(np.int64), user=d["user"][idx],
                       classes=[str(c) for c in d["classes"]], meta=meta)


def synthetic_landmarks(n_per_class: int = 200, n_classes: int = 8, seed: int = 0) -> LandmarkSet:
    """Synthetic hands for download-free sanity checks (clearly NOT real data).

    Each class is a fixed template of finger extensions; samples add rotation, scale,
    translation and jitter.  A correct pipeline should reach ~100 % on this.
    """
    rng = np.random.default_rng(seed)
    base_dirs = np.deg2rad([150, 110, 90, 70, 45])                  # thumb..pinky directions
    # distinct finger-extension patterns (bit masks), so every class is separable
    codes = rng.choice(np.arange(1, 32), n_classes - 1, replace=False)
    templates = np.array([[0] * 5] + [[(c >> f) & 1 for f in range(5)] for c in codes])
    lms, ys = [], []
    for c in range(n_classes):
        for _ in range(n_per_class):
            pts = [np.zeros(2)]
            for f, ang in enumerate(base_dirs):
                ext = templates[c, f]
                mcp = 0.3 * np.array([np.cos(ang), np.sin(ang)])
                L = 0.18 if ext else 0.06
                for k in range(1, 5):
                    bend = 0 if ext else np.deg2rad(60) * k
                    d = np.array([np.cos(ang - bend), np.sin(ang - bend)])
                    pts.append(mcp + d * L * (k - 1) if k > 1 else mcp * (0.5 if f == 0 else 1.0))
            pts = np.array(pts[:21])
            th = rng.uniform(-0.4, 0.4)
            R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
            pts = pts @ R.T * rng.uniform(0.1, 0.3) + rng.uniform(0.3, 0.7, 2)
            pts += rng.normal(0, 0.003, pts.shape)
            lms.append(pts * np.array([1, -1]) + np.array([0, 1]))
            ys.append(c)
    return LandmarkSet(lm=np.array(lms, np.float32), y=np.array(ys),
                       user=np.arange(len(ys)) % 20, classes=[f"syn{c}" for c in range(n_classes)],
                       meta={})
