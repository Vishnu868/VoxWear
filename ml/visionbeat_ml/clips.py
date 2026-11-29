"""Landmark clip files (.npz) and the dataset manifest.

One clip = one recording of one sign (or of background / no sign) by one signer.

npz contents:
    landmarks   float32 (N, 2, 21, 3)   slot 0 = Left, slot 1 = Right
    present     bool    (N, 2)
    timestamps  float64 (N,)            seconds from the start of the clip
    aspect      float32 ()              image width / height
    meta        str                     JSON, see REQUIRED_META
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

REQUIRED_META = ("clip_id", "label", "signer_id", "camera")
OPTIONAL_META = ("fps", "width", "height", "device", "lighting", "session", "recorded_at", "consent_id")
CAMERAS = ("rgb", "ir")
MANIFEST_FIELDS = ("path", "clip_id", "label", "signer_id", "camera", "lighting", "frames", "split")


@dataclass
class Clip:
    landmarks: np.ndarray
    present: np.ndarray
    timestamps: np.ndarray
    aspect: float
    meta: dict

    @property
    def label(self) -> str:
        return self.meta["label"]


def save_clip(path: Path, landmarks, present, timestamps, aspect: float, meta: dict) -> None:
    missing = [k for k in REQUIRED_META if k not in meta]
    if missing:
        raise ValueError(f"clip meta missing {missing}")
    if meta["camera"] not in CAMERAS:
        raise ValueError(f"camera must be one of {CAMERAS}")
    landmarks = np.asarray(landmarks, np.float32)
    present = np.asarray(present, bool)
    timestamps = np.asarray(timestamps, np.float64)
    n = len(timestamps)
    if landmarks.shape != (n, 2, 21, 3) or present.shape != (n, 2):
        raise ValueError(f"bad shapes {landmarks.shape} {present.shape} for {n} frames")
    if n > 1 and np.any(np.diff(timestamps) < 0):
        raise ValueError("timestamps must be ascending")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, landmarks=landmarks, present=present, timestamps=timestamps,
                        aspect=np.float32(aspect), meta=json.dumps(meta))


def load_clip(path: Path) -> Clip:
    with np.load(path, allow_pickle=False) as z:
        return Clip(z["landmarks"], z["present"], z["timestamps"], float(z["aspect"]),
                    json.loads(str(z["meta"])))


def assign_splits(signers: list[str], val_frac: float, test_frac: float, seed: int = 0) -> dict[str, str]:
    """Signer-independent split: every signer is entirely in train, val or test.

    Accuracy on val/test then measures how well the model works for people it has never seen,
    which is the number that matters for real users.
    """
    signers = sorted(set(signers))
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(len(signers)))
    n = len(signers)
    n_test = max(1, round(n * test_frac)) if n >= 3 and test_frac > 0 else 0
    n_val = max(1, round(n * val_frac)) if n - n_test >= 2 and val_frac > 0 else 0
    split = {}
    for rank, i in enumerate(order):
        split[signers[i]] = "test" if rank < n_test else "val" if rank < n_test + n_val else "train"
    return split


def build_manifest(root: Path, out_csv: Path, val_frac=0.15, test_frac=0.15, seed=0) -> list[dict]:
    rows = []
    for p in sorted(root.rglob("*.npz")):
        c = load_clip(p)
        rows.append({"path": str(p.relative_to(root)), "clip_id": c.meta["clip_id"],
                     "label": c.meta["label"], "signer_id": c.meta["signer_id"],
                     "camera": c.meta["camera"], "lighting": c.meta.get("lighting", ""),
                     "frames": len(c.timestamps)})
    if not rows:
        raise FileNotFoundError(f"no .npz clips under {root}")
    split = assign_splits([r["signer_id"] for r in rows], val_frac, test_frac, seed)
    for r in rows:
        r["split"] = split[r["signer_id"]]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        w.writeheader()
        w.writerows(rows)
    return rows


def read_manifest(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
