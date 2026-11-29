"""Synthetic landmark clips for testing the pipeline end to end before real data exists.

    visionbeat-ml synthetic --out datasets/synthetic --signs 12 --signers 8 --reps 6

Each synthetic "sign" has its own hand shape (finger curl), number of hands and wrist motion
path; each synthetic "signer" has their own hand size, position, speed and handedness. This is
NOT a substitute for real signing data: it only proves the code works and gives a sanity
check that the model can learn and generalise across people.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .clips import save_clip
from .vocab import BACKGROUND_LABEL

# canonical open right hand, wrist at origin, image y pointing down, units = hand size
_MCP_X = {"thumb": -0.45, "index": -0.22, "middle": 0.0, "ring": 0.2, "pinky": 0.38}
_FINGERS = ["thumb", "index", "middle", "ring", "pinky"]


def _hand_shape(curl: np.ndarray) -> np.ndarray:
    pts = np.zeros((21, 3), np.float32)
    for f, name in enumerate(_FINGERS):
        base_x = _MCP_X[name]
        base_y = -0.55 if name != "thumb" else -0.25
        seg = 0.32 if name != "thumb" else 0.25
        for j in range(4):
            k = 1 + f * 4 + j
            up = base_y - seg * j * (1 - curl[f])
            inward = seg * j * curl[f] * 0.6
            x = base_x * (1 + 0.15 * j) if name == "thumb" else base_x
            pts[k] = [x - (inward if name == "thumb" else 0), up + inward, -0.05 * j * curl[f]]
    return pts


class _SignSpec:
    def __init__(self, rng: np.random.Generator):
        self.curl = rng.uniform(0, 1, 5)
        self.two_hands = rng.random() < 0.35
        self.amp = rng.uniform(0.02, 0.12, 2)
        self.freq = rng.uniform(0.5, 2.0)
        self.phase = rng.uniform(0, 2 * np.pi)
        self.rot_speed = rng.uniform(-1.5, 1.5)
        self.curl_change = rng.uniform(-0.6, 0.6, 5) if rng.random() < 0.4 else np.zeros(5)


def _render(spec: _SignSpec | None, signer: dict, rng: np.random.Generator, fps: float = 30.0):
    lead, tail = rng.uniform(0.2, 0.6), rng.uniform(0.2, 0.5)
    dur = rng.uniform(1.1, 1.7) * signer["speed"]
    n = int((lead + dur + tail) * fps)
    ts = np.arange(n) / fps + rng.normal(0, 0.002, n).clip(-0.01, 0.01)
    ts = np.maximum.accumulate(ts - ts[0])
    lm = np.zeros((n, 2, 21, 3), np.float32)
    present = np.zeros((n, 2), bool)
    size = 0.11 * signer["size"]
    for i, t in enumerate(ts):
        active = lead <= t <= lead + dur
        if spec is None:   # background: idle hands drifting, or no hands
            if signer["bg_hands"] and rng.random() > 0.1:
                curl = np.clip(signer["bg_curl"] + rng.normal(0, 0.05, 5), 0, 1)
                pts = _hand_shape(curl) * size
                pts[:, :2] += signer["pos"] + [0.05 * np.sin(0.3 * t), 0.1 + 0.03 * np.cos(0.2 * t)]
                lm[i, 1], present[i, 1] = pts, True
            continue
        if not active:
            continue
        u = (t - lead) / dur
        curl = np.clip(spec.curl + spec.curl_change * u, 0, 1)
        a = spec.rot_speed * (u - 0.5)
        rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
        hands = [1, 0] if spec.two_hands else [1]
        for slot in hands:
            pts = _hand_shape(curl).copy()
            if slot == 0:
                pts[:, 0] *= -1
            pts[:, :2] = pts[:, :2] @ rot.T
            pts *= size
            off = np.array([np.sin(2 * np.pi * spec.freq * u + spec.phase) * spec.amp[0],
                            np.cos(2 * np.pi * spec.freq * u + spec.phase) * spec.amp[1]])
            sx = -0.12 if slot == 0 else 0.0
            pts[:, :2] += signer["pos"] + off + [sx, 0]
            lm[i, slot], present[i, slot] = pts, True
    lm += rng.normal(0, 0.002, lm.shape).astype(np.float32)
    if signer["left_handed"]:
        lm[..., 0] = 1.0 - lm[..., 0]
        lm, present = lm[:, ::-1].copy(), present[:, ::-1].copy()
    drop = rng.random(present.shape) < 0.05
    present &= ~drop
    lm[~present] = 0
    return lm, present, ts


def make_synthetic(out: Path, glosses: list[str], signers: int, reps: int, bg_reps: int | None = None,
                   seed: int = 0) -> int:
    rng = np.random.default_rng(seed)
    specs = {g: _SignSpec(rng) for g in glosses}
    count = 0
    for s in range(signers):
        signer = {"size": rng.uniform(0.8, 1.25), "pos": rng.uniform([0.4, 0.45], [0.6, 0.65]),
                  "speed": rng.uniform(0.8, 1.25), "left_handed": rng.random() < 0.15,
                  "bg_hands": rng.random() < 0.7, "bg_curl": rng.uniform(0, 1, 5)}
        sid = f"syn{s:03d}"
        for g in [BACKGROUND_LABEL] + glosses:
            for r in range(bg_reps if (g == BACKGROUND_LABEL and bg_reps is not None) else reps):
                lm, present, ts = _render(specs.get(g), signer, rng)
                meta = {"clip_id": f"{g}__{sid}__{r:03d}", "label": g, "signer_id": sid, "camera": "rgb",
                        "lighting": "synthetic", "fps": 30}
                save_clip(out / sid / f"{meta['clip_id']}.npz", lm, present, ts, 16 / 9, meta)
                count += 1
    return count
