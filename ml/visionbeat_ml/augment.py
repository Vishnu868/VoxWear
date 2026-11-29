"""Training-time augmentation on raw landmark clips.

Simulates what changes between people, sessions and the glasses camera: hand size and
position, small head tilts, tracking jitter, missed detections (common on IR), lower frame
rates and signing speed. Left-handed signers are covered by mirroring.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .clips import Clip


@dataclass
class AugmentConfig:
    rotate_deg: float = 12.0
    scale: tuple[float, float] = (0.85, 1.15)
    translate: float = 0.06
    jitter: float = 0.003
    mirror_p: float = 0.25
    hand_drop_p: float = 0.08
    burst_drop_p: float = 0.3
    speed: tuple[float, float] = (0.75, 1.33)
    frame_drop_max: float = 0.35


def augment_clip(clip: Clip, rng: np.random.Generator, cfg: AugmentConfig) -> Clip:
    lm = clip.landmarks.astype(np.float32).copy()
    present = clip.present.copy()
    ts = clip.timestamps.astype(np.float64).copy()
    aspect = clip.aspect

    # spatial: rotate / scale / translate around the image centre in aspect-corrected units
    a = np.deg2rad(rng.uniform(-cfg.rotate_deg, cfg.rotate_deg))
    s = rng.uniform(*cfg.scale)
    x = (lm[..., 0] - 0.5) * aspect
    y = lm[..., 1] - 0.5
    xr = (np.cos(a) * x - np.sin(a) * y) * s
    yr = (np.sin(a) * x + np.cos(a) * y) * s
    lm[..., 0] = xr / aspect + 0.5 + rng.uniform(-cfg.translate, cfg.translate)
    lm[..., 1] = yr + 0.5 + rng.uniform(-cfg.translate, cfg.translate)
    lm[..., 2] *= s
    lm += rng.normal(0, cfg.jitter, lm.shape).astype(np.float32)

    # mirror: a left-handed signer looks like a mirrored right-handed one
    if rng.random() < cfg.mirror_p:
        lm[..., 0] = 1.0 - lm[..., 0]
        lm = lm[:, ::-1].copy()
        present = present[:, ::-1].copy()

    # missed detections: random single frames and short bursts
    n = len(ts)
    if n:
        present &= rng.random(present.shape) >= cfg.hand_drop_p
        if rng.random() < cfg.burst_drop_p:
            length = int(rng.integers(3, 11))
            start = int(rng.integers(0, max(1, n - length)))
            present[start:start + length, int(rng.integers(0, 2))] = False

    # temporal: signing speed and dropped frames (lower effective FPS)
    ts = ts / rng.uniform(*cfg.speed)
    if n > 4:
        keep = rng.random(n) >= rng.uniform(0, cfg.frame_drop_max)
        keep[0] = keep[-1] = True
        lm, present, ts = lm[keep], present[keep], ts[keep]

    lm[~present] = 0.0
    return Clip(lm, present, ts, aspect, clip.meta)
