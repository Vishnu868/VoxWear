"""Hand-landmark feature engineering.

Two representations of the 21 MediaPipe hand landmarks are used:

* ``landmark_features``  -> the 86-d hand-crafted vector from the original VoxWear design
  (63 wrist-centred, scale-normalised coordinates + 15 distances + 5 bend angles +
  3 palm-normal components).  Used by the tree models (XGBoost / LightGBM / RF / LR).
* ``normalize_landmarks`` -> a (21, 2) wrist-centred, scale-normalised point set used by the
  neural models (MLP, Transformer, graph network) that learn their own features.

HaGRID ships 2-D landmarks (x, y).  We therefore run in "2-D mode": z is set to 0 for
training *and* at run time (live MediaPipe z is discarded) so train and test features
match.  The palm normal is still informative in 2-D: its z component is the signed area
of the (wrist, index-MCP, pinky-MCP) triangle, i.e. palm-facing vs back-facing.
"""
from itertools import combinations

import numpy as np

FINGERTIPS = [4, 8, 12, 16, 20]
# (MCP, PIP, TIP) triplets for the 5 finger bend angles
FINGER_JOINTS = [(1, 2, 4), (5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)]
TIP_PAIRS = list(combinations(FINGERTIPS, 2))            # 10 pairs
N_FEATURES = 86

# Hand skeleton (MediaPipe topology) used by the graph network and for drawing.
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8),
              (5, 9), (9, 10), (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16),
              (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

FEATURE_NAMES = ([f"{a}{i}" for i in range(21) for a in "xyz"]
                 + [f"d_tip{a}_tip{b}" for a, b in TIP_PAIRS]
                 + [f"d_wrist_tip{t}" for t in FINGERTIPS]
                 + [f"bend_{f}" for f in ["thumb", "index", "middle", "ring", "pinky"]]
                 + ["palm_nx", "palm_ny", "palm_nz"])
assert len(FEATURE_NAMES) == N_FEATURES


def _to3d(lm: np.ndarray) -> np.ndarray:
    lm = np.asarray(lm, dtype=np.float32)
    if lm.shape[-1] == 2:
        lm = np.concatenate([lm, np.zeros(lm.shape[:-1] + (1,), np.float32)], -1)
    return lm


def landmark_features_batch(lm: np.ndarray, use_z: bool = False) -> np.ndarray:
    """(N, 21, 2|3) landmarks -> (N, 86) features (vectorised)."""
    pts = _to3d(lm).copy()
    if pts.ndim == 2:
        pts = pts[None]
    if not use_z:
        pts[..., 2] = 0.0
    pts = pts - pts[:, :1]                                       # wrist-centred
    scale = np.linalg.norm(pts[:, 9], axis=-1, keepdims=True)[:, :, None] + 1e-8
    pts = pts / scale                                            # scale invariant
    coords = pts.reshape(len(pts), -1)                           # 63

    a, b = zip(*TIP_PAIRS)
    d_tt = np.linalg.norm(pts[:, list(a)] - pts[:, list(b)], axis=-1)      # 10
    d_wt = np.linalg.norm(pts[:, FINGERTIPS], axis=-1)                     # 5

    j = np.array(FINGER_JOINTS)
    v1 = pts[:, j[:, 0]] - pts[:, j[:, 1]]
    v2 = pts[:, j[:, 2]] - pts[:, j[:, 1]]
    cos = (v1 * v2).sum(-1) / (np.linalg.norm(v1, axis=-1) * np.linalg.norm(v2, axis=-1) + 1e-8)
    angles = np.arccos(np.clip(cos, -1, 1))                                 # 5

    normal = np.cross(pts[:, 5], pts[:, 17])                                # 3
    normal = normal / (np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-8)
    return np.concatenate([coords, d_tt, d_wt, angles, normal], 1).astype(np.float32)


def landmark_features(lm: np.ndarray, use_z: bool = False) -> np.ndarray:
    """(21, 2|3) landmarks -> (86,) features.  Same maths as the original VoxWear code."""
    return landmark_features_batch(np.asarray(lm)[None], use_z=use_z)[0]


def normalize_landmarks(lm: np.ndarray) -> np.ndarray:
    """(N, 21, 2|3) -> (N, 21, 2) wrist-centred, scaled by wrist->middle-MCP length."""
    pts = np.asarray(lm, dtype=np.float32)[..., :2]
    if pts.ndim == 2:
        pts = pts[None]
    pts = pts - pts[:, :1]
    scale = np.linalg.norm(pts[:, 9], axis=-1)[:, None, None] + 1e-8
    return (pts / scale).astype(np.float32)


def augment_landmarks(lm: np.ndarray, rng: np.random.Generator, rot_deg: float = 10.0,
                      scale: float = 0.1, jitter: float = 0.01, mirror_p: float = 0.5) -> np.ndarray:
    """Random rotation, anisotropic scale, jitter and left/right mirroring of (N, 21, 2) points.

    Mirroring is valid because HaGRID labels are hand-agnostic (left and right hands share
    a label); it doubles the effective number of hand shapes the model sees.
    """
    pts = np.asarray(lm, dtype=np.float32)[..., :2].copy()
    n = len(pts)
    c = pts[:, :1]
    pts = pts - c
    th = np.deg2rad(rng.uniform(-rot_deg, rot_deg, n))
    R = np.stack([np.stack([np.cos(th), -np.sin(th)], -1), np.stack([np.sin(th), np.cos(th)], -1)], -2)
    pts = np.einsum("nij,nkj->nki", R, pts)
    pts = pts * rng.uniform(1 - scale, 1 + scale, (n, 1, 2))
    flip = rng.random(n) < mirror_p
    pts[flip, :, 0] *= -1
    pts = pts + rng.normal(0, jitter, pts.shape) * np.linalg.norm(pts[:, 9:10], axis=-1, keepdims=True)
    return (pts + c).astype(np.float32)
