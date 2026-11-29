"""Per-frame hand features.

MIRRORED IN: android/core/vision/src/main/kotlin/com/visionbeat/vision/FrameFeatures.kt
Any change here must be made there too, and the golden vectors re-exported.

A frame holds up to two hands in fixed slots: slot 0 = "Left", slot 1 = "Right", as reported
by the hand tracker for a world-facing (non-mirrored) camera. Each hand is 21 landmarks with
normalised image coordinates (x, y in 0..1, z relative depth, same scale as x).

Per hand (66 values):
    [0]      presence (1.0 or 0.0)
    [1:3]    wrist location in the image, centred (x - 0.5, y - 0.5)
    [3:66]   21 x (x, y, z) relative to the wrist, aspect-corrected, divided by hand size
Inter-hand (2 values):
    right wrist - left wrist (aspect-corrected), divided by mean hand size, times 0.1
Total: 66 * 2 + 2 = 134.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

NUM_LANDMARKS = 21
WRIST = 0
MIDDLE_MCP = 9
HAND_FEATURES = 66
FRAME_FEATURES = HAND_FEATURES * 2 + 2
EPS = 1e-6
INTER_HAND_SCALE = 0.1

LEFT, RIGHT = 0, 1


def assign_slots(
    hands: Sequence[np.ndarray], labels: Sequence[Optional[str]]
) -> tuple[np.ndarray, np.ndarray]:
    """Place detected hands into the (Left, Right) slots.

    hands:  list of (21, 3) landmark arrays, at most 2 are used
    labels: matching handedness labels ("Left" / "Right" / None)
    Returns landmarks (2, 21, 3) float32 and present (2,) bool.

    Rule: use the handedness label; if two hands share a label (or a label is missing),
    the hand whose wrist is further left in the image goes to slot 0.
    """
    lm = np.zeros((2, NUM_LANDMARKS, 3), np.float32)
    present = np.zeros(2, bool)
    hands = [np.asarray(h, np.float32) for h in hands[:2]]
    labels = list(labels[:2])
    if not hands:
        return lm, present
    if len(hands) == 1:
        slot = RIGHT if labels[0] == "Right" else LEFT
        lm[slot], present[slot] = hands[0], True
        return lm, present
    if {labels[0], labels[1]} == {"Left", "Right"}:
        order = [LEFT, RIGHT] if labels[0] == "Left" else [RIGHT, LEFT]
    else:
        order = [LEFT, RIGHT] if hands[0][WRIST, 0] <= hands[1][WRIST, 0] else [RIGHT, LEFT]
    for h, slot in zip(hands, order):
        lm[slot], present[slot] = h, True
    return lm, present


def _hand_scale(pts: np.ndarray) -> float:
    d = pts[MIDDLE_MCP, :2] - pts[WRIST, :2]
    return float(np.sqrt(d[0] * d[0] + d[1] * d[1])) + EPS


def frame_features(landmarks: np.ndarray, present: np.ndarray, aspect: float) -> np.ndarray:
    """landmarks (2, 21, 3), present (2,), aspect = image width / height -> (134,) float32."""
    out = np.zeros(FRAME_FEATURES, np.float32)
    scales = [0.0, 0.0]
    wrists = [None, None]
    for s in (LEFT, RIGHT):
        if not present[s]:
            continue
        pts = landmarks[s].astype(np.float32).copy()
        base = s * HAND_FEATURES
        out[base] = 1.0
        out[base + 1] = pts[WRIST, 0] - 0.5
        out[base + 2] = pts[WRIST, 1] - 0.5
        pts[:, 0] *= aspect
        pts[:, 2] *= aspect
        scale = _hand_scale(pts)
        rel = (pts - pts[WRIST]) / scale
        out[base + 3: base + HAND_FEATURES] = rel.reshape(-1)
        scales[s] = scale
        wrists[s] = pts[WRIST, :2]
    if present[LEFT] and present[RIGHT]:
        mean_scale = 0.5 * (scales[LEFT] + scales[RIGHT])
        d = (wrists[RIGHT] - wrists[LEFT]) / mean_scale * INTER_HAND_SCALE
        out[HAND_FEATURES * 2: HAND_FEATURES * 2 + 2] = d
    return out


def sequence_features(landmarks: np.ndarray, present: np.ndarray, aspect: float) -> np.ndarray:
    """landmarks (N, 2, 21, 3), present (N, 2) -> (N, 134)."""
    return np.stack([frame_features(landmarks[i], present[i], aspect) for i in range(len(landmarks))]) \
        if len(landmarks) else np.zeros((0, FRAME_FEATURES), np.float32)
