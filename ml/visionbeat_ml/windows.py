"""Fixed-size model windows from timestamped frames.

MIRRORED IN: android/core/vision/src/main/kotlin/com/visionbeat/vision/WindowBuffer.kt

The camera may deliver 15, 24 or 30 FPS, and frames can be dropped. The model always sees
WINDOW_FRAMES samples spread evenly over WINDOW_SECONDS, ending at the newest frame.
Each sample takes the latest frame at or before its time ("sample and hold"); samples
before the first frame are zeros (no hands).
"""
from __future__ import annotations

import numpy as np

WINDOW_FRAMES = 48
WINDOW_SECONDS = 2.0


def sample_times(t_end: float, frames: int = WINDOW_FRAMES, seconds: float = WINDOW_SECONDS) -> np.ndarray:
    step = seconds / (frames - 1)
    return t_end - seconds + step * np.arange(frames, dtype=np.float64)


def resample_window(
    timestamps: np.ndarray,
    features: np.ndarray,
    t_end: float,
    frames: int = WINDOW_FRAMES,
    seconds: float = WINDOW_SECONDS,
) -> np.ndarray:
    """timestamps (N,) ascending seconds, features (N, F) -> (frames, F) float32."""
    out = np.zeros((frames, features.shape[1]), np.float32)
    if len(timestamps) == 0:
        return out
    times = sample_times(t_end, frames, seconds)
    # index of the latest frame with timestamp <= t (tiny tolerance for float error)
    idx = np.searchsorted(timestamps, times + 1e-6, side="right") - 1
    valid = idx >= 0
    out[valid] = features[idx[valid]]
    return out
