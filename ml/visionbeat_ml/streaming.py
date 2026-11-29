"""Turn a stream of window predictions into sign events.

MIRRORED IN: android/core/vision/src/main/kotlin/com/visionbeat/vision/SignDecoder.kt

The classifier runs every few frames on the latest window. A sign is emitted once when the
same non-background class is the top prediction with probability >= threshold for
`min_consecutive` evaluations in a row. It is not emitted again until the run is broken
(background, low confidence or another class), so holding a sign does not repeat it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

BACKGROUND = 0


@dataclass
class SignEvent:
    class_id: int
    confidence: float
    top3: list[tuple[int, float]]
    start_s: float
    end_s: float


@dataclass
class DecoderConfig:
    threshold: float = 0.6
    min_consecutive: int = 2
    window_seconds: float = 2.0


@dataclass
class _Run:
    class_id: int
    start_s: float
    count: int = 0
    prob_sum: np.ndarray = field(default_factory=lambda: np.zeros(0))
    emitted: bool = False


class StreamingDecoder:
    def __init__(self, num_classes: int, config: DecoderConfig | None = None):
        self.num_classes = num_classes
        self.cfg = config or DecoderConfig()
        self._run: Optional[_Run] = None

    def reset(self) -> None:
        self._run = None

    def update(self, t_end: float, probs: np.ndarray) -> Optional[SignEvent]:
        probs = np.asarray(probs, np.float64)
        top = int(np.argmax(probs))
        if top == BACKGROUND or probs[top] < self.cfg.threshold:
            self._run = None
            return None
        if self._run is None or self._run.class_id != top:
            self._run = _Run(top, t_end - self.cfg.window_seconds, 0, np.zeros(self.num_classes))
        run = self._run
        run.count += 1
        run.prob_sum = run.prob_sum + probs
        if run.emitted or run.count < self.cfg.min_consecutive:
            return None
        run.emitted = True
        mean = run.prob_sum / run.count
        order = np.argsort(-mean, kind="stable")
        top3 = [(int(i), float(mean[i])) for i in order if i != BACKGROUND][:3]
        return SignEvent(top, float(mean[top]), top3, float(run.start_s), float(t_end))
