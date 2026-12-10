"""End-to-end VoxWear pipeline with per-stage timing (the "simulated on-device" runtime).

frame --MediaPipe--> 21 landmarks --classifier--> gesture + confidence --threshold/smoothing-->
intent --agent (memory + scene)--> sentence --TTS--> speech

The same object is used by the demo (``scripts/demo.py``), the latency benchmark
(``scripts/benchmark_ondevice.py``) and the threaded live assistant (``main.py``).
"""
import time
from collections import deque

import numpy as np

from .agent import VoxWearAgent
from .gesture import GesturePredictor
from .intents import intent_of, phrase_of


class EventDebouncer:
    """Emit a gesture event only when it changes and at most once every `min_gap_s` seconds."""

    def __init__(self, min_gap_s: float = 2.0):
        self.min_gap_s, self.last, self.t = min_gap_s, None, -1e9

    def __call__(self, gesture: str, now: float) -> bool:
        if gesture != self.last and now - self.t >= self.min_gap_s:
            self.last, self.t = gesture, now
            return True
        return False


class VoxWearPipeline:
    def __init__(self, gesture_model: str, hand_model: str | None = "models/hand_landmarker.task",
                 agent: VoxWearAgent | None = None, threshold: float = 0.7, smoothing: int = 5,
                 env_weights: str | None = None, tracker=None):
        self.predictor = GesturePredictor(gesture_model)
        self.labels = self.predictor.labels
        self.threshold = threshold
        self.hist = deque(maxlen=max(1, smoothing))
        self.agent = agent or VoxWearAgent("offline")
        self.tracker = tracker
        if self.tracker is None and hand_model:
            from .gesture import HandTracker
            self.tracker = HandTracker(hand_model)
        self.env = None
        if env_weights:
            from .environment import EnvironmentDetector
            self.env = EnvironmentDetector(env_weights)

    def classify(self, lm: np.ndarray):
        t0 = time.perf_counter()
        p = self.predictor.predict_proba(lm)[0]
        self.hist.append(p)
        avg = np.mean(self.hist, 0)
        i = int(avg.argmax())
        g = self.labels[i]
        return ({"gesture": g, "confidence": float(avg[i]), "intent": intent_of(g), "phrase": phrase_of(g),
                 "accepted": bool(avg[i] >= self.threshold)}, (time.perf_counter() - t0) * 1e3)

    def process_landmarks(self, lm: np.ndarray, respond: bool = True) -> dict:
        timing = {}
        g, timing["classify_ms"] = self.classify(lm)
        reply = None
        if respond and g["accepted"]:
            t0 = time.perf_counter()
            reply = self.agent.respond(gesture=g)
            timing["agent_ms"] = (time.perf_counter() - t0) * 1e3
        return {**g, "reply": reply, "timing": timing}

    def process_frame(self, bgr: np.ndarray, respond: bool = True, describe_scene: bool = False) -> dict:
        timing = {}
        if describe_scene and self.env is not None:
            t0 = time.perf_counter()
            self.agent.update_environment(self.env.describe(bgr))
            timing["environment_ms"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        lm, handed = self.tracker.landmarks(bgr)
        timing["hand_landmarks_ms"] = (time.perf_counter() - t0) * 1e3
        if lm is None:
            self.hist.clear()
            return {"gesture": None, "reply": None, "timing": timing}
        out = self.process_landmarks(lm, respond=respond)
        out["timing"] = {**timing, **out["timing"]}
        out["handedness"] = handed
        out["landmarks"] = lm
        out["timing"]["total_ms"] = sum(v for k, v in out["timing"].items() if k.endswith("_ms"))
        return out
