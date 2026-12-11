"""Real-time gesture recognition: MediaPipe Tasks HandLandmarker -> landmarks -> classifier.

    tracker = HandTracker("models/hand_landmarker.task")
    rec = GestureRecognizer("models/gesture_transformer.pt", tracker=tracker)
    out = rec.predict(bgr_frame)      # {"gesture", "confidence", "intent", "phrase", ...} or None

Any trained bundle works: ``*.joblib`` (tree models on the 86-d features) or ``*.pt``
(neural models on normalised landmarks).  ``GesturePredictor`` can also be used on its own
with landmark arrays (no camera / MediaPipe needed), which is how the evaluation scripts
and tests use it.
"""
import os
from collections import deque

import numpy as np

from .features import landmark_features_batch, normalize_landmarks
from .intents import intent_of, phrase_of

HAND_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                  "hand_landmarker/float16/latest/hand_landmarker.task")


def open_camera(source="0"):
    """cv2.VideoCapture from a device number ("0", "1", ...) or a stream URL
    (e.g. a phone camera app: "http://192.168.1.5:8080/video")."""
    import cv2
    src = str(source)
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open camera {src!r}: check the device number or that the phone stream URL "
                           "opens in a browser on this computer")
    return cap


class GesturePredictor:
    """Landmarks (N, 21, 2|3) -> calibrated class probabilities, for any saved bundle."""

    def __init__(self, path: str, calibrated: bool = True, threads: int | None = None):
        self.path = path
        if path.endswith(".pt"):
            import torch
            from .models import build_neural
            if threads:
                torch.set_num_threads(threads)
            b = torch.load(path, map_location="cpu", weights_only=False)
            self.model = build_neural(b["arch"], len(b["labels"]))
            self.model.load_state_dict(b["state_dict"])
            self.model.eval()
            self.kind, self.name = "neural", b["arch"]
        else:
            import joblib
            b = joblib.load(path)
            self.model, self.kind = b["model"], "tree"
            self.name = os.path.basename(path).replace("gesture_", "").split(".")[0]
        self.labels = list(b["labels"])
        self.temperature = float(b.get("temperature", 1.0)) if calibrated else 1.0

    def predict_proba(self, lm: np.ndarray) -> np.ndarray:
        lm = np.asarray(lm, np.float32)
        if lm.ndim == 2:
            lm = lm[None]
        if self.kind == "neural":
            import torch
            with torch.no_grad():
                logits = self.model(torch.from_numpy(normalize_landmarks(lm))).numpy()
            z = logits / self.temperature
        else:
            p = self.model.predict_proba(landmark_features_batch(lm, use_z=False))
            z = np.log(np.clip(p, 1e-12, 1)) / self.temperature
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return (e / e.sum(1, keepdims=True)).astype(np.float32)


class HandTracker:
    """MediaPipe Tasks HandLandmarker (the maintained successor of mp.solutions.hands)."""

    def __init__(self, model_path: str = "models/hand_landmarker.task", max_hands: int = 1,
                 min_conf: float = 0.5, video: bool = False):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        if not os.path.exists(model_path):
            import urllib.request
            os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
            urllib.request.urlretrieve(HAND_MODEL_URL, model_path)
        self._mp = mp
        self.video = video
        opts = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO if video else vision.RunningMode.IMAGE,
            num_hands=max_hands, min_hand_detection_confidence=min_conf,
            min_hand_presence_confidence=min_conf, min_tracking_confidence=0.5)
        self.landmarker = vision.HandLandmarker.create_from_options(opts)
        self._ts = 0

    def detect(self, bgr: np.ndarray):
        """-> list of (landmarks (21,3) normalised, handedness str, score)."""
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        img = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        if self.video:
            self._ts += 33
            res = self.landmarker.detect_for_video(img, self._ts)
        else:
            res = self.landmarker.detect(img)
        out = []
        for hand, handed in zip(res.hand_landmarks, res.handedness):
            lm = np.array([[p.x, p.y, p.z] for p in hand], np.float32)
            out.append((lm, handed[0].category_name, float(handed[0].score)))
        return out

    def landmarks(self, bgr):
        hands = self.detect(bgr)
        return (hands[0][0], hands[0][1]) if hands else (None, None)

    def close(self):
        self.landmarker.close()


def draw_landmarks(bgr, lm, color=(0, 255, 0)):
    import cv2
    from .features import HAND_EDGES
    h, w = bgr.shape[:2]
    pts = [(int(x * w), int(y * h)) for x, y, *_ in lm]
    for i, j in HAND_EDGES:
        cv2.line(bgr, pts[i], pts[j], color, 2)
    for p in pts:
        cv2.circle(bgr, p, 3, (0, 0, 255), -1)
    return bgr


class GestureRecognizer:
    """Camera frame -> stable gesture event (confidence threshold + temporal smoothing)."""

    def __init__(self, model_path: str = "models/gesture_transformer.pt", threshold: float = 0.7,
                 smoothing: int = 5, tracker: HandTracker | None = None,
                 hand_model: str = "models/hand_landmarker.task", video: bool = False):
        self.predictor = GesturePredictor(model_path)
        self.labels = self.predictor.labels
        self.threshold = threshold
        self.history = deque(maxlen=max(1, smoothing))
        # video=True: MediaPipe tracks the hand between frames (steadier, faster) for a live camera
        self.tracker = tracker or HandTracker(hand_model, video=video)

    def classify_landmarks(self, lm: np.ndarray):
        probs = self.predictor.predict_proba(lm)[0]
        self.history.append(probs)
        avg = np.mean(self.history, 0)               # moving average over the last k frames
        i = int(np.argmax(avg))
        g = self.labels[i]
        return {"gesture": g, "confidence": float(avg[i]), "intent": intent_of(g),
                "phrase": phrase_of(g), "accepted": bool(avg[i] >= self.threshold)}

    def predict(self, bgr: np.ndarray, include_uncertain: bool = False):
        """Stable gesture or None. With include_uncertain=True a below-threshold best guess is returned too
        (its "accepted" flag is False), so a live display can show "hold still" instead of flickering."""
        lm, handed = self.tracker.landmarks(bgr)
        if lm is None:
            self.history.clear()
            return None
        out = self.classify_landmarks(lm)
        out.update({"landmarks": lm, "handedness": handed})
        return out if (out["accepted"] or include_uncertain) else None
