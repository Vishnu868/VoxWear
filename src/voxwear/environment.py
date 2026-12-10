"""Environment awareness: Ultralytics YOLO object detection -> spoken scene description.

The default detector is YOLO26n (Ultralytics, 2026: NMS-free end-to-end head), picked
after benchmarking YOLOv8n / YOLO11n / YOLO26n on CPU (see results/vision/).
"""
from collections import Counter

DEFAULT_WEIGHTS = "models/yolo/yolo26n.pt"
PLURALS = {"person": "people", "knife": "knives", "mouse": "mice", "sheep": "sheep", "skis": "skis",
           "scissors": "scissors", "bus": "buses", "couch": "couches", "wine glass": "wine glasses",
           "sandwich": "sandwiches", "toothbrush": "toothbrushes", "bench": "benches"}


def describe_detections(names, centers_x, width) -> str:
    """Turn detected class names + box centres into a short spatial sentence."""
    if not names:
        return "I don't see any notable objects."
    counts = Counter(names)
    parts = []
    for name, n in counts.most_common(6):
        cx = next(c for nm, c in zip(names, centers_x) if nm == name)
        side = "on your left" if cx < width / 3 else ("on your right" if cx > 2 * width / 3 else "ahead")
        if n > 1:
            parts.append(f"{n} {PLURALS.get(name, name + 's')} {side}")
        else:
            parts.append(f"{'an' if name[0] in 'aeiou' else 'a'} {name} {side}")
    return "I see " + ", ".join(parts) + "."


class EnvironmentDetector:
    def __init__(self, weights: str = DEFAULT_WEIGHTS, conf: float = 0.4, imgsz: int = 640):
        import os
        from ultralytics import YOLO
        from ultralytics.utils.downloads import attempt_download_asset
        if not os.path.exists(weights):
            os.makedirs(os.path.dirname(weights) or ".", exist_ok=True)
            attempt_download_asset(weights)
        self.model = YOLO(weights)
        self.conf, self.imgsz = conf, imgsz
        self.last_objects: list[dict] = []

    def detect(self, bgr):
        res = self.model(bgr, conf=self.conf, imgsz=self.imgsz, verbose=False)[0]
        objs = []
        for box, c, p in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist(), res.boxes.conf.tolist()):
            objs.append({"name": res.names[int(c)], "conf": float(p), "box": box,
                         "cx": (box[0] + box[2]) / 2})
        self.last_objects = objs
        return objs

    def describe(self, bgr) -> str:
        objs = self.detect(bgr)
        return describe_detections([o["name"] for o in objs], [o["cx"] for o in objs], bgr.shape[1])
