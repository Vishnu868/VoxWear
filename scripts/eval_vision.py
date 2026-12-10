"""Environment-awareness detector benchmark: YOLOv8n (original VoxWear) vs YOLO11n vs YOLO26n.

    python scripts/eval_vision.py --models yolov8n yolo11n yolo26n yolo26s

Data: Ultralytics *coco128* (128 real COCO images, 80 classes).  NOTE: these images come
from COCO train2017, which the released weights were trained on, so absolute mAP is
optimistic; the benchmark is used to *compare* detector generations and to measure CPU
latency, not to claim generalisation.  (COCO val2017 is not reachable from this machine;
the official val2017 mAP published by Ultralytics is quoted alongside in the report.)
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

COCO_NAMES = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["yolov8n", "yolo11n", "yolo26n", "yolo26s"])
    ap.add_argument("--data-root", default="data/raw/coco128")
    ap.add_argument("--weights-dir", default="models/yolo")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="results/vision")
    a = ap.parse_args()

    import cv2
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.weights_dir, exist_ok=True)

    from ultralytics.utils.downloads import attempt_download_asset
    attempt_download_asset(os.path.join(a.weights_dir, "yolo26n.pt"))
    names = YOLO(os.path.join(a.weights_dir, "yolo26n.pt")).names
    root = os.path.abspath(a.data_root)
    yaml_path = os.path.join(a.out, "coco128_local.yaml")
    with open(yaml_path, "w") as f:
        f.write(f"path: {root}\ntrain: images/train2017\nval: images/train2017\nnames:\n")
        for k, v in names.items():
            f.write(f"  {k}: {v}\n")

    imgs = sorted(os.listdir(os.path.join(root, "images", "train2017")))[:32]
    frames = [cv2.imread(os.path.join(root, "images", "train2017", p)) for p in imgs]
    results = {"_data": {"dataset": "coco128 (128 real COCO train2017 images; optimistic for COCO-trained weights)",
                         "latency_images": len(frames), "threads": a.threads}}
    for m in a.models:
        w = os.path.join(a.weights_dir, f"{m}.pt")
        attempt_download_asset(w)
        model = YOLO(w)
        r = model.val(data=yaml_path, imgsz=640, batch=8, device="cpu", plots=False, verbose=False,
                      project=os.path.abspath("runs/vision_val"), name=m, exist_ok=True)
        model(frames[0], verbose=False)                      # warm-up
        lat = []
        for fr in frames:                                     # end-to-end single-frame latency
            t0 = time.perf_counter()
            model(fr, imgsz=640, verbose=False)
            lat.append((time.perf_counter() - t0) * 1e3)
        n_params = sum(p.numel() for p in model.model.parameters())
        results[m] = {"mAP50": float(r.box.map50), "mAP50_95": float(r.box.map),
                      "precision": float(r.box.mp), "recall": float(r.box.mr),
                      "latency_ms_median": float(np.median(lat)), "latency_ms_p95": float(np.percentile(lat, 95)),
                      "params_M": n_params / 1e6,
                      "weights_mb": os.path.getsize(w) / 2 ** 20 if os.path.exists(w) else None}
        print(m, json.dumps(results[m]), flush=True)
        json.dump(results, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)

    # scene-description examples with the default detector
    from voxwear.environment import EnvironmentDetector
    det = EnvironmentDetector(os.path.join(a.weights_dir, "yolo26n.pt"))
    with open(os.path.join(a.out, "scene_descriptions.txt"), "w") as f:
        for p, fr in list(zip(imgs, frames))[:10]:
            f.write(f"{p}: {det.describe(fr)}\n")
    print(open(os.path.join(a.out, "scene_descriptions.txt")).read())


if __name__ == "__main__":
    main()
