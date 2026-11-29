"""Extract hand landmarks from recorded clips with MediaPipe Hand Landmarker.

    visionbeat-ml extract --videos datasets/raw --out datasets/landmarks --model hand_landmarker.task

Each video must have a sidecar JSON with the same name (written by the VisionBeat recorder
app), e.g. WATER__s012__0007.mp4 + WATER__s012__0007.json, containing at least
clip_id, label, signer_id and camera ("rgb" or "ir").

The raw video is kept so landmarks can be re-extracted later with a better hand model
(for example an IR-trained one) without recording again.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from .clips import save_clip
from .features import assign_slots

log = logging.getLogger(__name__)
VIDEO_EXTS = (".mp4", ".mov", ".mkv", ".avi")
MAX_SIDE = 640   # the glasses pipeline runs at about 640 px; match it


def _landmarker(model_path: Path):
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision

    opts = vision.HandLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=0.5, min_hand_presence_confidence=0.5, min_tracking_confidence=0.5)
    return vision.HandLandmarker.create_from_options(opts)


def extract_video(video: Path, meta: dict, model_path: Path, enhance_ir: bool = True):
    import cv2
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or float(meta.get("fps", 30))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    is_ir = meta.get("camera") == "ir"
    lms, presents, ts = [], [], []
    aspect = 1.0
    with _landmarker(model_path) as lm:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            h, w = frame.shape[:2]
            scale = MAX_SIDE / max(h, w)
            if scale < 1:
                frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
            h, w = frame.shape[:2]
            aspect = w / h
            if is_ir:
                g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                if enhance_ir:
                    g = clahe.apply(g)
                rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
            else:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pos_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            t_ms = int(pos_ms) if pos_ms and pos_ms > 0 else int(i * 1000 / fps)
            if ts and t_ms <= ts[-1] * 1000:
                t_ms = int(ts[-1] * 1000) + 1
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)), t_ms)
            hands = [np.array([[p.x, p.y, p.z] for p in h_]) for h_ in res.hand_landmarks]
            labels = [hd[0].category_name for hd in res.handedness]
            slots, present = assign_slots(hands, labels)
            lms.append(slots)
            presents.append(present)
            ts.append(t_ms / 1000.0)
            i += 1
    cap.release()
    t0 = ts[0] if ts else 0.0
    return (np.array(lms, np.float32).reshape(-1, 2, 21, 3), np.array(presents, bool).reshape(-1, 2),
            np.array(ts) - t0, aspect)


def extract_folder(videos: Path, out: Path, model_path: Path, overwrite: bool = False) -> dict:
    done = skipped = failed = 0
    for video in sorted(p for p in videos.rglob("*") if p.suffix.lower() in VIDEO_EXTS):
        sidecar = video.with_suffix(".json")
        target = out / video.relative_to(videos).with_suffix(".npz")
        if target.exists() and not overwrite:
            skipped += 1
            continue
        if not sidecar.exists():
            log.warning("no sidecar JSON for %s, skipping", video)
            failed += 1
            continue
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        try:
            landmarks, present, ts, aspect = extract_video(video, meta, model_path)
            save_clip(target, landmarks, present, ts, aspect, meta)
            rate = present.any(axis=1).mean() if len(present) else 0.0
            log.info("%s: %d frames, hands in %.0f%%", video.name, len(ts), 100 * rate)
            done += 1
        except Exception as e:  # keep going on bad files
            log.error("failed on %s: %s", video, e)
            failed += 1
    return {"extracted": done, "skipped": skipped, "failed": failed}
