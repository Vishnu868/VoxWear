"""VoxWear-FPV dataset recorder.

For each captured frame it saves: the RGB image, a night-vision (negative) image,
the 21 MediaPipe landmarks, and metadata.
Each run is one recording *session* of one person and one gesture (used for session-disjoint splits by
train_gesture.py --data custom and person-level results by eval_fpv.py).
SPACE = capture, A = auto-capture (every 0.5 s), Q = quit.

    python scripts/collect_dataset.py --person p01 --gesture palm --camera 0
    python scripts/collect_dataset.py --person p01 --gesture palm --camera http://192.168.1.5:8080/video

Use HaGRID gesture names (palm, like, dislike, fist, grip, ok, stop, call, ...) so the trained model can be
scored directly by scripts/eval_fpv.py. Every capture attempt is logged in sessions.csv, including attempts
where MediaPipe found no hand, so the hand-detection rate of your camera position is measured too.
"""
import argparse
import csv
import json
import os
import time
from datetime import datetime

import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from voxwear.gesture import HandTracker, draw_landmarks, open_camera  # noqa: E402
from voxwear.nightvision import lighting_condition, night_vision  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gesture", required=True)
    ap.add_argument("--samples", type=int, default=200)
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--person", default="p01", help="short id of the person recording (no names)")
    ap.add_argument("--camera", default="0", help="device number or phone stream URL")
    args = ap.parse_args()

    for sub in ("normal", "negative"):
        os.makedirs(os.path.join(args.out, sub, args.gesture), exist_ok=True)
    meta_path = os.path.join(args.out, "metadata.csv")
    new_file = not os.path.exists(meta_path)
    meta = open(meta_path, "a", newline="")
    writer = csv.writer(meta)
    if new_file:
        writer.writerow(["file", "gesture", "session", "timestamp", "lighting", "handedness", "landmarks", "person"])

    cap = open_camera(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    tracker = HandTracker()
    session = f"{args.person}_{args.gesture}_{datetime.now():%Y%m%d_%H%M%S}"
    saved, auto, last, failed = 0, False, 0.0, 0

    while saved < args.samples:
        ok, frame = cap.read()
        if not ok:
            break
        lm, handed = tracker.landmarks(frame)
        view = frame.copy()
        if lm is not None:
            draw_landmarks(view, lm)
        cv2.putText(view, f"{args.gesture} {saved}/{args.samples} {'AUTO' if auto else ''}",
                    (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
        cv2.imshow("VoxWear FPV recorder", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("a"):
            auto = not auto
        if key == ord(" ") or (auto and time.time() - last > 0.5):
            if lm is None:
                failed += 1
                last = time.time()                # count one failed attempt per 0.5 s, not per frame
                continue
            name = f"{args.gesture}_{datetime.now():%Y%m%d_%H%M%S_%f}.jpg"
            cv2.imwrite(os.path.join(args.out, "normal", args.gesture, name), frame)
            cv2.imwrite(os.path.join(args.out, "negative", args.gesture, name), night_vision(frame))
            writer.writerow([name, args.gesture, session, datetime.now().isoformat(),
                             lighting_condition(frame), handed, json.dumps(lm.round(5).tolist()), args.person])
            saved, last = saved + 1, time.time()

    meta.close()
    sess_path = os.path.join(args.out, "sessions.csv")
    new_sess = not os.path.exists(sess_path)
    with open(sess_path, "a", newline="") as fh:
        w = csv.writer(fh)
        if new_sess:
            w.writerow(["session", "person", "gesture", "saved", "no_hand_attempts"])
        w.writerow([session, args.person, args.gesture, saved, failed])
    tracker.close()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} samples for '{args.gesture}' ({failed} failed detections)")


if __name__ == "__main__":
    main()
