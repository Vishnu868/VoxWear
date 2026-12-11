"""EgoNRG first-person gesture videos -> MediaPipe hand-landmark sequences (same landmark format as HaGRID).

EgoNRG (Regal et al., 2025, doi:10.18738/T8/DC4J0Q, CC0): head-mounted videos of 12 navigation gestures from
32 participants, 4 camera positions (LF, LL, RF, RR). File names carry every label we need, e.g.

    Indoor_NP_S_P0012_Advance_LF_20250325_192053.mp4
    <env>_<NP|P = no people / people>_<S|NS = sleeves / no sleeves>_<participant>_<gesture>_<view>_<date>_<time>.mp4
    (3 files are named NP009 instead of P009; their recording dates match participant 9, so N?P is accepted)

so the converter works whether or not the zip kept the data/videos/<env>/<people>/<cover>/<gesture>/ folders.

    python scripts/preprocess_egonrg.py --videos data/raw/egonrg --out data/processed/egonrg_landmarks.npz

Each video is processed once and cached under data/interim/egonrg/ (re-running resumes). Each video gets its
own MediaPipe HandLandmarker in VIDEO (tracking) mode; up to 2 hands per frame are kept.

Output arrays (frames of all videos concatenated; video v owns rows offsets[v]:offsets[v+1]):
    lm (F, 2, 21, 3) image-normalised x, y, z of up to 2 hands   valid (F, 2) hand present
    handed (F, 2) 0 = Left, 1 = Right, -1 = none                   score (F, 2) handedness score
    offsets (V+1,)  label (V,) gesture index   classes (12,)  participant (V,)  env (V,)  people (V,)
    cover (V,)  view (V,)  fps (V,)  n_frames (V,)  video_file (V,)
"""
import argparse
import glob
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

CLASSES = ["Advance", "Approve", "Attention", "Deictic", "FollowMe", "GoLeft", "GoRight", "Halt", "MoveForward",
           "MoveInReverse", "Rally", "Stop"]
NAME = re.compile(r"^(?P<env>Indoor|Outdoor)_(?P<people>NP|P)_(?P<code>[A-Za-z0-9]+)_N?P(?P<pid>\d+)_"
                  r"(?P<gesture>[A-Za-z]+)_(?P<view>LF|LL|RF|RR)_(?P<stamp>\d{8}_\d{6})\.mp4$", re.I)
_model_path = None


def parse(path):
    m = NAME.match(os.path.basename(path))
    if not m or m["gesture"] not in CLASSES:
        return None
    parts = path.replace("\\", "/").split("/")
    cover = next((p for p in parts if p.lower() in ("covered", "uncovered")), m["code"])
    return {"env": m["env"], "people": m["people"].upper(), "participant": int(m["pid"]),
            "gesture": m["gesture"], "view": m["view"].upper(), "cover": cover, "file": os.path.basename(path)}


def _init(model):
    global _model_path
    _model_path = model                       # a fresh tracker is built per video (see process)


def process(path, cache_dir, max_side):
    import cv2
    out = os.path.join(cache_dir, os.path.basename(path).replace(".mp4", ".npz"))
    if os.path.exists(out):
        return out
    from voxwear.gesture import HandTracker
    # one tracker per video: VIDEO mode needs increasing timestamps and must not carry tracking state
    # from the previous clip into the first frames of the next one
    tracker = HandTracker(_model_path, max_hands=2, min_conf=0.4, video=True)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    lm, valid, handed, score = [], [], [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        if max(h, w) > max_side:
            s = max_side / max(h, w)
            frame = cv2.resize(frame, (int(w * s), int(h * s)))
        L = np.zeros((2, 21, 3), np.float32)
        V, H, S = np.zeros(2, bool), np.full(2, -1, np.int8), np.zeros(2, np.float32)
        for j, (pts, hd, sc) in enumerate(tracker.detect(frame)[:2]):
            L[j], V[j], H[j], S[j] = pts, True, 1 if hd == "Right" else 0, sc
        lm.append(L), valid.append(V), handed.append(H), score.append(S)
    cap.release()
    tracker.close()
    if not lm:                                    # unreadable video: store an empty sequence
        lm, valid, handed, score = [np.zeros((2, 21, 3), np.float32)], [np.zeros(2, bool)], \
                                   [np.full(2, -1, np.int8)], [np.zeros(2, np.float32)]
    tmp = out + ".tmp.npz"
    np.savez_compressed(tmp, lm=np.stack(lm), valid=np.stack(valid), handed=np.stack(handed),
                        score=np.stack(score), fps=fps)
    os.replace(tmp, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default="data/raw/egonrg")
    ap.add_argument("--views", nargs="*", default=None, help="keep only these camera views, e.g. LF RF")
    ap.add_argument("--cache", default="data/interim/egonrg")
    ap.add_argument("--out", default="data/processed/egonrg_landmarks.npz")
    ap.add_argument("--model", default="models/hand_landmarker.task")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--max-side", type=int, default=640)
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.videos, "**", "*.mp4"), recursive=True))
    metas = [(f, parse(f)) for f in files]
    skipped = [f for f, m in metas if m is None]
    metas = [(f, m) for f, m in metas if m and (not a.views or m["view"] in a.views)]
    print(f"{len(files)} mp4 files, {len(metas)} used, {len(skipped)} with unrecognised names", flush=True)
    if not metas:
        sys.exit("no EgoNRG videos found under " + a.videos)
    os.makedirs(a.cache, exist_ok=True)

    done = 0
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.model,)) as ex:
        futs = {ex.submit(process, f, a.cache, a.max_side): f for f, _ in metas}
        for fu in as_completed(futs):
            fu.result(timeout=600)                # a stuck video raises instead of hanging forever
            done += 1
            if done % 25 == 0 or done == len(metas):
                print(f"  {done}/{len(metas)} videos", flush=True)

    cols = {k: [] for k in ["lm", "valid", "handed", "score"]}
    offsets, info = [0], {k: [] for k in ["label", "participant", "env", "people", "cover", "view", "fps",
                                          "n_frames", "video_file"]}
    for f, m in metas:
        z = np.load(os.path.join(a.cache, os.path.basename(f).replace(".mp4", ".npz")))
        for k in cols:
            cols[k].append(z[k])
        offsets.append(offsets[-1] + len(z["lm"]))
        info["label"].append(CLASSES.index(m["gesture"]))
        for k in ["participant", "env", "people", "cover", "view"]:
            info[k].append(m[k])
        info["video_file"].append(m["file"])
        info["fps"].append(float(z["fps"]))
        info["n_frames"].append(len(z["lm"]))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    np.savez_compressed(a.out, **{k: np.concatenate(v) for k, v in cols.items()}, offsets=np.array(offsets),
                        classes=np.array(CLASSES), **{k: np.array(v) for k, v in info.items()})
    valid = np.concatenate(cols["valid"]).any(1)
    stats = {"videos": len(metas), "participants": len(set(info["participant"])), "frames": int(offsets[-1]),
             "frames_with_hand": float(valid.mean()), "views": sorted(set(info["view"])),
             "per_class": {c: info["label"].count(i) for i, c in enumerate(CLASSES)}}
    print(json.dumps(stats, indent=1))
    json.dump(stats, open(a.out.replace(".npz", "_stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
