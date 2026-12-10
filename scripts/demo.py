"""VoxWear inference demo (runs headless, no camera / microphone needed).

    # one image -> gesture -> sentence (+ annotated image)
    python scripts/demo.py --image data/raw/hagrid/images/grip/<id>.jpg
    # a scripted two-way conversation on REAL data: HaGRID photos (gestures),
    # LibriSpeech audio (speech from a nearby person) and a COCO photo (scene)
    python scripts/demo.py --conversation

Writes results/demo/ (transcript + annotated frames).
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def default_model():
    s = "results/gesture/summary.json"
    best = json.load(open(s))["best_by_val"] if os.path.exists(s) else "transformer"
    return f"models/gesture_{best}.pt" if best in ("mlp", "gcn", "transformer") else f"models/gesture_{best}.joblib"


def annotate(img, out, path):
    import cv2
    from voxwear.gesture import draw_landmarks
    vis = img.copy()
    if out.get("landmarks") is not None:
        draw_landmarks(vis, out["landmarks"])
    txt = f"{out['gesture']} {out['confidence']:.0%}" if out.get("gesture") else "no hand"
    cv2.putText(vis, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
    cv2.imwrite(path, vis)


def hand_crop(img_path, manifest):
    import cv2
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from eval_images import crop_box
    img = cv2.imread(img_path)
    k = os.path.splitext(os.path.basename(img_path))[0]
    if k in manifest:                       # crop the hand that carries the photo's gesture label
        m = manifest[k]                     # (HaGRID photos also label the other hand as no_gesture)
        i = m["labels"].index(m["class"]) if m["class"] in m["labels"] else 0
        img, _ = crop_box(img, m["bboxes"][i])
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image")
    ap.add_argument("--conversation", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--whisper", default="base.en")
    ap.add_argument("--llm", default="offline")
    ap.add_argument("--out", default="results/demo")
    a = ap.parse_args()
    import cv2
    from voxwear.agent import VoxWearAgent
    from voxwear.pipeline import VoxWearPipeline
    os.makedirs(a.out, exist_ok=True)
    model = a.model or default_model()
    agent = VoxWearAgent(a.llm)
    pipe = VoxWearPipeline(model, agent=agent, smoothing=1)
    man_path = "data/raw/hagrid/images/manifest.json"
    manifest = json.load(open(man_path)) if os.path.exists(man_path) else {}

    if a.image:
        img = hand_crop(a.image, manifest)
        o = pipe.process_frame(img)
        annotate(img, o, os.path.join(a.out, "demo_image.jpg"))
        print(json.dumps({k: v for k, v in o.items() if k != "landmarks"}, indent=2, default=float))
        return

    if not a.conversation:
        ap.print_help()
        return
    # ------------------------------------------------------------------ scripted conversation
    from voxwear.environment import EnvironmentDetector
    log = []

    def say(who, text):
        line = f"{who:>22}: {text}"
        print(line, flush=True)
        log.append(line)

    scene_imgs = sorted(glob.glob("data/raw/coco128/images/train2017/*.jpg"))
    env = EnvironmentDetector()
    # pick a real scene photo that contains a bottle or cup
    scene = None
    for p in scene_imgs:
        d = env.describe(cv2.imread(p))
        if "bottle" in d or "cup" in d:
            scene = (p, d)
            break
    if scene:
        agent.update_environment(scene[1])
        say("[YOLO26n scene]", f"{scene[1]}  ({os.path.basename(scene[0])})")

    def gesture_from(cls):
        files = sorted(glob.glob(f"data/raw/hagrid/images/{cls}/*.jpg"))
        for f in files:
            img = hand_crop(f, manifest)
            o = pipe.process_frame(img)
            if o.get("gesture"):
                annotate(img, o, os.path.join(a.out, f"frame_{cls}.jpg"))
                return o, f
        return None, None

    from voxwear.speech import SpeechToText
    import soundfile as sf
    stt = SpeechToText(a.whisper)
    flacs = sorted(glob.glob("data/raw/librispeech/LibriSpeech/test-clean/*/*/*.flac"))

    script = [("gesture", "palm"), ("speech", 0), ("gesture", "like"), ("gesture", "grip"),
              ("gesture", "fist"), ("gesture", "fist"), ("gesture", "hand_heart")]
    for kind, what in script:
        if kind == "gesture":
            o, f = gesture_from(what)
            if o is None:
                say("[camera]", f"no {what} image available")
                continue
            say("[camera -> gesture]", f"{o['gesture']} ({o['confidence']:.0%}, intent {o['intent']}, "
                f"{'accepted' if o['accepted'] else 'below 0.7 threshold'}) from {os.path.basename(f)} "
                f"[{o['timing']['hand_landmarks_ms']:.0f} ms MediaPipe + {o['timing']['classify_ms']:.1f} ms classifier]")
            if o["accepted"]:
                say("VoxWear speaks", o["reply"] or "(stays silent: no communicative intent)")
        else:
            if not flacs:
                continue
            audio, _ = sf.read(flacs[what], dtype="float32")
            audio = audio[: 16000 * 6]
            text = stt.transcribe(audio)
            say("[mic -> Whisper]", text or "(silence)")
            if text:
                say("VoxWear display", agent.respond(speech=text))
    with open(os.path.join(a.out, "conversation.txt"), "w") as f:
        f.write("VoxWear scripted conversation on real data (HaGRID photos, LibriSpeech audio, COCO scene)\n")
        f.write(f"gesture model: {model} | agent: {a.llm} | whisper: {a.whisper}\n\n")
        f.write("\n".join(log) + "\n")


if __name__ == "__main__":
    main()
