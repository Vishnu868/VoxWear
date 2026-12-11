"""VoxWear real-time assistant: gesture, speech, environment and agent threads + TTS output.

    python main.py                                  # offline agent, best gesture model
    python main.py --llm ollama:qwen3:4b            # local LLM through Ollama
    python main.py --llm openai:gpt-4o-mini         # API LLM (OPENAI_API_KEY)

Keys in the video window:  Q = quit,  E = toggle environment detection,  N = toggle night mode.
Needs a webcam, a microphone and a display (for headless use see scripts/demo.py).
"""
import argparse
import os

os.environ.setdefault("GLOG_minloglevel", "2")       # hide MediaPipe / LiteRT start-up chatter
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import queue
import sys
import threading
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from voxwear.agent import VoxWearAgent  # noqa: E402
from voxwear.gesture import GestureRecognizer, draw_landmarks, open_camera  # noqa: E402
from voxwear.intents import phrase_of  # noqa: E402
from voxwear.nightvision import enhance_low_light, lighting_condition  # noqa: E402
from voxwear.pipeline import EventDebouncer  # noqa: E402

CHEAT_SHEET = [                                   # clear one-handed gestures to try first
    ("palm", "open hand, fingers spread, palm to camera"), ("like", "thumbs up"), ("dislike", "thumbs down"),
    ("ok", "thumb + index circle, other fingers up"), ("stop", "flat hand, fingers together, palm to camera"),
    ("fist", "closed fist"), ("grip", "hand curled as if holding a bottle"), ("call", "thumb + little finger out"),
    ("point", "index finger pointing"), ("little_finger", "only the little finger up"),
    ("rock", "index + little finger up")]


def speech_worker(inbox: queue.Queue, stop: threading.Event, model_size: str):
    from voxwear.speech import SpeechToText
    stt = SpeechToText(model_size)
    while not stop.is_set():
        text = stt.transcribe(stt.record(3.0))
        if text:
            inbox.put(("speech", text))


def agent_worker(inbox: queue.Queue, outbox: queue.Queue, agent: VoxWearAgent, stop: threading.Event,
                 shown: dict):
    while not stop.is_set():
        try:
            kind, payload = inbox.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            reply = agent.respond(gesture=payload) if kind == "gesture" else agent.respond(speech=payload)
        except Exception as e:  # keep running on network / model errors
            reply = f"(agent error: {e})"
        now = time.strftime('%H:%M:%S')
        if kind == "gesture":
            print(f"[{now}] You signed: {payload['gesture'].upper():14s} -> VoxWear says: \"{reply or '(nothing)'}\"",
                  flush=True)
            if reply:
                shown["said"] = (reply, time.time())
                outbox.put(reply)                 # gestures are spoken; speech is displayed
        else:
            print(f"[{now}] Heard: \"{payload}\"  ->  shown to wearer: {reply}", flush=True)
            shown["heard"] = (payload, time.time())


def tts_worker(outbox: queue.Queue, stop: threading.Event):
    from voxwear.speech import TextToSpeech
    tts = TextToSpeech()
    while not stop.is_set():
        try:
            tts.say(outbox.get(timeout=0.5))
        except queue.Empty:
            continue


def env_worker(agent: VoxWearAgent, latest: dict, stop: threading.Event, enabled: dict, weights: str):
    from voxwear.environment import EnvironmentDetector
    env = None
    while not stop.is_set():
        if enabled["on"] and latest.get("frame") is not None:
            env = env or EnvironmentDetector(weights)
            agent.update_environment(env.describe(latest["frame"]))
        time.sleep(5)                             # scene refresh every 5 s


def put_box(img, text, y, color, scale=0.7):
    """Readable text: dark box behind coloured text."""
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(img, (10, y - h - 8), (20 + w, y + base + 4), (0, 0, 0), -1)
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/gesture_transformer.pt")
    ap.add_argument("--llm", default="offline")
    ap.add_argument("--whisper", default="base.en")
    ap.add_argument("--yolo", default="models/yolo/yolo26n.pt")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--no-speech", action="store_true", help="do not listen to the microphone")
    ap.add_argument("--camera", default="0", help="device number or phone stream URL")
    ap.add_argument("--mirror", action="store_true", help="mirror the preview (laptop webcam facing you)")
    args = ap.parse_args()

    stop = threading.Event()
    inbox, outbox = queue.Queue(maxsize=10), queue.Queue(maxsize=10)
    agent = VoxWearAgent(args.llm)
    recognizer = GestureRecognizer(args.model, threshold=args.threshold, video=True)
    latest, env_on, shown = {"frame": None}, {"on": False}, {}

    threads = [threading.Thread(target=agent_worker, args=(inbox, outbox, agent, stop, shown), daemon=True),
               threading.Thread(target=tts_worker, args=(outbox, stop), daemon=True),
               threading.Thread(target=env_worker, args=(agent, latest, stop, env_on, args.yolo), daemon=True)]
    if not args.no_speech:
        threads.append(threading.Thread(target=speech_worker, args=(inbox, stop, args.whisper), daemon=True))
    for t in threads:
        t.start()

    print("\n=== VoxWear is running ===")
    print("Hold a gesture steady for about 1 second. VoxWear speaks once, then waits until you change gesture.")
    print("Keys in the video window: Q = quit, E = scene detection on/off, N = night mode (auto/on/off)\n")
    print("Gestures to try (all 34 are in docs/GESTURES.md):")
    for g, how in CHEAT_SHEET:
        print(f"  {g:14s} {how:46s} -> \"{phrase_of(g)}\"")
    print(flush=True)

    debounce, night = EventDebouncer(2.0), "auto"
    cap = open_camera(args.camera)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dark = lighting_condition(frame) == "dark"
        proc = enhance_low_light(frame) if (night == "on" or (night == "auto" and dark)) else frame
        latest["frame"] = proc
        g = recognizer.predict(proc, include_uncertain=True)
        if g:
            draw_landmarks(frame, g["landmarks"])
        view = cv2.flip(frame, 1) if args.mirror else frame
        if g is None:
            put_box(view, "Show your hand to the camera", 35, (200, 200, 200))
        elif not g["accepted"]:
            put_box(view, f"Hold still...  (looks like {g['gesture'].upper()} {g['confidence']:.0%})", 35,
                    (0, 165, 255))
        else:
            say = phrase_of(g["gesture"]) or "(no command)"
            put_box(view, f"{g['gesture'].upper()} {g['confidence']:.0%}  ->  {say}", 35, (0, 230, 0))
            if debounce(g["gesture"], time.time()) and not inbox.full():
                inbox.put(("gesture", {k: v for k, v in g.items() if k != "landmarks"}))
        put_box(view, f"Scene: {'ON' if env_on['on'] else 'OFF'}   Night: {night}   Agent: {agent.state}", 70,
                (255, 255, 255), 0.55)
        H = view.shape[0]
        if "said" in shown and time.time() - shown["said"][1] < 5:
            put_box(view, f'VoxWear says: "{shown["said"][0]}"', H - 50, (0, 255, 255))
        if "heard" in shown and time.time() - shown["heard"][1] < 6:
            put_box(view, f'Heard: "{shown["heard"][0][:70]}"', H - 15, (255, 200, 0), 0.6)
        cv2.imshow("VoxWear", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("e"):
            env_on["on"] = not env_on["on"]
        if key == ord("n"):
            night = {"auto": "on", "on": "off", "off": "auto"}[night]

    stop.set()
    recognizer.tracker.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
