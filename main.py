"""VoxWear real-time assistant: gesture, speech, environment and agent threads + TTS output.

    python main.py                                  # offline agent, best gesture model
    python main.py --llm ollama:qwen3:4b            # local LLM through Ollama
    python main.py --llm openai:gpt-4o-mini         # API LLM (OPENAI_API_KEY)

Keys in the video window:  Q = quit,  E = toggle environment detection,  N = toggle night mode.
Needs a webcam, a microphone and a display (for headless use see scripts/demo.py).
"""
import argparse
import os
import queue
import sys
import threading
import time

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from voxwear.agent import VoxWearAgent  # noqa: E402
from voxwear.gesture import GestureRecognizer, draw_landmarks, open_camera  # noqa: E402
from voxwear.nightvision import enhance_low_light, lighting_condition  # noqa: E402
from voxwear.pipeline import EventDebouncer  # noqa: E402


def speech_worker(inbox: queue.Queue, stop: threading.Event, model_size: str):
    from voxwear.speech import SpeechToText
    stt = SpeechToText(model_size)
    while not stop.is_set():
        text = stt.transcribe(stt.record(3.0))
        if text:
            inbox.put(("speech", text))


def agent_worker(inbox: queue.Queue, outbox: queue.Queue, agent: VoxWearAgent, stop: threading.Event):
    while not stop.is_set():
        try:
            kind, payload = inbox.get(timeout=0.5)
        except queue.Empty:
            continue
        try:
            reply = agent.respond(gesture=payload) if kind == "gesture" else agent.respond(speech=payload)
        except Exception as e:  # keep running on network / model errors
            reply = f"(agent error: {e})"
        label = payload["gesture"] if kind == "gesture" else payload
        print(f"[{time.strftime('%H:%M:%S')}] User ({kind}): {label}\n"
              f"[{time.strftime('%H:%M:%S')}] VoxWear: {reply}")
        if kind == "gesture" and reply:
            outbox.put(reply)                     # gestures are spoken; speech is displayed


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/gesture_transformer.pt")
    ap.add_argument("--llm", default="offline")
    ap.add_argument("--whisper", default="base.en")
    ap.add_argument("--yolo", default="models/yolo/yolo26n.pt")
    ap.add_argument("--threshold", type=float, default=0.7)
    ap.add_argument("--no-speech", action="store_true")
    ap.add_argument("--camera", default="0", help="device number or phone stream URL")
    args = ap.parse_args()

    stop = threading.Event()
    inbox, outbox = queue.Queue(maxsize=10), queue.Queue(maxsize=10)
    agent = VoxWearAgent(args.llm)
    recognizer = GestureRecognizer(args.model, threshold=args.threshold)
    latest, env_on = {"frame": None}, {"on": False}

    threads = [threading.Thread(target=agent_worker, args=(inbox, outbox, agent, stop), daemon=True),
               threading.Thread(target=tts_worker, args=(outbox, stop), daemon=True),
               threading.Thread(target=env_worker, args=(agent, latest, stop, env_on, args.yolo), daemon=True)]
    if not args.no_speech:
        threads.append(threading.Thread(target=speech_worker, args=(inbox, stop, args.whisper), daemon=True))
    for t in threads:
        t.start()

    debounce, night = EventDebouncer(2.0), "auto"
    cap = open_camera(args.camera)
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dark = lighting_condition(frame) == "dark"
        proc = enhance_low_light(frame) if (night == "on" or (night == "auto" and dark)) else frame
        latest["frame"] = proc
        g = recognizer.predict(proc)
        status = "No gesture"
        if g:
            draw_landmarks(frame, g["landmarks"])
            status = f"{g['gesture'].upper()} {g['confidence']:.0%} ({g['intent']})"
            if debounce(g["gesture"], time.time()) and not inbox.full():
                inbox.put(("gesture", {k: v for k, v in g.items() if k != "landmarks"}))
        cv2.putText(frame, status, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        cv2.putText(frame, f"Env: {'ON' if env_on['on'] else 'OFF'}  Night: {night}  State: {agent.state}",
                    (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.imshow("VoxWear", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("e"):
            env_on["on"] = not env_on["on"]
        if key == ord("n"):
            night = {"auto": "on", "on": "off", "off": "auto"}[night]

    stop.set()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
