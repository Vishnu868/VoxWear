"""Simulated on-device benchmark of the VoxWear runtime (CPU only, single thread where possible).

    python scripts/benchmark_ondevice.py

Measures
  * per-model gesture-classifier latency (batch = 1, 1 thread), size, parameters
  * ONNX export + static INT8 quantisation (calibrated on validation users) of the neural models (size, latency, accuracy)
  * MediaPipe HandLandmarker latency on real HaGRID crops
  * offline agent latency
  * full frame -> sentence pipeline latency / FPS, and the end-to-end latency budget
    (gesture -> speech, speech -> text) combining results/speech and results/vision
Writes results/ondevice/metrics.json and fig_latency.png.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))


def timeit(fn, n=200, warm=20):
    for _ in range(warm):
        fn()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return float(np.median(ts)), float(np.percentile(ts, 95))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models-dir", default="models")
    ap.add_argument("--images", default="data/raw/hagrid/images")
    ap.add_argument("--eval-n", type=int, default=20000)
    ap.add_argument("--out", default="results/ondevice")
    a = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    os.environ["OMP_NUM_THREADS"] = "1"
    from voxwear.data import load_hagrid
    from voxwear.features import normalize_landmarks
    from voxwear.gesture import GesturePredictor
    os.makedirs(a.out, exist_ok=True)
    res = {"_env": {"threads": 1, "cpu": os.cpu_count(), "torch": torch.__version__}}

    te = load_hagrid(split="test", per_class=max(1, a.eval_n // 34), seed=1)
    one = te.lm[:1]

    # ---------------------------------------------------------------- classifiers
    res["classifiers"] = {}
    for f in sorted(glob.glob(os.path.join(a.models_dir, "gesture_*.joblib")) +
                    glob.glob(os.path.join(a.models_dir, "gesture_*.pt"))):
        name = os.path.basename(f).replace("gesture_", "").rsplit(".", 1)[0]
        if "_" in name and name not in ("random_forest",):
            continue                              # skip tagged experiment models
        if name == "majority":
            continue
        p = GesturePredictor(f, threads=1)
        if p.kind == "tree" and hasattr(p.model, "set_params"):
            try:
                p.model.set_params(n_jobs=1)
            except Exception:
                pass
        med, p95 = timeit(lambda: p.predict_proba(one))
        acc = float((p.predict_proba(te.lm).argmax(1) == te.y).mean())
        res["classifiers"][name] = {"latency_ms": med, "latency_p95_ms": p95,
                                    "size_mb": os.path.getsize(f) / 2 ** 20, "accuracy_subset": acc}
        print(name, res["classifiers"][name], flush=True)

    # ---------------------------------------------------------------- ONNX + INT8
    import onnxruntime as ort
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    # Static INT8 (QDQ) calibrated on validation hands. Dynamic INT8 was tried first and lost 5-9 pp
    # (activation ranges of the landmark inputs are badly served by on-the-fly per-batch scales).
    xv = normalize_landmarks(load_hagrid(split="val", per_class=30, seed=2).lm)

    class Calib(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"landmarks": xv[i:i + 64]} for i in range(0, len(xv), 64)])

        def get_next(self):
            return next(self.it, None)
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    res["onnx"] = {}
    xs = normalize_landmarks(te.lm)
    for name in ["transformer", "gcn", "mlp"]:
        f = os.path.join(a.models_dir, f"gesture_{name}.pt")
        if not os.path.exists(f):
            continue
        p = GesturePredictor(f, calibrated=False, threads=1)
        onnx_path = os.path.join(a.models_dir, f"gesture_{name}.onnx")
        torch.onnx.export(p.model, torch.from_numpy(xs[:2]), onnx_path, input_names=["landmarks"],
                          output_names=["logits"], dynamic_axes={"landmarks": {0: "batch"}, "logits": {0: "batch"}},
                          opset_version=17, dynamo=False)
        q_path = onnx_path.replace(".onnx", ".int8.onnx")
        quantize_static(onnx_path, q_path, Calib(), quant_format=QuantFormat.QDQ, per_channel=True,
                        weight_type=QuantType.QInt8, activation_type=QuantType.QInt8)
        for tag, path in [("fp32", onnx_path), ("int8", q_path)]:
            s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
            med, p95 = timeit(lambda: s.run(None, {"landmarks": xs[:1]}))
            logits = np.concatenate([s.run(None, {"landmarks": xs[i:i + 4096]})[0] for i in range(0, len(xs), 4096)])
            acc = float((logits.argmax(1) == te.y).mean())
            res["onnx"][f"{name}_{tag}"] = {"latency_ms": med, "latency_p95_ms": p95,
                                            "size_mb": os.path.getsize(path) / 2 ** 20, "accuracy_subset": acc}
            print(name, tag, res["onnx"][f"{name}_{tag}"], flush=True)

    # ---------------------------------------------------------------- MediaPipe + pipeline
    import cv2
    from voxwear.agent import VoxWearAgent
    from voxwear.gesture import HandTracker
    from voxwear.pipeline import VoxWearPipeline
    man = json.load(open(os.path.join(a.images, "manifest.json")))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from eval_images import crop_box
    crops = []
    for k, m in list(sorted(man.items()))[:60]:
        img = cv2.imread(os.path.join(a.images, m["path"]))
        c, _ = crop_box(img, m["bboxes"][0])
        crops.append(cv2.resize(c, (480, 480)))
    tracker = HandTracker(os.path.join(a.models_dir, "hand_landmarker.task"))
    lat = []
    for c in crops:
        t0 = time.perf_counter()
        tracker.detect(c)
        lat.append((time.perf_counter() - t0) * 1e3)
    res["mediapipe_hand_landmarker"] = {"latency_ms": float(np.median(lat[5:])),
                                        "latency_p95_ms": float(np.percentile(lat[5:], 95)), "input": "480x480 crop",
                                        "model_mb": os.path.getsize(os.path.join(a.models_dir, "hand_landmarker.task")) / 2 ** 20}
    ag = VoxWearAgent("offline")
    ag.update_environment("I see a bottle on your right, a person ahead.")
    g = {"gesture": "grip", "intent": "drink_request", "confidence": 0.93, "phrase": "I would like some water."}
    res["agent_offline_ms"] = timeit(lambda: ag.respond(gesture=g), n=500)[0]

    summ = json.load(open("results/gesture/summary.json")) if os.path.exists("results/gesture/summary.json") else {}
    best = summ.get("best_by_val", "transformer")
    pipe = VoxWearPipeline(os.path.join(a.models_dir, f"gesture_{best}.pt" if best in ("mlp", "gcn", "transformer")
                                        else f"gesture_{best}.joblib"), tracker=tracker, smoothing=1)
    tot = []
    for c in crops:
        o = pipe.process_frame(c)
        tot.append(sum(v for k, v in o["timing"].items() if k.endswith("_ms") and k != "total_ms"))
    res["pipeline_frame"] = {"model": best, "latency_ms": float(np.median(tot[5:])),
                             "fps": float(1000 / np.median(tot[5:]))}
    print("pipeline", res["pipeline_frame"], flush=True)

    tracker.close()
    # ---------------------------------------------------------------- latency budget
    sp = json.load(open("results/speech/metrics.json")) if os.path.exists("results/speech/metrics.json") else {}
    vi = json.load(open("results/vision/metrics.json")) if os.path.exists("results/vision/metrics.json") else {}
    budget = {"gesture_to_speech_ms": {
        "camera_frame@30fps": 33.0, "hand_landmarks": res["mediapipe_hand_landmarker"]["latency_ms"],
        "classifier": res["classifiers"].get(best, {}).get("latency_ms", 0.0),
        "smoothing_window(5 frames)": 5 * 33.0, "agent_offline": res["agent_offline_ms"],
        "tts_start(est.)": 150.0}}
    budget["gesture_to_speech_total_ms"] = float(sum(budget["gesture_to_speech_ms"].values()))
    if "base.en" in sp and "clean_3s_chunks" in sp["base.en"]:
        budget["speech_to_text_ms"] = {"buffer(3 s)": 3000.0,
                                       "whisper_base.en_chunk(4 threads)": sp["base.en"]["clean_3s_chunks"]["chunk_latency_median_s"] * 1e3}
        budget["speech_to_text_total_ms"] = float(sum(budget["speech_to_text_ms"].values()))
    if "yolo26n" in vi:
        budget["scene_update_ms(every 5 s, async)"] = vi["yolo26n"]["latency_ms_median"]
    res["latency_budget"] = budget
    json.dump(res, open(os.path.join(a.out, "metrics.json"), "w"), indent=2)
    print(json.dumps(budget, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    items = {**{k: v["latency_ms"] for k, v in res["classifiers"].items()},
             **{f"{k} (ONNX)": v["latency_ms"] for k, v in res["onnx"].items()}}
    ks = sorted(items, key=items.get)
    ax[0].barh(range(len(ks)), [items[k] for k in ks], color="#3b6ea8")
    ax[0].set_yticks(range(len(ks)), ks, fontsize=7)
    ax[0].set_xscale("log")
    ax[0].set_xlabel("ms per hand (batch 1, 1 CPU thread, log scale)")
    ax[0].set_title("Gesture classifier latency")
    st = budget["gesture_to_speech_ms"]
    left = 0
    for i, (k, v) in enumerate(st.items()):
        ax[1].barh(0, v, left=left, label=f"{k}: {v:.0f} ms")
        left += v
    ax[1].set_yticks([])
    ax[1].set_xlabel("ms")
    ax[1].set_title(f"Gesture -> speech latency budget ({left:.0f} ms)")
    ax[1].legend(fontsize=6.5, loc="upper center", bbox_to_anchor=(0.5, -0.25), ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(a.out, "fig_latency.png"), bbox_inches="tight")


if __name__ == "__main__":
    main()
