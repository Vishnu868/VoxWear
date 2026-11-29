"""Export a trained model for the glasses, plus golden test vectors.

    visionbeat-ml export --checkpoint runs/rgb_v1/best.pt --out exports/rgb_v1

Produces:
    visionbeat_sign.tflite   LiteRT model (needs the ai-edge-torch package)
    visionbeat_sign.onnx     ONNX model (fallback for NPU toolchains that prefer ONNX)
    labels.json              class id -> gloss and words in en / te / hi
    model_meta.json          window size, feature version, decoder settings
    golden/model.json        one input window and the expected probabilities

`visionbeat-ml golden` separately writes model-independent golden vectors (features, window
resampling, decoder) that the Android unit tests compare against.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import torch

from .features import FRAME_FEATURES, NUM_LANDMARKS, frame_features
from .model import ExportWrapper
from .streaming import DecoderConfig, StreamingDecoder
from .train import load_checkpoint
from .windows import WINDOW_FRAMES, WINDOW_SECONDS, resample_window

log = logging.getLogger(__name__)
FEATURE_VERSION = 1
FORMAT_VERSION = 1


def export(checkpoint: Path, out_dir: Path, name: str | None = None) -> dict:
    model, ckpt = load_checkpoint(checkpoint)
    wrapper = ExportWrapper(model).eval()
    out_dir.mkdir(parents=True, exist_ok=True)
    dummy = torch.zeros(1, WINDOW_FRAMES, FRAME_FEATURES)
    results = {}

    onnx_path = out_dir / "visionbeat_sign.onnx"
    try:
        torch.onnx.export(wrapper, (dummy,), str(onnx_path), input_names=["window"], output_names=["probs"],
                          opset_version=17, dynamo=False)
        results["onnx"] = str(onnx_path)
    except Exception as e:  # exporter differences between torch versions
        log.warning("ONNX export failed: %s", e)

    tflite_path = out_dir / "visionbeat_sign.tflite"
    try:
        import ai_edge_torch  # type: ignore

        ai_edge_torch.convert(wrapper, (dummy,)).export(str(tflite_path))
        results["tflite"] = str(tflite_path)
    except ImportError:
        log.warning("ai-edge-torch not installed: skipping TFLite. Install with `pip install ai-edge-torch` "
                    "(Linux or macOS, Python 3.10-3.12) and re-run export.")
    except Exception as e:
        log.warning("TFLite conversion failed: %s", e)

    cfg = ckpt["config"]
    (out_dir / "labels.json").write_text(ckpt["vocab_json"], encoding="utf-8")
    meta = {
        "format_version": FORMAT_VERSION,
        "feature_version": FEATURE_VERSION,
        "model_name": name or checkpoint.parent.name,
        "camera": cfg["data"].get("camera", "rgb"),
        "window_frames": WINDOW_FRAMES,
        "window_seconds": WINDOW_SECONDS,
        "features": FRAME_FEATURES,
        "classes": len(ckpt["labels"]),
        "decoder": cfg["decoder"],
        "val": ckpt.get("val"),
    }
    (out_dir / "model_meta.json").write_text(json.dumps(meta, indent=1))

    rng = np.random.default_rng(7)
    x = rng.normal(0, 0.5, (1, WINDOW_FRAMES, FRAME_FEATURES)).astype(np.float32)
    with torch.no_grad():
        probs = wrapper(torch.from_numpy(x))[0].numpy()
    golden = out_dir / "golden"
    golden.mkdir(exist_ok=True)
    (golden / "model.json").write_text(json.dumps({"input": x[0].round(6).tolist(),
                                                   "probs": probs.round(6).tolist()}))
    results.update({"labels": str(out_dir / "labels.json"), "meta": str(out_dir / "model_meta.json")})
    return results


def _random_hand(rng: np.random.Generator) -> np.ndarray:
    wrist = rng.uniform([0.2, 0.3, 0.0], [0.8, 0.9, 0.0])
    return (wrist + rng.normal(0, 0.06, (NUM_LANDMARKS, 3))).astype(np.float32)


def write_golden(out_dir: Path, seed: int = 11) -> None:
    """Model-independent golden vectors for the Android port."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    cases = []
    for present in ([True, True], [True, False], [False, True], [False, False]):
        lm = np.stack([_random_hand(rng), _random_hand(rng)])
        pr = np.array(present)
        lm[~pr] = 0
        aspect = float(rng.choice([4 / 3, 16 / 9]))
        cases.append({"landmarks": lm.round(6).tolist(), "present": present, "aspect": aspect,
                      "features": frame_features(lm.round(6), pr, aspect).round(6).tolist()})
    (out_dir / "features.json").write_text(json.dumps({"cases": cases}))

    ts = np.cumsum(rng.uniform(0.02, 0.08, 40))
    feats = rng.normal(0, 1, (40, 4)).astype(np.float32).round(5)
    t_end = float(ts[-1])
    (out_dir / "window.json").write_text(json.dumps({
        "timestamps": ts.round(6).tolist(), "features": feats.tolist(), "t_end": round(t_end, 6),
        "frames": 12, "seconds": 1.0,
        "window": resample_window(ts.round(6), feats, round(t_end, 6), 12, 1.0).tolist()}))

    num_classes = 5
    steps = []
    dec = StreamingDecoder(num_classes, DecoderConfig(threshold=0.6, min_consecutive=2, window_seconds=2.0))
    script = [0, 0, 2, 2, 2, 2, 0, 3, 3, 1, 1, 1, 0, 1, 1]
    for k, cls in enumerate(script):
        p = rng.dirichlet(np.ones(num_classes) * 0.5) * 0.3
        p[cls] += 0.7
        p /= p.sum()
        t = 0.2 * k
        ev = dec.update(t, p)
        steps.append({"t": round(t, 6), "probs": p.round(6).tolist(),
                      "event": None if ev is None else {"class_id": ev.class_id, "confidence": round(ev.confidence, 5),
                                                        "top3": [[i, round(c, 5)] for i, c in ev.top3],
                                                        "start_s": round(ev.start_s, 6), "end_s": round(ev.end_s, 6)}})
    (out_dir / "decoder.json").write_text(json.dumps({
        "num_classes": num_classes, "threshold": 0.6, "min_consecutive": 2, "window_seconds": 2.0, "steps": steps}))
