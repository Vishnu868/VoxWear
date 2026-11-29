"""Evaluate a trained model on held-out signers.

    visionbeat-ml evaluate --checkpoint runs/rgb_v1/best.pt --split test

Reports top-1 / top-3 accuracy overall, per signer, per lighting condition, the most confused
sign pairs, and how often background windows are wrongly reported as a sign (false alarms),
which matters as much as accuracy: a false alarm makes the glasses speak a word nobody signed.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from .clips import load_clip, read_manifest
from .dataset import clip_window, window_end
from .train import load_checkpoint
from .vocab import BACKGROUND_LABEL


@torch.no_grad()
def evaluate(checkpoint: Path, split: str = "test", manifest: Path | None = None,
             root: Path | None = None, threshold: float | None = None) -> dict:
    model, ckpt = load_checkpoint(checkpoint)
    cfg = ckpt["config"]
    labels: list[str] = ckpt["labels"]
    index = {g: i for i, g in enumerate(labels)}
    root = Path(root or cfg["data"]["root"])
    camera = cfg["data"].get("camera", "rgb")
    threshold = threshold if threshold is not None else cfg["decoder"]["threshold"]
    rows = [r for r in read_manifest(Path(manifest or cfg["data"]["manifest"]))
            if r["split"] == split and r["label"] in index and (camera == "all" or r["camera"] == camera)]
    if not rows:
        raise ValueError(f"no clips in split '{split}'")

    per_signer, per_light = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    confusions: Counter = Counter()
    c1 = c3 = n_sign = 0
    bg_total = bg_false = 0
    missed = 0
    for r in rows:
        clip = load_clip(root / r["path"])
        y = index[r["label"]]
        is_bg = r["label"] == BACKGROUND_LABEL
        x = torch.from_numpy(clip_window(clip, window_end(clip, is_bg, None)))[None]
        probs = torch.softmax(model(x), dim=-1)[0].numpy()
        order = np.argsort(-probs)
        top = int(order[0])
        if is_bg:
            bg_total += 1
            bg_false += int(top != 0 and probs[top] >= threshold)
            continue
        n_sign += 1
        ok1, ok3 = top == y, y in order[:3]
        c1 += ok1
        c3 += ok3
        missed += int(top == 0 or probs[top] < threshold)
        per_signer[r["signer_id"]][0] += ok1
        per_signer[r["signer_id"]][1] += 1
        per_light[r.get("lighting") or "unknown"][0] += ok1
        per_light[r.get("lighting") or "unknown"][1] += 1
        if not ok1:
            confusions[(labels[y], labels[top])] += 1

    report = {
        "split": split, "camera": camera, "sign_clips": n_sign, "background_clips": bg_total,
        "top1": c1 / n_sign if n_sign else None,
        "top3": c3 / n_sign if n_sign else None,
        "below_threshold_rate": missed / n_sign if n_sign else None,
        "false_alarm_rate": bg_false / bg_total if bg_total else None,
        "threshold": threshold,
        "per_signer_top1": {k: v[0] / v[1] for k, v in sorted(per_signer.items())},
        "per_lighting_top1": {k: v[0] / v[1] for k, v in sorted(per_light.items())},
        "top_confusions": [{"true": a, "predicted": b, "count": c} for (a, b), c in confusions.most_common(15)],
    }
    out = checkpoint.parent / f"eval_{split}.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))
    return report
