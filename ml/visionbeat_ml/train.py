"""Train the sign classifier.

    visionbeat-ml train --config configs/default.yaml --out runs/rgb_v1

Writes runs/<name>/best.pt (weights + configs + vocabulary), metrics.jsonl and summary.json.
"""
from __future__ import annotations

import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from .clips import read_manifest
from .dataset import WindowDataset
from .model import ModelConfig, SignClassifier, count_parameters
from .vocab import Vocabulary

log = logging.getLogger(__name__)


def select_rows(rows: list[dict], split: str, camera: str) -> list[dict]:
    return [r for r in rows if r["split"] == split and (camera == "all" or r["camera"] == camera)]


@torch.no_grad()
def evaluate_loader(model: nn.Module, loader: DataLoader, device: str) -> dict:
    model.eval()
    correct1 = correct3 = total = 0
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss_sum += nn.functional.cross_entropy(logits, y, reduction="sum").item()
        top3 = logits.topk(min(3, logits.shape[1]), dim=1).indices
        correct1 += (top3[:, 0] == y).sum().item()
        correct3 += (top3 == y[:, None]).any(dim=1).sum().item()
        total += len(y)
    if total == 0:
        return {"top1": float("nan"), "top3": float("nan"), "loss": float("nan"), "n": 0}
    return {"top1": correct1 / total, "top3": correct3 / total, "loss": loss_sum / total, "n": total}


def _lr_lambda(epoch: int, warmup: int, total: int):
    if epoch < warmup:
        return (epoch + 1) / max(1, warmup)
    progress = (epoch - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def train(cfg: dict, out_dir: Path, device: str | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tc, dc = cfg["train"], cfg["data"]
    torch.manual_seed(tc["seed"])
    np.random.seed(tc["seed"])
    out_dir.mkdir(parents=True, exist_ok=True)

    vocab = Vocabulary.from_csv(Path(dc["vocab"]))
    rows = read_manifest(Path(dc["manifest"]))
    camera = dc.get("camera", "rgb")
    train_rows, val_rows = select_rows(rows, "train", camera), select_rows(rows, "val", camera)
    if not train_rows:
        raise ValueError(f"no training clips for camera={camera}")
    root = Path(dc["root"])
    train_ds = WindowDataset(root, train_rows, vocab, train=True, empty_frac=tc["empty_frac"])
    val_ds = WindowDataset(root, val_rows, vocab, train=False)

    sampler = None
    if tc.get("balance_classes", True):
        labels = np.array(train_ds.labels())
        counts = np.bincount(labels, minlength=len(vocab)).astype(np.float64)
        weights = 1.0 / np.maximum(counts[labels], 1)
        sampler = WeightedRandomSampler(torch.as_tensor(weights), num_samples=len(labels), replacement=True)
    train_dl = DataLoader(train_ds, batch_size=tc["batch_size"], sampler=sampler, shuffle=sampler is None,
                          num_workers=tc.get("num_workers", 0), drop_last=len(train_ds) > tc["batch_size"])
    val_dl = DataLoader(val_ds, batch_size=256, num_workers=tc.get("num_workers", 0))

    mcfg = ModelConfig(num_classes=len(vocab), **cfg["model"])
    model = SignClassifier(mcfg).to(device)
    log.info("model parameters: %s, classes: %d, train clips: %d, val clips: %d",
             f"{count_parameters(model):,}", len(vocab), len(train_ds), len(val_ds))
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda e: _lr_lambda(e, tc["warmup_epochs"], tc["epochs"]))
    loss_fn = nn.CrossEntropyLoss(label_smoothing=tc["label_smoothing"])

    best, best_epoch, metrics_path = -1.0, -1, out_dir / "metrics.jsonl"
    metrics_path.write_text("")
    for epoch in range(tc["epochs"]):
        model.train()
        t0, loss_sum, n = time.time(), 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            loss_sum += loss.item() * len(y)
            n += len(y)
        sched.step()
        val = evaluate_loader(model, val_dl, device) if len(val_ds) else {"top1": float("nan")}
        record = {"epoch": epoch, "train_loss": loss_sum / max(n, 1), "val": val,
                  "lr": opt.param_groups[0]["lr"], "seconds": round(time.time() - t0, 1)}
        with open(metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")
        log.info("epoch %d loss %.4f val top1 %.3f top3 %s", epoch, record["train_loss"], val["top1"],
                 f"{val.get('top3', float('nan')):.3f}")
        score = val["top1"] if not math.isnan(val["top1"]) else -record["train_loss"]
        if score > best:
            best, best_epoch = score, epoch
            torch.save({"model": model.state_dict(), "model_config": mcfg.to_dict(), "config": cfg,
                        "labels": vocab.labels, "vocab_json": vocab.to_json(), "epoch": epoch,
                        "val": val}, out_dir / "best.pt")
        if epoch - best_epoch >= tc["patience"]:
            log.info("early stop at epoch %d (best %d)", epoch, best_epoch)
            break

    summary = {"best_epoch": best_epoch, "best_val_top1": best, "parameters": count_parameters(model),
               "classes": len(vocab), "camera": camera}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def load_checkpoint(path: Path, device: str = "cpu") -> tuple[SignClassifier, dict]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = SignClassifier(ModelConfig(**ckpt["model_config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, ckpt
