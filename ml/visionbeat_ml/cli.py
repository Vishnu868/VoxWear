"""Command line: visionbeat-ml <command> ...   (or: python -m visionbeat_ml <command>)

    extract    videos + sidecar JSON  -> landmark clips (.npz)
    index      landmark clips         -> manifest.csv with signer-independent splits
    train      manifest + vocabulary  -> runs/<name>/best.pt
    evaluate   checkpoint             -> accuracy report on held-out signers
    export     checkpoint             -> .tflite / .onnx + labels.json + model_meta.json
    golden     write golden vectors for the Android unit tests
    synthetic  generate a synthetic dataset to test the pipeline
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import yaml


def _load_config(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides or []:
        key, _, value = item.partition("=")
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="visionbeat-ml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("extract", help="landmarks from recorded videos")
    p.add_argument("--videos", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", required=True, help="hand_landmarker.task from MediaPipe")
    p.add_argument("--overwrite", action="store_true")

    p = sub.add_parser("index", help="build manifest with signer-independent splits")
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--val", type=float, default=0.15)
    p.add_argument("--test", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)

    p = sub.add_parser("train")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", required=True)
    p.add_argument("--set", nargs="*", default=[], help="override config, e.g. train.epochs=50")
    p.add_argument("--device")

    p = sub.add_parser("evaluate")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--manifest")
    p.add_argument("--root")

    p = sub.add_parser("export")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--name")

    p = sub.add_parser("golden")
    p.add_argument("--out", required=True)

    p = sub.add_parser("synthetic")
    p.add_argument("--out", required=True)
    p.add_argument("--signs", type=int, default=12)
    p.add_argument("--signers", type=int, default=8)
    p.add_argument("--reps", type=int, default=6)
    p.add_argument("--vocab-out", help="also write a matching vocabulary CSV here")
    p.add_argument("--seed", type=int, default=0)

    a = ap.parse_args(argv)
    if a.cmd == "extract":
        from .extract import extract_folder
        print(json.dumps(extract_folder(Path(a.videos), Path(a.out), Path(a.model), a.overwrite)))
    elif a.cmd == "index":
        from .clips import build_manifest
        rows = build_manifest(Path(a.root), Path(a.out), a.val, a.test, a.seed)
        splits = {s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}
        print(json.dumps({"clips": len(rows), **splits}))
    elif a.cmd == "train":
        from .train import train
        print(json.dumps(train(_load_config(a.config, a.set), Path(a.out), a.device), indent=1))
    elif a.cmd == "evaluate":
        from .evaluate import evaluate
        rep = evaluate(Path(a.checkpoint), a.split, a.manifest and Path(a.manifest), a.root and Path(a.root))
        print(json.dumps(rep, indent=1, ensure_ascii=False))
    elif a.cmd == "export":
        from .export import export
        print(json.dumps(export(Path(a.checkpoint), Path(a.out), a.name), indent=1))
    elif a.cmd == "golden":
        from .export import write_golden
        write_golden(Path(a.out))
        print(f"golden vectors written to {a.out}")
    elif a.cmd == "synthetic":
        from .synthetic import make_synthetic
        glosses = [f"SIGN_{i:02d}" for i in range(a.signs)]
        n = make_synthetic(Path(a.out), glosses, a.signers, a.reps, seed=a.seed)
        if a.vocab_out:
            Path(a.vocab_out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.vocab_out).write_text("gloss,category,en,te,hi\n" +
                                         "".join(f"{g},synthetic,{g.lower()},,\n" for g in glosses))
        print(json.dumps({"clips": n}))


if __name__ == "__main__":
    main()
