"""End to end on a small synthetic dataset: generate -> index -> train -> evaluate -> export."""
import json
from pathlib import Path

import yaml

from visionbeat_ml.cli import main

CONFIG = Path(__file__).parents[1] / "configs" / "default.yaml"


def test_full_pipeline(tmp_path: Path):
    data, vocab = tmp_path / "clips", tmp_path / "vocab.csv"
    main(["synthetic", "--out", str(data), "--signs", "5", "--signers", "6", "--reps", "4",
          "--vocab-out", str(vocab)])
    manifest = tmp_path / "manifest.csv"
    main(["index", "--root", str(data), "--out", str(manifest), "--val", "0.2", "--test", "0.2"])

    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["data"].update(root=str(data), manifest=str(manifest), vocab=str(vocab))
    cfg["model"].update(dim=64, conv_layers=1, attn_layers=1)
    cfg["train"].update(epochs=12, batch_size=32, patience=50, warmup_epochs=1)
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    run = tmp_path / "run"
    main(["train", "--config", str(cfg_path), "--out", str(run), "--device", "cpu"])
    summary = json.loads((run / "summary.json").read_text())
    assert summary["classes"] == 6
    assert summary["best_val_top1"] > 0.4      # chance is ~0.17; synthetic signs are learnable

    main(["evaluate", "--checkpoint", str(run / "best.pt"), "--split", "test"])
    report = json.loads((run / "eval_test.json").read_text())
    assert report["sign_clips"] > 0 and report["top1"] is not None

    out = tmp_path / "export"
    main(["export", "--checkpoint", str(run / "best.pt"), "--out", str(out)])
    labels = json.loads((out / "labels.json").read_text())
    assert labels["labels"][0]["gloss"] == "_background"
    meta = json.loads((out / "model_meta.json").read_text())
    assert meta["window_frames"] == 48 and meta["features"] == 134
    assert (out / "golden" / "model.json").exists()


def test_golden_vectors(tmp_path: Path):
    main(["golden", "--out", str(tmp_path)])
    for name in ("features.json", "window.json", "decoder.json"):
        assert json.loads((tmp_path / name).read_text())
