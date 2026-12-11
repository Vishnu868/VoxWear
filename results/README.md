# results/

Every number in `README.md`, `REPORT.md` and `docs/Project_Guide.pdf` is read from these files. They are produced by the scripts named below, all real data unless marked.

| Folder | Produced by | Contents |
|---|---|---|
| `gesture/<model>/` | `scripts/train_gesture.py` | `metrics.json` (val / test / calibrated test), `classification_report.txt` |
| `gesture/` | `scripts/analyze_gesture.py` | `summary.md/json` (model table, `best_by_val`), confusion, per-class F1, reliability, training curves, `fairness.json`, `robustness.json`, `top_confusions.json` |
| `ablation/` | `scripts/run_ablation.py` | feature groups, learning curve, augmentation on/off (1,000-per-class test subset) |
| `speech/` | `scripts/eval_speech.py` | Whisper WER / RTF on LibriSpeech test-clean (clean, babble 5 dB, white 10 dB), sample transcripts |
| `vision/` | `scripts/eval_vision.py` | YOLOv8n / YOLO11n / YOLO26n / YOLO26s on coco128 (optimistic: train2017 images), scene sentences |
| `end_to_end/` | `scripts/eval_images.py` | real HaGRID test photos → MediaPipe → classifier, day / night-vision / low light / night mode |
| `ondevice/` | `scripts/benchmark_ondevice.py` | 1-thread latency, size, ONNX fp32 / INT8, MediaPipe, pipeline FPS, latency budget |
| `egonrg/` | `scripts/train_egonrg.py` + `hand_visibility.json` | EgoNRG first-person stress test: hand visibility per camera, person-disjoint CV of baselines and sequence models |
| `demo/` | `scripts/demo.py --conversation` | scripted conversation built from real photos, audio and a scene image |
| `synthetic_sanity_check/` | `scripts/train_gesture.py --data synthetic` | **synthetic** template hands — only proves the code can learn; not a result |
