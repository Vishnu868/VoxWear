#!/usr/bin/env bash
# Reproduces every number in REPORT.md (CPU only).  Long steps are resumable / idempotent.
#   bash scripts/run_all_experiments.sh            # everything (~6-8 h on a 4-core CPU)
#   SKIP_TRAIN=1 bash scripts/run_all_experiments.sh   # reuse trained models
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

# 1. data (HaGRIDv2 annotations 719 MB, LibriSpeech test-clean 347 MB, coco128 7 MB,
#    ~270 real HaGRID test photos pulled from the remote zips with HTTP range requests)
python scripts/download_data.py --hagrid --librispeech --coco128
python scripts/download_data.py --hagrid-images 8 || true
python scripts/preprocess_hagrid.py

# 2. gesture models (subject-independent HaGRID split, 6,000 hands/class for training)
if [ -z "${SKIP_TRAIN:-}" ]; then
  python scripts/train_gesture.py --models majority logreg xgboost lightgbm random_forest --n-jobs 4
  python scripts/train_gesture.py --models transformer gcn mlp --n-jobs 4 --epochs 15
fi
python scripts/analyze_gesture.py
python scripts/run_ablation.py --parts features learning augmentation

# 3. speech, vision, real-image end-to-end, on-device benchmark, demo
python scripts/eval_speech.py --models tiny.en base.en small.en turbo --n 150
python scripts/eval_vision.py --models yolov8n yolo11n yolo26n yolo26s
BEST=$(python -c "import json;b=json.load(open('results/gesture/summary.json'))['best_by_val'];print(f'models/gesture_{b}.pt' if b in ('mlp','gcn','transformer') else f'models/gesture_{b}.joblib')")
python scripts/eval_images.py --model "$BEST"
python scripts/benchmark_ondevice.py
python scripts/demo.py --conversation
python scripts/make_figures.py
python -m pytest -q tests
