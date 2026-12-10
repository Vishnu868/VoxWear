#!/usr/bin/env bash
# internal helper: wait for training, then run the evaluation stages in order
cd "$(dirname "$0")/.."
while pgrep -f "scripts/train_gesture.py" > /dev/null; do sleep 60; done
set -x
python scripts/analyze_gesture.py > logs/analyze.log 2>&1
python scripts/eval_vision.py --models yolov8n yolo11n yolo26n yolo26s > logs/vision.log 2>&1
python scripts/eval_speech.py --models tiny.en base.en small.en turbo --n 150 > logs/speech.log 2>&1
BEST=$(python -c "import json;b=json.load(open('results/gesture/summary.json'))['best_by_val'];print(f'models/gesture_{b}.pt' if b in ('mlp','gcn','transformer') else f'models/gesture_{b}.joblib')")
python scripts/eval_images.py --model "$BEST" > logs/images.log 2>&1
python scripts/benchmark_ondevice.py > logs/bench.log 2>&1
python scripts/run_ablation.py --parts features learning augmentation > logs/ablation.log 2>&1
python scripts/demo.py --conversation > logs/demo.log 2>&1
echo QUEUE_DONE
