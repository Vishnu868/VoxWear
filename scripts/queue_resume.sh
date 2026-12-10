#!/usr/bin/env bash
# Resume the evaluation queue (ablation is resumable: finished keys are skipped).
set -x
cd "$(dirname "$0")/.."
python scripts/run_ablation.py --parts features learning augmentation >> logs/ablation.log 2>&1
python scripts/benchmark_ondevice.py > logs/bench.log 2>&1
python scripts/demo.py --conversation > logs/demo.log 2>&1
echo QUEUE_DONE
