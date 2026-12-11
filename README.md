# VoxWear: A Bidirectional Gesture–Speech Communication Assistant Using Agentic AI

**A wearable-perspective assistant that turns hand gestures into natural speech and nearby speech into text. An agentic core adds context: it remembers the conversation and sees the surroundings through YOLO object detection. Every learned component is trained and evaluated on real public data with a person-disjoint test set.**

> All numbers below were measured in this rebuild on real public data. Full write-up: [`REPORT.md`](REPORT.md) · complete guide with simple explanations, code walkthrough and glossary: [`docs/Project_Guide.pdf`](docs/Project_Guide.pdf).

---

## Problem

- **466 million** people worldwide have disabling hearing loss (WHO), and tens of millions have speech or voice disorders
- Voice communication is impossible on noisy industrial floors (90+ dB)
- Existing systems: third-person-view data only, poor low-light performance, no context-aware reasoning, one direction only

## Solution

1. **Gesture → speech**: MediaPipe hand landmarks → gesture classifier → intent → agent → spoken sentence
2. **Speech → text**: Whisper transcribes people nearby for the wearer
3. **Agentic AI**: 10-message memory + intent + scene reasoning; runs fully offline, optional local (Ollama) or API LLM
4. **Environment awareness**: YOLO26n scene description every 5 s
5. **Day / night**: measured night mode (denoise + auto gain) for dark scenes

## Architecture

```mermaid
flowchart TB
    W[FPV camera · 30 fps] --> NM[Night mode<br/>denoise + gain, auto when dark]
    NM --> MP[MediaPipe Tasks HandLandmarker<br/>21 landmarks]
    MP --> CL[Landmark Transformer / XGBoost<br/>34 gestures]
    CL --> TH[Calibrated conf ≥ 0.7<br/>5-frame smoothing + debounce]
    NM --> YO[YOLO26n · scene every 5 s]
    M[Microphone 16 kHz] --> VAD[Energy VAD · 3 s buffers] --> WH[Whisper base.en]
    TH --> AG
    WH --> AG
    YO --> AG
    subgraph AG[Agentic core]
        MEM[Memory · 10 messages] --> INT[Intent + scene reasoning]
        INT --> LLM[offline reasoner · Ollama · OpenAI-compatible]
        LLM --> POST[Safety · politeness · brevity]
    end
    AG --> TTS[TTS · speaks for the wearer]
    AG --> UI[Display · text for the wearer]
```

## Data (all real, all public)

| Component | Dataset | Use |
|---|---|---|
| Gestures | **HaGRIDv2** (1,086,158 images; 1,308,352 hands with MediaPipe landmarks; 64,156 people; 34 classes) | Train / validate / test, **split by person** |
| Real pixels | ~270 HaGRIDv2 test-split photos (pulled from the remote zips with HTTP range requests) | End-to-end + day/night check |
| Speech | LibriSpeech test-clean | Whisper WER, clean and noisy |
| Scene | Ultralytics coco128 (COCO images) | YOLOv8n vs YOLO11n vs YOLO26n |
| First-person stress test | EgoNRG head-mounted videos (761, left-front camera) | Hand visibility + recognition on unseen people |

Why HaGRIDv2: the original VoxWear-FPV recordings are lost; HaGRIDv2 is the largest public hand-gesture set, is captured with phone cameras close to the hand (near a wearable view), ships MediaPipe landmarks (exactly VoxWear's classifier input), and has a person-level split. HaGRID landmarks are 2-D, so VoxWear runs in "2-D mode" (z = 0 in training and at run time).

## Results

### Gesture recognition (34 classes, 201,119 test hands from 4,105 people never seen in training, chance 2.9 %)

| Model | Accuracy | Macro-F1 | Coverage @0.7 → acc. | 30° tilt | Size |
|---|---|---|---|---|---|
| Majority class (chance) | 0.0245 | 0.0014 | – | – | – |
| Logistic regression (86-d) | 0.9389 | 0.9440 | 92.0 % → 97.2 % | – | 0.01 MB |
| Random forest (86-d) | 0.9474 | 0.9510 | 92.3 % → 97.8 % | – | 58 MB |
| LightGBM (86-d) | 0.9495 | 0.9538 | 94.2 % → 97.5 % | 0.767 | 6.6 MB |
| XGBoost (86-d, original VoxWear design) | 0.9520 | 0.9560 | 94.0 % → 97.8 % | 0.788 | 8.2 MB |
| MLP | 0.9526 | 0.9567 | 95.8 % → 97.3 % | 0.897 | 0.45 MB |
| Hand-graph GCN | 0.9525 | 0.9570 | 96.1 % → 97.1 % | 0.900 | 0.25 MB |
| **Landmark Transformer (best on validation, default)** | **0.9539** | **0.9583** | **96.7 % → 96.9 %** | 0.899 | 1.2 MB |

Coverage @0.7 is the share of hands where calibrated confidence ≥ 0.7, so VoxWear speaks; the arrow gives accuracy on those hands. The 30° tilt column is accuracy on 20 k test hands rotated by 30°. Training uses 6,000 hands per class (204,000 hands, 28,170 people), a documented CPU-budget reduction; the test set is the full HaGRID test split. Accuracy stays within 94–97 % across the gender, age and race annotations.

<p align="center"><img src="results/gesture/fig_model_comparison.png" width="49%"> <img src="results/gesture/fig_robustness.png" width="49%"></p>

### Real photos, end to end (272 HaGRID test photos → MediaPipe → classifier)

| Condition | Hand found | End-to-end correct |
|---|---|---|
| Close-up crop (wearable-like) | 97.3 % | **92.1 %** |
| Full photo | 97.0 % | 90.0 % |
| Original "night-vision" negative image | 4.3 % | 2.4 % |
| Simulated low light (held-out half) | 27.0 % | 22.1 % |
| Low light + VoxWear night mode (held-out half) | **54.6 %** | **46.6 %** |

The original negative image makes MediaPipe miss almost every hand. Denoising before brightening (bilateral filter + auto gain) doubles detection in the dark.

### Speech → text (LibriSpeech test-clean, 150 utterances, 40 speakers)

| Whisper | WER clean | WER babble 5 dB | Real-time factor (CPU) |
|---|---|---|---|
| tiny.en | 6.1 % | 54.0 % | 0.04 |
| **base.en (default)** | **4.7 %** | 37.1 % | 0.08 |
| small.en | 3.3 % | 17.2 % | 0.22 |
| large-v3-turbo | 1.8 % | 8.3 % | 0.69 |

### Scene detection (coco128; optimistic, since these images are from COCO train2017)

| Model | mAP50-95 | Median CPU latency |
|---|---|---|
| YOLOv8n (original) | 0.447 | 45.9 ms |
| YOLO11n | 0.505 | 39.6 ms |
| **YOLO26n (default)** | 0.489 | **28.8 ms** |
| YOLO26s | 0.573 | 74.8 ms |

### On-device (1 CPU thread)
| Stage | Result |
|---|---|
| MediaPipe hand landmarks | 19 ms per frame |
| Landmark Transformer | 0.87 ms (PyTorch) / 0.56 ms (ONNX) |
| Full frame → gesture | **≈ 47 FPS** |
| Gesture → spoken sentence | ≈ 0.37 s, including 5-frame smoothing |
| Speech → text | ≈ 3.4 s: 3 s buffer + Whisper base.en |
| INT8 ONNX (static, calibrated) | 2–3× smaller, −0.3 to −0.4 pp accuracy |


### First-person stress test (EgoNRG, head-mounted cameras, 761 videos, 32 people, 12 arm signals)

On real head-mounted video the hand is rarely in view:

- MediaPipe finds a hand in only 5.0% of frames.
- 79% of videos contain no detected hand.

Learned models reach only **20–22 %** on unseen people (majority baseline 8.4 %). This is reported as a limitation. Arm signals outside the camera's view need a different sensor or a pixel-based video model. See `REPORT.md` §7.8.

## Results reported in the original project

The original README listed: gesture test accuracy 88–93 %, F1 0.87–0.92, 20–30 FPS, Whisper base WER < 5 % on clear speech, YOLOv8n mAP@0.5 85–90 %, 2–5 s end-to-end with an API LLM. Those numbers came from a private FPV dataset with a random (not person-disjoint) split and cannot be reproduced; the rebuilt numbers above and in `REPORT.md` are measured here on public data.

## Project structure

```
├── main.py                      # live multi-threaded assistant (webcam + mic + TTS)
├── src/voxwear/
│   ├── features.py              # 86-d landmark features, normalisation, augmentation
│   ├── data.py                  # HaGRID loader, person-disjoint splits, synthetic sanity set
│   ├── models.py                # MLP, hand-graph GCN, Landmark Transformer
│   ├── train.py                 # training loops, temperature calibration, model bundles
│   ├── metrics.py               # accuracy, macro-F1, ECE, selective accuracy
│   ├── gesture.py               # MediaPipe Tasks tracker + predictor + recogniser
│   ├── intents.py               # gesture -> intent -> sentence
│   ├── agent.py                 # memory + offline reasoner / Ollama / OpenAI with fallback
│   ├── speech.py                # Whisper STT (VAD, hallucination filter) + TTS
│   ├── environment.py           # YOLO26n scene description
│   ├── nightvision.py           # night-vision modality, low-light, night mode
│   ├── sequence.py              # landmark sequences, BiGRU / temporal Transformer (EgoNRG)
│   └── pipeline.py              # frame -> sentence with per-stage timing
├── scripts/
│   ├── download_data.py         # resumable downloads (HaGRID, LibriSpeech, coco128, photo subset)
│   ├── preprocess_hagrid.py     # annotation JSON -> landmark arrays
│   ├── train_gesture.py         # train + evaluate any model (HaGRID / synthetic / own recordings)
│   ├── analyze_gesture.py       # tables, confusion, calibration, fairness, robustness
│   ├── run_ablation.py          # feature groups, learning curve, augmentation
│   ├── eval_speech.py           # Whisper tiny/base/small/turbo on LibriSpeech
│   ├── eval_vision.py           # YOLOv8n / YOLO11n / YOLO26n
│   ├── eval_images.py           # real photos -> MediaPipe -> classifier, day/night
│   ├── benchmark_ondevice.py    # latency, size, ONNX INT8, latency budget
│   ├── download_egonrg.py / preprocess_egonrg.py / train_egonrg.py   # first-person stress test
│   ├── demo.py                  # headless demo on real data
│   ├── collect_dataset.py       # record your own FPV gestures (RGB + night vision)
│   ├── make_figures.py
│   └── run_all_experiments.sh   # reproduces every number
├── tests/                       # pytest (28 tests)
├── models/                      # small trained models + MediaPipe hand model
├── results/                     # metrics.json / reports / figures per experiment
└── docs/                        # figures + Project_Guide.pdf (builder: build_guide_pdf.py)
```

## Getting started

```bash
pip install -r requirements.txt
python scripts/download_data.py --hagrid --librispeech --coco128
python scripts/preprocess_hagrid.py
python scripts/train_gesture.py --models all
python scripts/analyze_gesture.py
python scripts/demo.py --conversation          # headless demo on real data
python main.py                                 # live: webcam + microphone (gestures: docs/GESTURES.md)
python main.py --llm ollama:qwen3:4b           # optional local LLM
pytest -q
```

`bash scripts/run_all_experiments.sh` reproduces every result. Record your own wearable gestures with `python scripts/collect_dataset.py --gesture hello` and train on them with `python scripts/train_gesture.py --data custom --custom-dir dataset`.

## Tech stack

MediaPipe Tasks · PyTorch · XGBoost · LightGBM · scikit-learn · OpenAI Whisper · Ultralytics YOLO26 · ONNX Runtime · OpenCV · pyttsx3 / espeak-ng · Ollama / OpenAI-compatible LLMs (optional)

## Team

Amrita Vishwa Vidyapeetham, Coimbatore

- Dodla Nithya Sai
- M. Vishnu Vardhan
- P. Sreekar Reddy
- S. Beena Reddy
