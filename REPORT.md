# VoxWear: A Bidirectional Gesture–Speech Communication Assistant Using Agentic AI

**Project Report · Amrita Vishwa Vidyapeetham, Coimbatore**

Dodla Nithya Sai · M. Vishnu Vardhan · P. Sreekar Reddy · S. Beena Reddy

---

## Abstract

VoxWear is a camera-and-microphone assistant for smart glasses. It helps people who cannot speak and people who cannot hear. A hand sign seen by the wearable camera is turned into a spoken sentence. Speech from the other person is transcribed and displayed. An agent with short-term memory and scene context, supplied by an object detector, links the two directions.

We rebuilt the original prototype, whose private data was lost, into a reproducible pipeline on public data:

- **MediaPipe Tasks HandLandmarker** finds 21 hand landmarks.
- A **gesture classifier** maps the landmarks to 34 gestures.
- **Whisper** transcribes speech.
- **YOLO26** describes the scene.
- An offline-first agent writes the reply, and can optionally use a local or cloud LLM.

Gesture recognition is trained and tested on **HaGRIDv2**: 1.31 M annotated hands from 64,156 people. Test people never appear in training.

On the full test split (201,119 hands from 4,105 people, 34 classes, chance 2.9 %):

| Model | Accuracy | Macro-F1 | Size |
|---|---|---|---|
| **Landmark Transformer** | **95.4 %** | **0.958** | 1.2 MB |
| Original XGBoost design | 95.2 % | 0.956 | 8.2 MB |

The Transformer stays far more accurate when the hand is tilted. After temperature scaling, VoxWear speaks for 96.7 % of hands, at 96.9 % accuracy.

On real test photos run through the whole chain (camera pixels → MediaPipe → classifier), end-to-end accuracy is:

- 92.1 % on close-up, wearable-like crops.
- 90.0 % on full photos.
- 46.6 % in simulated darkness with the new night mode, up from 22.1 % without it (held-out half of the photos). The original "negative image" night-vision mode breaks hand detection (4.3 %).

A stress test on real head-mounted video (EgoNRG: 761 clips, 32 people, 12 arm signals) shows the limit of the approach. The hand is visible to MediaPipe in only 5 % of frames, and landmark-based models reach 20–22 % on unseen people (majority baseline 8.4 %).

Whisper base.en reaches 4.7 % WER on LibriSpeech test-clean, at 12× real time on CPU. YOLO26n is 1.6× faster than the original YOLOv8n and more accurate. The whole frame-to-gesture pipeline runs at about 47 FPS on one CPU core, and a gesture becomes speech in about 0.37 s.

## 1. Introduction

About 466 million people live with disabling hearing loss (WHO). Many more cannot speak after a stroke, a tracheostomy or because of a speech disorder.

Most assistive systems for these people have three gaps:

- They look at the signer from the front.
- They need good light.
- They translate in one direction only.

A wearable sees the user's own hands from the user's point of view. It can also hear the other person and see the room. VoxWear uses all three signals: it speaks for the wearer, writes down what others say, and uses memory and scene context to make the reply useful. For example, "drink" plus a visible bottle produces "Could you pass me the bottle on my right?".

## 2. Problem Statement

> How can a wearable, CPU-only system translate the user's hand gestures into speech and other people's speech into text, in real time, robustly for people it has never seen, including in poor light, and with a reply that uses conversation memory and scene context?

## 3. Objectives

1. Recognise a vocabulary of communicative hand gestures from landmarks, for **people never seen in training**, with calibrated confidence.
2. Compare the original XGBoost design with modern alternatives (LightGBM, MLP, hand-graph GCN, landmark Transformer), and select the best on validation users only.
3. Measure the speech-to-text and scene-detection components on real data, and pick models suited to a CPU.
4. Close the loop on real camera images (pixels → landmarks → gesture), including dark scenes.
5. Show that the pipeline runs in real time on a single CPU core (latency, model size, ONNX INT8).
6. Report everything honestly: baselines, chance level, limitations, and what could not be reproduced.

## 4. Data

| Purpose | Dataset | Real? | Used |
|---|---|---|---|
| Gestures (main) | **HaGRIDv2**, annotations with MediaPipe landmarks (Nuzhdin et al., 2024) | real | 1,308,352 hands · 64,156 people · 34 classes |
| End-to-end pixels | HaGRIDv2 **test-split photos** | real | 272 photos / 329 hands, all 34 classes, pulled from the 40 GB archives with HTTP range requests |
| Speech | LibriSpeech test-clean | real | 150 utterances, 40 speakers, 20.1 min, plus babble and white noise |
| Scene | coco128 (Ultralytics) | real | 128 COCO images (from train2017, so results are optimistic) |
| First-person stress test | **EgoNRG** left-front camera (+ a 4-camera probe of one participant) | real | 761 videos · 32 people · 12 arm signals |
| Sanity check | synthetic template hands | synthetic | only proves the code learns; never used as a result |

**Why HaGRIDv2.**

- The original VoxWear-FPV recordings are lost.
- HaGRIDv2 is the largest public hand-gesture dataset.
- Its photos are taken with phone cameras held close to the hand, which is the nearest public match to a wearable view.
- It ships **MediaPipe landmarks**, exactly VoxWear's classifier input.
- It has per-person IDs, which allows a strict person-disjoint split.

**Alternatives considered.**

| Dataset | Why not used |
|---|---|
| Jester, EgoGesture | Video, dynamic gestures, request-only access |
| EgoNRG (2025) | True head-mounted view; used as a stress test (§7.8), not as main data, because its arm signals are mostly outside the camera's view |
| ASL alphabets | Fingerspelling, not communicative intents |

**Split.**

- The official HaGRIDv2 train / val / test split is by `user_id`.
- Two users (12 test hands) also appear in train. We drop them, and the training script asserts that no test user is in training.
- Training uses 6,000 hands per class: 204,000 hands from 28,170 people. This is a CPU-budget reduction.
- Validation uses 1,000 per class.
- Testing uses the **full** test split: 201,119 hands from 4,105 people.

**2-D mode.** HaGRID landmarks have no z coordinate. VoxWear therefore sets z = 0 in training *and* at run time, and keeps the original 86-d feature layout.

**Intents.** Each gesture maps to an intent and a default sentence, for example:

- palm → "Hello!"
- grip → "I would like some water."
- fist → "I am in pain." (urgent)

middle_finger and no_gesture are never spoken.

![dataset](docs/figures/dataset_overview.png)
![skeletons](docs/figures/class_skeletons.png)

## 5. Methodology

![architecture](docs/figures/architecture.png)

### 5.1 Landmarks
MediaPipe Tasks HandLandmarker (float16, 7.5 MB) runs a palm detector and then a landmark regressor, giving 21 points per hand. The legacy `mp.solutions.hands` API used by the original code is deprecated.

Landmarks are wrist-centred and scaled by the wrist–middle-MCP length:

$$q_i = (p_i - p_0)\,/\,\lVert p_9 - p_0 \rVert$$

### 5.2 Features (original 86-d vector, kept)

| Group | Count | Definition |
|---|---|---|
| Coordinates | 63 | the normalised $q_i$ (x, y, z) |
| Fingertip distances | 10 | $\lVert q_a - q_b\rVert$ over pairs of fingertips |
| Tip–wrist distances | 5 | $\lVert q_{tip}\rVert$ |
| Bend angles | 5 | $\theta=\arccos\frac{(q_{MCP}-q_{PIP})\cdot(q_{tip}-q_{PIP})}{\lVert\cdot\rVert\lVert\cdot\rVert}$ |
| Palm normal | 3 | $n = (q_5 \times q_{17})/\lVert\cdot\rVert$ |

![features](docs/figures/features.png)

### 5.3 Models

- **Baselines.** Majority class; multinomial logistic regression; random forest (300 trees).
- **XGBoost (original design).** Additive trees $F(x)=\sum_m \eta f_m(x)$ fitted to the gradient of the multi-class log-loss, with regulariser $\Omega(f)=\gamma T+\tfrac12\lambda\lVert w\rVert^2$. Settings: depth 6, $\eta=0.1$, up to 1,500 rounds, early stopping after 50 rounds (it stopped at 189).
- **LightGBM.** 63 leaves, $\eta=0.08$, early stopping.
- **MLP** on the 21 × 2 normalised points. 115 k parameters.
- **Hand-graph GCN.** $\hat A = D^{-1/2}(A+I)D^{-1/2}$ over the skeleton, plus a learnable $B$. Each layer computes $H \leftarrow H + \mathrm{GELU}(W(\hat A+B)\,\mathrm{LN}(H))$. 4 layers, width 96, readout [mean ‖ max]. 64 k parameters.
- **Landmark Transformer.** One token per joint (MLP embedding + learned joint-identity embedding), plus a [CLS] token. 4 pre-LN layers, d = 96, 4 heads. 314 k parameters. Attention is
  $\mathrm{Attention}(Q,K,V)=\mathrm{softmax}(QK^\top/\sqrt{d_k})V$.

**Training the neural models.**

- Loss: cross-entropy with label smoothing $\varepsilon=0.1$:
  $L=-\sum_c y'_c\log\mathrm{softmax}(z)_c,\; y'_c=(1-\varepsilon)\mathbb 1[c=y]+\varepsilon/C$.
- Optimiser: AdamW (lr 2·10⁻³, weight decay 0.05) with a one-cycle schedule, batch 512, gradient clipping 1.0.
- Length: 15 epochs (CPU budget), early stopping on validation macro-F1.
- Augmentation: rotation ±10°, scale ±10 %, jitter σ = 1 %, left/right mirroring.

### 5.4 Calibration and run-time decision

**Temperature scaling.** $\hat p=\mathrm{softmax}(\log p/T)$, with $T$ fitted by minimising NLL on the validation users. Fitted values:

| Model | T | Meaning |
|---|---|---|
| Transformer | 0.72 | under-confident because of label smoothing |
| MLP | 0.68 | under-confident because of label smoothing |
| GCN | 0.62 | under-confident because of label smoothing |
| XGBoost | 1.14 | slightly over-confident |

**Calibration error.**

$$\mathrm{ECE}=\sum_b \tfrac{|B_b|}{N}\,|\mathrm{acc}(B_b)-\mathrm{conf}(B_b)|$$

computed over 15 bins.

**Run-time decision.**

1. Average the probabilities of the last 5 frames.
2. Fire an event when the confidence is ≥ 0.7, the gesture is new, and at least 2 s have passed (debounce).

### 5.5 Speech, scene, night mode, agent

**Speech.** Whisper (tiny.en / base.en / small.en / large-v3-turbo):

- Input: 80-bin log-Mel spectrogram.
- Architecture: encoder–decoder Transformer.
- Live use adds energy VAD, 3 s chunks and a hallucination filter.
- Metric: $\mathrm{WER}=(S+D+I)/N$, computed after Whisper's English normaliser.

**Scene.** YOLO26n (Ultralytics, 2025) runs every 5 s:

- It is end-to-end, with no NMS step.
- Its boxes become a sentence with directions, e.g. "I see a bottle on your right, 2 people ahead".
- Compared against YOLOv8n (original), YOLO11n and YOLO26s.

**Night mode.** Bilateral filter (d = 7, σ = 40), then a gain that brings the mean brightness to 110 (capped at 12×).

- This was chosen among 6 variants using even-indexed photos only.
- Results are reported on the untouched odd-indexed half.
- The original night-vision modality (a colour negative) is kept for recording, but it is not used for detection.

**Agent.** States IDLE → PROCESSING → RESPONDING; memory of the last 10 messages (5 exchanges) plus the scene.

- **Offline reasoner (default).** Phrase table; object-aware requests; urgent repetition; yes/no answers to the last question. Output is capped at 2 sentences.
- **Optional LLMs.** `ollama:<model>` or `openai:<model>`, with automatic fallback to the offline reasoner.

## 6. Experimental Setup

- CPU only: 4 cores, 15 GB RAM. Python 3.13, PyTorch 2.15, XGBoost 3.4, MediaPipe 1.3, Ultralytics 8.4.
- The model is selected on validation macro-F1. Every test number below is computed once, on the test split.
- Reproduce everything with `bash scripts/run_all_experiments.sh`.

## 7. Results

### 7.1 Gesture recognition (unseen people, 201,119 hands, 34 classes, chance 2.9 %)

| Model | Acc | Macro-F1 | Bal. acc | Top-3 | ECE raw→cal. | Coverage@0.7 | Acc@0.7 | Train (s) | Size (MB) |
|---|---|---|---|---|---|---|---|---|---|
| Majority (chance) | 0.0245 | 0.0014 | 0.0294 | 0.0786 | 0.005→0.005 | 0.000 | – | 0 | 0.00 |
| Logistic regression | 0.9389 | 0.9440 | 0.9501 | 0.9850 | 0.022→0.013 | 0.920 | 0.9717 | 762 | 0.01 |
| Random forest | 0.9474 | 0.9510 | 0.9555 | 0.9888 | 0.040→0.008 | 0.923 | 0.9776 | 121 | 57.83 |
| XGBoost (original) | 0.9520 | 0.9560 | 0.9599 | 0.9905 | 0.009→0.002 | 0.940 | 0.9775 | 196 | 8.17 |
| LightGBM | 0.9495 | 0.9538 | 0.9579 | 0.9896 | 0.015→0.005 | 0.942 | 0.9747 | 120 | 6.57 |
| MLP | 0.9526 | 0.9567 | 0.9607 | 0.9909 | 0.080→0.009 | 0.958 | 0.9726 | 52 | 0.45 |
| Hand-graph GCN | 0.9525 | 0.9570 | 0.9610 | 0.9901 | 0.133→0.011 | 0.961 | 0.9707 | 529 | 0.25 |
| **Landmark Transformer (best by val)** | **0.9539** | **0.9583** | **0.9625** | **0.9910** | 0.073→0.012 | **0.967** | 0.9692 | 2810 | 1.22 |

With 201 k test hands the 95 % interval is about ±0.1 pp. The ranking among the top four models is real, but the gaps are small.

The most frequent confusions are depth-ambiguous pairs:

| True gesture | Predicted as | Rate |
|---|---|---|
| thumb_index2 | thumb_index | 26 % |
| thumb_index | thumb_index2 | 22 % |
| timeout | holy | 6.8 % |
| one | mute | 4.3 % |

![comparison](results/gesture/fig_model_comparison.png)
![confusion](results/gesture/fig_confusion_transformer.png)
![reliability](results/gesture/fig_reliability.png)

**Fairness (Transformer).**

| Group | Accuracy range |
|---|---|
| Gender (female / male) | 96.2 % / 96.0 % |
| Age bands | 95.3 % – 96.6 % |
| Race | 94.2 % (Indian) – 96.3 % (White) |

Hands without demographic annotation score 93.2 %. Per-user accuracy over 2,027 users with ≥ 20 hands:

| Statistic | Accuracy |
|---|---|
| Mean | 94.6 % |
| Median | 96.4 % |
| 10th percentile | 87.1 % |

**Robustness** (20,000 test hands; accuracy):

| Model | clean | jitter 0.05 | jitter 0.1 | rotate 15° | rotate 30° | rotate 45° | occlude index | occlude thumb |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.951 | 0.917 | 0.829 | 0.923 | 0.788 | 0.579 | 0.670 | 0.749 |
| LightGBM | 0.948 | 0.911 | 0.809 | 0.917 | 0.767 | 0.556 | 0.646 | 0.715 |
| MLP | 0.951 | 0.943 | 0.897 | 0.943 | 0.897 | 0.680 | 0.604 | 0.733 |
| GCN | 0.952 | 0.942 | 0.895 | 0.944 | 0.900 | 0.674 | 0.547 | 0.736 |
| Transformer | 0.952 | 0.942 | 0.886 | 0.947 | 0.899 | 0.674 | 0.620 | 0.664 |

The neural models lose about 5 pp at 30° tilt, while the tree models lose about 17–18 pp. Tilt is common with a head-worn camera. Occluding a finger hurts every model.

![robustness](results/gesture/fig_robustness.png)

### 7.2 Ablations
Ablations are evaluated on a class-balanced subset of the test users, 1,000 hands per class (34,000 hands).

**Feature groups** (XGBoost, 2,000 training hands per class):

| Feature set | # features | Accuracy |
|---|---|---|
| all 86 | 86 | 0.957 |
| coords only | 63 | 0.952 |
| geometry only (no coords) | 23 | 0.920 |
| coords + distances | 78 | 0.955 |
| all - palm_normal | 83 | 0.956 |
| all - angles | 81 | 0.955 |

- Coordinates alone already reach 95.2 %. The hand-crafted geometry adds about 0.5 pp.
- Geometry alone is about 3.7 pp worse.
- The palm normal adds almost nothing in 2-D mode, which is expected because its z-based parts are zero.

**Learning curve** (training hands per class; accuracy):

| Hands / class | XGBoost | MLP | Transformer |
|---|---|---|---|
| 100 | 0.929 | 0.937 | 0.929 |
| 300 | 0.944 | 0.948 | 0.948 |
| 1,000 | 0.953 | 0.955 | 0.955 |
| 3,000 | 0.958 | 0.961 | 0.961 |
| 6,000 | 0.961 | 0.962 | – |

Even 100 examples per gesture give about 93 %. Going from 3,000 to 6,000 per class adds ≤ 0.3 pp. This supports the CPU-budget choice of 6,000 rather than all ~29,000. The Transformer was not run at 6,000 here, because the main run already trains it at that size.

**Augmentation** (1,000 per class): on clean test hands it changes nothing measurable.

| Model | With augmentation | Without |
|---|---|---|
| MLP | 0.957 | 0.958 |
| Transformer | 0.955 | 0.955 |

Whether augmentation or the architecture causes the neural models' tilt robustness was not separated.

![ablation](results/ablation/fig_ablation.png)

### 7.3 Speech-to-text (LibriSpeech test-clean, 150 utterances, 40 speakers, 4 CPU threads)

| Model | Params | WER clean | WER babble 5 dB | WER white 10 dB | RTF |
|---|---|---|---|---|---|
| tiny.en | 37 M | 6.1 % | 54.0 % | 13.2 % | 0.040 |
| **base.en (default)** | 72 M | **4.7 %** | 37.1 % | 8.1 % | 0.081 |
| small.en | 241 M | 3.3 % | 17.2 % | 5.7 % | 0.216 |
| large-v3-turbo | 807 M | 1.8 % | 8.3 % | not run | 0.694 |

Streaming base.en in 3 s chunks, as the live app does, gives 19.5 % WER because words are cut at chunk edges. Each chunk takes a median of 432 ms.

### 7.4 Scene detection (coco128, 4 threads; optimistic, see §9)

| Model | Params | mAP50 | mAP50-95 | Median latency |
|---|---|---|---|---|
| YOLOv8n (original) | 3.2 M | 0.606 | 0.447 | 45.9 ms |
| YOLO11n | 2.6 M | 0.674 | 0.505 | 39.6 ms |
| **YOLO26n (default)** | 2.6 M | 0.654 | 0.489 | **28.8 ms** |
| YOLO26s | 10.0 M | 0.754 | 0.573 | 74.8 ms |

### 7.5 Real photos end to end (272 test photos, 329 hands, Transformer)

| Condition | Hand found | Correct when found | End-to-end |
|---|---|---|---|
| Close-up crop (wearable-like) | 97.3 % | 94.7 % | **92.1 %** |
| Full photo | 97.0 % | 92.8 % | 90.0 % |
| Original night-vision (negative) | 4.3 % | 57.1 % | 2.4 % |
| Simulated low light | 25.5 % | 77.4 % | 19.8 % |
| Low light + night mode | 57.4 % | 87.8 % | 50.5 % |

On the held-out half (163 hands), night mode changes:

| Measure | Without night mode | With night mode |
|---|---|---|
| Detection | 27.0 % | 54.6 % |
| End-to-end accuracy | 22.1 % | 46.6 % |

![examples](results/end_to_end/examples.png)

### 7.6 On-device (1 CPU thread)
Classifier latency at batch 1 on 1 thread, measured on a 20,400-hand test subset:

| Classifier | Median ms | Size MB | Acc. (subset) |
|---|---|---|---|
| MLP | 0.17 | 0.45 | 0.963 |
| Logistic regression | 0.29 | 0.01 | 0.951 |
| GCN | 0.30 | 0.25 | 0.963 |
| LightGBM | 0.82 | 6.57 | 0.960 |
| Landmark Transformer | 0.87 | 1.22 | 0.964 |
| XGBoost | 2.27 | 8.17 | 0.962 |
| Random forest | 5.82 | 57.83 | 0.957 |

ONNX export and static INT8 (QDQ, per-channel, calibrated on 1,020 validation hands):

| Model | Median ms | Size MB | Acc. (subset) |
|---|---|---|---|
| transformer fp32 | 0.564 | 1.30 | 0.964 |
| transformer int8 | 1.291 | 0.62 | 0.961 |
| gcn fp32 | 0.109 | 0.25 | 0.963 |
| gcn int8 | 0.169 | 0.12 | 0.960 |
| mlp fp32 | 0.013 | 0.45 | 0.963 |
| mlp int8 | 0.040 | 0.15 | 0.959 |

INT8 makes the models 2–3× smaller for a 0.3–0.4 pp accuracy drop.

- **Dynamic INT8 was rejected.** It was tried first and lost 5–9 pp, or up to 60 pp with per-channel weights.
- **INT8 is slower on this x86 CPU.** The tiny matrices are dominated by quantise/de-quantise overhead. The benefit is expected on NPUs and ARM boards with integer kernels. That is not measured here.

**Other components (1 thread):**

| Component | Result |
|---|---|
| MediaPipe HandLandmarker (480×480 crop) | 19.2 ms median (7.5 MB) |
| Full frame → gesture pipeline (Transformer) | 21.3 ms, **≈ 47 FPS** |
| Offline agent reply | 2 µs |

**Latency budgets:**

- **Gesture → speech ≈ 368 ms.** Most of it is the 5-frame smoothing window (165 ms) and the estimated TTS start (150 ms).
- **Speech → text ≈ 3.4 s.** That is a 3 s buffer plus 432 ms for Whisper.

![latency](results/ondevice/fig_latency.png)

### 7.7 Agent demo
`python scripts/demo.py --conversation` builds a conversation from real inputs:

- HaGRID test photos → MediaPipe → classifier
- LibriSpeech audio → Whisper
- a coco128 image → YOLO26n

See `results/demo/conversation.txt`.

### 7.8 First-person stress test: EgoNRG (head-mounted cameras)

HaGRID photos come from a phone held in front of the person. To test truly head-worn cameras we used **EgoNRG** (Regal et al., 2025, CC0):

- 761 videos from the left-front head-mounted camera
- 32 people, 12 military/industrial arm signals
- 15 fps, 480×640 grayscale, about 2.7 s per clip

Each video was converted to MediaPipe hand-landmark sequences (`scripts/preprocess_egonrg.py`).

**Hand visibility is the bottleneck.**

- MediaPipe finds a hand in only **5.0% of frames**.
- **79% of the videos contain no detected hand at all.**
- Arm-raised signals (Halt, Rally, Stop) are never seen by this camera.
- Gloves and sleeves halve detection again: 1.8% of frames vs 7.2% with bare arms.

A probe of all four cameras for one participant (24 recordings) shows that only the cameras on the signalling arm's side ever see the hand, and only briefly at the image edge:

| Camera | Frames with a hand | Videos with any hand |
|---|---|---|
| LF | 0.0% | 0% |
| LL | 0.0% | 0% |
| RF | 7.6% | 38% |
| RR | 7.0% | 42% |

**Recognition on unseen people** (4 person-disjoint folds of 8 people, class-stratified; chance 8.3 %):

| Model | Accuracy (95 % CI) | Macro-F1 | Fold mean ± std |
|---|---|---|---|
| Majority (train prior) | 0.084 (0.066–0.106) | 0.023 | 0.084 ± 0.001 |
| Pooled statistics + logistic regression | 0.218 (0.190–0.249) | 0.193 | 0.218 ± 0.015 |
| Pooled statistics + XGBoost | 0.201 (0.174–0.231) | 0.204 | 0.201 ± 0.012 |
| Pooled + HaGRID-model probabilities + LR | 0.223 (0.195–0.254) | 0.218 | 0.223 ± 0.007 |
| Sequence BiGRU | 0.201 (0.174–0.231) | 0.196 | 0.201 ± 0.024 |
| Sequence Transformer | 0.212 (0.184–0.242) | 0.203 | 0.211 ± 0.036 |

All learned models reach 20–22 %, and their 95 % intervals overlap, so none is clearly better. The highest pooled accuracy is 22.3% (Pooled + HaGRID-model probabilities + LR). That is well above the 8.4 % majority baseline, but far from the HaGRID result. With a hand visible in so few frames, the models have little more to go on than when and where a hand briefly appears.

This is reported as a **negative result**. A landmark-based recogniser needs the hand in front of the camera. Arm signals outside the field of view need one of:

- a wider or downward-looking camera
- a wrist IMU
- a pixel-based video model

EgoNRG's segmentation masks suit that last option.

![egonrg](results/egonrg/fig_egonrg.png)

## 8. Results Reported in the Original Project

The original README reported these numbers. They come from a private FPV dataset with a random (not person-disjoint) split. That data is lost, so the numbers **cannot be reproduced**, and we list them only for reference.

- Gesture accuracy 88–93 %, F1 0.87–0.92
- 20–30 FPS
- Whisper base WER < 5 % on clear speech
- YOLOv8n mAP@0.5 85–90 %
- 2–5 s end-to-end latency with an API LLM

All numbers in §7 were measured in this rebuild.

## 9. Discussion

**Landmarks carry nearly all the information.** Learned models span only 93.9–95.4 %. The neural models are therefore not mainly about accuracy. Their advantages are:

- 7–30× smaller size
- much better tolerance to rotation
- no hand-crafted features

The original XGBoost remains a strong, very well calibrated baseline.

**The weakest link is detection.** In the full chain, finding the hand in the dark limits accuracy, not classifying it. Brightening alone amplifies sensor noise and made detection worse. Denoising first roughly doubles it.

**Speech in babble.** Speech recognition degrades sharply when other people are talking. small.en halves base.en's error there, at 2.7× the compute.

**coco128 is optimistic.** Its images come from the YOLO training set, so the mAP values are only valid for comparing models. COCO val2017 is served over plain HTTP only, which the sandbox proxy blocks.

## 10. Limitations

- HaGRID is phone-camera, front-facing data. The first-person view is only approximated by close-up crops. On real head-mounted video (EgoNRG, §7.8) the hand is rarely in view, and landmark-based recognition reaches only 20–22 %.
- Only 2-D landmarks are available, so depth-dependent pairs stay confused.
- Gestures are static; continuous sign language is out of scope.
- CPU budget: 6,000 hands per class and 15 epochs. The learning curve suggests only small further gains.
- Low light is simulated. Latency was measured on a cloud CPU, not on glasses hardware.
- There was no user study with deaf or non-verbal users.

## 11. Future Work

- Evaluate on first-person data where the hand is in front of the camera (EgoGesture, on request) and on recordings from real smart glasses (`scripts/collect_dataset.py`). For arm signals outside the view, add a pixel-based video model or a wrist IMU.
- Recognise dynamic gestures with a temporal Transformer over landmark sequences, and add Indian Sign Language.
- Personalise with a few shots per new user, to lift the worst-performing users.
- Add a directional microphone or speech enhancement, and streaming Whisper with overlapping chunks.
- Deploy the INT8 ONNX models on a Raspberry Pi 5 or Jetson, and measure power.

## 12. References

1. A. Nuzhdin et al. HaGRIDv2: 1M Images for Static and Dynamic Hand Gesture Recognition. arXiv:2412.01508, 2024.
2. A. Kapitanov et al. HaGRID – HAnd Gesture Recognition Image Dataset. WACV, 2024.
3. F. Zhang et al. MediaPipe Hands: On-device Real-time Hand Tracking. CVPR Workshops, 2020.
4. T. Chen, C. Guestrin. XGBoost: A Scalable Tree Boosting System. KDD, 2016.
5. G. Ke et al. LightGBM. NeurIPS, 2017.
6. A. Vaswani et al. Attention Is All You Need. NeurIPS, 2017.
7. S. Yan, Y. Xiong, D. Lin. ST-GCN. AAAI, 2018.
8. C. Guo et al. On Calibration of Modern Neural Networks. ICML, 2017.
9. A. Radford et al. Robust Speech Recognition via Large-Scale Weak Supervision (Whisper). ICML, 2023.
10. V. Panayotov et al. LibriSpeech. ICASSP, 2015.
11. G. Jocher, J. Qiu et al. Ultralytics YOLO (YOLOv8, YOLO11, YOLO26), 2023–2026.
12. T.-Y. Lin et al. Microsoft COCO. ECCV, 2014.
13. World Health Organization. Deafness and hearing loss, fact sheet.
14. F. Regal et al. EgoNRG: An Egocentric Multi-View Hand-Arm Segmentation and Classification Dataset for Real-World HRI in Military and Industrial Settings. Texas Data Repository, 2025, doi:10.18738/T8/DC4J0Q.
