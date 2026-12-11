"""Static closing chapters of the project guide (code walkthrough, glossary, references).

Imported by docs/build_guide_pdf.py; uses its helper functions (H1, H2, P, SIMPLE, TECH, NOTE, CODE, TABLE, BUL).
"""


def add_tail(g, best_name, best_acc, xgb_acc):
    H1, H2, P, SIMPLE, TECH, NOTE, CODE, TABLE, BUL = (g["H1"], g["H2"], g["P"], g["SIMPLE"], g["TECH"], g["NOTE"],
                                                       g["CODE"], g["TABLE"], g["BUL"])
    story, Paragraph, S, KeepTogether, Spacer = g["story"], g["Paragraph"], g["S"], g["KeepTogether"], g["Spacer"]

    # ============================================================== code walkthrough
    H1("Code Walkthrough")
    SIMPLE("The code is organised like a kitchen: <font face='DVM'>scripts/</font> are the recipes you run "
           "(download, train, evaluate), <font face='DVM'>src/voxwear/</font> holds the reusable tools those recipes "
           "use, <font face='DVM'>tests/</font> checks that the tools work, and <font face='DVM'>results/</font> holds "
           "what came out of the oven.")
    TABLE([["File", "Purpose"],
           ["scripts/download_data.py", "Resumable downloads (HTTP Range + retries): HaGRID annotations, a few real HaGRID "
            "photos pulled out of the 40 GB zips with range requests (remotezip), LibriSpeech test-clean, coco128."],
           ["scripts/preprocess_hagrid.py", "Parses 102 annotation JSON files one at a time (< 3 GB RAM) into one "
            "compressed array file: landmarks, label, split, user, bbox, age/gender/race."],
           ["src/voxwear/features.py", "86-d feature vector (vectorised), landmark normalisation, augmentation."],
           ["src/voxwear/data.py", "Split loading, per-class sub-sampling, LandmarkSet.subset, synthetic hands."],
           ["src/voxwear/models.py", "LandmarkMLP, HandGCN, LandmarkTransformer."],
           ["src/voxwear/train.py", "Tree and neural training loops, temperature scaling, model bundles."],
           ["src/voxwear/metrics.py", "Accuracy, macro-F1, top-3, ECE, reliability curve, selective accuracy."],
           ["src/voxwear/gesture.py", "GesturePredictor (any saved model), HandTracker (MediaPipe Tasks), "
            "GestureRecognizer (threshold + smoothing)."],
           ["src/voxwear/intents.py", "Gesture → intent → default sentence table."],
           ["src/voxwear/agent.py", "Memory, offline reasoner, Ollama / OpenAI back-ends with fallback, post-processing."],
           ["src/voxwear/speech.py", "Whisper STT with VAD and hallucination filter; TTS with fall-backs."],
           ["src/voxwear/environment.py", "YOLO26n detection → spatial sentence."],
           ["src/voxwear/nightvision.py", "Night-vision modality, low-light simulation, night-mode enhancement."],
           ["src/voxwear/pipeline.py", "Frame → sentence pipeline with per-stage timing; event debouncer."],
           ["scripts/train_gesture.py", "Trains/evaluates any model on HaGRID, synthetic or your own recordings."],
           ["scripts/analyze_gesture.py", "Tables, confusion matrix, calibration, fairness, robustness figures."],
           ["scripts/run_ablation.py", "Feature-group ablation, learning curve, augmentation on/off."],
           ["scripts/eval_speech.py / eval_vision.py", "Whisper and YOLO benchmarks on real data."],
           ["scripts/eval_images.py", "Real photos → MediaPipe → classifier, day / night / low-light."],
           ["scripts/benchmark_ondevice.py", "Latency, size, ONNX + INT8, latency budget."],
           ["scripts/demo.py, main.py", "Headless demo on real data; live multi-threaded assistant."],
           ["scripts/collect_dataset.py", "Record your own FPV gestures (RGB + night-vision + landmarks)."]],
          [5.0, 11.6])
    H2("The feature extractor (vectorised)")
    CODE("""pts = lm - lm[:, :1]                                   # wrist-centred
pts = pts / np.linalg.norm(pts[:, 9], axis=-1)[:, :, None]   # scale: wrist -> middle MCP
coords = pts.reshape(len(pts), -1)                     # 63
d_tt = np.linalg.norm(pts[:, A] - pts[:, B], axis=-1)  # 10 fingertip pairs
d_wt = np.linalg.norm(pts[:, TIPS], axis=-1)           # 5 tip-wrist
cos = (v1 * v2).sum(-1) / (|v1| |v2|);  angles = arccos(cos)   # 5 bend angles
normal = cross(pts[:, 5], pts[:, 17]) / |...|          # 3 palm normal  -> 86 total""")
    H2("The Transformer forward pass")
    CODE("""h = self.inp(x) + self.joint                 # (B, 21, 96): point embedding + joint identity
h = torch.cat([self.cls.expand(B, -1, -1), h], 1)   # prepend [CLS] -> (B, 22, 96)
h = self.encoder(h)                          # 4 x (pre-LN multi-head self-attention + FFN)
return self.head(self.norm(h[:, 0]))         # [CLS] -> 34 logits""")
    H2("One frame through the pipeline")
    CODE("""lm, hand = tracker.landmarks(frame)           # MediaPipe Tasks, 21 x 3
p = predictor.predict_proba(lm)                # model + temperature scaling
avg = mean(last 5 p);  g = labels[argmax(avg)]
if avg.max() >= 0.7 and debounce(g, now):      # stable, confident, new gesture
    reply = agent.respond(gesture={g, intent_of(g), conf})   # memory + scene
    tts.say(reply)""")
    H2("How to run everything")
    CODE("""pip install -r requirements.txt
python scripts/download_data.py --hagrid --librispeech --coco128
python scripts/preprocess_hagrid.py
python scripts/train_gesture.py --models all          # trees + neural nets
python scripts/analyze_gesture.py
bash scripts/run_all_experiments.sh                   # every number in the report
python scripts/demo.py --conversation                 # headless demo on real data
python main.py                                        # live: webcam + microphone
pytest -q""")

    # ============================================================== glossary
    H1("Glossary")
    GLOSS = [
        ("Agent (agentic AI)", "A component that keeps state (memory), reasons over several inputs and decides what to do."),
        ("Augmentation", "Random but label-preserving changes to training data (rotation, scaling, mirroring)."),
        ("Balanced accuracy", "Mean per-class recall; fair when classes differ in size."),
        ("Calibration / ECE", "How well confidence matches accuracy; expected calibration error measures the gap."),
        ("[CLS] token", "Extra learned token whose final state summarises the whole input of a Transformer."),
        ("Confusion matrix", "Table of true vs predicted classes."),
        ("Debouncing", "Ignoring repeated or too-frequent events so the device does not repeat itself."),
        ("Early stopping", "Stop training when validation performance stops improving."),
        ("FPV", "First-person view: camera at the wearer's eyes, looking at their own hands."),
        ("GCN", "Graph convolutional network; passes information along the edges of a graph (here: bones)."),
        ("Gradient boosting", "Adding small trees one by one, each correcting the errors of the sum so far."),
        ("Handedness", "Whether a detected hand is left or right."),
        ("INT8 quantisation", "Storing weights as 8-bit integers to shrink and speed up a model."),
        ("Label smoothing", "Training targets of 1−ε for the true class and ε/C elsewhere; reduces over-confidence."),
        ("Landmark", "A keypoint on the hand (wrist, joints, fingertips): 21 in MediaPipe."),
        ("Macro-F1", "Average over classes of the harmonic mean of precision and recall."),
        ("mAP@0.5 / 0.5:0.95", "Mean average precision of a detector at IoU 0.5 / averaged over IoU 0.5–0.95."),
        ("ONNX", "Open format for neural networks that runs in many on-device runtimes."),
        ("RTF", "Real-time factor: processing time / audio duration (< 1 means faster than real time)."),
        ("Self-attention", "Each token computes weighted sums of all tokens, weights from query-key similarity."),
        ("SNR", "Signal-to-noise ratio in dB; 5 dB means the speech is about 3× stronger than the noise (power)."),
        ("Subject-independent", "Evaluation where the test people never appear in training."),
        ("Temperature scaling", "Post-hoc calibration: softmax(logits / T)."),
        ("TTS / STT", "Text-to-speech / speech-to-text."),
        ("VAD", "Voice activity detection: deciding whether a buffer contains speech."),
        ("WER", "Word error rate = (substitutions + deletions + insertions) / reference words."),
        ("Whisper", "OpenAI's encoder-decoder Transformer speech recogniser."),
        ("YOLO", "'You Only Look Once' single-stage object detectors (Ultralytics)."),
    ]
    TABLE([["Term", "Meaning"]] + [[a, b] for a, b in GLOSS], [4.4, 12.2])

    # ============================================================== references
    H1("References")
    for ref in [
        "A. Nuzhdin, A. Nagaev, A. Sautin, A. Kapitanov, K. Kvanchiani. HaGRIDv2: 1M Images for Static and Dynamic "
        "Hand Gesture Recognition. arXiv:2412.01508, 2024.",
        "A. Kapitanov, K. Kvanchiani, A. Nagaev, R. Kraynov, A. Makhliarchuk. HaGRID – HAnd Gesture Recognition Image "
        "Dataset. WACV, 2024.",
        "F. Zhang et al. MediaPipe Hands: On-device Real-time Hand Tracking. CVPR Workshops, 2020.",
        "T. Chen, C. Guestrin. XGBoost: A Scalable Tree Boosting System. KDD, 2016.",
        "G. Ke et al. LightGBM: A Highly Efficient Gradient Boosting Decision Tree. NeurIPS, 2017.",
        "A. Vaswani et al. Attention Is All You Need. NeurIPS, 2017.",
        "S. Yan, Y. Xiong, D. Lin. Spatial Temporal Graph Convolutional Networks (ST-GCN). AAAI, 2018.",
        "T. Kipf, M. Welling. Semi-Supervised Classification with Graph Convolutional Networks. ICLR, 2017.",
        "C. Guo, G. Pleiss, Y. Sun, K. Weinberger. On Calibration of Modern Neural Networks. ICML, 2017.",
        "A. Radford et al. Robust Speech Recognition via Large-Scale Weak Supervision (Whisper). ICML, 2023.",
        "V. Panayotov, G. Chen, D. Povey, S. Khudanpur. LibriSpeech: an ASR corpus based on public domain audio "
        "books. ICASSP, 2015.",
        "G. Jocher, J. Qiu et al. Ultralytics YOLO (YOLOv8, YOLO11, YOLO26). github.com/ultralytics/ultralytics, 2023–2026.",
        "T.-Y. Lin et al. Microsoft COCO: Common Objects in Context. ECCV, 2014.",
        "World Health Organization. Deafness and hearing loss, fact sheet.",
    ]:
        story.append(Paragraph(ref, S["bullet"], bulletText="•"))
