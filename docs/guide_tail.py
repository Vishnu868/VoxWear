"""Static closing chapters of the project guide (code walkthrough, viva, glossary, references).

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

    # ============================================================== viva
    H1("Likely Viva Questions (with Answers)")
    QA = [
        ("What problem does VoxWear solve?",
         "Two-way communication for people who cannot speak or hear: it speaks a sentence for the wearer's hand "
         "gesture and transcribes nearby speech, using memory and the visible scene to make replies context-aware."),
        ("Why landmarks instead of raw images?",
         "21 points are a compact, privacy-preserving, background- and skin-tone-independent representation; a "
         "classifier on them is tiny and fast. The heavy vision work is done once by MediaPipe."),
        ("Why HaGRIDv2?",
         "It is the largest public gesture set (1.08 M images, 64 k people with landmarks), it ships MediaPipe "
         "landmarks, it is collected with phone cameras close to the hand, and it has a person-level split."),
        ("What does subject-independent mean and why does it matter?",
         "No person in the test set appears in training. A random split lets the model memorise individual hands "
         "and overstates accuracy; a wearable will always meet new users."),
        ("The original code used a random 80/20 split. What is wrong with that?",
         "Frames of the same person (often near-duplicates) land in both train and test, which inflates accuracy. "
         "The rebuild splits by user_id and asserts there is no overlap."),
        ("Explain the 86 features.",
         "63 wrist-centred, scale-normalised coordinates, 10 fingertip-pair and 5 tip-wrist distances, 5 finger bend "
         "angles and the 3-d palm normal from the cross product of index-MCP and pinky-MCP vectors."),
        ("Why is z zero?",
         "HaGRID provides 2-D landmarks. To keep training and run-time features identical, live MediaPipe z is "
         "discarded as well (2-D mode)."),
        ("Which model is best and why?",
         f"{best_name} ({best_acc}) chosen by validation macro-F1; the original XGBoost reached {xgb_acc}. "
         "See the results chapter for the comparison and the cost in size and latency."),
        ("How does self-attention help for hands?",
         "Each joint attends to all others with learned weights, so relations like thumb-tip-to-index-tip (ok) or "
         "fingertip-to-palm (fist) are modelled directly, regardless of their distance along the skeleton."),
        ("What is a GCN doing here?",
         "Message passing along the bones: each joint's feature is updated from its skeletal neighbours using the "
         "normalised adjacency plus a learnable correction."),
        ("What is temperature scaling?",
         "Dividing the log-probabilities by one scalar T fitted on validation data; it changes confidence but not "
         "the predicted class, and reduces calibration error (ECE)."),
        ("Why a 0.7 threshold?",
         "It is the original VoxWear design: below 0.7 the device stays silent. With calibrated probabilities the "
         "threshold has a meaning (≈70 % expected accuracy at the boundary); the coverage/accuracy trade-off is "
         "plotted in the results."),
        ("What did you find about night vision?",
         "The negative/green 'night-vision' image breaks MediaPipe hand detection (it is trained on normal RGB). In "
         "dark scenes, denoising before brightening (bilateral filter + auto gain) is what restores detection."),
        ("Why YOLO26n instead of YOLOv8n?",
         "Benchmarked on the same images and CPU: newer generations give similar or better mAP at lower latency; "
         "YOLO26 is NMS-free (end-to-end), which simplifies deployment."),
        ("Why Whisper base.en by default?",
         "Best accuracy/latency trade-off on CPU among tiny/base/small/turbo: a 3 s chunk is transcribed well under "
         "3 s, so the system keeps up in real time."),
        ("How does the agent work without an internet connection?",
         "The offline reasoner combines the intent, the last spoken question in memory and the YOLO scene "
         "description with explicit rules (e.g. drink request + visible bottle → ask for the bottle; repeated pain → "
         "escalate). LLM back-ends are optional and fall back to it on failure."),
        ("What safety measures exist?",
         "Offensive and no-gesture classes are never spoken; urgent intents always contain a request for help; "
         "replies are limited to two sentences; low-confidence gestures are not spoken."),
        ("How did you evaluate fairness?",
         "Accuracy split by HaGRID's auto-annotated gender, race and age groups, plus the per-person accuracy "
         "distribution."),
        ("What are the main limitations?",
         "HaGRID gestures are static hand shapes, not a full sign language; landmarks are 2-D; the hand annotations "
         "come from an older MediaPipe; scene and speech benchmarks are small; no user study with the target users."),
        ("Did you test on real first-person (head-mounted) video?",
         "Yes, as a stress test on EgoNRG (761 head-mounted videos, 32 people, 12 arm signals). MediaPipe sees a hand "
         "in only about 5 % of frames because the arm signals happen outside the side-facing cameras, often with "
         "gloves; landmark models reach 20–22 % (majority 8.4 %). Lesson: a landmark system needs the hand in front "
         "of the camera; out-of-view signals need another sensor or a pixel-based video model."),
        ("How would you deploy it on glasses?",
         "Export the classifier to ONNX/INT8 (done, static INT8 calibrated, < 1 MB), run MediaPipe on the device GPU/NPU, stream audio to "
         "an on-device Whisper (or a smaller distilled model), and keep the agent offline with an optional LLM."),
    ]
    for q, a in QA:
        story.append(KeepTogether([Paragraph(f"<b>Q: {q}</b>", S["body"]),
                                   Paragraph(f"<font color='#2E7D4F'><b>A:</b></font> {a}", S["body"]),
                                   Spacer(1, 3)]))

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
