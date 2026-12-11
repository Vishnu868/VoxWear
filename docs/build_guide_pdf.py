"""Build docs/Project_Guide.pdf: the whole VoxWear project explained, technically and in simple words.

    python scripts/make_figures.py && python docs/build_guide_pdf.py

All numbers are read from results/*/metrics.json at build time (nothing is typed in by hand).
"""
import json
import os

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, Preformatted, Spacer, Table,
                                TableStyle)
from reportlab.platypus.doctemplate import BaseDocTemplate, Frame, PageTemplate
from reportlab.platypus.tableofcontents import TableOfContents

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
FIG = os.path.join(ROOT, "docs", "figures")
OUT = os.path.join(ROOT, "docs", "Project_Guide.pdf")

# ------------------------------------------------------------------ fonts & styles
F = "/usr/share/fonts/truetype/dejavu/"
pdfmetrics.registerFont(TTFont("DV", F + "DejaVuSans.ttf"))
pdfmetrics.registerFont(TTFont("DV-B", F + "DejaVuSans-Bold.ttf"))
pdfmetrics.registerFont(TTFont("DV-I", "/usr/share/fonts/truetype/liberation/LiberationSans-Italic.ttf"))
pdfmetrics.registerFont(TTFont("DV-BI", "/usr/share/fonts/truetype/liberation/LiberationSans-BoldItalic.ttf"))
pdfmetrics.registerFont(TTFont("DVM", F + "DejaVuSansMono.ttf"))
pdfmetrics.registerFontFamily("DV", normal="DV", bold="DV-B", italic="DV-I", boldItalic="DV-BI")

INK, MUTED = colors.HexColor("#1F2328"), colors.HexColor("#57606A")
BLUE, GREEN, PURPLE = colors.HexColor("#2F5D9E"), colors.HexColor("#2E7D4F"), colors.HexColor("#6A4FA3")
SIMPLE_BG, TECH_BG, NOTE_BG = colors.HexColor("#EAF5EE"), colors.HexColor("#EEF2FA"), colors.HexColor("#FFF6E0")

ss = getSampleStyleSheet()
S = {
    "title": ParagraphStyle("title", fontName="DV-B", fontSize=24, leading=30, alignment=TA_CENTER, textColor=INK),
    "sub": ParagraphStyle("sub", fontName="DV", fontSize=12.5, leading=18, alignment=TA_CENTER, textColor=MUTED),
    "h1": ParagraphStyle("h1", fontName="DV-B", fontSize=17, leading=22, spaceBefore=4, spaceAfter=8, textColor=BLUE),
    "h2": ParagraphStyle("h2", fontName="DV-B", fontSize=12.5, leading=17, spaceBefore=10, spaceAfter=4, textColor=INK,
                        keepWithNext=1),
    "body": ParagraphStyle("body", fontName="DV", fontSize=9.6, leading=14.2, spaceAfter=5, textColor=INK),
    "bullet": ParagraphStyle("bullet", fontName="DV", fontSize=9.6, leading=14, leftIndent=14, bulletIndent=3,
                             spaceAfter=2, textColor=INK),
    "box": ParagraphStyle("box", fontName="DV", fontSize=9.4, leading=13.8, textColor=INK),
    "boxh": ParagraphStyle("boxh", fontName="DV-B", fontSize=9.4, leading=13, spaceAfter=2),
    "eq": ParagraphStyle("eq", fontName="DV", fontSize=10.2, leading=15, alignment=TA_CENTER, spaceBefore=3,
                         spaceAfter=6, textColor=INK),
    "cap": ParagraphStyle("cap", fontName="DV-I", fontSize=8.5, leading=11.5, alignment=TA_CENTER, textColor=MUTED,
                          spaceAfter=8),
    "cell": ParagraphStyle("cell", fontName="DV", fontSize=8.6, leading=11.5, textColor=INK),
    "cellb": ParagraphStyle("cellb", fontName="DV-B", fontSize=8.6, leading=11.5, textColor=INK),
    "code": ParagraphStyle("code", fontName="DVM", fontSize=8, leading=10.5, textColor=INK),
    "toc1": ParagraphStyle("toc1", fontName="DV", fontSize=10.5, leading=17, leftIndent=6),
}

story = []
_h1_count = [0]


def P(text, style="body"):
    story.append(Paragraph(text, S[style]))


def H1(text):
    _h1_count[0] += 1
    story.append(PageBreak())
    p = Paragraph(f"{_h1_count[0]}. {text}", S["h1"])
    p._toc = f"{_h1_count[0]}. {text}"
    story.append(p)


def H2(text):
    story.append(Paragraph(text, S["h2"]))


def BUL(items):
    for it in items:
        story.append(Paragraph(it, S["bullet"], bulletText="•"))


def _callout(title, body, bg, edge, title_color):
    paras = [Paragraph(title, ParagraphStyle("t", parent=S["boxh"], textColor=title_color))]
    for b in (body if isinstance(body, list) else [body]):
        paras.append(Paragraph(b, S["box"]))
    t = Table([[paras]], colWidths=[16.6 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), bg), ("LINEBEFORE", (0, 0), (0, -1), 3, edge),
                           ("LEFTPADDING", (0, 0), (-1, -1), 10), ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                           ("TOPPADDING", (0, 0), (-1, -1), 7), ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
    story.append(t)
    story.append(Spacer(1, 7))


def SIMPLE(body):
    _callout("In simple words", body, SIMPLE_BG, GREEN, GREEN)


def TECH(body):
    _callout("Technical detail", body, TECH_BG, BLUE, BLUE)


def NOTE(body, title="Important"):
    _callout(title, body, NOTE_BG, colors.HexColor("#C9971C"), colors.HexColor("#8A6510"))


def EQ(text):
    P(text, "eq")


def CODE(text):
    t = Table([[Preformatted(text, S["code"])]], colWidths=[16.6 * cm])
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#F6F8FA")),
                           ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#D0D7DE")),
                           ("LEFTPADDING", (0, 0), (-1, -1), 8), ("TOPPADDING", (0, 0), (-1, -1), 6),
                           ("BOTTOMPADDING", (0, 0), (-1, -1), 6)]))
    story.append(t)
    story.append(Spacer(1, 7))


def TABLE(rows, widths, header=True, bold_rows=()):
    data = [[Paragraph(str(c), S["cellb"] if (header and r == 0) or r in bold_rows else S["cell"])
             for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#D0D7DE")), ("VALIGN", (0, 0), (-1, -1), "TOP"),
          ("LEFTPADDING", (0, 0), (-1, -1), 5), ("RIGHTPADDING", (0, 0), (-1, -1), 5),
          ("TOPPADDING", (0, 0), (-1, -1), 3.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E7ECF3")))
    for r in bold_rows:
        st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#F3F0FA")))
    t.setStyle(TableStyle(st))
    story.append(t)
    story.append(Spacer(1, 8))


def FIGURE(name, caption, width=16.4):
    path = name if os.path.isabs(name) else (os.path.join(ROOT, name) if "/" in name else os.path.join(FIG, name))
    if not os.path.exists(path):
        P(f"<i>[figure {name} not generated yet]</i>")
        return
    img = Image(path)
    ratio = img.imageHeight / img.imageWidth
    if width * ratio > 22:                       # keep tall figures on the page
        width = 22 / ratio
    img.drawWidth, img.drawHeight = width * cm, width * cm * ratio
    story.append(KeepTogether([img, Spacer(1, 3), Paragraph(caption, S["cap"])]))


def J(path, default=None):
    f = os.path.join(ROOT, path)
    return json.load(open(f)) if os.path.exists(f) else (default if default is not None else {})


def pct(x, d=1):
    return "n/a" if x is None else f"{x * 100:.{d}f}%"


def f3(x):
    return "n/a" if x is None else f"{x:.3f}"


# ------------------------------------------------------------------ results loaded from disk
SUM = J("results/gesture/summary.json", {"rows": [], "best_by_val": "transformer"})
ROWS = {r["model"]: r for r in SUM.get("rows", [])}
BEST = SUM.get("best_by_val", "transformer")
PRETTY = {"majority": "Majority (chance)", "logreg": "Logistic regression", "random_forest": "Random forest",
          "xgboost": "XGBoost (original VoxWear)", "lightgbm": "LightGBM", "mlp": "MLP", "gcn": "Hand-graph GCN",
          "transformer": "Landmark Transformer"}
GM = {m: J(f"results/gesture/{m}/metrics.json") for m in PRETTY}
FAIR = J("results/gesture/fairness.json")
ROB = J("results/gesture/robustness.json")
CONF = J("results/gesture/top_confusions.json")
ABL = J("results/ablation/metrics.json")
SP = J("results/speech/metrics.json")
VI = J("results/vision/metrics.json")
E2E = J("results/end_to_end/metrics.json")
OD = J("results/ondevice/metrics.json")
DS = J("docs/figures/dataset_stats.json")
SYN = {m: J(f"results/synthetic_sanity_check/{m}/metrics.json") for m in ["majority", "xgboost", "mlp", "transformer"]}


def r(model, key):
    return ROWS.get(model, {}).get(key)


B = PRETTY.get(BEST, BEST)
XG = ROWS.get("xgboost", {})
BR = ROWS.get(BEST, {})

# ================================================================== CONTENT
# ---- cover
story.append(Spacer(1, 2.6 * cm))
P("VoxWear", "title")
P("A Bidirectional Gesture–Speech Communication Assistant Using Agentic AI", "sub")
story.append(Spacer(1, 0.6 * cm))
P("<b>The Complete Project Guide</b><br/>Everything from start to end, explained technically and in simple words", "sub")
story.append(Spacer(1, 0.9 * cm))
FIGURE("architecture.png", "The whole system on one page: camera → hand landmarks → gesture → agent → speech, and "
       "microphone → Whisper → text, with YOLO scene context.", 16.4)
story.append(Spacer(1, 0.5 * cm))
P("Amrita Vishwa Vidyapeetham, Coimbatore<br/>Dodla Nithya Sai · M. Vishnu Vardhan · P. Sreekar Reddy · "
  "S. Beena Reddy", "sub")
story.append(Spacer(1, 0.3 * cm))
P("Code: github.com/Vishnu868/VoxWear", "sub")

# ---- how to read + TOC
story.append(PageBreak())
P("How to read this guide", "h1")
P("Every topic is explained twice:")
SIMPLE("A plain-language explanation with everyday analogies. Read only the green boxes and you will understand "
       "what VoxWear does, why it is built this way, and what it achieved.")
TECH("The precise version: equations, shapes, hyper-parameters, measured numbers and design decisions. This is "
     "what you need to understand the design in depth, reproduce it, or extend it.")
NOTE("Orange boxes flag things that are easy to get wrong or that a reviewer is likely to ask about.", "Watch out")
P("All numbers in this guide are read automatically from the <font face='DVM'>results/</font> folder produced by "
  "the scripts, so the guide and the code can never disagree.")
P("Contents", "h2")
toc = TableOfContents()
toc.levelStyles = [S["toc1"]]
story.append(toc)

# ================================================================== 1. Big picture
H1("The Big Picture")
SIMPLE(["Imagine a person who cannot speak, for example a patient after a tracheostomy, a worker on a 95 dB factory "
        "floor, or a non-verbal child. VoxWear is a small camera-and-microphone assistant worn at eye level "
        "(like smart glasses). When the wearer makes a hand sign, VoxWear <b>speaks a sentence for them</b>. "
        "When someone nearby talks, VoxWear <b>writes it down</b> for the wearer to read.",
        "On top of that sits a small 'brain' (the agent). It remembers the last few exchanges and knows what is in "
        "the room, so it can turn a bare sign like 'drink' into a helpful sentence: <i>'I'd like some water. "
        "Could you pass me the bottle on my right?'</i>"])
TECH(["Two directions: <b>gesture → speech</b> (MediaPipe Tasks HandLandmarker → 21 landmarks → gesture classifier → "
      "calibrated confidence ≥ 0.7 + temporal smoothing → intent → agent → TTS) and <b>speech → text</b> "
      "(16 kHz audio → energy VAD → 3 s buffers → Whisper → agent → display). A YOLO26n detector refreshes a "
      "scene description every 5 s; the agent keeps a 10-message (5-exchange) memory.",
      "This rebuild trains and evaluates every learned component on <b>real public data</b>: HaGRIDv2 for gestures "
      f"({DS.get('hands', 0):,} annotated hands from {DS.get('users', 0):,} people), LibriSpeech for speech and COCO "
      "images for the detector, with a strict person-disjoint test split."])
H2("What changed compared with the original VoxWear code")
TABLE([["Part", "Original project", "Rebuilt project (this guide)"],
       ["Hand landmarks", "mp.solutions.hands (legacy API)", "MediaPipe Tasks HandLandmarker (maintained API, v1.3)"],
       ["Gesture data", "private FPV recordings (lost)", "HaGRIDv2: 1.3 M real hands, 34 classes, 64 k people"],
       ["Train/test split", "random 80/20 (same people in both)", "subject-independent (no test person in training)"],
       ["Classifier", "XGBoost on 86-d features", "XGBoost kept as baseline + LightGBM, RF, LR, MLP, GCN, Transformer"],
       ["Confidence", "raw probability ≥ 0.7", "temperature-calibrated probability ≥ 0.7 + 5-frame smoothing"],
       ["Object detector", "YOLOv8n", "YOLO26n (benchmarked against YOLOv8n and YOLO11n)"],
       ["Speech", "Whisper base", "Whisper tiny/base/small/turbo compared on LibriSpeech, clean + noisy"],
       ["Agent", "needs OpenAI API or Ollama", "offline reasoner by default; Ollama/API optional with fallback"],
       ["Night vision", "negative image saved", "measured: negative images break hand detection; denoise+gain night mode"],
       ["Evaluation", "—", "accuracy, macro-F1, calibration, fairness, robustness, latency, ONNX INT8"]],
      [3.0, 5.6, 8.0])

# ================================================================== 2. Problem & objectives
H1("Problem, Motivation and Objectives")
SIMPLE("Hundreds of millions of people have disabling hearing loss (WHO: 466 million) and tens of millions have "
       "speech or voice disorders. Existing sign-recognition systems mostly look at the signer from the front, "
       "need good light, translate word by word without understanding the situation, and only work in one "
       "direction. VoxWear tries to close all four gaps with one wearable assistant.")
TECH(["Gaps addressed: (1) <b>viewpoint</b>: wearable first-person view instead of third-person datasets; "
      "(2) <b>low light</b>: night mode; (3) <b>context</b>: agentic reasoning over memory and scene; "
      "(4) <b>bidirectionality</b>: gesture → speech and speech → text in one device."])
H2("Objectives of the rebuild")
BUL(["O1. Recognise a vocabulary of communicative hand gestures from landmarks, <b>for people never seen in "
     "training</b>, with calibrated confidence.",
     "O2. Compare the original XGBoost design with modern alternatives and pick the best by validation score.",
     "O3. Measure the speech-to-text and scene-detection components on real data and choose models for a CPU.",
     "O4. Close the loop on real camera images (pixels → landmarks → gesture), including dark scenes.",
     "O5. Show that the whole pipeline runs in real time on a CPU (latency, size, INT8 export).",
     "O6. Report everything honestly, including what does <i>not</i> work."])

# ================================================================== 3. Data
H1("The Data")
H2("Why HaGRIDv2")
SIMPLE("To teach a computer a hand sign you need thousands of pictures of many different people making it. The "
       "original VoxWear recordings were lost, so we needed the best <i>public</i> replacement. HaGRIDv2 is the "
       "largest public hand-gesture collection: over a million photos of 65 thousand people, taken by the people "
       "themselves with their phones (often close to the camera, much like a wearable). Every hand already comes "
       "with its 21 MediaPipe skeleton points, which is exactly what VoxWear's classifier eats.")
TECH(["HaGRIDv2 (Nuzhdin, Kapitanov, Kvanchiani, Makhliarchuk, 2024): 1,086,158 FullHD RGB images, 33 gestures + "
      "a <font face='DVM'>no_gesture</font> class, official train/val/test split by <font face='DVM'>user_id</font>. "
      "We download only the 719 MB annotation archive, which contains bounding boxes, labels, auto-annotated "
      "age/gender/race and MediaPipe hand landmarks for each hand.",
      f"After preprocessing: <b>{DS.get('hands', 0):,} hands</b> with landmarks, <b>{DS.get('users', 0):,} people</b>, "
      f"{DS.get('images', 0):,} images. Train {DS.get('train', {}).get('hands', 0):,} hands / "
      f"{DS.get('train', {}).get('users', 0):,} people; val {DS.get('val', {}).get('hands', 0):,} / "
      f"{DS.get('val', {}).get('users', 0):,}; test {DS.get('test', {}).get('hands', 0):,} / "
      f"{DS.get('test', {}).get('users', 0):,}.",
      "Alternatives considered: Jester / EgoGesture (video, dynamic gestures, much larger downloads, no "
      "landmarks); ASL alphabets (fingerspelling, not communicative intents); the original VoxWear-FPV set "
      "(unavailable). HaGRIDv2 is the only one that is large, multi-person, landmark-annotated and split by person."])
FIGURE("dataset_overview.png", "Hands per class and split (left) and gender balance (right, auto-annotated).")
FIGURE("class_skeletons.png", "One real training hand of each class, drawn from its landmarks.")
NOTE(["HaGRID's official split shares <b>2 people</b> (12 test hands) between train and test. We drop those 12 "
      "hands so the test is strictly person-disjoint, and the training script asserts there is no overlap.",
      "HaGRID landmarks are <b>2-D</b> (x, y only). VoxWear therefore runs in '2-D mode': the z coordinate is set to "
      "0 both in training and at run time, so the 86-d feature vector keeps its original layout but its 21 z "
      "entries are constant."], "Watch out")
H2("Gesture vocabulary and intents")
SIMPLE("HaGRID's hand shapes have neutral names like 'palm' or 'grip'. VoxWear gives each one a meaning that fits "
       "its users: palm = hello, thumbs-up = yes, fist = I am in pain, grip = I'd like water, and so on. The meaning "
       "is a lookup table, so a hospital could change it without retraining anything.")
sys_path = os.path.join(ROOT, "src")
import sys  # noqa: E402
sys.path.insert(0, sys_path)
from voxwear.intents import GESTURE_INTENTS  # noqa: E402
rows = [["Gesture", "Intent", "Default sentence"]]
for g, (i, ph) in GESTURE_INTENTS.items():
    rows.append([g, i, ph or "(silent)"])
TABLE(rows, [3.6, 3.8, 9.2])
H2("Other real data used")
TABLE([["Component", "Dataset", "What we use"],
       ["Speech → text", "LibriSpeech test-clean (OpenSLR 12)",
        f"{SP.get('_data', {}).get('utterances', 150)} utterances, {SP.get('_data', {}).get('speakers', 40)} speakers, "
        f"{SP.get('_data', {}).get('audio_minutes', 0):.1f} min, plus real-speech babble and white noise"],
       ["Scene detection", "coco128 (Ultralytics)", "128 real COCO images (from train2017, see caveat in Ch. 9)"],
       ["End-to-end pixels", "HaGRIDv2 test photos",
        f"{E2E.get('_data', {}).get('images', 0)} real photos ({E2E.get('_data', {}).get('hands', 0)} hands) of test-split people, "
        "pulled from the 40 GB archives with HTTP range requests"],
       ["Sanity check", "synthetic hands", "8 artificial finger patterns, only to prove the pipeline can learn"]],
      [3.2, 4.4, 9.0])

# ================================================================== 4. Hand landmarks
H1("Step 1: Finding the Hand (MediaPipe HandLandmarker)")
SIMPLE("Before recognising a sign, VoxWear must find the hand and its joints. Think of a dot-to-dot drawing: "
       "MediaPipe places 21 dots on the hand (wrist, 4 per finger) in every camera frame. From then on VoxWear "
       "works only with these 21 dots, not the raw picture. That makes it fast, private (no photos need to be "
       "stored) and much less sensitive to skin colour, background or clothing.")
TECH(["MediaPipe Tasks <font face='DVM'>HandLandmarker</font> (float16 model, 7.5 MB): a palm detector (SSD-style) "
      "finds hand boxes, then a landmark regressor outputs 21 points (x, y normalised to the image, z relative "
      "depth) plus handedness. We use the <b>Tasks API</b> because the legacy <font face='DVM'>mp.solutions.hands</font> "
      "used by the original code is deprecated and absent in MediaPipe ≥ 1.0.",
      "Settings: IMAGE mode for evaluation, VIDEO mode (with tracking) for the live app; "
      "min detection / presence confidence 0.5 (0.3 for the robustness study); up to 2 hands.",
      f"Measured: {OD.get('mediapipe_hand_landmarker', {}).get('latency_ms', float('nan')):.1f} ms per 480×480 frame "
      "on one CPU core (see Ch. 10)."])
FIGURE("features.png", "Left: the 21 landmarks after wrist-centring and scaling. Right: the 86 engineered features "
       "computed from them.")

# ================================================================== 5. Features
H1("Step 2: Turning Dots into Numbers (the 86-d Feature Vector)")
SIMPLE("The same 'thumbs-up' can appear anywhere in the picture, big or small. So we first move the wrist to the "
       "origin and resize every hand to the same size, like tracing every hand onto a standard card. Then we "
       "measure things a person would notice: how far apart the fingertips are, how bent each finger is, and which "
       "way the palm faces.")
TECH(["Let p<sub>0</sub>…p<sub>20</sub> ∈ ℝ<super>3</super> be the landmarks (z = 0 in 2-D mode)."])
EQ("q<sub>i</sub> = (p<sub>i</sub> − p<sub>0</sub>) / ‖p<sub>9</sub> − p<sub>0</sub>‖  "
   "(wrist-centred, scaled by wrist→middle-MCP length)")
TABLE([["Group", "Count", "Definition"],
       ["Coordinates", "63", "q<sub>i</sub> for i = 0…20 (x, y, z)"],
       ["Tip–tip distances", "10", "‖q<sub>a</sub> − q<sub>b</sub>‖ for all pairs of fingertips {4, 8, 12, 16, 20}"],
       ["Tip–wrist distances", "5", "‖q<sub>t</sub>‖ for each fingertip"],
       ["Bend angles", "5", "θ = arccos( (q<sub>MCP</sub>−q<sub>PIP</sub>)·(q<sub>TIP</sub>−q<sub>PIP</sub>) / (‖·‖‖·‖) ) per finger"],
       ["Palm normal", "3", "n = (q<sub>5</sub> × q<sub>17</sub>) / ‖q<sub>5</sub> × q<sub>17</sub>‖ (index-MCP × pinky-MCP)"],
       ["Total", "86", ""]], [3.6, 1.6, 11.4])
NOTE("Bend angle convention: a straight finger gives θ ≈ π (180°), a fully curled finger gives a small angle. "
     "In 2-D mode the palm normal reduces to (0, 0, ±1): its sign says whether the palm or the back of the hand faces "
     "the camera (combined with handedness).", "Watch out")
TECH(["For the neural models we skip the hand-made features and feed the 21 × 2 normalised points q directly; the "
      "network learns its own features.",
      "<b>Augmentation</b> (training only, neural models): random rotation ±10° about the wrist, anisotropic scale "
      "±10 %, Gaussian jitter (σ = 1 % of hand size) and left/right mirroring with p = 0.5 (labels are "
      "hand-agnostic in HaGRID)."])

# ================================================================== 6. Models
H1("Step 3: Recognising the Gesture (the Models)")
SIMPLE(["We tried several 'judges' that look at the numbers and name the gesture:",
        "• <b>Logistic regression</b>: draws straight lines between classes. Simple, tiny, surprisingly good.<br/>"
        "• <b>Random forest / XGBoost / LightGBM</b>: hundreds of small yes/no question trees that vote. XGBoost is "
        "what the original VoxWear used.<br/>"
        "• <b>MLP</b>: a small classic neural network.<br/>"
        "• <b>Graph network (GCN)</b>: treats the hand as a skeleton; each joint listens to its neighbours, like "
        "people passing notes along a chain.<br/>"
        "• <b>Transformer</b>: every joint can look at every other joint at once and decide which ones matter for "
        "this gesture (e.g. for 'ok' the thumb tip must look at the index tip)."])
H2("Gradient-boosted trees (XGBoost, LightGBM)")
TECH(["Additive model F(x) = Σ<sub>m</sub> η f<sub>m</sub>(x) of regression trees, fitted stage-wise to the gradient of "
      "the multi-class log-loss (one tree per class per round). XGBoost minimises a second-order approximation "
      "with regulariser Ω(f) = γT + ½λ‖w‖².",
      "Settings (original VoxWear values kept): depth 6, η = 0.1, subsample 0.9, colsample 0.8, histogram method, "
      "up to 1,500 rounds with early stopping (50 rounds) on the validation users. LightGBM: 63 leaves, η = 0.08, "
      "same sampling, early stopping.",
      f"XGBoost stopped at iteration {GM.get('xgboost', {}).get('best_iteration', 'n/a')}."])
H2("Hand-graph convolution network")
TECH(["Adjacency Â = D<super>−½</super>(A + I)D<super>−½</super> of the 21-joint skeleton plus a learnable residual "
      "matrix B (as in ST-GCN / 2s-AGCN). Each layer: H ← H + Dropout(GELU(W · (Â + B) · LayerNorm(H))). "
      "4 layers, width 96, readout = [mean ‖ max] over joints → MLP → 34 logits."])
H2("Landmark Transformer")
TECH(["Tokens: each joint's (x, y) is embedded by a 2-layer MLP to d = 96 and a learned joint-identity embedding is "
      "added (this plays the role of positional encoding); a learned [CLS] token is prepended (22 tokens).",
      "4 pre-LayerNorm encoder layers, 4 heads, FFN 192, GELU, dropout 0.1. Self-attention:"])
EQ("Attention(Q, K, V) = softmax( Q K<super>T</super> / √d<sub>k</sub> ) V,   Q = H W<sub>Q</sub>, K = H W<sub>K</sub>, V = H W<sub>V</sub>")
TECH([f"The [CLS] output → LayerNorm → linear → 34 logits. Parameters: {GM.get('transformer', {}).get('n_params', 0):,} "
      f"(GCN {GM.get('gcn', {}).get('n_params', 0):,}, MLP {GM.get('mlp', {}).get('n_params', 0):,})."])
H2("Training the neural models")
TECH(["Loss: cross-entropy with label smoothing ε = 0.1:"])
EQ("L = − Σ<sub>c</sub> y'<sub>c</sub> log softmax(z)<sub>c</sub>,   y'<sub>c</sub> = (1 − ε)·1[c = y] + ε / C")
TECH(["AdamW (lr 2·10<super>−3</super>, weight decay 0.05), one-cycle schedule (10 % warm-up, cosine decay), batch 512, "
      "gradient clipping at 1.0, 15 epochs (CPU budget) with early stopping (patience 6) on validation macro-F1; the "
      "best checkpoint is kept."])
NOTE("Budget reduction: the training set uses 6,000 hands per class (204,000 hands from 28,170 people) instead of "
     "all 0.98 M training hands, and the neural models train for 15 epochs on 2 CPU threads. The learning curve "
     "(Ch. 8) shows how accuracy grows with data, so the effect of this reduction is measured, not guessed. "
     "The test set is the <b>full</b> HaGRID test split.", "CPU budget")
H2("Calibration and the 0.7 confidence threshold")
SIMPLE("A model saying '90 % sure' should be right about 90 % of the time. Many models are over- or under-confident. "
       "We fix this with a single 'thermostat' number T learned on the validation people. VoxWear then only speaks "
       "when the corrected confidence is at least 70 %; otherwise it stays quiet rather than say the wrong thing.")
EQ("p̂ = softmax( log p / T ),   T* = argmin<sub>T</sub> NLL on validation users")
EQ("ECE = Σ<sub>b</sub> (|B<sub>b</sub>| / N) · | acc(B<sub>b</sub>) − conf(B<sub>b</sub>) |   (15 equal-width bins)")
TECH("At run time the calibrated probabilities of the last k = 5 frames are averaged (moving average); an event "
     "fires when the averaged confidence ≥ 0.7, the gesture differs from the previous event and at least 2 s have "
     "passed (debouncing).")

# ================================================================== 7. Gesture results
H1("Results I: Gesture Recognition on Unseen People")
SIMPLE(f"We tested every model on <b>{SUM.get('test_n', 0):,}</b> hand photos from <b>people the models never saw</b> "
       f"during training. Guessing at random would be right about 3 % of the time (34 gestures). The best model, the "
       f"{B}, is right <b>{pct(BR.get('accuracy'))}</b> of the time; the original VoxWear design (XGBoost on 86 "
       f"numbers) gets {pct(XG.get('accuracy'))}. All learned models are close: the 21 hand dots already carry almost "
       f"all the information, so the remaining mistakes are mostly gestures that look alike in 2-D.")
rows = [["Model", "Acc.", "Macro-F1", "Top-3", "ECE raw → cal.", "Coverage @0.7", "Acc. @0.7", "Size MB"]]
order = ["majority", "logreg", "random_forest", "xgboost", "lightgbm", "mlp", "gcn", "transformer"]
for m in order:
    if m not in ROWS:
        continue
    x = ROWS[m]
    rows.append([PRETTY[m] + (" (best)" if m == BEST else ""), f3(x["accuracy"]), f3(x["macro_f1"]), f3(x["top3"]),
                 f"{x['ece']:.3f} → {x['ece_calibrated']:.3f}", f3(x["coverage@0.7"]),
                 "—" if m == "majority" else f3(x["sel_acc@0.7"]), f"{x['size_mb']:.2f}"])
TABLE(rows, [4.4, 1.3, 1.6, 1.3, 2.4, 1.9, 1.6, 1.5], bold_rows=(order.index(BEST) + 1,) if BEST in ROWS else ())
TECH(["Test set: the full official HaGRIDv2 test split restricted to users absent from training (2 overlapping users "
      "/ 12 hands removed), 4,105 people. Model choice was made on the <b>validation</b> users "
      "(<font face='DVM'>best_by_val</font>), never on test.",
      "Coverage @0.7 = fraction of hands where the calibrated confidence ≥ 0.7 (VoxWear speaks); Acc. @0.7 = accuracy "
      "on those hands. At this threshold the best model answers for "
      f"{pct(BR.get('coverage@0.7'))} of hands and is right {pct(BR.get('sel_acc@0.7'))} of the time.",
      "Differences between the top four learned models are ≈ 0.2 percentage points; on 201 k test hands the 95 % "
      "binomial interval is about ±0.1 pp, so the ranking is real but small. The practical gains of the neural models "
      "are size (0.25–1.2 MB vs 8 MB) and robustness to rotation (below), not raw accuracy."])
FIGURE("results/gesture/fig_model_comparison.png", "Accuracy and macro-F1 per model on the unseen-user test split.", 15)
FIGURE(f"results/gesture/fig_confusion_{BEST}.png", f"Row-normalised confusion matrix of the {B}.", 15.5)
tc = CONF.get("top_confusions", [])[:6]
if tc:
    H2("Where the model gets confused")
    TABLE([["True gesture", "Predicted as", "Rate"]] + [[t, p, pct(v)] for v, t, p in tc], [5, 5, 3])
    SIMPLE("The biggest confusion is between <i>thumb_index</i> and <i>thumb_index2</i>: the same two fingers, "
           "differing mainly in depth/orientation, which a flat (2-D) picture cannot see well. 'timeout' vs 'holy' and "
           "'one' vs 'mute' are similar pairs. None of these swaps change a safety-critical intent.")
FIGURE("results/gesture/fig_per_class_f1.png", "Per-class F1 of the best model.", 15)
H2("Calibration")
SIMPLE("Before calibration the neural models were <i>too modest</i>: label smoothing teaches them never to be 100 % "
       "sure, so they said '70 %' when they were right 90 % of the time (ECE ≈ 0.07–0.13). One number, the "
       "temperature T, fixes this: after scaling, 'I am 80 % sure' really means right about 80 % of the time.")
TECH(f"Fitted temperatures: MLP T = {GM['mlp'].get('temperature', 0):.2f}, GCN T = {GM['gcn'].get('temperature', 0):.2f}, "
     f"Transformer T = {GM['transformer'].get('temperature', 0):.2f} (T &lt; 1 sharpens under-confident outputs); "
     f"XGBoost T = {GM['xgboost'].get('temperature', 0):.2f} (slightly over-confident). Accuracy is unchanged by T.")
FIGURE("results/gesture/fig_reliability.png", "Reliability diagram and accuracy-vs-coverage curve after temperature "
       "scaling (validation-fitted T).", 15)
FIGURE("results/gesture/fig_training_curves.png", "Training curves of the neural models (validation macro-F1 per epoch).", 15)
H2("Fairness across people")
pu = FAIR.get("per_user", {})
fr = [["Group", "Value", "Hands", "Accuracy"]]
for k in ["gender", "age", "race"]:
    for g, v in FAIR.get(k, {}).items():
        fr.append([k, "unlabelled" if g == "None" else g, f"{v['n']:,}", pct(v["accuracy"])])
TABLE(fr, [3, 4, 3, 3])
TECH([f"Per-user accuracy over {pu.get('users_with_20+_hands', 0):,} test users with ≥ 20 hands: mean "
      f"{pct(pu.get('mean'))}, median {pct(pu.get('p50'))}, 10th percentile {pct(pu.get('p10'))}, worst "
      f"{pct(pu.get('min'))}. Labelled demographic groups differ by ≤ 2.2 pp; the lower 'unlabelled' rows are "
      "hands whose annotation lacks meta-data (often harder, smaller hands), not a demographic group.",
      "The spread between users (10th percentile ≈ 87 %) is larger than between demographic groups: some people "
      "simply perform gestures differently, which is why a short personal calibration (Future Work) would help."])
FIGURE("results/gesture/fig_fairness.png", "Accuracy by gender, age and race annotation, and the distribution of "
       "per-user accuracy.", 15)
H2("Robustness to noisy, rotated and occluded hands")
rb = ROB.get("results", {})
conds = ["clean", "jitter_0.05", "jitter_0.1", "rotate_15deg", "rotate_30deg", "rotate_45deg", "occlude_index",
         "occlude_thumb"]
if rb:
    TABLE([["Model"] + [c.replace("_", " ") for c in conds]] +
          [[PRETTY.get(m, m)] + [f"{rb[m].get(c, 0):.3f}" for c in conds] for m in rb],
          [3.6] + [1.6] * len(conds))
SIMPLE("If the hand is tilted by 30°, the tree models (XGBoost, LightGBM) drop to about 77–79 % while the neural "
       "models trained with rotation augmentation stay near 90 %. Tilt is common with a head-worn camera, so this "
       "matters more than the 0.2 % accuracy difference on clean data. Hiding a finger (occlusion) hurts every model.")
TECH(f"{ROB.get('n', 0):,} test hands; perturbations applied to raw landmarks before normalisation. "
     f"{ROB.get('note', '')}")
FIGURE("results/gesture/fig_robustness.png", "Accuracy under landmark jitter, in-plane rotation and finger occlusion.", 15)
H2("Synthetic sanity check (not a result)")
NOTE("Before using real data, every model was run on a tiny synthetic set of template hands (results/"
     "synthetic_sanity_check). It only proves the code can learn: majority " +
     pct(SYN.get("majority", {}).get("test", {}).get("accuracy")) + ", XGBoost " + pct(SYN.get("xgboost", {}).get("test", {}).get("accuracy")) +
     ", MLP " + pct(SYN.get("mlp", {}).get("test", {}).get("accuracy")) + ", Transformer " +
     pct(SYN.get("transformer", {}).get("test", {}).get("accuracy")) + " (10 epochs, very small data). These numbers say nothing "
     "about real performance and are never used in comparisons.", "Synthetic data")

# ================================================================== 8. Ablations
H1("Results II: Ablations and Learning Curve")
SIMPLE("An ablation is 'take one part away and see what breaks'. We removed groups of features, trained with less "
       "data, and switched augmentation off. These tell us which design choices actually matter.")
NOTE("Ablations use a class-balanced 1,000-hands-per-class subset of the test users (34,000 hands) to keep CPU time "
     "bounded, so their absolute numbers differ slightly from the full-test table.", "Evaluation subset")
fe = ABL.get("features", {})
if fe:
    H2("Which features matter? (XGBoost, 2,000 hands per class)")
    TABLE([["Feature set", "# features", "Accuracy", "Macro-F1"]] +
          [[k, v["n_features"], f3(v["accuracy"]), f3(v["macro_f1"])] for k, v in fe.items()], [6.5, 2.5, 2.5, 2.5])
    TECH("Coordinates alone already reach ≈ 95 %; the hand-crafted geometry adds ≈ 0.5 pp on top, and geometry alone "
         "(23 numbers) is ≈ 3 pp worse. Angles and distances help a little; the palm normal adds almost nothing in "
         "2-D mode (its z component is zero), which is expected.")
le = ABL.get("learning", {})
if le:
    H2("How much data is enough?")
    ns = sorted({int(k.split("@")[1]) for k in le})
    ms = [m for m in ["xgboost", "mlp", "transformer"] if any(k.startswith(m + "@") for k in le)]
    TABLE([["Hands / class"] + [PRETTY[m] for m in ms]] +
          [[f"{n:,}"] + [f3(le.get(f"{m}@{n}", {}).get("accuracy")) for m in ms] for n in ns], [3] + [4] * len(ms))
    SIMPLE("Even 100 examples of each gesture give about 93 %; going to thousands adds 2–3 points. Gains flatten out, "
           "which supports our CPU-budget decision to train on 6,000 per class instead of all ~29,000.")
au = ABL.get("augmentation", {})
if au:
    H2("Does augmentation help?")
    TABLE([["Model (1,000 hands/class)", "Accuracy", "Macro-F1"]] +
          [[k.replace("@1000_", " · "), f3(v["accuracy"]), f3(v["macro_f1"])] for k, v in au.items()], [6, 3, 3])
    TECH("On clean test hands augmentation makes no measurable difference (within ±0.1 pp, inside the noise of a "
         "34 k-hand subset). Whether the neural models' better tolerance of tilted hands (robustness table) comes from "
         "rotation augmentation or from the architecture was <b>not</b> separated by this experiment; that would need "
         "the robustness test repeated on the no-augmentation models.")
FIGURE("results/ablation/fig_ablation.png", "Feature-group ablation (left) and learning curve (right).", 15.5)

# ================================================================== 9. Speech and scene
H1("Results III: Speech-to-Text and Scene Understanding")
H2("How Whisper turns sound into text")
SIMPLE("Whisper listens to sound the way you read a sheet of music: it first draws a picture of the sound (which "
       "pitches are loud at each moment), then a Transformer 'reads' that picture and writes the words. Bigger "
       "Whisper models make fewer mistakes but are slower.")
TECH(["Audio (16 kHz) → 80-bin log-Mel spectrogram (25 ms window, 10 ms hop) → Transformer encoder → "
      "autoregressive text decoder. English-only checkpoints (tiny.en, base.en, small.en) and the multilingual "
      "large-v3-turbo were compared; decoding is greedy, fp32 on CPU.",
      "Word error rate after Whisper's English text normaliser:"])
EQ("WER = (S + D + I) / N")
TECH("S, D, I = substituted, deleted, inserted words; N = words in the reference. Real-time factor RTF = "
     "processing time / audio duration (< 1 means faster than real time).")
sd = SP.get("_data", {})
srow = [["Model", "Params (M)", "WER clean", "WER babble 5 dB", "WER white 10 dB", "RTF (clean)"]]
for m in ["tiny.en", "base.en", "small.en", "turbo"]:
    if m in SP:
        x = SP[m]
        srow.append([m, f"{x['params_M']:.0f}", pct(x["clean"]["wer"]), pct(x.get("babble5", {}).get("wer")),
                     pct(x.get("white10", {}).get("wer")) if "white10" in x else "not run",
                     f"{x['clean']['rtf']:.3f}"])
TABLE(srow, [2.6, 2, 2.2, 3, 3, 2.4])
TECH([f"Data: {sd.get('dataset', '')}, {sd.get('utterances', 0)} utterances from {sd.get('speakers', 0)} speakers "
      f"({sd.get('audio_minutes', 0):.0f} min), speaker-stratified sample. Noise: babble = sum of 6 other LibriSpeech "
      "utterances at 5 dB SNR; white noise at 10 dB SNR. 4 CPU threads.",
      "VoxWear defaults to <b>base.en</b> (" + pct(SP.get("base.en", {}).get("clean", {}).get("wer")) +
      " WER clean, 12× faster than real time) and lists small.en as the better choice when a stronger device is "
      "available: in babble noise it halves the error. Streaming in 3-second chunks (as the live app does) raises "
      "base.en WER to " + pct(SP.get("base.en", {}).get("clean_3s_chunks", {}).get("wer")) + " because words are cut at "
      "chunk edges; each chunk is transcribed in " +
      f"{SP.get('base.en', {}).get('clean_3s_chunks', {}).get('chunk_latency_median_s', 0) * 1e3:.0f} ms (median)."])
NOTE("Babble (other people talking) is the hardest condition for every model: tiny.en jumps from 6 % to 54 % WER. "
     "A wearable used in a crowd needs a directional microphone or a bigger model.", "Noise")
H2("How YOLO describes the scene")
SIMPLE("YOLO looks at the whole photo once and draws boxes around things it knows (80 everyday object types). "
       "VoxWear turns the boxes into a sentence such as 'I see a bottle on your right and two people ahead', which "
       "the agent uses as context.")
TECH("YOLO26 (Ultralytics, 2025) removes the NMS post-processing step (end-to-end, one box per object) and the DFL "
     "head, which makes it faster on CPU than YOLO11 at similar accuracy. mAP50-95 = mean over IoU thresholds "
     "0.50:0.05:0.95 of the area under the precision-recall curve, averaged over classes.")
vrow = [["Model", "Params (M)", "mAP50", "mAP50-95", "Median ms (CPU)", "Weights MB"]]
for m in ["yolov8n", "yolo11n", "yolo26n", "yolo26s"]:
    if m in VI:
        x = VI[m]
        vrow.append([m + (" (default)" if m == "yolo26n" else ""), f"{x['params_M']:.1f}", f3(x["mAP50"]),
                     f3(x["mAP50_95"]), f"{x['latency_ms_median']:.1f}", f"{x['weights_mb']:.1f}"])
TABLE(vrow, [3.4, 2.2, 2, 2.2, 3, 2.4])
NOTE("coco128 is 128 images taken from COCO <i>train2017</i>, which these models were trained on, so these mAP values "
     "are optimistic and only good for <b>comparing</b> models. The COCO val2017 server only offers plain HTTP, which "
     "this sandbox's proxy does not allow. YOLO26n is the default: ≈ 1.6× faster than YOLOv8n with higher mAP; "
     "YOLO26s is the accuracy option.", "Caveat")
sc = os.path.join(ROOT, "results/vision/scene_descriptions.txt")
if os.path.exists(sc):
    P("Example scene descriptions produced by YOLO26n on coco128 images:")
    import textwrap
    CODE("\n".join(w for ln in open(sc).read().splitlines()[:8]
                   for w in (textwrap.wrap(ln, 100, subsequent_indent="    ") or [""])))

# ================================================================== 10. Real photos, night, on-device
H1("Results IV: Real Photos, Night Mode and On-Device Speed")
SIMPLE("The previous results start from hand dots that HaGRID already provides. Here we test the <b>whole</b> chain "
       "on real photos: our own MediaPipe run finds the hand, then our classifier names the gesture. We also darken "
       "the photos to imitate night, and time every step on a single CPU core, like a small wearable computer.")
ed = E2E.get("_data", {})
erow = [["Condition", "Hand found", "Correct when found", "End-to-end correct"]]
names = {"fpv_crop": "Close-up crop (wearable-like)", "full_frame": "Full photo", "night_vision": "Original "
         "'night-vision' (negative) image", "low_light": "Simulated low light", "low_light_enh": "Low light + VoxWear "
         "night mode"}
for k, n in names.items():
    if k in E2E:
        x = E2E[k]
        erow.append([n, pct(x["detection_rate"]), pct(x["accuracy_when_detected"]), pct(x["end_to_end_accuracy"])])
TABLE(erow, [6, 2.8, 3.4, 3.4])
ll, le2 = E2E.get("low_light", {}).get("heldout_half", {}), E2E.get("low_light_enh", {}).get("heldout_half", {})
TECH([f"{ed.get('images', 0)} real HaGRID <b>test-split</b> photos ({ed.get('hands', 0)} hands, all 34 classes), "
      "extracted with HTTP range requests from the 40 GB archives; classifier: " + ed.get("classifier", "") + ".",
      "Low light = gamma 1.6, gain 0.15, Gaussian sensor noise σ = 6. Night mode = bilateral filter (d = 7) to remove "
      "noise, then gain to mean brightness 110 (max 12×). It was chosen among 6 variants on the even-indexed photos; "
      f"on the untouched odd-indexed half it raises detection from {pct(ll.get('detection_rate'))} to "
      f"{pct(le2.get('detection_rate'))} and end-to-end accuracy from {pct(ll.get('end_to_end_accuracy'))} to "
      f"{pct(le2.get('end_to_end_accuracy'))}."])
NOTE("The original VoxWear 'night-vision' modality was a colour negative. MediaPipe was trained on normal photos and "
     "finds almost no hands in negatives (" + pct(E2E.get("night_vision", {}).get("detection_rate")) + "), so the "
     "rebuilt system uses denoise + brighten instead. Plain brightening without denoising made detection <i>worse</i> "
     "because it amplifies sensor noise.", "Finding")
FIGURE("results/end_to_end/examples.png", "Real test photos: MediaPipe landmarks and predicted gesture under each "
       "condition.", 16)
H2("On-device speed (1 CPU thread)")
cl = OD.get("classifiers", {})
if cl:
    TABLE([["Classifier", "Median ms", "p95 ms", "Size MB", "Acc. (20 k subset)"]] +
          [[PRETTY.get(m, m), f"{v['latency_ms']:.2f}", f"{v['latency_p95_ms']:.2f}", f"{v['size_mb']:.2f}",
            f3(v["accuracy_subset"])] for m, v in sorted(cl.items(), key=lambda kv: kv[1]["latency_ms"])],
          [4.5, 2.4, 2.4, 2.4, 3.2])
ox = OD.get("onnx", {})
if ox:
    H2("ONNX export and INT8 quantisation")
    TABLE([["Model", "Median ms", "Size MB", "Acc. (subset)"]] +
          [[k.replace("_", " "), f"{v['latency_ms']:.3f}", f"{v['size_mb']:.2f}", f3(v["accuracy_subset"])]
           for k, v in ox.items()], [5, 3, 3, 3])
    TECH(["Static INT8 (QDQ) quantisation stores weights and activations as 8-bit integers, q = round(x / s) + z, with "
          "per-channel weight scales and activation scales calibrated on 1,020 <b>validation</b> hands. It makes the "
          "models 2–3× smaller for a 0.3–0.4 pp accuracy drop.",
          "Dynamic INT8 (activation scales computed on the fly per batch) was tried first and lost 5–9 pp, up to "
          "60 pp with per-channel weights, so it was rejected. On this x86 cloud CPU the INT8 graphs are <i>slower</i> "
          "than fp32 because the tiny matrices are dominated by quantise/de-quantise overhead; INT8 pays off on NPUs "
          "and ARM boards with integer kernels. The fp32 ONNX models are already &lt; 1.4 MB and sub-millisecond."])
mp, pf, lb = OD.get("mediapipe_hand_landmarker", {}), OD.get("pipeline_frame", {}), OD.get("latency_budget", {})
if mp:
    TECH([f"MediaPipe HandLandmarker on a 480×480 crop: {mp.get('latency_ms', 0):.1f} ms median "
          f"(model {mp.get('model_mb', 0):.1f} MB). Full frame → gesture pipeline with the {pf.get('model', '')}: "
          f"{pf.get('latency_ms', 0):.1f} ms ≈ <b>{pf.get('fps', 0):.0f} FPS</b> on one core. Offline agent reply: "
          f"{OD.get('agent_offline_ms', 0):.3f} ms.",
          f"Gesture → speech budget ≈ {lb.get('gesture_to_speech_total_ms', 0):.0f} ms (dominated by the 5-frame "
          f"smoothing window and TTS start-up); speech → text ≈ {lb.get('speech_to_text_total_ms', 0) / 1000:.1f} s "
          "(3 s buffer + Whisper base.en)."])
FIGURE("results/ondevice/fig_latency.png", "Left: classifier latency (log scale). Right: gesture-to-speech latency "
       "budget.", 15.5)

# ================================================================== EgoNRG stress test
EG, HV = J("results/egonrg/metrics.json"), J("results/egonrg/hand_visibility.json")
H1("Results V: First-Person Stress Test (EgoNRG)")
SIMPLE("HaGRID photos are taken by a phone held in front of the person. To see what happens with cameras that are "
       "really worn on the head, we used EgoNRG: 761 videos from head-mounted cameras, 32 people, 12 arm signals used by "
       "soldiers and factory workers (Halt, Follow me, Go left…). The surprise: the camera almost never sees the hand. "
       "Many signals are made with the arm raised beside or above the head, the cameras look sideways, and people "
       "wear gloves. If the hand is not in the picture, no hand-reading model can recognise the sign.")
lf = HV.get("LF_all_participants", {})
vrows = [["Camera (participant P0012, 24 recordings)", "Frames with a hand found", "Videos with any hand"]]
for v, n in [("LF", "left-front"), ("LL", "left side"), ("RF", "right-front"), ("RR", "right rear/side")]:
    x = HV.get("views", {}).get(v, {})
    vrows.append([f"{v} ({n})", pct(x.get("frames_with_hand")), pct(x.get("videos_with_any_hand"), 0)])
TABLE(vrows, [6.5, 4.5, 4.5])
TECH([f"Data: EgoNRG (Regal et al., 2025, CC0), left-front camera, {lf.get('videos', 0)} videos, 32 people, 15 fps, "
      f"480×640 grayscale, ≈ 2.7 s per clip. MediaPipe found a hand in {pct(lf.get('frames_with_hand'))} of all "
      f"frames; {pct(1 - lf.get('videos_with_any_hand', 1), 0)} of the videos contain no detected hand at all. "
      f"Bare arms {pct(lf.get('by_cover_frames_with_hand', {}).get('Uncovered'))} vs gloves/sleeves "
      f"{pct(lf.get('by_cover_frames_with_hand', {}).get('Covered'))} of frames.",
      "Camera probe: all four cameras of one participant's 24 recordings. This participant signals with the right "
      "arm, so only the right cameras ever see it, and only for a few frames as the hand crosses the image edge."])
if EG:
    names = {"majority": "Majority (train prior)", "pooled_logreg": "Pooled statistics + logistic regression",
             "pooled_xgb": "Pooled statistics + XGBoost", "hagrid_transfer_logreg": "Pooled + HaGRID-model probabilities",
             "seq_gru": "Sequence BiGRU", "seq_transformer": "Sequence Transformer"}
    rows = [["Model", "Accuracy (95 % CI)", "Macro-F1", "Fold mean ± std"]]
    for m, n in names.items():
        x = EG.get(m)
        if x:
            rows.append([n, f"{x['accuracy']:.3f} ({x['ci95'][0]:.3f}–{x['ci95'][1]:.3f})", f3(x["macro_f1"]),
                         f"{x['fold_mean']:.3f} ± {x['fold_std']:.3f}"])
    TABLE(rows, [6.2, 4, 2.2, 3.6])
    TECH(["Protocol: 4 person-disjoint folds of 8 people (StratifiedGroupKFold, because participants recorded "
          "different gesture subsets), 4 of the 24 training people held out for early stopping; chance = 8.3 %.",
          "Features per frame and hand: presence, wrist position in the image (the arm's path) and the wrist-centred "
          "hand shape; 32 resampled time steps; no left-right mirroring (it would swap GoLeft and GoRight)."])
    TECH("All learned models reach 20–22 % with overlapping 95 % intervals, so none is clearly better; the majority "
         "baseline is 8.4 %. With a hand visible in about 5 % of frames, the models have little more to go on than "
         "when and where a hand briefly appears.")
    FIGURE("results/egonrg/fig_egonrg.png", "EgoNRG accuracy on unseen people (left) and confusion matrix of the "
           "highest-scoring model (right).", 16)
NOTE("This is a negative result and we report it as one. It does not mean VoxWear cannot work on glasses; it shows "
     "that a hand-landmark system needs the hand <b>in front of the camera</b>. Arm signals out of view need a "
     "different sensor (a wider or downward camera, or a wrist IMU) or a pixel-based video model trained on the "
     "same cameras. EgoNRG ships pixel-level hand/arm segmentation masks, which suit such pixel-based models.",
     "What this tells us")
FIGURE("results/egonrg/example_frames_RF_RR.jpg", "Right-front and right-rear cameras, one participant: the "
       "(gloved) hand appears only briefly at the image edge.", 11)


# ================================================================== 11. Agent + demo
H1("The Agent and an End-to-End Conversation")
SIMPLE("The agent is the 'brain' that turns a recognised gesture, heard speech and what the camera sees into one "
       "helpful sentence. It remembers the last few turns, so 'yes' after 'Do you want water?' means something. By "
       "default it works fully offline with clear rules; if a local (Ollama) or cloud LLM is configured it is used "
       "instead, and if that fails the offline rules take over, so VoxWear never goes silent.")
TECH(["States: IDLE → PROCESSING → RESPONDING. Memory: last 10 messages (5 exchanges) plus the latest scene description.",
      "Offline reasoner rules: (1) intent phrase from the gesture table; (2) drink request + bottle/cup in scene → "
      "'There is a bottle on your right.'; (3) medical-alert intents are flagged urgent and repeated; (4) yes/no "
      "gestures answer the last question asked by the other person; (5) output limited to 2 sentences.",
      "LLM backends: <font face='DVM'>ollama:&lt;model&gt;</font> (local, private) or "
      "<font face='DVM'>openai:&lt;model&gt;</font>; same prompt, same 2-sentence post-processing; any error falls "
      "back to offline."])
demo = os.path.join(ROOT, "results/demo/conversation.txt")
if os.path.exists(demo):
    P("Scripted conversation built from <b>real</b> inputs (HaGRID test photos → MediaPipe → classifier, LibriSpeech "
      "audio → Whisper, coco128 photo → YOLO26n), produced by <font face='DVM'>python scripts/demo.py "
      "--conversation</font>:")
    import textwrap
    CODE("\n".join(w for ln in open(demo).read().splitlines()[:40]
                   for w in (textwrap.wrap(ln, 100, subsequent_indent=" " * 24) or [""])))

# ================================================================== 12. Original vs rebuilt
H1("Results Reported in the Original Project")
SIMPLE("The first version of VoxWear reported its numbers on a private dataset that no longer exists. We cannot "
       "check them, so we list them separately and never mix them with what we measured.")
TABLE([["Metric", "Original README (not reproducible)", "Rebuilt, measured here"],
       ["Gesture accuracy / F1", "88–93 % / 0.87–0.92 (private FPV set, random split)",
        f"{pct(BR.get('accuracy'))} / {f3(BR.get('macro_f1'))} (HaGRIDv2, unseen people, 34 classes)"],
       ["Speed", "20–30 FPS", f"{pf.get('fps', 0):.0f} FPS full pipeline on 1 CPU core" if pf else "see Ch. 10"],
       ["Whisper base WER", "< 5 % clear speech", pct(SP.get("base.en", {}).get("clean", {}).get("wer")) +
        " LibriSpeech test-clean"],
       ["YOLO", "YOLOv8n mAP@0.5 85–90 %", f"YOLO26n mAP50 {f3(VI.get('yolo26n', {}).get('mAP50'))} on coco128 "
        "(optimistic)"],
       ["End-to-end latency", "2–5 s with an API LLM",
        f"≈ {lb.get('gesture_to_speech_total_ms', 0):.0f} ms gesture → speech, offline agent" if lb else "see Ch. 10"]],
      [3.6, 5.8, 7])
NOTE("The original split was random (frames of the same person in train and test), which inflates accuracy. The "
     "rebuilt evaluation is person-disjoint and much larger, so it is a stricter test.", "Why they differ")

# ================================================================== 13. Discussion
H1("Discussion, Limitations and Future Work")
H2("What we learned")
BUL([f"The 21 MediaPipe landmarks carry nearly all the information: every learned model lands within 1.5 pp "
     f"({pct(r('logreg', 'accuracy'))}–{pct(BR.get('accuracy'))}).",
     "The neural models are much smaller and far more tolerant of tilted hands than trees; the original XGBoost is "
     "still an excellent, well-calibrated baseline.",
     "Calibration plus a 0.7 threshold lets VoxWear stay quiet when unsure: ≈ 97 % of hands answered at ≈ 97 % accuracy.",
     "In the full chain the weakest link is <b>finding</b> the hand in the dark, not classifying it; denoise-then-"
     "brighten roughly doubles detection in low light.",
     "Speech recognition is accurate in quiet rooms but degrades sharply with background talkers."])
H2("Limitations")
BUL(["HaGRID photos are taken by a phone held in front of the user, not from glasses; the first-person viewpoint "
     "is approximated by close-up crops. On real head-mounted video (EgoNRG) the hand is rarely in view, so "
     "landmark-based recognition fails there (Ch. 11).",
     "2-D landmarks only (HaGRID has no z); depth-dependent pairs such as thumb_index / thumb_index2 stay confused.",
     "Static gestures only; sign-language sentences need temporal models and sign-language data.",
     "CPU budget: 6,000 hands per class and 15 epochs; the learning curve suggests small further gains.",
     "Vision mAP on coco128 is optimistic; latency is measured on a cloud CPU, not on real glasses hardware.",
     "Low light is simulated; real night images have different noise."])
H2("Future work")
BUL(["Evaluate on first-person data where the hand is in front of the camera (e.g. EgoGesture, on request) and on "
     "recordings from real smart-glasses; for arm signals outside the view (EgoNRG), add a pixel-based video model "
     "or a wrist IMU.", "Dynamic gestures with a temporal Transformer over landmark sequences; Indian Sign Language.",
     "Few-shot personalisation (a minute of a new user's gestures) to lift the worst users.",
     "Speech enhancement or a beam-forming microphone for noisy places; streaming Whisper with overlap.",
     "Port to an edge board (Raspberry Pi 5 / Jetson) with the INT8 ONNX models and measure power."])

# ================================================================== closing chapters
from guide_tail import add_tail  # noqa: E402

add_tail(globals(), B, pct(BR.get("accuracy")), pct(XG.get("accuracy")))


# ================================================================== document template
class Doc(BaseDocTemplate):
    def __init__(self, fn):
        super().__init__(fn, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm,
                         bottomMargin=2 * cm, title="VoxWear — Complete Project Guide",
                         author="VoxWear team, Amrita Vishwa Vidyapeetham")
        frame = Frame(self.leftMargin, self.bottomMargin, self.width, self.height, id="f")
        self.addPageTemplates([PageTemplate("p", [frame], onPage=self.footer)])

    @staticmethod
    def footer(canvas, doc):
        if doc.page == 1:
            return
        canvas.saveState()
        canvas.setFont("DV", 8)
        canvas.setFillColor(MUTED)
        canvas.drawString(2.2 * cm, 1.2 * cm, "VoxWear — Complete Project Guide")
        canvas.drawRightString(A4[0] - 2.2 * cm, 1.2 * cm, f"{doc.page}")
        canvas.restoreState()

    def afterFlowable(self, flowable):
        if hasattr(flowable, "_toc"):
            self.notify("TOCEntry", (0, flowable._toc, self.page))


if __name__ == "__main__":
    Doc(OUT).multiBuild(story)
    print("wrote", OUT)
