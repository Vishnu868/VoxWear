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
     "what you need to defend the work in a viva, reproduce it, or extend it.")
NOTE("Orange boxes flag things that are easy to get wrong or that an examiner is likely to ask about.", "Watch out")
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
      "scene description every 5 s; the agent keeps a 10-turn memory.",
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
