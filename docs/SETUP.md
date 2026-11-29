# Setup guide

Step by step, from a fresh laptop to the VisionBeat app running on your phone and a model trained on your own data.

## 1. Tools to install (once)

| Tool | Why | Get it |
|---|---|---|
| Git | Download the code | git-scm.com |
| Python 3.11 | Training and the cloud server | python.org (tick "Add to PATH" on Windows) |
| Android Studio | Build and run the Android apps | developer.android.com/studio |
| An Android phone | Stand-in for the glasses | Settings > About phone > tap "Build number" 7 times > Developer options > turn on **USB debugging** |

## 2. Get the code

```bash
git clone https://github.com/vishnu868/voxwear.git
cd voxwear
```

## 3. Install the apps on your phone

**Quickest (no Android Studio needed):** on GitHub, open the repository > **Actions** > the latest green run > **Artifacts** > download `visionbeat-apks`. Unzip it, copy the two `.apk` files to your phone, and open them to install (allow "install unknown apps" when asked).

**With Android Studio:** File > Open > choose the `android` folder. Wait for Gradle sync, plug in the phone, pick `app` (or `recorder`) in the run menu, press Run.

### Try the VisionBeat app

1. Open **VisionBeat**, allow camera and microphone.
2. Press **Wake** (or the phone's volume-up key, which stands in for the glasses' wake button).
3. **Sign → Voice:** hold the phone at your temple, rear camera forward, and raise your hands. The header shows `hands 1` / `hands 2`. Until a sign model is trained, the app only tracks hands.
4. **Captions:** speak near the phone; the words appear in the green "lens" box. Choose English, Telugu or Hindi.
5. **See for me:** needs the cloud server (step 5).

## 4. Python setup (ML pipeline)

```bash
cd ml
python -m venv .venv
```
Activate it: `source .venv/bin/activate` (macOS / Linux) or `.venv\Scripts\activate` (Windows).
```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev,extract,export]"
pytest -q
```

Try the full pipeline on synthetic data (about 2 minutes):
```bash
visionbeat-ml synthetic --out datasets/synthetic --signs 10 --signers 8 --reps 6 --vocab-out datasets/synthetic_vocab.csv
visionbeat-ml index --root datasets/synthetic --out datasets/manifest.csv
visionbeat-ml train --out runs/synthetic --set data.root=datasets/synthetic data.vocab=datasets/synthetic_vocab.csv train.epochs=20
visionbeat-ml evaluate --checkpoint runs/synthetic/best.pt
```

## 5. Cloud server (backend)

You need an Anthropic API key (console.anthropic.com). Keep it secret: never paste it into chat or commit it.

```bash
cd backend
python -m venv .venv
```
Activate the environment as in step 4, then:
```bash
pip install -e ".[dev]"
pytest -q
```
Run it on your laptop. Set the variables (`export` on macOS / Linux; on Windows PowerShell use `$env:NAME="value"`):
```bash
export ANTHROPIC_API_KEY=your-key
export VISIONBEAT_DEVICE_KEYS=my-phone-key
uvicorn app.main:app --host 0.0.0.0 --port 8080
```
In the VisionBeat app: **Settings** > Server URL `http://<your laptop's Wi-Fi IP>:8080`, device key `my-phone-key`. The phone and laptop must be on the same Wi-Fi.

For real use, deploy `backend/` to a cloud host (it includes a Dockerfile, e.g. Google Cloud Run) with HTTPS.

## 6. Train on real sign data

When the dataset person uploads clips (zip files from the Recorder app):

```bash
cd ml
# 1. unzip every zip into datasets/raw/  (folders per signer, .mp4 + .json pairs)
# 2. download MediaPipe's hand model once
curl -L -o hand_landmarker.task https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
# 3. landmarks, splits, training, evaluation
visionbeat-ml extract --videos datasets/raw --out datasets/landmarks --model hand_landmarker.task
visionbeat-ml index --root datasets/landmarks --out datasets/manifest.csv
visionbeat-ml train --out runs/rgb_v1
visionbeat-ml evaluate --checkpoint runs/rgb_v1/best.pt --split test
# 4. export for the phone / glasses
visionbeat-ml export --checkpoint runs/rgb_v1/best.pt --out exports/rgb_v1
```

The `.tflite` export needs `pip install ai-edge-torch`, which runs on Linux or macOS (on Windows, use WSL or Google Colab).

Copy `visionbeat_sign.tflite`, `labels.json` and `model_meta.json` from `exports/rgb_v1/` into `android/app/src/main/assets/models/rgb/`, rebuild the app, and it starts recognising signs.

**Read the evaluation report honestly.** `top1` is the accuracy on signers the model never saw. Also check `false_alarm_rate` (background clips wrongly read as signs) and the most confused sign pairs, which tell you which signs need more or better recordings.
