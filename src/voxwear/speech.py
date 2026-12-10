"""Speech-to-text (OpenAI Whisper, 3 s chunks @ 16 kHz) and text-to-speech.

The default Whisper size is chosen from the measured accuracy / CPU-latency trade-off
(see results/speech/): ``base.en`` transcribes a 3 s chunk well under real time on a laptop
CPU, ``small.en`` is more accurate but ~3x slower, ``turbo`` (large-v3-turbo) is the most
accurate but too slow for a wearable CPU.
"""
import re
import shutil
import subprocess

import numpy as np

SAMPLE_RATE = 16000
DEFAULT_WHISPER = "base.en"


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if len(audio) else 0.0


def is_speech(audio: np.ndarray, silence_rms: float = 0.01, min_active: float = 0.1,
              frame: int = 400) -> bool:
    """Energy voice-activity detection: >= min_active of 25 ms frames above the silence RMS."""
    n = len(audio) // frame
    if n == 0:
        return False
    frames = audio[: n * frame].reshape(n, frame)
    active = np.sqrt((frames.astype(np.float64) ** 2).mean(1)) > silence_rms
    return bool(active.mean() >= min_active)


_HALLUCINATIONS = re.compile(r"^\W*(thanks? (you )?for watching|you|thank you\.?|\.+)\W*$", re.I)


class SpeechToText:
    def __init__(self, model_size: str = DEFAULT_WHISPER, language: str = "en", device: str = "cpu"):
        import whisper
        self.model = whisper.load_model(model_size, device=device)
        self.model_size = model_size
        self.language = language

    def record(self, seconds: float = 3.0) -> np.ndarray:
        import sounddevice as sd
        audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE, channels=1, dtype="float32")
        sd.wait()
        return audio.ravel()

    def transcribe(self, audio: np.ndarray, silence_rms: float = 0.01, vad: bool = True):
        if vad and not is_speech(audio, silence_rms):
            return None
        result = self.model.transcribe(audio.astype(np.float32), language=self.language, fp16=False,
                                       temperature=0.0, condition_on_previous_text=False)
        text = result["text"].strip()
        if not text or _HALLUCINATIONS.match(text):       # common Whisper artefacts on noise
            return None
        return text


class TextToSpeech:
    """pyttsx3 if available, else the espeak-ng / espeak CLI, else print (headless servers)."""

    def __init__(self, rate: int = 170):
        self.engine, self.cli = None, None
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
            self.engine.setProperty("rate", rate)
        except Exception:
            self.cli = shutil.which("espeak-ng") or shutil.which("espeak")
        self.rate = rate

    @property
    def backend(self) -> str:
        return "pyttsx3" if self.engine else (self.cli or "print")

    def say(self, text: str):
        if not text:
            return
        if self.engine:
            self.engine.say(text)
            self.engine.runAndWait()
        elif self.cli:
            subprocess.run([self.cli, "-s", str(self.rate), text], check=False)
        else:
            print(f"[TTS] {text}")
