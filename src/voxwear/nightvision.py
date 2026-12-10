"""Day / night modalities used by the VoxWear FPV recorder and the robustness evaluation."""
import numpy as np


def night_vision(bgr: np.ndarray) -> np.ndarray:
    """VoxWear "negative / night-vision" modality: bitwise NOT, green tint, contrast boost."""
    import cv2
    neg = cv2.bitwise_not(bgr)
    gray = cv2.cvtColor(neg, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    out = np.zeros_like(bgr)
    out[..., 1] = gray                                   # green channel only
    out[..., 0] = (gray * 0.2).astype(np.uint8)
    out[..., 2] = (gray * 0.2).astype(np.uint8)
    return out


def low_light(bgr: np.ndarray, gain: float = 0.15, noise_sigma: float = 6.0, seed: int = 0) -> np.ndarray:
    """Simulated dim scene: gamma-darkened image + sensor shot noise (a real image, degraded)."""
    rng = np.random.default_rng(seed)
    x = (bgr.astype(np.float32) / 255.0) ** 1.6 * gain * 255.0
    x = x + rng.normal(0, noise_sigma, x.shape)
    return np.clip(x, 0, 255).astype(np.uint8)


def enhance_low_light(bgr: np.ndarray, target_mean: float = 110.0, max_gain: float = 12.0) -> np.ndarray:
    """On-device 'night mode': edge-preserving denoise (bilateral) + automatic exposure gain.

    Denoising *before* amplification is the key step: plain gain amplifies sensor noise and
    makes MediaPipe miss the hand (see results/end_to_end/).  Chosen among 6 variants on
    half of the real test images; reported on the other half as well.
    """
    import cv2
    den = cv2.bilateralFilter(bgr, 7, 40, 7)
    g = min(max_gain, target_mean / (float(den.mean()) + 1e-3))
    return np.clip(den.astype(np.float32) * g, 0, 255).astype(np.uint8)


def lighting_condition(bgr: np.ndarray) -> str:
    import cv2
    v = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2].mean()
    return "dark" if v < 60 else ("dim" if v < 110 else "bright")
