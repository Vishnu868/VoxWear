"""Classification metrics used throughout the evaluation."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, top_k_accuracy_score


def expected_calibration_error(probs: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """ECE = sum_b |B_b|/N * |acc(B_b) - conf(B_b)| over equal-width confidence bins."""
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


def reliability_curve(probs, y, n_bins: int = 15):
    conf = probs.max(1)
    correct = probs.argmax(1) == y
    edges = np.linspace(0, 1, n_bins + 1)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out.append((float(conf[m].mean()), float(correct[m].mean()), int(m.sum())))
    return out


def selective_metrics(probs, y, threshold: float):
    """Accuracy on the predictions kept by a confidence threshold, and the fraction kept."""
    conf = probs.max(1)
    keep = conf >= threshold
    acc = float((probs.argmax(1)[keep] == y[keep]).mean()) if keep.any() else float("nan")
    return {"threshold": threshold, "coverage": float(keep.mean()), "selective_accuracy": acc}


def classification_metrics(probs: np.ndarray, y: np.ndarray, n_classes: int) -> dict:
    pred = probs.argmax(1)
    labels = np.arange(n_classes)
    out = {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", labels=labels, zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", labels=labels, zero_division=0)),
        "top3_accuracy": float(top_k_accuracy_score(y, probs, k=3, labels=labels)),
        "ece": expected_calibration_error(probs, y),
        "nll": float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], 1e-12, 1)))),
        "n": int(len(y)),
    }
    out["at_threshold_0.7"] = selective_metrics(probs, y, 0.7)
    return out
