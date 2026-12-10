import numpy as np
import pytest
import torch

from voxwear.data import synthetic_landmarks
from voxwear.features import normalize_landmarks
from voxwear.metrics import classification_metrics, expected_calibration_error, selective_metrics
from voxwear.models import NEURAL_MODELS, build_neural, count_params, hand_adjacency
from voxwear.train import apply_temperature, fit_temperature, train_neural, train_tree, tree_features, tree_proba


@pytest.mark.parametrize("name", list(NEURAL_MODELS))
def test_neural_forward_shapes(name):
    m = build_neural(name, 34).eval()
    x = torch.randn(7, 21, 2)
    assert m(x).shape == (7, 34)
    assert count_params(m) < 1_000_000            # small enough for a wearable


def test_transformer_is_permutation_sensitive_only_through_joint_embedding():
    m = build_neural("transformer", 5).eval()
    x = torch.randn(2, 21, 2)
    perm = torch.randperm(21)
    assert not torch.allclose(m(x), m(x[:, perm]))  # joint identity matters


def test_adjacency_normalised_symmetric():
    A = hand_adjacency()
    assert A.shape == (21, 21)
    assert torch.allclose(A, A.T)


def test_tree_and_neural_learn_synthetic():
    s = synthetic_landmarks(n_per_class=80, n_classes=6)
    idx = np.random.default_rng(0).permutation(len(s))
    tr, te = idx[:360], idx[360:]
    F = tree_features(s.lm)
    model, _ = train_tree("xgboost", F[tr], s.y[tr], F[te], s.y[te], 6, n_jobs=1)
    acc = (tree_proba(model, F[te], 6).argmax(1) == s.y[te]).mean()
    assert acc > 0.9
    net, _, hist = train_neural("mlp", s.lm[tr], s.y[tr], s.lm[te], s.y[te], 6, epochs=8, batch=64,
                                log=lambda _: None)
    assert hist[-1]["val_acc"] > 0.5


def test_metrics_and_temperature():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 500)
    logits = rng.normal(0, 1, (500, 4))
    logits[np.arange(500), y] += 3
    p = np.exp(logits * 3)
    p /= p.sum(1, keepdims=True)
    flip = rng.random(500) < 0.3                   # 30 % label noise -> probabilities over-confident
    y = np.where(flip, (y + 1) % 4, y)
    T = fit_temperature(p, y)
    assert T > 1
    assert expected_calibration_error(apply_temperature(p, T), y) < expected_calibration_error(p, y)
    m = classification_metrics(p, y, 4)
    assert 0 <= m["accuracy"] <= 1 and m["top3_accuracy"] >= m["accuracy"]
    s = selective_metrics(p, y, 0.7)
    assert 0 <= s["coverage"] <= 1
