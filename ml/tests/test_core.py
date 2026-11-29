import numpy as np
import pytest
import torch

from visionbeat_ml.features import FRAME_FEATURES, HAND_FEATURES, assign_slots, frame_features
from visionbeat_ml.model import ExportWrapper, ModelConfig, SignClassifier, count_parameters
from visionbeat_ml.streaming import DecoderConfig, StreamingDecoder
from visionbeat_ml.vocab import BACKGROUND_LABEL, Vocabulary
from visionbeat_ml.windows import WINDOW_FRAMES, resample_window

rng = np.random.default_rng(0)


def hand(x=0.5, y=0.5, s=0.1):
    return (np.array([x, y, 0.0]) + rng.normal(0, s, (21, 3))).astype(np.float32)


def test_slots_follow_labels_then_position():
    a, b = hand(0.3), hand(0.7)
    lm, pr = assign_slots([a, b], ["Right", "Left"])
    assert pr.all() and np.allclose(lm[1], a) and np.allclose(lm[0], b)
    lm, pr = assign_slots([b, a], ["Right", "Right"])        # same label -> by wrist x
    assert np.allclose(lm[0], a) and np.allclose(lm[1], b)
    lm, pr = assign_slots([a], ["Right"])
    assert pr.tolist() == [False, True]
    lm, pr = assign_slots([], [])
    assert not pr.any()


def test_features_shape_presence_and_missing_hand_zeros():
    lm = np.stack([hand(), hand()])
    f = frame_features(lm, np.array([True, False]), 16 / 9)
    assert f.shape == (FRAME_FEATURES,)
    assert f[0] == 1.0 and np.all(f[HAND_FEATURES:] == 0)


def test_shape_features_invariant_to_position_and_size():
    h = hand()
    lm1 = np.stack([h, np.zeros_like(h)])
    moved = h.copy()
    moved[:, :2] = (moved[:, :2] - 0.5) * 1.7 + 0.55
    moved[:, 2] *= 1.7
    lm2 = np.stack([moved, np.zeros_like(h)])
    pr = np.array([True, False])
    f1, f2 = frame_features(lm1, pr, 4 / 3), frame_features(lm2, pr, 4 / 3)
    assert np.allclose(f1[3:HAND_FEATURES], f2[3:HAND_FEATURES], atol=1e-4)   # shape identical
    assert not np.allclose(f1[1:3], f2[1:3])                                   # location differs


def test_resample_sample_and_hold():
    ts = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    feats = np.arange(5, dtype=np.float32)[:, None]
    w = resample_window(ts, feats, t_end=2.0, frames=5, seconds=2.0)
    assert w[:, 0].tolist() == [0, 1, 2, 3, 4]
    w = resample_window(ts, feats, t_end=2.9, frames=3, seconds=2.0)       # samples at 0.9, 1.9, 2.9
    assert w[:, 0].tolist() == [1, 3, 4]
    w = resample_window(ts + 5, feats, t_end=5.5, frames=3, seconds=2.0)   # before first frame -> zeros
    assert w[:, 0].tolist() == [0, 0, 1]


def onehot(c, n=4, p=0.9):
    v = np.full(n, (1 - p) / (n - 1))
    v[c] = p
    return v


def test_decoder_emits_once_per_run_and_respects_threshold():
    d = StreamingDecoder(4, DecoderConfig(threshold=0.6, min_consecutive=2, window_seconds=2.0))
    assert d.update(0.0, onehot(2)) is None
    ev = d.update(0.2, onehot(2))
    assert ev and ev.class_id == 2 and ev.top3[0][0] == 2 and ev.start_s == pytest.approx(-2.0)
    assert d.update(0.4, onehot(2)) is None                # held sign is not repeated
    assert d.update(0.6, onehot(0)) is None                # background breaks the run
    assert d.update(0.8, onehot(2)) is None
    assert d.update(1.0, onehot(2)) is not None            # emitted again after the break
    assert d.update(1.2, onehot(3, p=0.5)) is None         # below threshold
    assert d.update(1.4, onehot(3, p=0.5)) is None
    assert all(c != 0 for c, _ in ev.top3)


def test_model_size_shape_and_probabilities():
    m = SignClassifier(ModelConfig(num_classes=74)).eval()
    assert count_parameters(m) < 5_000_000
    x = torch.randn(3, WINDOW_FRAMES, FRAME_FEATURES)
    assert m(x).shape == (3, 74)
    p = ExportWrapper(m)(x)
    assert torch.allclose(p.sum(-1), torch.ones(3), atol=1e-5)


def test_vocab_file_loads_with_background_first():
    from pathlib import Path
    v = Vocabulary.from_csv(Path(__file__).parents[1] / "configs" / "vocab_v1.csv")
    assert v.labels[0] == BACKGROUND_LABEL and len(v) > 50
    assert all(s.text["en"] and s.text["te"] and s.text["hi"] for s in v.signs)
