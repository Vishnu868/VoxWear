import numpy as np
import pytest

from voxwear.nightvision import enhance_low_light, low_light, night_vision
from voxwear.pipeline import EventDebouncer
from voxwear.speech import is_speech


def test_debouncer():
    d = EventDebouncer(2.0)
    assert d("palm", 0.0)
    assert not d("palm", 5.0)          # same gesture -> no repeat
    assert not d("like", 1.0)          # too soon
    assert d("like", 2.5)


def test_vad():
    sr = 16000
    t = np.arange(sr) / sr
    assert is_speech((0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32))
    assert not is_speech(np.zeros(sr, np.float32))


def test_image_modalities():
    img = (np.random.default_rng(0).random((64, 64, 3)) * 255).astype(np.uint8)
    nv = night_vision(img)
    assert nv.shape == img.shape and nv[..., 1].mean() > nv[..., 0].mean()
    dark = low_light(img)
    assert dark.mean() < img.mean() * 0.3
    assert enhance_low_light(dark).mean() > dark.mean() * 2


def test_predictor_roundtrip(tmp_path):
    from voxwear.data import synthetic_landmarks
    from voxwear.gesture import GesturePredictor
    from voxwear.pipeline import VoxWearPipeline
    from voxwear.train import save_neural, save_tree, train_neural, train_tree, tree_features
    s = synthetic_landmarks(n_per_class=40, n_classes=3)
    labels = ["palm", "like", "grip"]
    m, _ = train_tree("logreg", tree_features(s.lm), s.y, tree_features(s.lm), s.y, 3, n_jobs=1)
    save_tree(m, labels, 1.0, str(tmp_path / "t.joblib"))
    p = GesturePredictor(str(tmp_path / "t.joblib"))
    pr = p.predict_proba(s.lm[:5])
    assert pr.shape == (5, 3) and np.allclose(pr.sum(1), 1, atol=1e-5)
    net, _, _ = train_neural("gcn", s.lm, s.y, s.lm, s.y, 3, epochs=1, batch=32, log=lambda _: None)
    save_neural(net, "gcn", labels, 1.3, str(tmp_path / "n.pt"))
    p2 = GesturePredictor(str(tmp_path / "n.pt"))
    assert p2.predict_proba(s.lm[0]).shape == (1, 3)
    pipe = VoxWearPipeline(str(tmp_path / "t.joblib"), hand_model=None, threshold=0.0)
    out = pipe.process_landmarks(s.lm[0])
    assert out["gesture"] in labels and "classify_ms" in out["timing"]
    assert out["reply"] is not None


@pytest.mark.skipif(not __import__("os").path.exists("models/hand_landmarker.task"),
                    reason="MediaPipe model not downloaded")
def test_hand_tracker_on_blank_image():
    from voxwear.gesture import HandTracker
    t = HandTracker("models/hand_landmarker.task")
    assert t.detect(np.zeros((256, 256, 3), np.uint8)) == []
    t.close()
