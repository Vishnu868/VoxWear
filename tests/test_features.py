import numpy as np
import pytest

from voxwear.data import synthetic_landmarks
from voxwear.features import (FEATURE_NAMES, N_FEATURES, augment_landmarks, landmark_features,
                              landmark_features_batch, normalize_landmarks)


@pytest.fixture
def hands():
    return synthetic_landmarks(n_per_class=5, n_classes=4).lm


def test_feature_dimension(hands):
    f = landmark_features_batch(hands)
    assert f.shape == (len(hands), N_FEATURES) == (len(hands), 86)
    assert len(FEATURE_NAMES) == 86
    assert np.isfinite(f).all()


def test_single_matches_batch(hands):
    assert np.allclose(landmark_features(hands[0]), landmark_features_batch(hands[:1])[0])


def test_translation_and_scale_invariance(hands):
    h = hands[0]
    moved = h * 2.5 + np.array([0.3, -0.1])
    assert np.allclose(landmark_features(h), landmark_features(moved), atol=1e-4)


def test_z_is_ignored_in_2d_mode(hands):
    h3 = np.concatenate([hands[0], np.random.rand(21, 1)], 1)
    assert np.allclose(landmark_features(h3), landmark_features(hands[0]))
    assert not np.allclose(landmark_features(h3, use_z=True), landmark_features(hands[0]))


def test_bend_angles_range(hands):
    ang = landmark_features_batch(hands)[:, 78:83]
    assert (ang >= 0).all() and (ang <= np.pi + 1e-6).all()


def test_normalize_landmarks(hands):
    n = normalize_landmarks(hands)
    assert n.shape == (len(hands), 21, 2)
    assert np.allclose(n[:, 0], 0)
    assert np.allclose(np.linalg.norm(n[:, 9], axis=-1), 1, atol=1e-4)


def test_augmentation_preserves_shape_and_wrist(hands):
    rng = np.random.default_rng(0)
    aug = augment_landmarks(hands, rng, jitter=0.0)
    assert aug.shape == hands.shape
    assert np.allclose(aug[:, 0], hands[:, 0], atol=1e-5)          # rotation/scale about the wrist
    assert not np.allclose(aug, hands)
