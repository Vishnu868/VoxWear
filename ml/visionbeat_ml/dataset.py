"""PyTorch dataset: clips -> fixed-size feature windows."""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch

from .augment import AugmentConfig, augment_clip
from .clips import Clip, load_clip
from .features import FRAME_FEATURES, sequence_features
from .vocab import BACKGROUND_LABEL, Vocabulary
from .windows import WINDOW_FRAMES, WINDOW_SECONDS, resample_window

log = logging.getLogger(__name__)


def window_end(clip: Clip, is_background: bool, rng: np.random.Generator | None) -> float:
    """Where the model window ends for a training / evaluation sample.

    Sign clips: just after the last frame with a hand (the sign has finished), with random
    jitter during training. Background clips: anywhere in the clip during training.
    """
    ts = clip.timestamps
    if len(ts) == 0:
        return 0.0
    if is_background:
        if rng is None:
            return float(ts[-1])
        return float(rng.uniform(min(ts[0] + 0.5, ts[-1]), ts[-1]))
    active = clip.present.any(axis=1)
    last = float(ts[active][-1]) if active.any() else float(ts[-1])
    return last + (float(rng.uniform(-0.2, 0.3)) if rng is not None else 0.1)


def clip_window(clip: Clip, t_end: float) -> np.ndarray:
    feats = sequence_features(clip.landmarks, clip.present, clip.aspect)
    return resample_window(clip.timestamps, feats, t_end, WINDOW_FRAMES, WINDOW_SECONDS)


class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, root: Path, rows: list[dict], vocab: Vocabulary, train: bool,
                 aug: AugmentConfig | None = None, empty_frac: float = 0.05):
        self.root = Path(root)
        self.vocab = vocab
        self.train = train
        self.aug = aug or AugmentConfig()
        self.empty_frac = empty_frac if train else 0.0
        unknown = sorted({r["label"] for r in rows} - set(vocab.labels))
        if unknown:
            log.warning("skipping clips with labels not in vocabulary: %s", unknown)
        self.items = [(r["path"], vocab.index[r["label"]]) for r in rows if r["label"] in vocab.index]
        self._cache: dict[str, Clip] = {}

    def _load(self, path: str) -> Clip:
        if path not in self._cache:
            self._cache[path] = load_clip(self.root / path)
        return self._cache[path]

    def __len__(self) -> int:
        return len(self.items)

    def labels(self) -> list[int]:
        return [y for _, y in self.items]

    def __getitem__(self, i: int):
        path, y = self.items[i]
        rng = np.random.default_rng() if self.train else None
        if rng is not None and rng.random() < self.empty_frac:
            return torch.zeros(WINDOW_FRAMES, FRAME_FEATURES), 0
        clip = self._load(path)
        if rng is not None:
            clip = augment_clip(clip, rng, self.aug)
        is_bg = self.vocab.labels[y] == BACKGROUND_LABEL
        x = clip_window(clip, window_end(clip, is_bg, rng))
        return torch.from_numpy(x), y
