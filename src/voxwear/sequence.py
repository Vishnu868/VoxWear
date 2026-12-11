"""Dynamic (moving) gestures from MediaPipe hand-landmark sequences — used for first-person EgoNRG videos.

A clip is a sequence of frames, each with up to two hands (21 landmarks, image-normalised x, y).
Per frame and per hand slot we keep
    present flag (1) + wrist position in the image (2, the arm's trajectory) + wrist-centred,
    scale-normalised hand shape (21 x 2 = 42)                                  -> 45 numbers,
two slots -> 90 numbers per frame, resampled to a fixed number of time steps.
"""
import numpy as np
import torch
import torch.nn as nn

FRAME_DIM = 90


def assign_slots(valid, handed, score):
    """Order the (up to) two detected hands into stable slots: 0 = 'Left' label, 1 = 'Right' label."""
    T = len(valid)
    order = np.tile(np.array([0, 1]), (T, 1))
    for t in range(T):
        hs = [j for j in range(2) if valid[t, j]]
        if len(hs) == 1 and handed[t, hs[0]] == 1:
            order[t] = [1, 0] if hs[0] == 0 else [0, 1]
        elif len(hs) == 1:
            order[t] = [hs[0], 1 - hs[0]]
        elif len(hs) == 2 and handed[t, 0] == 1 and handed[t, 1] != 1:
            order[t] = [1, 0]
    return order


def frame_features(lm, valid, handed, score):
    """lm (T, 2, 21, 3), valid (T, 2) ... -> (T, 90) features."""
    T = len(lm)
    order = assign_slots(valid, handed, score)
    out = np.zeros((T, 2, 45), np.float32)
    for t in range(T):
        for s in range(2):
            j = order[t, s]
            if not valid[t, j]:
                continue
            p = lm[t, j, :, :2]
            wrist = p[0]
            scale = np.linalg.norm(p[9] - p[0]) + 1e-6
            out[t, s, 0] = 1.0
            out[t, s, 1:3] = (wrist - 0.5) * 2          # image position in [-1, 1]
            out[t, s, 3:] = ((p - wrist) / scale).ravel()
    return out.reshape(T, FRAME_DIM)


def resample(x, steps=32):
    """Linear resampling of a (T, F) sequence to (steps, F)."""
    T = len(x)
    if T == 1:
        return np.repeat(x, steps, 0)
    pos = np.linspace(0, T - 1, steps)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, T - 1)
    w = (pos - lo)[:, None]
    return (1 - w) * x[lo] + w * x[hi]


def augment_sequence(x, rng):
    """x (steps, 90). Small rotation / scale / shift of positions and shapes, time crop, frame jitter.
    No left-right mirroring: it would turn GoLeft into GoRight."""
    x = x.copy()
    steps = len(x)
    a = np.deg2rad(rng.uniform(-10, 10))
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]], np.float32)
    v = x.reshape(steps, 2, 45)
    for s in range(2):
        pos = v[:, s, 1:3] @ R.T * rng.uniform(0.9, 1.1) + rng.normal(0, 0.05, 2)
        shp = v[:, s, 3:].reshape(steps, 21, 2) @ R.T * rng.uniform(0.9, 1.1)
        m = v[:, s, :1]
        v[:, s, 1:3] = pos * m
        v[:, s, 3:] = (shp.reshape(steps, 42) + rng.normal(0, 0.02, (steps, 42))) * m
    x = v.reshape(steps, 90)
    c0, c1 = rng.integers(0, max(1, steps // 8)), rng.integers(0, max(1, steps // 8))   # time crop + re-stretch
    return resample(x[c0:steps - c1], steps).astype(np.float32)


def pooled_features(seq):
    """(N, steps, 90) -> time-order-free statistics (N, 450): mean, std, min, max, first-last difference."""
    return np.concatenate([seq.mean(1), seq.std(1), seq.min(1), seq.max(1), seq[:, -1] - seq[:, 0]], 1)


class SeqGRU(nn.Module):
    def __init__(self, n_classes, d_in=FRAME_DIM, hidden=96, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, hidden), nn.GELU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
        self.head = nn.Sequential(nn.LayerNorm(4 * hidden), nn.Dropout(dropout), nn.Linear(4 * hidden, n_classes))

    def forward(self, x):
        h, _ = self.gru(self.inp(x))
        return self.head(torch.cat([h.mean(1), h.max(1).values], 1))


class SeqTransformer(nn.Module):
    """Temporal Transformer: one token per time step, learned positional embedding, [CLS] readout."""

    def __init__(self, n_classes, d_in=FRAME_DIM, steps=32, d=96, layers=3, heads=4, dropout=0.2):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(d_in, d), nn.GELU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.zeros(1, steps + 1, d))
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        enc = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, activation="gelu", batch_first=True,
                                         norm_first=True)
        self.encoder = nn.TransformerEncoder(enc, layers)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, n_classes)
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)

    def forward(self, x):
        h = self.inp(x)
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], 1) + self.pos[:, :h.shape[1] + 1]
        return self.head(self.norm(self.encoder(h)[:, 0]))
