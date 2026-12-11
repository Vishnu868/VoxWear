"""Gesture classifiers.

Tree / linear models consume the 86-d hand-crafted features; neural models consume the
(21, 2) normalised landmark set directly:

* ``LandmarkMLP``          3-layer MLP on the flattened 42 coordinates (+ BatchNorm, dropout)
* ``HandGCN``              graph convolution network over the 21-joint hand skeleton
* ``LandmarkTransformer``  Transformer encoder: one token per joint + learned joint embedding
                           + [CLS] token, multi-head self-attention between joints.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .features import HAND_EDGES


class LandmarkMLP(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 256, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(42, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.GELU(), nn.Linear(hidden // 2, n_classes))

    def forward(self, x):                      # x: (B, 21, 2)
        return self.net(x)


def hand_adjacency(self_loops: bool = True) -> torch.Tensor:
    A = torch.zeros(21, 21)
    for i, j in HAND_EDGES:
        A[i, j] = A[j, i] = 1
    if self_loops:
        A += torch.eye(21)
    d = A.sum(1).rsqrt()
    return d[:, None] * A * d[None, :]          # D^-1/2 (A + I) D^-1/2


class GraphConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.lin = nn.Linear(cin, cout)
        # learnable residual edge weights on top of the fixed skeleton (as in ST-GCN / 2s-AGCN)
        self.B = nn.Parameter(torch.zeros(21, 21))

    def forward(self, x, A):                    # x: (B, 21, C)
        return self.lin(torch.einsum("ij,bjc->bic", A + self.B, x))


class HandGCN(nn.Module):
    def __init__(self, n_classes: int, hidden: int = 96, layers: int = 4, dropout: float = 0.2):
        super().__init__()
        self.register_buffer("A", hand_adjacency())
        self.inp = nn.Linear(2, hidden)
        self.joint = nn.Parameter(torch.zeros(1, 21, hidden))
        self.layers = nn.ModuleList([GraphConv(hidden, hidden) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Linear(hidden, n_classes))

    def forward(self, x):
        h = self.inp(x) + self.joint
        for g, n in zip(self.layers, self.norms):
            h = h + self.drop(F.gelu(g(n(h), self.A)))
        return self.head(torch.cat([h.mean(1), h.amax(1)], -1))


class LandmarkTransformer(nn.Module):
    """Pre-LN Transformer encoder over the 21 joints (each joint = one token)."""

    def __init__(self, n_classes: int, d_model: int = 96, heads: int = 4, layers: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(2, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.joint = nn.Parameter(torch.randn(1, 21, d_model) * 0.02)       # learned joint identity
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)

    def forward(self, x):                       # x: (B, 21, 2)
        h = self.inp(x) + self.joint
        h = torch.cat([self.cls.expand(h.shape[0], -1, -1), h], 1)
        h = self.encoder(h)
        return self.head(self.norm(h[:, 0]))


NEURAL_MODELS = {"mlp": LandmarkMLP, "gcn": HandGCN, "transformer": LandmarkTransformer}


def build_neural(name: str, n_classes: int, **kw) -> nn.Module:
    return NEURAL_MODELS[name](n_classes, **kw)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def predict_proba_torch(model: nn.Module, x: np.ndarray, batch: int = 8192) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(x), batch):
        out.append(F.softmax(model(torch.from_numpy(x[i:i + batch])), -1).numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)
