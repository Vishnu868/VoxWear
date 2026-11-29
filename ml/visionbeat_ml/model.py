"""Sign classifier: temporal convolutions + a small Transformer over hand-feature windows.

Built only from ops that convert cleanly to TFLite / LiteRT and ONNX: Linear, Conv1d,
LayerNorm, matmul, softmax, SiLU. Attention is written out by hand for that reason.
Default size: ~1.1M parameters, ~4.5 MB FP32 / ~2.3 MB FP16 / ~1.2 MB INT8.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from .features import FRAME_FEATURES
from .windows import WINDOW_FRAMES


@dataclass
class ModelConfig:
    num_classes: int
    frames: int = WINDOW_FRAMES
    features: int = FRAME_FEATURES
    dim: int = 160
    conv_layers: int = 3
    kernel: int = 5
    attn_layers: int = 2
    heads: int = 4
    ff_mult: int = 2
    dropout: float = 0.1

    def to_dict(self) -> dict:
        return asdict(self)


class ConvBlock(nn.Module):
    """Depthwise temporal conv + pointwise MLP, residual, channels-last LayerNorm."""

    def __init__(self, dim: int, kernel: int, dropout: float):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.pw = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Linear(dim * 2, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                      # (B, T, D)
        h = self.norm(x)
        h = self.dw(h.transpose(1, 2)).transpose(1, 2)
        return x + self.drop(self.pw(h))


class AttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, ff_mult: int, dropout: float):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.head_dim = heads, dim // heads
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * ff_mult), nn.SiLU(), nn.Linear(dim * ff_mult, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x):                      # (B, T, D)
        b, t, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = q.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = k.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, t, self.heads, self.head_dim).transpose(1, 2)
        att = torch.softmax(q @ k.transpose(-1, -2) / math.sqrt(self.head_dim), dim=-1)
        h = (att @ v).transpose(1, 2).reshape(b, t, d)
        x = x + self.drop(self.proj(h))
        return x + self.drop(self.ff(self.norm2(x)))


class SignClassifier(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.inp = nn.Sequential(nn.LayerNorm(cfg.features * 2), nn.Linear(cfg.features * 2, cfg.dim), nn.SiLU())
        self.pos = nn.Parameter(torch.zeros(1, cfg.frames, cfg.dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.conv = nn.Sequential(*[ConvBlock(cfg.dim, cfg.kernel, cfg.dropout) for _ in range(cfg.conv_layers)])
        self.attn = nn.Sequential(*[AttentionBlock(cfg.dim, cfg.heads, cfg.ff_mult, cfg.dropout)
                                    for _ in range(cfg.attn_layers)])
        self.norm = nn.LayerNorm(cfg.dim * 2)
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(cfg.dim * 2, cfg.num_classes))

    def forward(self, x):                      # (B, T, F) -> logits (B, C)
        vel = torch.cat([torch.zeros_like(x[:, :1]), x[:, 1:] - x[:, :-1]], dim=1)
        h = self.inp(torch.cat([x, vel], dim=-1)) + self.pos
        h = self.attn(self.conv(h))
        pooled = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=-1)
        return self.head(self.norm(pooled))


class ExportWrapper(nn.Module):
    """What ships on the device: window (1, T, F) -> probabilities (1, C)."""

    def __init__(self, model: SignClassifier):
        super().__init__()
        self.model = model

    def forward(self, x):
        return torch.softmax(self.model(x), dim=-1)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
