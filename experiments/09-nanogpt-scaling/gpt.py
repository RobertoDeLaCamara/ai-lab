"""A small GPT after nanoGPT, its learning-rate schedule and the scaling-law fits."""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import curve_fit
from torch import nn


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class GPT(nn.Module):
    """Decoder-only model; the token embeddings are also the output layer.

    init="small" draws every weight with standard deviation 0.02, and the two projections back
    into the residual stream with 0.02 / sqrt(2 * layers), as nanoGPT does. init="default" keeps
    PyTorch's defaults, the model of experiment 07: embeddings with standard deviation 1.
    """

    def __init__(
        self, vocab: int, dim: int, layers: int, heads: int, context: int, init: str = "small"
    ):
        super().__init__()
        self.tokens = nn.Embedding(vocab, dim)
        self.positions = nn.Embedding(context, dim)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)
        if init == "small":
            for module in self.modules():
                if isinstance(module, (nn.Linear, nn.Embedding)):
                    nn.init.normal_(module.weight, std=0.02)
                if isinstance(module, nn.Linear):
                    nn.init.zeros_(module.bias)
            for block in self.blocks:
                for proj in (block.attn.out, block.mlp[2]):
                    nn.init.normal_(proj.weight, std=0.02 / math.sqrt(2 * layers))
        elif init != "default":
            raise ValueError(f"unknown init {init!r}")

    def forward(self, idx):
        x = self.tokens(idx) + self.positions(torch.arange(idx.shape[1], device=idx.device))
        for block in self.blocks:
            x = block(x)
        return self.norm(x) @ self.tokens.weight.T


def parameters(model: GPT) -> tuple[int, int]:
    """All parameters, and those outside the token and position embeddings (Kaplan's N)."""
    total = sum(p.numel() for p in model.parameters())
    return total, total - model.tokens.weight.numel() - model.positions.weight.numel()


def optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.AdamW:
    """AdamW with weight decay on matrices only, not on biases and norms."""
    matrices = [p for p in model.parameters() if p.dim() >= 2]
    others = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": matrices, "weight_decay": weight_decay}, {"params": others}]
    return torch.optim.AdamW(groups, lr=lr, weight_decay=0.0)


def lr_at(step: int, steps: int, lr: float, warmup: int, floor: float) -> float:
    """Linear warmup to lr, then cosine decay to floor * lr at the last step."""
    if step < warmup:
        return lr * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - 1 - warmup)
    return lr * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress)))


def power_law(n, a, alpha, c):
    return a * n**-alpha + c


def fit(n, loss) -> tuple[float, float, float]:
    """L = a * N^-alpha + c, N in millions."""
    n, loss = np.asarray(n, float) / 1e6, np.asarray(loss, float)
    guess = (loss[0] - loss[-1], 0.3, loss[-1] * 0.8)
    bounds = ([0, 0, 0], [np.inf, 3, loss.min()])
    (a, alpha, c), _ = curve_fit(power_law, n, loss, p0=guess, bounds=bounds, maxfev=20000)
    return float(a), float(alpha), float(c)


def slope(n, loss) -> float:
    """alpha of a pure power law L = (Nc / N)^alpha: minus the slope of log L against log N."""
    return float(-np.polyfit(np.log(np.asarray(n, float)), np.log(np.asarray(loss, float)), 1)[0])


def envelope(curves: dict, budgets) -> list[tuple[float, object, float]]:
    """For each compute budget, the run with the lowest loss once it has spent that compute.

    curves maps a run to (compute, loss) points in increasing compute; the loss at a budget is
    interpolated in log compute. Returns (budget, run, loss); budgets outside every run's range
    are skipped.
    """
    out = []
    for c in budgets:
        best = None
        for run, points in curves.items():
            xs = np.log([p[0] for p in points])
            if not xs[0] <= math.log(c) <= xs[-1]:
                continue
            loss = float(np.interp(math.log(c), xs, [p[1] for p in points]))
            if best is None or loss < best[1]:
                best = (run, loss)
        if best is not None:
            out.append((c, best[0], best[1]))
    return out
