"""Causal self-attention written out, and a small language model built from it."""

from __future__ import annotations

import math

import torch
from torch import nn


def attention(q, k, v, causal: bool = True, scale: bool = True):
    """q, k, v: (batch, heads, time, head_dim).

    Each position takes a weighted mean of the values of the positions it attends to.
    """
    scores = q @ k.transpose(-2, -1)
    if scale:
        scores = scores / math.sqrt(q.shape[-1])
    if causal:
        t = q.shape[-2]
        future = torch.ones(t, t, dtype=torch.bool, device=q.device).triu(1)
        scores = scores.masked_fill(future, float("-inf"))
    return scores.softmax(-1) @ v


class SelfAttention(nn.Module):
    """Multi-head self-attention, laid out like nn.MultiheadAttention so weights can be copied."""

    def __init__(self, dim: int, heads: int, causal: bool = True, scale: bool = True):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} is not divisible by {heads} heads")
        self.heads, self.causal, self.scale = heads, causal, scale
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        b, t, d = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        y = attention(*qkv, causal=self.causal, scale=self.scale)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, causal: bool, scale: bool):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = SelfAttention(dim, heads, causal, scale)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TinyLM(nn.Module):
    """Decoder-only language model. The output layer shares its weights with the token embedding."""

    def __init__(
        self,
        vocab: int,
        dim: int,
        layers: int,
        heads: int,
        context: int,
        causal: bool = True,
        scale: bool = True,
        positions: bool = True,
    ):
        super().__init__()
        self.tokens = nn.Embedding(vocab, dim)
        self.positions = nn.Embedding(context, dim) if positions else None
        self.blocks = nn.ModuleList(Block(dim, heads, causal, scale) for _ in range(layers))
        self.norm = nn.LayerNorm(dim)

    def set_causal(self, causal: bool) -> None:
        for block in self.blocks:
            block.attn.causal = causal

    def forward(self, idx):
        x = self.tokens(idx)
        if self.positions is not None:
            x = x + self.positions(torch.arange(idx.shape[1], device=idx.device))
        for block in self.blocks:
            x = block(x)
        return self.norm(x) @ self.tokens.weight.T
