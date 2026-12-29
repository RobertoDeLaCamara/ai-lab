#!/usr/bin/env python3
"""Answer the questions of the README.

Usage:
    uv run --no-sync python experiments/07-attention-from-scratch/run.py [--only a3 a4]
        [--set train.steps=300]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from functools import cache
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from ailab import load_config

HERE = Path(__file__).resolve().parent
EXP06 = HERE.parent / "06-tokenizer"
sys.path.insert(0, str(HERE))
from attention import SelfAttention, TinyLM, attention  # noqa: E402

CFG: dict = {}


def device() -> torch.device:
    return torch.device(CFG["device"])


def load_exp06():
    spec = importlib.util.spec_from_file_location("exp06_run", EXP06 / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CFG.update(load_config(EXP06 / "config.yaml"))
    return module


# --- A1, A2, A4: attention on its own -------------------------------------------------------


def max_error(x, reference) -> float:
    return (x.double() - reference).abs().max().item()


def a1() -> None:
    """Same output as scaled_dot_product_attention and nn.MultiheadAttention?"""
    torch.manual_seed(0)
    q, k, v = (torch.randn(4, 8, 256, 64, device=device(), dtype=torch.float64) for _ in range(3))
    reference = attention(q, k, v)
    print("  error against float64        mine      SDPA")
    for dtype in (torch.float32, torch.bfloat16):
        args = [x.to(dtype) for x in (q, k, v)]
        mine = max_error(attention(*args), reference)
        sdpa = max_error(F.scaled_dot_product_attention(*args, is_causal=True), reference)
        print(f"  {dtype!s:24}  {mine:9.1e}  {sdpa:9.1e}")

    dim, heads = 512, 8
    ours = SelfAttention(dim, heads).to(device(), torch.float64)
    torch_mha = nn.MultiheadAttention(dim, heads, batch_first=True).to(device(), torch.float64)
    with torch.no_grad():
        torch_mha.in_proj_weight.copy_(ours.qkv.weight)
        torch_mha.in_proj_bias.copy_(ours.qkv.bias)
        torch_mha.out_proj.weight.copy_(ours.out.weight)
        torch_mha.out_proj.bias.copy_(ours.out.bias)
    x = torch.randn(4, 256, dim, device=device(), dtype=torch.float64)
    mask = nn.Transformer.generate_square_subsequent_mask(256, device=device(), dtype=torch.float64)
    theirs = torch_mha(x, x, x, attn_mask=mask, need_weights=False)[0]
    print(f"  whole layer against nn.MultiheadAttention, float64: {max_error(ours(x), theirs):.1e}")


def peak_and_time(f, *args, repeat: int = 20) -> tuple[float, float]:
    """Milliseconds per call and extra memory in MB."""
    torch.cuda.synchronize()
    f(*args)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    start = time.perf_counter()
    for _ in range(repeat):
        f(*args)
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) / repeat * 1000
    return ms, (torch.cuda.max_memory_allocated() - base) / 2**20


def a2() -> None:
    """Time and memory by sequence length, bfloat16, forward pass only."""
    b = CFG["benchmark"]
    variants = {"mine": lambda q, k, v: attention(q, k, v)}
    for name, backend in (
        ("SDPA flash", SDPBackend.FLASH_ATTENTION),
        ("SDPA memory-efficient", SDPBackend.EFFICIENT_ATTENTION),
        ("SDPA math", SDPBackend.MATH),
    ):

        def run(q, k, v, backend=backend):
            with sdpa_kernel(backend):
                return F.scaled_dot_product_attention(q, k, v, is_causal=True)

        variants[name] = run
    print(f"  batch 1, {b['heads']} heads of {b['head_dim']}")
    print("  tokens  variant                       ms      MB")
    for t in b["lengths"]:
        shape = (1, b["heads"], t, b["head_dim"])
        q, k, v = (torch.randn(shape, device=device(), dtype=torch.bfloat16) for _ in range(3))
        for name, f in variants.items():
            try:
                ms, mb = peak_and_time(f, q, k, v)
                print(f"  {t:6}  {name:24}  {ms:7.3f}  {mb:6.0f}")
            except (RuntimeError, torch.OutOfMemoryError) as err:
                print(f"  {t:6}  {name:24}  not available: {str(err).splitlines()[0][:60]}")
                torch.cuda.empty_cache()


def a4() -> None:
    """Dividing by sqrt(head_dim): softmax and gradients on random inputs, then the small model."""
    print("  head dim  scaled  top weight  entropy  gradient (rms): softmax input  queries")
    for d in (16, 64, 256):
        grads: dict[bool, tuple[float, float]] = {}
        for scale in (True, False):
            g = torch.Generator(device=device()).manual_seed(0)
            q, k, v, upstream = (
                torch.randn(32, 4, 128, d, device=device(), generator=g) for _ in range(4)
            )
            q.requires_grad_(True)
            scores = q @ k.transpose(-2, -1) / (d**0.5 if scale else 1)
            future = torch.ones(128, 128, dtype=torch.bool, device=device()).triu(1)
            logits = scores.masked_fill(future, float("-inf"))
            logits.retain_grad()
            weights = logits.softmax(-1)
            ((weights @ v) * upstream).sum().backward()
            top = weights.max(-1).values.mean().item()
            entropy = -(weights * weights.clamp_min(1e-30).log()).sum(-1).mean().item()
            visible = ~future.expand_as(logits)
            grads[scale] = (
                logits.grad[visible].pow(2).mean().sqrt().item(),
                q.grad.pow(2).mean().sqrt().item(),
            )
            row = f"  {d:8}  {'yes' if scale else 'no':6}  {top:10.2f}  {entropy:7.2f}"
            print(row + f"  {grads[scale][0]:28.4f}  {grads[scale][1]:7.4f}")
        ratio = [grads[False][i] / grads[True][i] for i in (0, 1)]
        print(
            f"  {'':8}  gradient without / with scaling: {ratio[0]:.1f}x at the softmax input",
            end="",
        )
        print(f", {ratio[1]:.1f}x at the queries")
    print(f"  small model, validation loss with scaling:    {summary(losses())}")
    print(f"  small model, validation loss without scaling: {summary(losses(scale=False))}")


# --- A3, A5, A6: a small model ---------------------------------------------------------------


@cache
def data() -> tuple[torch.Tensor, torch.Tensor]:
    """Train and validation tokens, with the BPE of experiment 06 trained on the train text."""
    r6 = load_exp06()
    docs = r6.train_docs(CFG["data"]["train_mb"])
    merges = r6.bpe.train(r6.count(docs), CFG["data"]["vocab_size"])
    rank, known = r6.bpe.ranks(merges), {}

    def encode(texts: list[str]) -> torch.Tensor:
        ids: list[int] = []
        for text in texts:
            for word in r6.bpe.PATTERN.findall(text):
                if word not in known:
                    known[word] = r6.bpe.encode_word(word, rank)
                ids.extend(known[word])
        return torch.tensor(ids, dtype=torch.long, device=device())

    return encode(docs), encode(r6.valid_docs())


def batch(tokens: torch.Tensor, size: int, context: int, g: torch.Generator):
    starts = torch.randint(len(tokens) - context - 1, (size,), device=tokens.device, generator=g)
    rows = starts[:, None] + torch.arange(context + 1, device=tokens.device)
    window = tokens[rows]
    return window[:, :-1], window[:, 1:]


def evaluate(model: TinyLM, tokens: torch.Tensor) -> float:
    """Mean loss over fixed, non-overlapping windows."""
    c, n = CFG["model"]["context"], CFG["train"]["batch_size"]
    windows = tokens[: (len(tokens) // (c + 1)) * (c + 1)].view(-1, c + 1)
    windows = windows[: CFG["train"]["eval_batches"] * n]
    losses = []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for chunk in windows.split(n):
            logits = model(chunk[:, :-1])
            losses.append(F.cross_entropy(logits.flatten(0, 1).float(), chunk[:, 1:].flatten()))
    model.train()
    return torch.stack(losses).mean().item()


@cache
def train(seed: int, **variant) -> tuple[TinyLM, float, float]:
    """A small model trained with the variant's settings: the model, seconds and last train loss."""
    m, t = {**CFG["model"], **variant}, CFG["train"]
    torch.manual_seed(seed)
    model = TinyLM(
        CFG["data"]["vocab_size"],
        m["dim"],
        m["layers"],
        m["heads"],
        m["context"],
        m.get("causal", True),
        m.get("scale", True),
        m.get("positions", True),
    ).to(device())
    opt = torch.optim.AdamW(model.parameters(), lr=t["lr"], weight_decay=0.1)
    g = torch.Generator(device=device()).manual_seed(seed)
    train_tokens = data()[0]
    start = time.perf_counter()
    for _ in range(t["steps"]):
        x, y = batch(train_tokens, t["batch_size"], m["context"], g)
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(model(x).flatten(0, 1).float(), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    return model, time.perf_counter() - start, loss.item()


def losses(**variant) -> list[float]:
    return [evaluate(train(seed, **variant)[0], data()[1]) for seed in CFG["train"]["seeds"]]


def summary(values: list[float]) -> str:
    mean = sum(values) / len(values)
    spread = max(values) - min(values)
    return f"{mean:.3f} (range {spread:.3f})"


def evaluate_all(models: list[TinyLM]) -> list[float]:
    return [evaluate(m, data()[1]) for m in models]


def a3() -> None:
    """Without the causal mask."""
    torch.manual_seed(0)
    layer = SelfAttention(64, 4, causal=True).to(device())
    x = torch.randn(1, 32, 64, device=device())
    changed = x.clone()
    changed[0, 20] += 1.0
    for causal in (True, False):
        layer.causal = causal
        leak = (layer(changed)[0, :20] - layer(x)[0, :20]).abs().max().item()
        name = "with" if causal else "without"
        print(f"  {name} mask: changing token 20 moves positions 0-19 by {leak:.1e}")
    print(f"  validation loss, {len(CFG['train']['seeds'])} seeds:")
    print(f"    trained with the mask:                     {summary(losses())}")
    cheat = [train(s, causal=False)[0] for s in CFG["train"]["seeds"]]
    print(f"    trained without, evaluated without:        {summary(evaluate_all(cheat))}")
    for model in cheat:
        model.set_causal(True)
    print(f"    trained without, evaluated with the mask:  {summary(evaluate_all(cheat))}")
    for model in cheat:
        model.set_causal(False)


def a5() -> None:
    """1, 4 and 8 heads, same dimension and number of parameters."""
    for heads in (1, 4, 8):
        model, seconds, _ = train(CFG["train"]["seeds"][0], heads=heads)
        params = sum(p.numel() for p in model.parameters())
        print(f"  {heads} heads: loss {summary(losses(heads=heads))}", end="")
        print(f", {params:,} parameters, {seconds:.0f} s")


def a6() -> None:
    """Without positional encoding."""
    torch.manual_seed(0)
    layer = SelfAttention(64, 4).to(device())
    x = torch.randn(1, 32, 64, device=device())
    order = torch.randperm(32, device=device())
    for causal in (False, True):
        layer.causal = causal
        gap = (layer(x[:, order]) - layer(x)[:, order]).abs().max().item()
        name = "causal" if causal else "no mask"
        print(f"  {name}: permuted input against permuted output, largest difference {gap:.1e}")
    print(f"  validation loss with positions:    {summary(losses())}")
    print(f"  validation loss without positions: {summary(losses(positions=False))}")


PARTS = {"a1": a1, "a2": a2, "a3": a3, "a4": a4, "a5": a5, "a6": a6}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=HERE / "config.yaml")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. train.steps=300")
    ap.add_argument("--only", nargs="+", choices=PARTS, default=list(PARTS))
    args = ap.parse_args()
    CFG.update(load_config(args.config, args.set))
    if device().type == "cuda":
        torch.cuda.set_per_process_memory_fraction(CFG["max_vram_fraction"])
    for name, part in PARTS.items():
        if name in args.only:
            print(f"\n{name.upper()} {part.__doc__}", flush=True)
            part()
    return 0


if __name__ == "__main__":
    sys.exit(main())
