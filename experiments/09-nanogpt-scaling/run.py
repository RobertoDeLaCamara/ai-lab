#!/usr/bin/env python3
"""Answer the questions of the README.

Usage:
    uv run --no-sync python experiments/09-nanogpt-scaling/run.py [--only n4 n1]
        [--set train.tokens=5_000_000]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from functools import cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ailab import load_config

HERE = Path(__file__).resolve().parent
EXP06 = HERE.parent / "06-tokenizer"
EXP08 = HERE.parent / "08-embeddings"
sys.path.insert(0, str(HERE))
import gpt  # noqa: E402

CFG: dict = {}


def device() -> torch.device:
    return torch.device(CFG["device"])


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.CFG.update(load_config(path.parent / "config.yaml"))
    return module


@cache
def exp08():
    """Experiment 08, for its analogies, word groups and neighbours."""
    module = load("exp08_run", EXP08 / "run.py")
    module.CFG["device"] = CFG["device"]
    return module


@cache
def data() -> dict[str, torch.Tensor]:
    """Train tokens (100 MB), the first 20 MB of them, and validation tokens."""
    r6 = load("exp06_run", EXP06 / "run.py")
    d = CFG["data"]
    small = r6.train_docs(d["small_mb"])
    merges = r6.bpe.train(r6.count(small), d["vocab_size"])
    rank, known = r6.bpe.ranks(merges), {}

    def encode(texts: list[str]) -> torch.Tensor:
        ids: list[int] = []
        for text in texts:
            for word in r6.bpe.PATTERN.findall(text):
                if word not in known:
                    known[word] = r6.bpe.encode_word(word, rank)
                ids.extend(known[word])
        return torch.tensor(ids, dtype=torch.long, device=device())

    out = {
        "train": encode(r6.train_docs(d["train_mb"])),
        "small": encode(small),
        "valid": encode(r6.valid_docs()),
    }
    print("  tokens: " + ", ".join(f"{k} {len(v) / 1e6:.1f} M" for k, v in out.items()), flush=True)
    return out


def evaluate(model: gpt.GPT, tokens: torch.Tensor, batches: int, context: int) -> float:
    """Mean loss over fixed, non-overlapping windows from the start of tokens."""
    n = CFG["train"]["batch_size"]
    windows = tokens[: batches * n * (context + 1)].view(-1, context + 1)
    losses = []
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        for chunk in windows.split(n):
            logits = model(chunk[:, :-1])
            losses.append(F.cross_entropy(logits.flatten(0, 1).float(), chunk[:, 1:].flatten()))
    model.train()
    return torch.stack(losses).mean().item()


@cache
def run(
    dim: int,
    layers: int,
    lr: float,
    tokens: int,
    seed: int = 0,
    init: str = "small",
    source: str = "train",
    context: int | None = None,
    schedule: bool = True,
    embeddings: bool = False,
) -> dict:
    """Train one model; its sizes, losses, validation curve and, if asked, embeddings."""
    t, c = CFG["train"], context or CFG["model"]["context"]
    steps = tokens // (t["batch_size"] * c)
    torch.manual_seed(seed)
    model = gpt.GPT(
        CFG["data"]["vocab_size"], dim, layers, dim // CFG["model"]["head_dim"], c, init
    ).to(device())
    start = model.tokens.weight.detach().clone()
    total, n = gpt.parameters(model)
    opt = gpt.optimizer(model, lr, t["weight_decay"])
    warmup = max(1, int(t["warmup"] * steps))
    g = torch.Generator(device=device()).manual_seed(seed)
    train_tokens, valid = data()[source], data()["valid"]
    curve, began = [], time.perf_counter()
    for step in range(steps):
        rate = gpt.lr_at(step, steps, lr, warmup, t["floor"]) if schedule else lr
        for group in opt.param_groups:
            group["lr"] = rate
        starts = torch.randint(
            len(train_tokens) - c - 1, (t["batch_size"],), generator=g, device=device()
        )
        window = train_tokens[starts[:, None] + torch.arange(c + 1, device=device())]
        with torch.autocast("cuda", torch.bfloat16):
            loss = F.cross_entropy(
                model(window[:, :-1]).flatten(0, 1).float(), window[:, 1:].flatten()
            )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (step + 1) % t["curve_every"] == 0:
            seen = (step + 1) * t["batch_size"] * c
            curve.append((seen, evaluate(model, valid, t["curve_batches"], c)))
    torch.cuda.synchronize()
    out = {
        "total": total,
        "n": n,
        "steps": steps,
        "seconds": time.perf_counter() - began,
        "valid": evaluate(model, valid, t["eval_batches"], c),
        "train": evaluate(model, train_tokens, t["eval_batches"], c),
        "curve": curve,
    }
    if embeddings:
        out["embeddings"], out["start"] = model.tokens.weight.detach().clone(), start
    del model, opt
    torch.cuda.empty_cache()
    return out


def millions(n: int) -> str:
    return f"{n / 1e6:.2f} M"


def sizes() -> list[tuple[int, int]]:
    return [tuple(s) for s in CFG["model"]["sizes"]]


def best_lr(dim: int, layers: int) -> float:
    t = CFG["train"]
    return min(t["lrs"], key=lambda lr: run(dim, layers, lr, t["sweep_tokens"])["valid"])


def scaling() -> tuple[list[int], list[float]]:
    """N1's runs: non-embedding parameters and validation loss averaged over the seeds."""
    t, ns, losses = CFG["train"], [], []
    for dim, layers in sizes():
        runs = [run(dim, layers, best_lr(dim, layers), t["tokens"], s) for s in t["seeds"]]
        ns.append(runs[0]["n"])
        losses.append(float(np.mean([r["valid"] for r in runs])))
    return ns, losses


# --- the questions ----------------------------------------------------------------------------


def n4() -> None:
    """Best learning rate by size, on a short run."""
    t = CFG["train"]
    print(f"  validation loss after {t['sweep_tokens'] / 1e6:.0f} M tokens, seed 0")
    print("  dim x layers  parameters  " + "  ".join(f"lr {lr:<6g}" for lr in t["lrs"]) + "  best")
    for dim, layers in sizes():
        cells = [run(dim, layers, lr, t["sweep_tokens"]) for lr in t["lrs"]]
        row = "  ".join(f"{c['valid']:9.3f}" for c in cells)
        label = f"{dim} x {layers}"
        print(f"  {label:12}  {millions(cells[0]['n']):>10}  {row}  {best_lr(dim, layers):g}")


def n1() -> None:
    """Validation loss against parameters, fitted with a power law."""
    t = CFG["train"]
    print(
        f"  {t['tokens'] / 1e6:.0f} M tokens per run, seeds {t['seeds']}, each size at its best lr"
    )
    print("  dim x layers  parameters (all)        lr     validation loss by seed     mean  time")
    for dim, layers in sizes():
        lr = best_lr(dim, layers)
        runs = [run(dim, layers, lr, t["tokens"], s) for s in t["seeds"]]
        by_seed = ", ".join(f"{r['valid']:.3f}" for r in runs)
        mean = np.mean([r["valid"] for r in runs])
        label = f"{dim} x {layers}"
        print(
            f"  {label:12}  {millions(runs[0]['n']):>10} ({millions(runs[0]['total'])})  {lr:<6g}"
            f"  {by_seed:26}  {mean:.3f}  {runs[0]['seconds']:.0f} s"
        )
    ns, losses = scaling()
    a, alpha, c = gpt.fit(ns, losses)
    print(f"  fit L = {a:.3f} · (N / 1 M)^-{alpha:.3f} + {c:.3f}")
    print(
        f"  pure power law L ∝ N^-alpha (Kaplan's form): alpha = {gpt.slope(ns, losses):.3f}"
        "; Kaplan 0.076"
    )


def n2() -> None:
    """Fitted on the 5 smaller sizes, does the law predict the largest?"""
    ns, losses = scaling()
    a, alpha, c = gpt.fit(ns[:-1], losses[:-1])
    predicted = gpt.power_law(ns[-1] / 1e6, a, alpha, c)
    pure = gpt.slope(ns[:-1], losses[:-1])
    pure_pred = losses[-2] * (ns[-1] / ns[-2]) ** -pure
    print(f"  fit on the 5 smaller: L = {a:.3f} · (N / 1 M)^-{alpha:.3f} + {c:.3f}")
    print(
        f"  {millions(ns[-1])}: predicted {predicted:.3f}, measured {losses[-1]:.3f}, "
        f"error {predicted - losses[-1]:+.3f}"
    )
    print(
        f"  pure power law from the same points (alpha = {pure:.3f}): predicted {pure_pred:.3f}, "
        f"error {pure_pred - losses[-1]:+.3f}"
    )


def n3() -> None:
    """At a fixed compute C = 6 · N · D, which size has the lowest loss?"""
    t, curves, sizes_by_run = CFG["train"], {}, {}
    for dim, layers in sizes():
        runs = [run(dim, layers, best_lr(dim, layers), t["tokens"], s) for s in t["seeds"]]
        total = runs[0]["total"]
        points = [
            (6 * total * seen, float(np.mean([r["curve"][i][1] for r in runs])))
            for i, (seen, _) in enumerate(runs[0]["curve"])
        ]
        curves[(dim, layers)], sizes_by_run[(dim, layers)] = points, total
    low = min(p[0][0] for p in curves.values())
    high = max(p[-1][0] for p in curves.values())
    print("  N counts every parameter here, embeddings included, as Chinchilla does")
    print("  compute (FLOPs)  best size   its loss  tokens seen  tokens per parameter")
    for c, size, loss in gpt.envelope(curves, np.geomspace(low, high, 12)):
        total = sizes_by_run[size]
        seen = c / (6 * total)
        label = f"{size[0]} x {size[1]}"
        print(f"  {c:15.2e}  {label:9}  {loss:8.3f}  {seen / 1e6:8.1f} M  {seen / total:8.1f}")


def n5() -> None:
    """Same parameters, different shape: wide and shallow or narrow and deep."""
    t = CFG["train"]
    lr = best_lr(256, 4)
    print(f"  {t['tokens'] / 1e6:.0f} M tokens, seed 0, lr {lr:g} (the best of 256 x 4)")
    for dim, layers in (tuple(s) for s in CFG["model"]["shapes"]):
        r = run(dim, layers, lr, t["tokens"])
        label = f"{dim} x {layers}"
        print(f"  {label:9}  {millions(r['n'])}  validation {r['valid']:.3f}  {r['seconds']:.0f} s")


def n6() -> None:
    """Initialization: standard deviation 1 (experiment 07) against 0.02 (nanoGPT)."""
    e, t, x = exp08(), CFG["train"], CFG["exp07"]
    tokens = x["steps"] * t["batch_size"] * x["context"]
    ids, k = e.frequent(), e.CFG["neighbours"]
    print(
        f"  the small model of experiment 07: {x['dim']} x {x['layers']}, {x['steps']} steps, "
        f"constant lr {x['lr']}, 20 MB"
    )
    for init in ("default", "small"):
        runs = [
            run(x["dim"], x["layers"], x["lr"], tokens, s, init, "small", x["context"], False, True)
            for s in x["seeds"]
        ]
        label = "std 1 (experiment 07)" if init == "default" else "std 0.02 (nanoGPT)"
        print(f"  {label}: validation " + ", ".join(f"{r['valid']:.3f}" for r in runs))
        for s, r in zip(x["seeds"], runs, strict=True):
            emb, start = r["embeddings"].float(), r["start"].float()
            moved = (emb[ids] - start[ids]).norm() / start[ids].norm()
            kept = e.w2v.shared_neighbours(emb, start, ids, k)
            e.report(f"  seed {s}", emb)
            print(
                f"      moved {moved:.0%} of their starting length; "
                f"{kept:.0%} of the {k} nearest still those of the start"
            )
        seed0, seed1 = runs[0]["embeddings"], runs[1]["embeddings"]
        print(
            f"    seed 0 and seed 1 share {e.w2v.shared_neighbours(seed0, seed1, ids, k):.0%} "
            "of the nearest neighbours"
        )
    lr = best_lr(256, 4)
    print(f"  256 x 4, {t['tokens'] / 1e6:.0f} M tokens, lr {lr:g}:")
    for init in ("default", "small"):
        r = run(256, 4, lr, t["tokens"], 0, init)
        print(f"    init {init:7}  validation {r['valid']:.3f}")


def n7() -> None:
    """The largest model on repeated data: 20 MB about four times, or 100 MB once."""
    t = CFG["train"]
    dim, layers = sizes()[-1]
    lr = best_lr(dim, layers)
    for source in ("train", "small"):
        r = run(dim, layers, lr, t["tokens"], 0, source=source)
        passes = t["tokens"] / len(data()[source])
        print(
            f"  {source:5} ({len(data()[source]) / 1e6:.1f} M tokens, {passes:.1f} passes): "
            f"train {r['train']:.3f}, validation {r['valid']:.3f}, "
            f"gap {r['valid'] - r['train']:+.3f}"
        )
        points = ", ".join(f"{seen / 1e6:.0f} M {loss:.2f}" for seen, loss in r["curve"][2::3])
        print(f"    validation along the way: {points}")


PARTS = {"n4": n4, "n1": n1, "n2": n2, "n3": n3, "n5": n5, "n6": n6, "n7": n7}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=HERE / "config.yaml")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. train.tokens=5e6")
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
