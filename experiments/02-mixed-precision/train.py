#!/usr/bin/env python3
"""Mixed precision: speed, memory and accuracy of fp32, bf16 and fp16 on one GPU.

The whole dataset lives on the device, so the data loader cannot hide a GPU speedup.

Usage:
    uv run --no-sync python experiments/02-mixed-precision/train.py \
        [--set precision=bf16] [--set model.name=small] [--set seed=1]
"""

from __future__ import annotations

import argparse
import contextlib
import math
import time
from pathlib import Path

import torch
from torch import nn

from ailab import load_config, start_run

HERE = Path(__file__).resolve().parent
AUTOCAST_DTYPE = {
    "fp32": None,
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp16-noscaler": torch.float16,
}


def build_model(name: str) -> nn.Module:
    if name == "small":
        return nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )
    if name == "resnet18":
        from torchvision.models import resnet18

        model = resnet18(num_classes=10)
        # Stem for 28x28 grayscale: keep the resolution instead of reducing it 4x
        model.conv1 = nn.Conv2d(1, 64, 3, padding=1, bias=False)
        model.maxpool = nn.Identity()
        return model
    raise ValueError(f"unknown model {name!r}")


def autocast(device: torch.device, precision: str):
    dtype = AUTOCAST_DTYPE[precision]
    return torch.autocast(device.type, dtype=dtype) if dtype else contextlib.nullcontext()


def load_data(root: Path, train: bool, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    from torchvision.datasets import FashionMNIST

    ds = FashionMNIST(root, train=train, download=True)
    x = ds.data.to(device).unsqueeze(1).float().div_(255).sub_(0.2860).div_(0.3530)
    return x, ds.targets.to(device)


def train_epoch(model, x, y, order, batch_size, optimizer, scaler, precision) -> float:
    """One epoch without the last partial batch. Returns the mean loss."""
    model.train()
    steps = len(order) // batch_size
    total = torch.zeros((), device=x.device)
    for i in range(steps):
        idx = order[i * batch_size : (i + 1) * batch_size]
        optimizer.zero_grad(set_to_none=True)
        with autocast(x.device, precision):
            loss = nn.functional.cross_entropy(model(x[idx]), y[idx])
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += loss.detach()
    return total.item() / steps  # .item() waits for the GPU, so epoch timings are real


@torch.no_grad()
def evaluate(model, x, y, precision, batch_size: int = 1000) -> float:
    model.eval()
    correct = torch.zeros((), device=x.device)
    for xb, yb in zip(x.split(batch_size), y.split(batch_size), strict=True):
        with autocast(x.device, precision):
            correct += (model(xb).argmax(1) == yb).sum()
    return correct.item() / len(x)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=HERE / "config.yaml")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. precision=bf16")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)

    precision, batch_size = cfg["precision"], cfg["train"]["batch_size"]
    if precision not in AUTOCAST_DTYPE:
        raise ValueError(f"unknown precision {precision!r}")
    device = torch.device(cfg["device"])
    torch.manual_seed(cfg["seed"])
    if device.type == "cuda":
        torch.cuda.set_per_process_memory_fraction(cfg["max_vram_fraction"])

    root = Path(cfg["data"]["root"]).expanduser()
    x, y = load_data(root, True, device)
    x_test, y_test = load_data(root, False, device)
    model = build_model(cfg["model"]["name"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    # Disabled, the scaler is a no-op, so every precision runs the same loop
    scaler = torch.amp.GradScaler(device.type, enabled=precision == "fp16")
    shuffle = torch.Generator().manual_seed(cfg["seed"])

    name = f"02-mixed-precision-{cfg['model']['name']}-{precision}-s{cfg['seed']}"
    with start_run(name, cfg):
        import mlflow

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        for epoch in range(cfg["train"]["epochs"]):
            order = torch.randperm(len(x), generator=shuffle).to(device)
            start = time.perf_counter()
            loss = train_epoch(model, x, y, order, batch_size, optimizer, scaler, precision)
            seconds = time.perf_counter() - start
            acc = evaluate(model, x_test, y_test, precision)
            metrics = {
                "test_accuracy": acc,
                "images_per_sec": len(order) // batch_size * batch_size / seconds,
                "diverged": float(not math.isfinite(loss)),
            }
            if math.isfinite(loss):
                metrics["train_loss"] = loss
            if scaler.is_enabled():
                metrics["loss_scale"] = scaler.get_scale()
            if device.type == "cuda":
                metrics["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2**20
            mlflow.log_metrics(metrics, step=epoch)
            print(f"{name} epoch {epoch}: " + " ".join(f"{k}={v:.4f}" for k, v in metrics.items()))


if __name__ == "__main__":
    main()
