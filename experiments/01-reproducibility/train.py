#!/usr/bin/env python3
"""Reproducibility experiment: measure variance with and without deterministic mode.

This experiment answers:
1. With all seeds fixed and cuDNN deterministic, do two runs produce bit-identical results?
2. Without deterministic mode, how much variance does cuDNN introduce?

Usage:
    # Deterministic run with seed 0
    uv run python experiments/01-reproducibility/train.py

    # Non-deterministic run
    uv run python experiments/01-reproducibility/train.py --set deterministic=false

    # Different seed
    uv run python experiments/01-reproducibility/train.py --set seed=42
"""

from __future__ import annotations

import argparse
import hashlib
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from ailab import load_config, start_run


class SmallCNN(nn.Module):
    """Same architecture as 00-hello-lab for fair comparison.

    Two conv blocks (channels → 2*channels) with max pooling, then MLP to 10 classes.
    """

    def __init__(self, channels: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(channels, channels * 2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels * 2 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x))


def set_seed(seed: int, deterministic: bool, cudnn_benchmark: bool | None = None) -> None:
    """Set all random seeds and configure deterministic behavior.

    This must be called BEFORE creating any tensors, models, or data loaders.

    Args:
        seed: Random seed for all generators.
        deterministic: If True, enable full deterministic mode.
        cudnn_benchmark: Override cuDNN autotuning. None keeps the default for the mode:
            off when deterministic, on otherwise.
    """
    # Python's random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # PyTorch CPU
    torch.manual_seed(seed)

    # PyTorch CUDA (all GPUs)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        # Disable cuDNN autotuning (picks fastest algo, which may vary)
        torch.backends.cudnn.benchmark = False
        # Force deterministic algorithms in cuDNN
        torch.backends.cudnn.deterministic = True
        # Strictest mode: raises error if any non-deterministic op is used
        # Set warn_only=True if you want warnings instead of errors
        torch.use_deterministic_algorithms(True, warn_only=False)
    else:
        # Allow non-deterministic behavior for speed
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False
        torch.use_deterministic_algorithms(False)

    if cudnn_benchmark is not None:
        torch.backends.cudnn.benchmark = cudnn_benchmark


def worker_init_fn(worker_id: int) -> None:
    """Initialize each DataLoader worker with a deterministic seed.

    Without this, each worker has its own random state that isn't controlled
    by the main process's seed, breaking reproducibility.
    """
    # Derive worker seed from PyTorch's initial seed
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def get_dataloaders(cfg: dict) -> tuple[DataLoader, DataLoader]:
    """Create train and test dataloaders with deterministic shuffling.

    Key for reproducibility:
    - Use a Generator with fixed seed for shuffling
    - Use worker_init_fn to seed each worker
    """
    steps = [transforms.ToTensor()]
    if cfg["data"]["normalize"]:
        steps.append(transforms.Normalize((0.2860,), (0.3530,)))  # FashionMNIST mean/std
    transform = transforms.Compose(steps)
    root = Path(cfg["data"]["root"]).expanduser()

    train_ds = datasets.FashionMNIST(root, train=True, download=True, transform=transform)
    test_ds = datasets.FashionMNIST(root, train=False, download=True, transform=transform)

    # Generator for reproducible shuffling order
    g = torch.Generator()
    g.manual_seed(cfg["seed"])

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=2,
        worker_init_fn=worker_init_fn,
        generator=g,
        persistent_workers=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=2,
    )
    return train_loader, test_loader


# Logged with every run so analyze.py never compares hashes computed in different ways.
# 1: SHA256 of the torch.save() bytes (runs up to 2026-12-16). It depends on the serialization
#    format, so a PyTorch upgrade could change the hash of identical weights.
# 2: SHA256 of each tensor's name, dtype, shape and raw bytes, independent of torch.save.
HASH_VERSION = "2"


def model_hash(model: nn.Module) -> str:
    """Compute SHA256 hash of model weights for exact comparison.

    Two models with identical weights will have the same hash.
    This is more precise than comparing metrics, which could match by chance.
    Hashes the raw tensor bytes rather than torch.save() output, so the result
    depends only on the weights, not on PyTorch's serialization format.
    """
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        t = tensor.detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        # reshape(-1) also handles 0-d tensors; view as uint8 gives the exact bit pattern
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()[:16]


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    mixed_precision: bool = False,
) -> float:
    """Train for one epoch, return average loss.

    With mixed_precision, only the forward pass and the loss run under autocast. bfloat16 has the
    same exponent range as float32, so no GradScaler is needed and autocast is the only change.
    """
    model.train()
    total_loss = 0.0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
            loss = criterion(model(X), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * X.size(0)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    mixed_precision: bool = False,
) -> tuple[float, float]:
    """Evaluate model, return (loss, accuracy)."""
    model.eval()
    total_loss = 0.0
    correct = 0
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=mixed_precision):
            logits = model(X)
            loss = criterion(logits, y)
        total_loss += loss.item() * X.size(0)
        correct += (logits.argmax(1) == y).sum().item()
    n = len(loader.dataset)
    return total_loss / n, correct / n


def main():
    parser = argparse.ArgumentParser(description="Reproducibility experiment")
    parser.add_argument(
        "--config",
        default="experiments/01-reproducibility/config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        dest="overrides",
        help="Override config values: --set key.sub=value",
    )
    args = parser.parse_args()

    cfg = load_config(args.config, args.overrides)
    seed = cfg["seed"]
    deterministic = cfg["deterministic"]
    mixed_precision = cfg["mixed_precision"]
    cudnn_benchmark = cfg["cudnn_benchmark"]
    device = torch.device(cfg["device"])

    print(
        f"Configuration: seed={seed}, deterministic={deterministic}, "
        f"mixed_precision={mixed_precision}, cudnn_benchmark={cudnn_benchmark}, device={device}"
    )

    # IMPORTANT: Set seed before ANY tensor/model creation
    set_seed(seed, deterministic, cudnn_benchmark)

    if cfg["num_threads"] is not None:
        torch.set_num_threads(cfg["num_threads"])

    # Create data loaders (uses the seed via generator)
    train_loader, test_loader = get_dataloaders(cfg)

    # Create model (weight initialization uses the seed)
    model = SmallCNN(cfg["model"]["channels"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    criterion = nn.CrossEntropyLoss()

    # Run name encodes the key parameters for easy filtering
    det_str = "det" if deterministic else "nondet"
    amp_str = "-amp" if mixed_precision else ""
    bench_str = "" if cudnn_benchmark is None else f"-bench{int(cudnn_benchmark)}"
    run_name = f"01-reproducibility-s{seed}-{det_str}{amp_str}{bench_str}"
    if not cfg["data"]["normalize"]:
        run_name += "-nonorm"

    with start_run(run_name, cfg, seed=str(seed), deterministic=str(deterministic)):
        import mlflow

        start_time = time.perf_counter()

        for epoch in range(cfg["train"]["epochs"]):
            epoch_start = time.perf_counter()
            train_loss = train_epoch(
                model, train_loader, optimizer, criterion, device, mixed_precision
            )
            test_loss, test_acc = evaluate(model, test_loader, criterion, device, mixed_precision)
            # .item() in both loops already waited for the GPU, so this is real elapsed time
            epoch_time = time.perf_counter() - epoch_start

            mlflow.log_metrics(
                {
                    "train_loss": train_loss,
                    "test_loss": test_loss,
                    "test_accuracy": test_acc,
                    "epoch_time_sec": epoch_time,
                },
                step=epoch,
            )

            print(f"Epoch {epoch}: train_loss={train_loss:.4f}, test_acc={test_acc:.4f}")

        elapsed = time.perf_counter() - start_time

        # Log final model hash for exact comparison between runs
        final_hash = model_hash(model)
        mlflow.log_param("model_hash", final_hash)
        mlflow.log_param("hash_version", HASH_VERSION)
        mlflow.log_metric("training_time_sec", elapsed)

        print(f"\nTraining time: {elapsed:.2f}s")
        print(f"Model hash: {final_hash}")
        print(f"Final test accuracy: {test_acc:.4f}")


if __name__ == "__main__":
    main()
