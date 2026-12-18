"""00-hello-lab: tiny FashionMNIST CNN to validate GPU + MLflow + artifact store end to end.

uv sync --group gpu
set -a; . ./.env; set +a
uv run python experiments/00-hello-lab/train.py [--set train.epochs=1]
"""

from __future__ import annotations

import argparse
import subprocess
import time
from pathlib import Path

import mlflow
import torch
from torch import nn
from torch.utils.data import DataLoader

from ailab import load_config, start_run

HERE = Path(__file__).resolve().parent


class SmallCNN(nn.Module):
    def __init__(self, channels: int = 32, n_classes: int = 10) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, channels, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(channels, channels * 2, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(channels * 2 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def pick_device(pref: str) -> torch.device:
    if pref == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(pref)


def train_step(model, batch, optimizer, loss_fn, device) -> float:
    x, y = (t.to(device, non_blocking=True) for t in batch)
    optimizer.zero_grad(set_to_none=True)
    loss = loss_fn(model(x), y)
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        pred = model(x.to(device)).argmax(1).cpu()
        correct += (pred == y).sum().item()
        total += y.numel()
    model.train()
    return correct / total


def loaders(cfg: dict) -> tuple[DataLoader, DataLoader]:
    from torchvision import datasets, transforms

    tf = transforms.ToTensor()
    root = Path(cfg["data"]["root"]).expanduser()
    train = datasets.FashionMNIST(root, train=True, download=True, transform=tf)
    test = datasets.FashionMNIST(root, train=False, download=True, transform=tf)
    kw = {"batch_size": cfg["train"]["batch_size"], "num_workers": 2, "pin_memory": True}
    return DataLoader(train, shuffle=True, **kw), DataLoader(test, **kw)


def gpu_info() -> str:
    try:
        return subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return "nvidia-smi not available"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=HERE / "config.yaml")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. train.epochs=1")
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    torch.manual_seed(cfg["seed"])
    device = pick_device(cfg["device"])

    train_dl, test_dl = loaders(cfg)
    model = SmallCNN(cfg["model"]["channels"]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"])
    loss_fn = nn.CrossEntropyLoss()

    with start_run("00-hello-lab", cfg, device=str(device)):
        mlflow.log_text(gpu_info(), "nvidia-smi.txt")
        if device.type == "cuda":
            mlflow.set_tag("gpu", torch.cuda.get_device_name(0))
        step = 0
        t0 = time.perf_counter()
        for epoch in range(cfg["train"]["epochs"]):
            for batch in train_dl:
                loss = train_step(model, batch, opt, loss_fn, device)
                if step % 100 == 0:
                    mlflow.log_metric("train_loss", loss, step=step)
                step += 1
            acc = evaluate(model, test_dl, device)
            mlflow.log_metric("test_accuracy", acc, step=epoch)
            print(f"epoch {epoch}: test_accuracy={acc:.4f}")
        mlflow.log_metric("train_seconds", time.perf_counter() - t0)
        path = HERE / "outputs" / "model.pt"
        path.parent.mkdir(exist_ok=True)
        torch.save(model.state_dict(), path)
        mlflow.log_artifact(str(path))


if __name__ == "__main__":
    main()
