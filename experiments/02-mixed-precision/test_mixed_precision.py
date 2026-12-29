"""Fast CPU checks for 02-mixed-precision. Skipped when torch is not installed (CI)."""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

_spec = importlib.util.spec_from_file_location("exp02_train", Path(__file__).with_name("train.py"))
train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train)


@pytest.mark.parametrize("name", ["small", "resnet18"])
def test_model_output_shape(name):
    if name == "resnet18":
        pytest.importorskip("torchvision")
    assert train.build_model(name).eval()(torch.zeros(2, 1, 28, 28)).shape == (2, 10)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_training_reduces_loss_and_keeps_fp32_weights(precision):
    torch.manual_seed(0)
    model = train.build_model("small")
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    x, y = torch.randn(32, 1, 28, 28), torch.randint(0, 10, (32,))
    losses = [
        train.train_epoch(model, x, y, torch.arange(32), 16, opt, scaler, precision)
        for _ in range(8)
    ]
    assert losses[-1] < losses[0]
    assert all(p.dtype == torch.float32 for p in model.parameters())


def test_autocast_changes_the_output_dtype():
    model = train.build_model("small")
    with train.autocast(torch.device("cpu"), "bf16"):
        assert model(torch.zeros(1, 1, 28, 28)).dtype == torch.bfloat16
