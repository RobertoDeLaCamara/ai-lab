"""Fast CPU checks for 00-hello-lab. Skipped when torch is not installed (CI has no GPU group)."""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("hello_train", HERE / "train.py")
train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train)


def test_one_step_reduces_loss_on_fixed_batch():
    torch.manual_seed(0)
    model = train.SmallCNN(channels=8)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    loss_fn = torch.nn.CrossEntropyLoss()
    batch = (torch.randn(16, 1, 28, 28), torch.randint(0, 10, (16,)))
    first = train.train_step(model, batch, opt, loss_fn, torch.device("cpu"))
    for _ in range(20):
        last = train.train_step(model, batch, opt, loss_fn, torch.device("cpu"))
    assert last < first


def test_pick_device_cpu():
    assert train.pick_device("cpu").type == "cpu"


@pytest.mark.gpu
def test_cuda_visible():
    assert torch.cuda.is_available()
    x = torch.ones(2, device="cuda")
    assert x.sum().item() == 2
