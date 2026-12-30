"""Tests for 09-nanogpt-scaling. CPU only, no data."""

import importlib.util
import itertools
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

_spec = importlib.util.spec_from_file_location("exp09_gpt", Path(__file__).with_name("gpt.py"))
gpt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gpt)


def test_output_does_not_see_the_future():
    torch.manual_seed(0)
    model = gpt.GPT(50, 32, 2, 4, 16).eval()
    x = torch.randint(50, (2, 16))
    changed = x.clone()
    changed[:, 10:] = (changed[:, 10:] + 1) % 50
    with torch.no_grad():
        assert torch.allclose(model(x)[:, :10], model(changed)[:, :10], atol=1e-5)
        assert not torch.allclose(model(x)[:, 10:], model(changed)[:, 10:], atol=1e-5)


def test_parameters_without_embeddings_are_about_12_layers_dim_squared():
    total, n = gpt.parameters(gpt.GPT(4096, 128, 4, 4, 256))
    assert total - n == 4096 * 128 + 256 * 128
    assert 12 * 4 * 128**2 <= n <= 12 * 4 * 128**2 * 1.02


def test_small_init_draws_with_standard_deviation_002():
    torch.manual_seed(0)
    small, default = gpt.GPT(4096, 128, 4, 4, 64), gpt.GPT(4096, 128, 4, 4, 64, init="default")
    assert small.tokens.weight.std().item() == pytest.approx(0.02, rel=0.05)
    assert default.tokens.weight.std().item() == pytest.approx(1, rel=0.05)
    out = small.blocks[0].attn.out.weight.std().item()
    assert out == pytest.approx(0.02 / np.sqrt(8), rel=0.1)


def test_weight_decay_only_on_matrices():
    opt = gpt.optimizer(gpt.GPT(50, 32, 1, 4, 8), 1e-3, 0.1)
    decayed, rest = opt.param_groups
    assert decayed["weight_decay"] == 0.1 and all(p.dim() == 2 for p in decayed["params"])
    assert rest["weight_decay"] == 0 and all(p.dim() == 1 for p in rest["params"])


def test_learning_rate_warms_up_then_decays_to_the_floor():
    rates = [gpt.lr_at(s, 100, 1.0, 10, 0.1) for s in range(100)]
    assert rates[0] == pytest.approx(0.1) and rates[9] == pytest.approx(1)
    assert all(a >= b for a, b in itertools.pairwise(rates[9:]))
    assert rates[-1] == pytest.approx(0.1)


def test_fit_recovers_a_known_law():
    n = np.array([1e5, 3e5, 1e6, 3e6, 1e7])
    loss = gpt.power_law(n / 1e6, 1.5, 0.3, 2.0)
    a, alpha, c = gpt.fit(n, loss)
    assert (a, alpha, c) == pytest.approx((1.5, 0.3, 2.0), rel=1e-3)


def test_slope_of_a_pure_power_law():
    n = np.array([1e5, 1e6, 1e7])
    assert gpt.slope(n, 5 * n**-0.076) == pytest.approx(0.076)


def test_envelope_picks_the_lowest_run_at_each_budget():
    curves = {
        "small": [(1, 5.0), (10, 4.0), (100, 3.8)],
        "large": [(10, 4.5), (100, 3.5), (1000, 3.0)],
    }
    best = {c: run for c, run, _ in gpt.envelope(curves, [1, 10, 100, 1000])}
    assert best == {1: "small", 10: "small", 100: "large", 1000: "large"}
