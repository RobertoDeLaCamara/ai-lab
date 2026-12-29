"""Tests for 07-attention-from-scratch. CPU only, no data."""

import importlib.util
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
F = torch.nn.functional

_spec = importlib.util.spec_from_file_location(
    "exp07_attention", Path(__file__).with_name("attention.py")
)
att = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(att)


@pytest.fixture(autouse=True)
def seed():
    torch.manual_seed(0)


def qkv(t=16, d=8):
    return [torch.randn(2, 3, t, d, dtype=torch.float64) for _ in range(3)]


@pytest.mark.parametrize("causal", [True, False])
def test_matches_scaled_dot_product_attention(causal):
    q, k, v = qkv()
    want = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
    assert torch.allclose(att.attention(q, k, v, causal=causal), want)


def test_without_scaling_is_attention_on_scaled_queries():
    q, k, v = qkv()
    want = att.attention(q * q.shape[-1] ** 0.5, k, v)
    assert torch.allclose(att.attention(q, k, v, scale=False), want)


def test_matches_nn_multiheadattention():
    ours = att.SelfAttention(16, 4).double()
    theirs = torch.nn.MultiheadAttention(16, 4, batch_first=True).double()
    with torch.no_grad():
        theirs.in_proj_weight.copy_(ours.qkv.weight)
        theirs.in_proj_bias.copy_(ours.qkv.bias)
        theirs.out_proj.weight.copy_(ours.out.weight)
        theirs.out_proj.bias.copy_(ours.out.bias)
    x = torch.randn(2, 10, 16, dtype=torch.float64)
    mask = torch.nn.Transformer.generate_square_subsequent_mask(10, dtype=torch.float64)
    assert torch.allclose(ours(x), theirs(x, x, x, attn_mask=mask, need_weights=False)[0])


@pytest.mark.parametrize("causal", [True, False])
def test_the_mask_stops_the_future_from_reaching_the_past(causal):
    layer = att.SelfAttention(8, 2, causal=causal)
    x = torch.randn(1, 12, 8)
    changed = x.clone()
    changed[0, 7] += 1
    moved = (layer(changed)[0, :7] - layer(x)[0, :7]).abs().max().item()
    assert (moved == 0) is causal


def test_without_mask_or_positions_order_does_not_matter():
    layer = att.SelfAttention(8, 2, causal=False)
    x, order = torch.randn(1, 12, 8), torch.randperm(12)
    assert torch.allclose(layer(x[:, order]), layer(x)[:, order], atol=1e-6)


def test_the_number_of_heads_does_not_change_the_parameters():
    sizes = {
        heads: sum(p.numel() for p in att.TinyLM(50, 16, 2, heads, 8).parameters())
        for heads in (1, 4, 8)
    }
    assert len(set(sizes.values())) == 1


def test_small_model_shapes_and_options():
    model = att.TinyLM(50, 16, 2, 4, 8, positions=False)
    assert model(torch.randint(50, (3, 8))).shape == (3, 8, 50)
    model.set_causal(False)
    assert not any(block.attn.causal for block in model.blocks)
    with pytest.raises(ValueError):
        att.SelfAttention(10, 4)
