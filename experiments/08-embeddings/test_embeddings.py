"""Tests for 08-embeddings. CPU only, no data."""

import importlib.util
from pathlib import Path

import pytest
import yaml

torch = pytest.importorskip("torch")

_spec = importlib.util.spec_from_file_location("exp08_w2v", Path(__file__).with_name("w2v.py"))
w2v = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(w2v)


def toy_embeddings():
    # 0-3 in one direction, 4-7 in another, 8 halfway; analogy 0:1 :: 4:5 holds by construction
    e = torch.zeros(9, 4)
    e[0], e[1], e[4], e[5] = (
        torch.tensor([1.0, 0, 0, 0]),
        torch.tensor([1.0, 1, 0, 0]),
        torch.tensor([0, 0, 1.0, 0]),
        torch.tensor([0, 1.0, 1, 0]),
    )
    e[2], e[3] = torch.tensor([1.0, 0, 0, 0.1]), torch.tensor([1.0, 0.1, 0, 0])
    e[6], e[7] = torch.tensor([0, 0, 1.0, 0.1]), torch.tensor([0, 0.1, 1, 0])
    e[8] = torch.tensor([1.0, 0, 1, 0])
    return e


def test_analogy_finds_the_fourth_word():
    assert w2v.analogy(toy_embeddings(), 0, 1, 4) == 5


def test_neighbours_exclude_the_word_itself():
    near = w2v.neighbours(toy_embeddings(), [0], 3)[0].tolist()
    assert 0 not in near and set(near) == {1, 2, 3}


def test_group_purity_is_one_for_separate_groups():
    e = toy_embeddings()
    assert w2v.group_purity(e, {"a": [0, 2, 3], "b": [4, 6, 7]}) == 1


def test_shared_neighbours_of_a_matrix_with_itself_is_one():
    e = torch.randn(30, 8)
    assert w2v.shared_neighbours(e, e, list(range(10)), 5) == 1


def test_mean_cosine_after_centering_is_near_zero():
    e = torch.randn(200, 16) + 3
    assert w2v.mean_cosine(e, list(range(200))) > 0.8
    assert abs(w2v.mean_cosine(e, list(range(200)), centre=True)) < 0.01


def test_word2vec_does_not_start_from_the_global_seed():
    tokens = torch.randint(20, (500,))
    torch.manual_seed(0)
    global_draw = torch.nn.Embedding(20, 8).weight.detach()
    common = {"vocab": 20, "dim": 8, "window": 2, "negatives": 2, "passes": 0, "batch_size": 16}
    start = w2v.train_word2vec(tokens, lr=0.01, seed=0, **common)
    assert not torch.allclose(start, global_draw)
    assert torch.equal(start, w2v.train_word2vec(tokens, lr=0.01, seed=0, **common))


def test_word2vec_brings_together_tokens_with_the_same_contexts():
    # 0 and 1 only ever sit between two 4s, 2 and 3 between two 5s
    tokens = torch.tensor([4, 0, 4, 1, 4, 5, 2, 5, 3, 5] * 200)
    common = {"vocab": 6, "dim": 8, "window": 1, "negatives": 2, "batch_size": 64, "lr": 0.05}
    e = w2v.unit(w2v.train_word2vec(tokens, passes=20, seed=0, **common))
    assert e[0] @ e[1] > e[0] @ e[2]
    assert e[2] @ e[3] > e[2] @ e[1]


def test_words_file_is_complete():
    words = yaml.safe_load(Path(__file__).with_name("words.yaml").read_text("utf-8"))
    assert all(len(a) == 4 for items in words["analogies"].values() for a in items)
    assert sum(len(items) for items in words["analogies"].values()) == 29
    assert all(len(set(ws)) == 10 for ws in words["categories"].values())
