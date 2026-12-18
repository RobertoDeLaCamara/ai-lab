import pytest

from ailab.config import load_config
from ailab.tracking import flatten


def test_load_with_overrides(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("train:\n  epochs: 3\n  lr: 0.1\nname: x\n")
    cfg = load_config(f, ["train.epochs=1", "model.channels=8", "name=y"])
    assert cfg == {"train": {"epochs": 1, "lr": 0.1}, "name": "y", "model": {"channels": 8}}


def test_bad_override(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("a: 1\n")
    with pytest.raises(ValueError):
        load_config(f, ["novalue"])
    with pytest.raises(ValueError):
        load_config(f, ["a.b=2"])


def test_flatten():
    assert flatten({"a": {"b": 1, "c": {"d": 2}}, "e": 3}) == {"a.b": 1, "a.c.d": 2, "e": 3}
