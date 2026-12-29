"""Tests for 06-tokenizer. Nothing is downloaded."""

import importlib.util
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("tokenizers")

_spec = importlib.util.spec_from_file_location("exp06_run", Path(__file__).with_name("run.py"))
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)
bpe = run.bpe

TEXT = (
    "Once upon a time, there was a little girl named Lily. She loved to play outside in the sun. "
    "One day, she saw a big dog. The dog's name was Max, and it was 3 years old!\n\n"
    'Lily said, "Hi, Max!" Max wagged his tail. They played all day.'
)


def test_merge_replaces_every_occurrence_left_to_right():
    assert bpe.merge([1, 1, 1, 2, 1, 1], (1, 1), 9) == [9, 1, 2, 9]


def test_wikipedia_example():
    # https://en.wikipedia.org/wiki/Byte_pair_encoding: aa first, then ab, then the two new tokens
    merges = bpe.train(Counter({"aaabdaaabac": 1}), 259)
    assert bpe.vocab(merges)[256:] == [b"aa", b"ab", b"aaab"]


def test_record_keeps_the_count_of_each_merge():
    record = []
    bpe.train(Counter({"aaabdaaabac": 1}), 259, record)
    assert record == [4, 2, 2]


def test_smaller_vocabulary_is_a_prefix():
    counts = bpe.count_words([TEXT])
    assert bpe.train(counts, 300) == bpe.train(counts, 330)[:44]


@pytest.mark.parametrize("text", [TEXT, "naïve café, 東京 🙂 and \t tabs", ""])
def test_encode_then_decode_gives_the_text_back(text):
    merges = bpe.train(bpe.count_words([TEXT]), 330)
    ids = bpe.encode(text, bpe.ranks(merges))
    assert bpe.decode(ids, bpe.vocab(merges)) == text


def test_encoding_compresses_the_training_text():
    merges = bpe.train(bpe.count_words([TEXT]), 330)
    assert len(bpe.encode(TEXT, bpe.ranks(merges))) < len(TEXT.encode()) / 2
    assert bpe.bytes_per_token(bpe.count_words([TEXT]), bpe.ranks(merges, 256)) == 1


def test_no_split_treats_each_document_as_a_word():
    assert bpe.count_words(["a b", "a b"], split=False) == Counter({"a b": 2})


def test_byte_map_is_the_one_of_gpt2():
    chars = run.byte_to_char()
    assert len(set(chars.values())) == 256
    assert chars[ord(" ")] == "Ġ" and chars[ord("\n")] == "Ċ"
    assert run.to_bytes("Ġcat") == b" cat"


def test_split_into_words_matches_tokenizers():
    tok = run.hf_train([TEXT], 300)
    assert bpe.PATTERN.findall(TEXT) == run.hf_words(tok, TEXT)


def test_merges_from_tokenizers_are_bytes():
    merges = run.hf_merges(run.hf_train([TEXT], 300))
    assert len(merges) == 300 - 256
    assert all(isinstance(a, bytes) and isinstance(b, bytes) for a, b in merges)


def test_stories_drop_separators_and_cut_partial_stories(tmp_path):
    path = tmp_path / "t.txt"
    path.write_text(f"One.\n{run.SEP}\nTwo.\n{run.SEP}\nThree, cut", encoding="utf-8")
    assert run.stories(path) == ["One.", "Two.", "Three, cut"]
    assert run.stories(path, max_mb=1) == ["One.", "Two."]
