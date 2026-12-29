#!/usr/bin/env python3
"""Train a byte-level BPE on TinyStories and answer the questions of the README.

Usage:
    uv run --no-sync python experiments/06-tokenizer/run.py [--only t1] [--set train_mb=20]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path

import requests
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

from ailab import load_config

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bpe  # noqa: E402

SEP = "<|endoftext|>"
URL = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{revision}/{name}"
TRAIN, VALID = "TinyStoriesV2-GPT4-train.txt", "TinyStoriesV2-GPT4-valid.txt"
CFG: dict = {}


# --- Data -------------------------------------------------------------------------------------


def fetch(name: str, max_mb: int | None = None, sha256: str | None = None) -> Path:
    """Download once to data.root. With max_mb, only the start, cut after the last whole story."""
    root = Path(CFG["data"]["root"]).expanduser()
    path = root / (f"{Path(name).stem}-first-{max_mb}mb.txt" if max_mb else name)
    if path.exists():
        return path
    root.mkdir(parents=True, exist_ok=True)
    headers = {"Range": f"bytes=0-{max_mb * 1_000_000 - 1}"} if max_mb else {}
    print(f"  downloading {name}" + (f" (first {max_mb} MB)" if max_mb else ""), flush=True)
    url = URL.format(revision=CFG["data"]["revision"], name=name)
    with requests.get(url, headers=headers, timeout=60, stream=True) as r:
        r.raise_for_status()
        data = b"".join(r.iter_content(1 << 20))
    if sha256 and hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError(f"{name}: sha256 does not match the pinned revision")
    if max_mb:
        data = data[: data.rindex(SEP.encode()) + len(SEP)]
    tmp = path.with_suffix(".part")
    tmp.write_bytes(data)
    tmp.rename(path)
    return path


def stories(path: Path, max_mb: int | None = None) -> list[str]:
    """Whole stories from the first max_mb MB, without the separators."""
    data = path.read_bytes()
    if max_mb:
        data = data[: max_mb * 1_000_000]
        data = data[: data.rindex(SEP.encode())]
    return [s.strip() for s in data.decode("utf-8").split(SEP) if s.strip()]


@cache
def train_docs(mb: int) -> list[str]:
    return stories(fetch(TRAIN, CFG["data"]["download_mb"]), mb)


@cache
def valid_docs() -> list[str]:
    return stories(fetch(VALID, sha256=CFG["data"]["valid_sha256"]))


def count(docs: list[str], split: bool = True) -> Counter:
    """Word counts, in parallel."""
    n = CFG["workers"]
    chunks = [docs[i * len(docs) // n : (i + 1) * len(docs) // n] for i in range(n)]
    total: Counter = Counter()
    with ProcessPoolExecutor(n) as ex:
        for part in ex.map(partial(bpe.count_words, split=split), chunks):
            total.update(part)
    return total


@cache
def valid_counts() -> Counter:
    return count(valid_docs())


@cache
def trained(mb: int) -> tuple[list[bpe.Pair], list[int]]:
    """Merges and the count of each merged pair."""
    record: list[int] = []
    return bpe.train(count(train_docs(mb)), max(CFG["vocab_sizes"]), record), record


def merges(mb: int) -> list[bpe.Pair]:
    return trained(mb)[0]


def repo_text(pattern: str) -> str:
    """Every file of the repo that git tracks and matches pattern, in any folder."""
    root = HERE.parents[1]
    out = subprocess.run(["git", "ls-files", pattern], cwd=root, capture_output=True, text=True)
    text = "\n".join((root / f).read_text("utf-8") for f in out.stdout.split())
    if not text:
        raise ValueError(f"no tracked files match {pattern}")
    return text


def show(token: bytes) -> str:
    return repr(token.decode("utf-8", errors="replace"))


# --- Reference implementation: Hugging Face tokenizers -----------------------------------------


def byte_to_char() -> dict[int, str]:
    """GPT-2's map from bytes to printable characters, used by ByteLevel: a space becomes 'Ġ'."""
    printable = [
        *range(ord("!"), ord("~") + 1),
        *range(ord("¡"), ord("¬") + 1),
        *range(ord("®"), ord("ÿ") + 1),
    ]
    chars, extra = {b: chr(b) for b in printable}, 0
    for b in range(256):
        if b not in chars:
            chars[b], extra = chr(256 + extra), extra + 1
    return chars


CHAR_TO_BYTE = {c: b for b, c in byte_to_char().items()}


def to_bytes(text: str) -> bytes:
    return bytes(CHAR_TO_BYTE[c] for c in text)


def hf_train(docs: list[str], vocab_size: int, split: bool = True) -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=split)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=0,
        show_progress=False,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(docs, trainer=trainer, length=len(docs))
    return tok


def hf_merges(tok: Tokenizer) -> list[tuple[bytes, bytes]]:
    pairs = json.loads(tok.to_str())["model"]["merges"]
    pairs = [p.split(" ") if isinstance(p, str) else p for p in pairs]
    return [(to_bytes(a), to_bytes(b)) for a, b in pairs]


def hf_bytes_per_token(tok: Tokenizer, docs: list[str]) -> float:
    n_tokens = sum(len(e.ids) for e in tok.encode_batch(docs))
    return sum(len(d.encode("utf-8")) for d in docs) / n_tokens


def hf_words(tok: Tokenizer, doc: str) -> list[str]:
    return [to_bytes(w).decode("utf-8") for w, _ in tok.pre_tokenizer.pre_tokenize_str(doc)]


# --- Questions --------------------------------------------------------------------------------


def t1() -> None:
    """Compression on held-out stories, by vocabulary size."""
    m = merges(CFG["train_mb"])
    print(f"  trained on {CFG['train_mb']} MB, evaluated on the validation file")
    print("  vocabulary  bytes/token  tokens/word (whitespace not counted)")
    words = sum(n for w, n in valid_counts().items() if w.strip())
    for size in CFG["vocab_sizes"]:
        rank = bpe.ranks(m, size)
        ratio = bpe.bytes_per_token(valid_counts(), rank)
        tokens = sum(
            n * len(bpe.encode_word(w, rank)) for w, n in valid_counts().items() if w.strip()
        )
        print(f"  {size:10}  {ratio:11.2f}  {tokens / words:11.2f}")


def t2() -> None:
    """What is learned first, and which words become one token."""
    m = merges(CFG["train_mb"])
    tokens = bpe.vocab(m)
    print("  first 20 merges:", " ".join(show(t) for t in tokens[256:276]))
    frequent = [w for w, _ in valid_counts().most_common() if w.strip()][:100]
    for size in CFG["vocab_sizes"]:
        rank = bpe.ranks(m, size)
        whole = sum(len(bpe.encode_word(w, rank)) == 1 for w in frequent)
        longest = sorted(tokens[256:size], key=len, reverse=True)[:4]
        print(
            f"  {size:5}: {whole:3} of the 100 most frequent words are one token; longest: ", end=""
        )
        print(" ".join(show(t) for t in longest))
    sentence = valid_docs()[0].split(".")[0] + "."
    for size in (CFG["vocab_sizes"][0], CFG["vocab_sizes"][-1]):
        ids = bpe.encode(sentence, bpe.ranks(m, size))
        print(f"  {size:5}: " + "|".join(tokens[i].decode("utf-8", errors="replace") for i in ids))


def t3() -> None:
    """Same data, same vocabulary size: my merges against Hugging Face tokenizers."""
    docs, size = train_docs(CFG["train_mb"]), max(CFG["vocab_sizes"])
    sample = valid_docs()
    tok = hf_train(sample[:1], 300)  # only for its pre-tokenizer
    differ = [d for d in sample if bpe.PATTERN.findall(d) != hf_words(tok, d)]
    print(f"  splitting into words: {len(differ)} of {len(sample)} validation stories differ")
    if differ:
        mine, theirs = bpe.PATTERN.findall(differ[0]), hf_words(tok, differ[0])
        first = next(i for i, (a, b) in enumerate(zip(mine, theirs, strict=False)) if a != b)
        print(f"    first difference: mine {mine[first : first + 3]}")
        print(f"                      theirs {theirs[first : first + 3]}")

    start = time.perf_counter()
    tok = hf_train(docs, size)
    seconds = time.perf_counter() - start
    vocab = bpe.vocab(merges(CFG["train_mb"]))
    mine = [(vocab[a], vocab[b]) for a, b in merges(CFG["train_mb"])]
    theirs = hf_merges(tok)
    same = sum(a == b for a, b in zip(mine, theirs, strict=False))
    first = next((i for i, (a, b) in enumerate(zip(mine, theirs, strict=False)) if a != b), None)
    shared = len({a + b for a, b in mine} & {a + b for a, b in theirs})
    print(f"  merges: {len(mine)} mine, {len(theirs)} theirs (trained in {seconds:.1f} s)")
    print(
        f"  same merge at the same position: {same}; same resulting tokens, in any order: {shared}"
    )
    if first is not None:
        print(f"  first difference at merge {first}: mine {mine[first]}, theirs {theirs[first]}")
        print(f"    next ones: mine {mine[first + 1]}, theirs {theirs[first + 1]}")
        count_of = dict(zip(mine, trained(CFG["train_mb"])[1], strict=True))
        differ = [k for k, (a, b) in enumerate(zip(mine, theirs, strict=False)) if a != b]
        ties = sum(count_of[mine[k]] == count_of.get(theirs[k]) for k in differ)
        print(f"  differences where both pairs had the same count (a tie): {ties} of {len(differ)}")
    rank = bpe.ranks(merges(CFG["train_mb"]))
    print(
        f"  bytes/token on validation: mine {bpe.bytes_per_token(valid_counts(), rank):.3f}", end=""
    )
    print(f", theirs {hf_bytes_per_token(tok, sample):.3f}")


def t4() -> None:
    """With and without splitting into words first, both with tokenizers on the same data."""
    docs, size = train_docs(CFG["no_split_mb"]), max(CFG["vocab_sizes"])
    sample = valid_docs()
    code = repo_text("*.py")
    for split in (True, False):
        start = time.perf_counter()
        tok = hf_train(docs, size, split)
        seconds = time.perf_counter() - start
        vocab = sorted((to_bytes(t) for t in tok.get_vocab()), key=len, reverse=True)
        spanning = [t for t in vocab if b" " in t.strip()]
        name = "split" if split else "no split"
        print(f"  {name:8}: trained in {seconds:5.1f} s on {CFG['no_split_mb']} MB")
        print(f"    bytes/token: stories {hf_bytes_per_token(tok, sample):.2f}", end="")
        print(f", Python code {hf_bytes_per_token(tok, [code]):.2f}")
        print(f"    tokens with a space inside: {len(spanning)}", end="")
        print(f"; longest: {', '.join(map(show, vocab[:3]))}")


def t5() -> None:
    """Compression of text unlike the stories."""
    m = merges(CFG["train_mb"])
    texts = {
        "stories (validation)": valid_counts(),
        "Python code of this repo": bpe.count_words([repo_text("*.py")]),
        "Markdown of this repo": bpe.count_words([repo_text("*.md")]),
    }
    print("  " + " " * 26 + "".join(f"{s:>7}" for s in CFG["vocab_sizes"]) + "  single bytes")
    for name, counts in texts.items():
        ratios = [bpe.bytes_per_token(counts, bpe.ranks(m, s)) for s in CFG["vocab_sizes"]]
        rank = bpe.ranks(m)
        ids = [i for w, n in counts.items() for i in bpe.encode_word(w, rank) * n]
        single = sum(i < 256 for i in ids) / len(ids)
        print(f"  {name:26}" + "".join(f"{r:7.2f}" for r in ratios) + f"  {single:11.0%}")
    code, tokens = texts["Python code of this repo"], bpe.vocab(m)
    late: Counter = Counter()
    for w, n in code.items():
        for i in bpe.encode_word(w, bpe.ranks(m)):
            late[tokens[i]] += n * (i >= 4096)
    share = sum(late.values()) / sum(
        n * len(bpe.encode_word(w, bpe.ranks(m))) for w, n in code.items()
    )
    print(f"  code tokens learned after 4096: {share:.0%}; most used:", end="")
    print(" " + " ".join(show(t) for t, _ in late.most_common(4)))


def t6() -> None:
    """Training time as the data grows."""
    size = max(CFG["vocab_sizes"])
    print("    MB  distinct words  count (s)  my merges (s)  tokenizers (s)")
    for mb in CFG["scaling_mb"]:
        docs = train_docs(mb)
        start = time.perf_counter()
        counts = count(docs)
        counted = time.perf_counter()
        bpe.train(counts, size)
        trained = time.perf_counter()
        hf_train(docs, size)
        hf = time.perf_counter() - trained
        print(f"  {mb:4}  {len(counts):14}  {counted - start:9.1f}", end="")
        print(f"  {trained - counted:13.1f}  {hf:14.1f}")


PARTS = {"t1": t1, "t2": t2, "t3": t3, "t4": t4, "t5": t5, "t6": t6}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=HERE / "config.yaml")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. train_mb=20")
    ap.add_argument("--only", choices=PARTS)
    args = ap.parse_args()
    CFG.update(load_config(args.config, args.set))
    for name, part in PARTS.items():
        if args.only in (None, name):
            print(f"\n{name.upper()} {part.__doc__}", flush=True)
            part()
    return 0


if __name__ == "__main__":
    sys.exit(main())
