"""Byte-level BPE, small enough to read in one sitting.

Training works on word counts: the text is split into words first, and each distinct word is kept
once with its count. A merge then only touches the words that contain the pair. With split=False
each document is one "word".
"""

from __future__ import annotations

import heapq
import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from itertools import pairwise

# GPT-2's split, written for Python's re, which lacks \p{L} and \p{N}: [^\W\d_] stands for letters
# and \d for numbers. Close to the original but not identical; T3 measures the difference.
PATTERN = re.compile(r"'(?:[sdmt]|ll|ve|re)| ?[^\W\d_]+| ?\d+| ?(?:[^\s\w]|_)+|\s+(?!\S)|\s+")

Pair = tuple[int, int]


def count_words(docs: Iterable[str], split: bool = True) -> Counter:
    counts: Counter = Counter()
    for doc in docs:
        if split:
            counts.update(PATTERN.findall(doc))
        else:
            counts[doc] += 1
    return counts


def merge(ids: list[int], pair: Pair, new: int) -> list[int]:
    """Replace every occurrence of pair, left to right, with new."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out


def train(counts: Counter, vocab_size: int, record: list[int] | None = None) -> list[Pair]:
    """Merges in the order they were learned. Ids 0-255 are bytes; merge i creates id 256 + i.

    Each step merges the most frequent pair. Ties go to the smallest pair of ids. If record is a
    list, the count of each merged pair is appended to it.
    """
    words = [list(w.encode("utf-8")) for w in counts]
    freq = list(counts.values())
    pair_count: Counter = Counter()
    where: defaultdict[Pair, set[int]] = defaultdict(set)  # words that may contain the pair
    for i, w in enumerate(words):
        for pair in pairwise(w):
            pair_count[pair] += freq[i]
            where[pair].add(i)
    # Entries go stale when a count changes; a stale entry is skipped when it comes out.
    heap = [(-n, pair) for pair, n in pair_count.items()]
    heapq.heapify(heap)

    merges: list[Pair] = []
    while heap and len(merges) < vocab_size - 256:
        neg, pair = heapq.heappop(heap)
        if -neg <= 0 or pair_count[pair] != -neg:
            continue
        new = 256 + len(merges)
        merges.append(pair)
        if record is not None:
            record.append(-neg)
        changed = set()
        for i in where.pop(pair):
            for p in pairwise(words[i]):
                pair_count[p] -= freq[i]
                changed.add(p)
            words[i] = merge(words[i], pair, new)
            for p in pairwise(words[i]):
                pair_count[p] += freq[i]
                where[p].add(i)
                changed.add(p)
        for p in changed:
            if pair_count[p] > 0:
                heapq.heappush(heap, (-pair_count[p], p))
    return merges


def vocab(merges: list[Pair]) -> list[bytes]:
    tokens = [bytes([i]) for i in range(256)]
    for a, b in merges:
        tokens.append(tokens[a] + tokens[b])
    return tokens


def ranks(merges: list[Pair], vocab_size: int | None = None) -> dict[Pair, int]:
    """The first vocab_size - 256 merges. A smaller vocabulary is a prefix of a larger one."""
    n = len(merges) if vocab_size is None else vocab_size - 256
    return {pair: i for i, pair in enumerate(merges[:n])}


def encode_word(word: str, rank: dict[Pair, int]) -> list[int]:
    """Apply the merges in the order they were learned."""
    ids = list(word.encode("utf-8"))
    while len(ids) > 1:
        pair = min(pairwise(ids), key=lambda p: rank.get(p, len(rank)))
        if pair not in rank:
            break
        ids = merge(ids, pair, 256 + rank[pair])
    return ids


def encode(text: str, rank: dict[Pair, int]) -> list[int]:
    return [i for word in PATTERN.findall(text) for i in encode_word(word, rank)]


def decode(ids: list[int], tokens: list[bytes]) -> str:
    return b"".join(tokens[i] for i in ids).decode("utf-8", errors="replace")


def bytes_per_token(counts: Counter, rank: dict[Pair, int]) -> float:
    """Compression of the text that counts describes: higher is better."""
    n_bytes = n_tokens = 0
    for word, n in counts.items():
        n_bytes += n * len(word.encode("utf-8"))
        n_tokens += n * len(encode_word(word, rank))
    return n_bytes / n_tokens
