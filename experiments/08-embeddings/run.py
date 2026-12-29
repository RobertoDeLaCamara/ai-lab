#!/usr/bin/env python3
"""Answer the questions of the README.

Usage:
    uv run --no-sync python experiments/08-embeddings/run.py [--only e1 e2] [--set word2vec.dim=64]
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from functools import cache
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness

from ailab import load_config

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w2v  # noqa: E402

CFG: dict = {}
OUT = HERE / "outputs"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cache
def exp07():
    """The small model of experiment 07, with its own config and the same memory cap."""
    module = load("exp07_run", HERE.parent / "07-attention-from-scratch" / "run.py")
    module.CFG.update(load_config(module.HERE / "config.yaml"))
    module.CFG["device"] = CFG["device"]
    return module


@cache
def vocab() -> list[bytes]:
    """Tokens of the BPE used by experiment 07, rebuilt the same way."""
    r6 = exp07().load_exp06()
    data = exp07().CFG["data"]
    merges = r6.bpe.train(r6.count(r6.train_docs(data["train_mb"])), data["vocab_size"])
    return r6.bpe.vocab(merges)


def token(word: str) -> int:
    return vocab().index((" " + word).encode())


def name(i: int) -> str:
    return vocab()[i].decode("utf-8", errors="replace").strip() or repr(vocab()[i])


@cache
def words() -> dict:
    return yaml.safe_load((HERE / "words.yaml").read_text("utf-8"))


@cache
def frequent() -> list[int]:
    """The most frequent tokens that are a whole word with its leading space."""
    counts = torch.bincount(exp07().data()[0], minlength=len(vocab())).tolist()
    whole = [i for i, t in enumerate(vocab()) if t[:1] == b" " and t[1:].isalpha() and len(t) > 2]
    return sorted(whole, key=lambda i: -counts[i])[: CFG["frequent"]]


@cache
def word2vec(seed: int = 0, **change) -> torch.Tensor:
    settings = {**CFG["word2vec"], **change}
    return w2v.train_word2vec(exp07().data()[0], len(vocab()), seed=seed, **settings)


@cache
def language_model(seed: int = 0) -> torch.Tensor:
    """Token embeddings of the small model of experiment 07 (shared with its output layer)."""
    return exp07().train(seed)[0].tokens.weight.detach()


def initial_embeddings(seed: int) -> torch.Tensor:
    """The token embeddings the small model starts from: built the way experiment 07 builds it."""
    m = exp07().CFG["model"]
    torch.manual_seed(seed)
    model = exp07().TinyLM(
        exp07().CFG["data"]["vocab_size"], m["dim"], m["layers"], m["heads"], m["context"]
    )
    return model.tokens.weight.detach().to(CFG["device"])


def analogies(embeddings: torch.Tensor) -> dict[str, tuple[int, int]]:
    """Right answers and total, by relation."""
    out = {}
    for relation, items in words()["analogies"].items():
        right = sum(
            w2v.analogy(embeddings, *(token(w) for w in item[:3])) == token(item[3])
            for item in items
        )
        out[relation] = (right, len(items))
    return out


def groups() -> dict[str, list[int]]:
    return {g: [token(w) for w in ws] for g, ws in words()["categories"].items()}


def report(label: str, embeddings: torch.Tensor) -> int:
    scores = analogies(embeddings)
    right = sum(r for r, _ in scores.values())
    total = sum(n for _, n in scores.values())
    detail = ", ".join(f"{rel} {r}/{n}" for rel, (r, n) in scores.items())
    purity = w2v.group_purity(embeddings, groups())
    print(f"  {label:28} analogies {right:2}/{total} ({detail}); groups {purity:.0%}")
    return right


def e1() -> None:
    """word2vec on the stories: analogies and groups, by seed."""
    for seed in CFG["seeds"]:
        start = time.perf_counter()
        emb = word2vec(seed)
        report(f"word2vec, seed {seed} ({time.perf_counter() - start:.0f} s)", emb)
    sizes = [len(m) for m in groups().values()]
    chance = sum(n * (n - 1) for n in sizes) / sum(sizes) / (sum(sizes) - 1)
    print(f"  groups by chance: {chance:.0%}. Nearest tokens to a few words:")
    for w in ("dog", "happy", "red", "ran"):
        print(
            f"    {w:6}", ", ".join(name(i) for i in w2v.neighbours(word2vec(0), [token(w)], 6)[0])
        )


def e2() -> None:
    """word2vec against the embeddings of the small language model."""
    lm = language_model(0)
    report("small model of experiment 07", lm)
    report("word2vec, seed 0", word2vec(0))
    k, ids = CFG["neighbours"], frequent()
    print(f"  shared nearest {k} of the {len(ids)} most frequent words:")
    pairs = {
        "word2vec seed 0 and seed 1": (word2vec(0), word2vec(1)),
        "word2vec seed 0 and the small model": (word2vec(0), lm),
        "small model seed 0 and seed 1": (lm, language_model(1)),
        "small model seed 0 and where it started": (lm, initial_embeddings(0)),
    }
    for label, (a, b) in pairs.items():
        print(f"    {label:40} {w2v.shared_neighbours(a, b, ids, k):.0%}")
    start = initial_embeddings(0).float()
    moved = (lm.float()[ids] - start[ids]).norm() / start[ids].norm()
    print(f"  the small model's vectors moved {moved:.0%} of their starting length in training")
    for w in ("dog", "happy", "red", "ran"):
        print(
            f"    {w:6} small model:",
            ", ".join(name(i) for i in w2v.neighbours(lm, [token(w)], 6)[0]),
        )


def e3() -> None:
    """One setting changed at a time."""
    base = CFG["word2vec"]
    for setting, values in CFG["grid"].items():
        for value in values:
            start = time.perf_counter()
            emb = word2vec(0) if value == base[setting] else word2vec(0, **{setting: value})
            report(f"{setting} {value} ({time.perf_counter() - start:.0f} s)", emb)


def kept_neighbours(high: np.ndarray, low: np.ndarray, k: int) -> float:
    """Share of each point's k nearest neighbours (cosine in high, distance in low) kept in low."""
    h = high / np.linalg.norm(high, axis=1, keepdims=True)
    sims = h @ h.T
    np.fill_diagonal(sims, -2)
    dist = ((low[:, None] - low[None]) ** 2).sum(-1)
    np.fill_diagonal(dist, np.inf)
    near_h = np.argsort(-sims, axis=1)[:, :k]
    near_l = np.argsort(dist, axis=1)[:, :k]
    return float(np.mean([len(set(a) & set(b)) / k for a, b in zip(near_h, near_l, strict=True)]))


def e4() -> None:
    """2-D maps of the most frequent words: are the real neighbours still near?"""
    k = CFG["neighbours"]
    ids = list(dict.fromkeys(frequent() + [i for g in groups().values() for i in g]))
    for label, emb in (("word2vec", word2vec(0)), ("small model", language_model(0))):
        high = w2v.unit(emb[ids]).cpu().numpy()
        maps = {
            "PCA": PCA(2, random_state=0).fit_transform(high),
            "t-SNE": TSNE(
                2, perplexity=30, metric="cosine", init="pca", random_state=0
            ).fit_transform(high),
        }
        for method, low in maps.items():
            kept = kept_neighbours(high, low, k)
            trust = trustworthiness(high, low, n_neighbors=k, metric="cosine")
            print(f"  {label:11} {method:5}: {kept:.0%} of the {k} nearest kept", end="")
            print(f"; trustworthiness {trust:.2f}")
        plot(label, ids, maps["t-SNE"])
    print(f"  {len(ids)} words; maps of the groups in {OUT.relative_to(HERE.parents[1])}/")


def plot(label: str, ids: list[int], low: np.ndarray) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(low[:, 0], low[:, 1], s=3, c="0.85")
    where = {t: n for n, t in enumerate(ids)}
    for n, (group, members) in enumerate(groups().items()):
        xy = low[[where[t] for t in members]]
        ax.scatter(xy[:, 0], xy[:, 1], s=12, label=group, color=f"C{n}")
        for (x, y), t in zip(xy, members, strict=True):
            ax.annotate(name(t), (x, y), fontsize=7, color=f"C{n}")
    ax.set_title(f"t-SNE of {label} embeddings: {len(ids)} frequent words")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.savefig(OUT / f"tsne-{label.replace(' ', '-')}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)


def e5() -> None:
    """Mean cosine between different tokens, before and after removing the mean vector."""
    ids = frequent()
    for label, emb in (("word2vec", word2vec(0)), ("small model", language_model(0))):
        raw, centred = w2v.mean_cosine(emb, ids), w2v.mean_cosine(emb, ids, centre=True)
        print(f"  {label:11}: mean cosine {raw:.2f}, after removing the mean {centred:.2f}")
        report(f"{label}, mean removed", emb - emb[ids].mean(0))


PARTS = {"e1": e1, "e2": e2, "e3": e3, "e4": e4, "e5": e5}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=HERE / "config.yaml")
    ap.add_argument("--set", action="append", default=[], help="override, e.g. word2vec.dim=64")
    ap.add_argument("--only", nargs="+", choices=PARTS, default=list(PARTS))
    args = ap.parse_args()
    CFG.update(load_config(args.config, args.set))
    if CFG["device"] == "cuda":
        torch.cuda.set_per_process_memory_fraction(CFG["max_vram_fraction"])
    for name_, part in PARTS.items():
        if name_ in args.only:
            print(f"\n{name_.upper()} {part.__doc__}", flush=True)
            part()
    return 0


if __name__ == "__main__":
    sys.exit(main())
