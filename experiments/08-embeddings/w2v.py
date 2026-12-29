"""Skip-gram with negative sampling (word2vec), and ways to look at any embedding matrix."""

from __future__ import annotations

import torch
import torch.nn.functional as F

INIT_SEED_OFFSET = 1_000_003


def train_word2vec(
    tokens: torch.Tensor,
    vocab: int,
    dim: int,
    window: int,
    negatives: int,
    passes: float,
    batch_size: int,
    lr: float,
    seed: int,
) -> torch.Tensor:
    """Input embeddings (vocab, dim). Each step draws batch_size (centre, context) pairs at random.

    A token is pushed towards the tokens around it and away from `negatives` tokens drawn from the
    unigram distribution raised to 3/4, as in the paper. No subsampling of frequent tokens.

    The initial vectors come from their own generator. With torch.manual_seed(seed) they would be
    the same matrix as the token embeddings of any model built right after the same seed, such as
    the small model of experiment 07, and the two would look alike for that reason alone.
    """
    g = torch.Generator(device=tokens.device).manual_seed(seed)
    init = torch.Generator().manual_seed(INIT_SEED_OFFSET + seed)
    noise = torch.bincount(tokens, minlength=vocab).float().pow(0.75)
    centre_emb = torch.nn.Embedding(vocab, dim).to(tokens.device)
    with torch.no_grad():
        centre_emb.weight.copy_(torch.randn(vocab, dim, generator=init))
    context_emb = torch.nn.Embedding(vocab, dim).to(tokens.device)
    torch.nn.init.zeros_(context_emb.weight)
    opt = torch.optim.Adam([centre_emb.weight, context_emb.weight], lr=lr)
    n = len(tokens)
    for _ in range(int(passes * n / batch_size)):
        centre = torch.randint(window, n - window, (batch_size,), device=tokens.device, generator=g)
        distance = torch.randint(1, window + 1, (batch_size,), device=tokens.device, generator=g)
        side = torch.randint(0, 2, (batch_size,), device=tokens.device, generator=g) * 2 - 1
        c = centre_emb(tokens[centre])
        positive = (c * context_emb(tokens[centre + side * distance])).sum(-1)
        drawn = torch.multinomial(noise, batch_size * negatives, replacement=True, generator=g)
        negative = torch.einsum("bd,bkd->bk", c, context_emb(drawn.view(batch_size, negatives)))
        loss = -(F.logsigmoid(positive).mean() + F.logsigmoid(-negative).sum(-1).mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return centre_emb.weight.detach()


def unit(embeddings: torch.Tensor) -> torch.Tensor:
    return F.normalize(embeddings.float(), dim=-1)


def neighbours(embeddings: torch.Tensor, ids: list[int], k: int) -> torch.Tensor:
    """The k nearest tokens to each id by cosine, over the whole vocabulary, itself excluded."""
    e = unit(embeddings)
    sims = e[ids] @ e.T
    sims[torch.arange(len(ids)), ids] = -2
    return sims.topk(k).indices


def analogy(embeddings: torch.Tensor, a: int, b: int, c: int) -> int:
    """The token d such that a is to b as c is to d: nearest to b - a + c, the three excluded."""
    e = unit(embeddings)
    sims = e @ F.normalize(e[b] - e[a] + e[c], dim=0)
    sims[[a, b, c]] = -2
    return int(sims.argmax())


def group_purity(embeddings: torch.Tensor, groups: dict[str, list[int]]) -> float:
    """Among the words of all groups: share of each word's nearest ones (as many as its group has
    other members) that are in its own group. Chance is about 1 / number of groups."""
    ids = [i for members in groups.values() for i in members]
    label = [name for name, members in groups.items() for _ in members]
    e = unit(embeddings[ids])
    sims = e @ e.T
    sims.fill_diagonal_(-2)
    hits = total = 0
    for row, name in enumerate(label):
        k = len(groups[name]) - 1
        nearest = sims[row].topk(k).indices.tolist()
        hits += sum(label[j] == name for j in nearest)
        total += k
    return hits / total


def shared_neighbours(a: torch.Tensor, b: torch.Tensor, ids: list[int], k: int) -> float:
    """Mean share of the k nearest neighbours that two embedding matrices agree on."""
    na, nb = neighbours(a, ids, k), neighbours(b, ids, k)
    return sum(len(set(x.tolist()) & set(y.tolist())) for x, y in zip(na, nb, strict=True)) / (
        k * len(ids)
    )


def mean_cosine(embeddings: torch.Tensor, ids: list[int], centre: bool = False) -> float:
    """Mean cosine between different tokens of ids."""
    e = embeddings[ids].float()
    if centre:
        e = e - e.mean(0)
    e = unit(e)
    sims = e @ e.T
    n = len(ids)
    return ((sims.sum() - sims.diagonal().sum()) / (n * (n - 1))).item()
