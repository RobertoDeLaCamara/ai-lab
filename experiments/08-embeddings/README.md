# 08 · embeddings

> Phase: 1 · Status: done · Date: 2026-12-29

## Objective
What do token embeddings learn, and are word2vec's like the ones a language model learns? Measure: accuracy
on 29 analogies and 6 groups of words written before training, nearest neighbours shared between the two
models, and how well 2-D maps keep those neighbours.

## Prerequisites
- [Efficient Estimation of Word Representations in Vector Space](https://arxiv.org/abs/1301.3781) and
  [Distributed Representations of Words and Phrases](https://arxiv.org/abs/1310.4546): word2vec, skip-gram,
  negative sampling.
- [07 · attention-from-scratch](../07-attention-from-scratch/README.md): the small model whose embeddings are
  compared.
- Hardware: RTX 5060 Ti, capped at 20 % of its memory (3.2 GB). About a minute per run.
- Data: 20 MB of TinyStoriesV2 (CDLA-Sharing-1.0) and the 4096-token BPE of experiment 06, as in experiment 07.

## Questions
Agreed on 2026-12-29, before writing any code.

| # | Question | Measured with |
|---|---|---|
| E1 | Does word2vec learn meaningful relations in the stories? | Accuracy on the analogies and groups of `words.yaml` |
| E2 | Are its embeddings like those of the small model of experiment 07? | The same analogies and groups, and how many of the 10 nearest neighbours they share |
| E3 | What matters most: more training, dimension or context window? | Accuracy with 1 and 10 passes, 32 to 256 dimensions, windows of 2, 5 and 10 |
| E4 | Does a 2-D map keep the real neighbours? | PCA against t-SNE: how many of the 10 nearest neighbours stay near in the map |
| E5 | Do all vectors point the same way? | Mean cosine between random tokens, in both models, before and after removing the mean |

`words.yaml` has the analogies (gender, plural, past tense, opposites) and the groups (colors, animals, family,
emotions, quantities, past verbs). It was written before training anything; four words were replaced first
because they are not a single token. UMAP was left out: it needs `umap-learn` and `numba`, and PCA and t-SNE
are already in scikit-learn.

A quick probe came before the questions (skip-gram, 128 dimensions, window 5, negative sampling), so these were
already known:
- E1: after 10 passes, `dog` is near `Spot`, `loyal` and `barking`, and `red` near `blue`, `yellow` and `green`.
  2 of 5 trial analogies were right: boy : girl :: he : she, and mom : dad :: she : he.
- E3: after 1 pass the neighbours were noise. 10 passes took 19 s.

## Predictions
Written on 2026-12-29, before running:
- **E1:** word2vec gets 12 of the 29 analogies right, and gender is its best relation.
- **E2:** word2vec gets more analogies right than the small model of experiment 07.
- **E3:** training longer matters more than dimension or window.

## Setup
```bash
uv run --no-sync python -W ignore experiments/08-embeddings/run.py            # everything, about 5 min
uv run --no-sync python -W ignore experiments/08-embeddings/run.py --only e3  # one question
```
Experiment 06 must have downloaded TinyStories first. The small models are trained again with the settings of
experiment 07 (seeds 0 and 1), so its `config.yaml` applies. E4 saves two t-SNE maps in `outputs/`.

| File | Content |
|---|---|
| `w2v.py` | Skip-gram with negative sampling, neighbours, analogies (3CosAdd), group purity, mean cosine |
| `run.py` | The five questions |
| `words.yaml` | The 29 analogies and 6 groups, written before training |
| `config.yaml` | word2vec settings, seeds, the E3 grid, memory cap |

word2vec here: 128 dimensions, window 5, 5 negatives drawn from the unigram distribution raised to 3/4, 10
passes, Adam with learning rate 0.003, batches of 8192 pairs, no subsampling of frequent tokens. Only the centre
vectors are used. An analogy a : b :: c : ? is right when the token nearest to b − a + c, leaving out a, b and c,
is the expected one. Group purity is the share of each word's 9 nearest words (among all 60 group words) that
are in its own group; by chance it is 15 %.

## Result
Run on 2026-12-29. word2vec takes 15 to 27 s per seed on the GPU.

**E1 · word2vec learns relations, unevenly.** 7, 9 and 8 of the 29 analogies with seeds 0, 1 and 2. Groups:
58 to 60 % of each word's nearest words are in its own group, against 15 % by chance.

| Relation | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Gender (8) | 3 | 3 | 2 |
| Plural (7) | 1 | 2 | 2 |
| Past tense (7) | 3 | 4 | 4 |
| Opposites (7) | 0 | 0 | 0 |

Nearest tokens (seed 0): `dog` → Spot, Max, cat, barking; `happy` → grateful, glad, creative, surprised;
`red` → yellow, blue, orange, metal; `ran` → chased, walked, quickly, followed. Past tense is the easiest
relation; opposites fail every time, because opposites appear in the same contexts and end up as neighbours,
not as a shared offset.

**E2 · The small model's embeddings learned almost nothing of this.** 0 of 29 analogies and 33 % group purity,
against 7 and 60 % for word2vec seed 0. Its nearest tokens are noise: `dog` → cabinet, cl, l, junk.

| Shared 10 nearest, 500 most frequent words | |
|---|---|
| word2vec seed 0 and seed 1 | 23 % |
| word2vec seed 0 and the small model | 3 % |
| Small model seed 0 and seed 1 | 1 % |
| Small model seed 0 and its own random start | 45 % |

The small model's vectors moved only 46 % of their starting length in 1500 steps, so they are still mostly the
random matrix they started from. Two seeds of word2vec agree on a quarter of the neighbours; two seeds of the
small model agree on nothing. The model reaches loss 3.36 in experiment 07 with embeddings that barely carry
meaning: with 2 layers, the attention and MLP weights do the work.

A first run gave 17 % shared neighbours between word2vec and the small model. Both drew their initial vectors
after `torch.manual_seed(seed)`, so they started from the same random matrix, and the small model never moved
far from it. word2vec now draws its start from its own generator, and the overlap fell to 3 %. A test checks
it.

**E3 · Training longer matters most.** One setting changed at a time from 10 passes, 128 dimensions, window 5,
seed 0.

| Setting | Analogies | Groups |
|---|---|---|
| 1 pass | 0/29 | 25 % |
| 3 passes | 1/29 | 40 % |
| **10 passes (base)** | **7/29** | **60 %** |
| 32 dimensions | 5/29 | 64 % |
| 256 dimensions | 7/29 | 53 % |
| Window 2 | 6/29 | 69 % |
| Window 10 | 5/29 | 51 % |

Passes move analogies from 0 to 7. Dimension and window move them by 2 at most, which is the spread between
seeds in E1. Groups behave differently: a narrow window gives the purest groups (69 %), because words that fit
the same slot in a sentence (colors, numbers) share their close neighbours.

**E4 · t-SNE keeps neighbours much better than PCA.** On the 517 most frequent words plus the group words:

| Model | Map | 10 nearest kept | Trustworthiness |
|---|---|---|---|
| word2vec | PCA | 8 % | 0.64 |
| word2vec | t-SNE | 35 % | 0.82 |
| Small model | PCA | 5 % | 0.60 |
| Small model | t-SNE | 27 % | 0.75 |

Even t-SNE keeps only a third of the real neighbours. In `outputs/tsne-word2vec.png` colors, animals, family
and emotions form tight clusters, `two`, `three`, `four` and `both` sit together, but `few`, `all`, `ten` and
`some` are scattered, and the past verbs form a loose cloud. In `outputs/tsne-small-model.png` most groups are
mixed; only some past verbs and some emotions stay loosely together.

**E5 · No common direction to remove.** Mean cosine between different tokens is 0.10 for word2vec and 0.01 for
the small model, and 0.00 for both after removing the mean vector. Removing it changes neither analogies nor
groups. The strong common direction reported for the embeddings of large models does not show in these two
small ones.

**Predictions against results:**
- **E1:** wrong twice. 7 to 9 analogies, not 12; and past tense, not gender, is the best relation.
- **E2:** right, 7 to 0.
- **E3:** right. Passes move analogies from 0 to 7; dimension and window by 2 at most.

**Limits:** 29 analogies and 60 group words are few, so differences of 1 or 2 are noise. E3 uses one seed.
Words are BPE tokens, so only words that are a single token can be tested. The small model is tiny and short
trained; a larger one would learn better embeddings. 3CosAdd excludes the three input words, which helps.

## What surprised me
**The small model barely moved its embeddings.** After 1500 steps its vectors had moved only 46 % of their
starting length, and 45 % of each word's nearest neighbours were still those of the random matrix it started
from. Yet the same model reaches loss 3.36 in experiment 07. With so little training, the attention and MLP
weights learn to predict from almost random token vectors, and nothing forces the embeddings themselves to
carry meaning. word2vec, whose only job is the vectors, gets 7 to 9 analogies; the language model gets none.
Good loss does not mean good embeddings, and it showed up only because the first run gave a suspicious overlap
with word2vec: both had started from the same random matrix.

## Proposed exercise
Start the small model of experiment 07 from the word2vec vectors instead of random ones, and compare its loss
curve and its analogies after training. Does a good start help it, or does it overwrite the vectors?
