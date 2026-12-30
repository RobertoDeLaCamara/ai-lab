# 09 · nanogpt-scaling

> Phase: 1 · Status: done · Date: 2026-12-29

## Objective
How does the loss of a small GPT fall as it grows, and can a fitted law predict a larger model? Measure: the
validation loss of six sizes from 0.1 M to 10.7 M parameters on TinyStories, the exponent of a power law fitted
to them, and the effect of learning rate, shape, initialization and repeated data.

## Prerequisites
- [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361) (Kaplan et al., 2020): loss as a
  power law in non-embedding parameters, with α ≈ 0.076.
- [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556) (Hoffmann et al., 2022):
  about 20 tokens per parameter at the compute optimum.
- [nanoGPT](https://github.com/karpathy/nanoGPT): the model layout and initialization followed here.
- [07 · attention-from-scratch](../07-attention-from-scratch/README.md) and
  [08 · embeddings](../08-embeddings/README.md): the small model this one grows from.
- Hardware: RTX 5060 Ti, capped at 20 % of its memory (3.2 GB). About 15 min for everything, run in the day.
- Data: the first 100 MB of TinyStoriesV2 (CDLA-Sharing-1.0) and the 4096-token BPE of experiment 06.

## Questions
Agreed on 2026-12-29, before writing any code. Sizes are counted without the embeddings, as in Kaplan et al.

| # | Question | Measured with |
|---|---|---|
| N1 | How does the loss fall as the model grows? | 6 sizes from 0.1 M to 10.7 M parameters, 20 M tokens each (one pass over 100 MB); L = a·N^−α + c fitted, α compared with Kaplan's 0.076 |
| N2 | Does the law predict the largest model? | Fit on the 5 smaller sizes, predict the 10.7 M one, error |
| N3 | At a fixed compute, which size is best? | For each compute C ≈ 6·N·D, the size with the lowest loss on the curves of N1, and its tokens per parameter against Chinchilla's ~20 |
| N4 | How much does the best learning rate fall as the model grows? | Short sweep of 3e-4, 1e-3 and 3e-3 on each size; N1 uses each size's best |
| N5 | Does shape matter, width or depth? | About 3 M parameters as 512 × 1, 256 × 4 and 128 × 16, same tokens |
| N6 | How much does initialization matter, and does it explain experiment 08? | Standard deviation 1 against 0.02: loss, analogies and neighbours of the embeddings, and how far they move from the start |
| N7 | What if the data repeats? | The 10.7 M model with 4 passes over 20 MB against 1 pass over 100 MB: loss, and the gap between train and validation |

The model is new, in `gpt.py`, after nanoGPT: attention through `scaled_dot_product_attention`, weights drawn
with standard deviation 0.02, embeddings shared with the output, warmup then cosine decay, AdamW. N2 and N3 need
no more training: they come from the curves of N1.

A quick probe came before the questions, so these were already known:
- 20 MB of TinyStories is 4.9 M tokens and 100 MB is 24.7 M; encoding 100 MB takes 11 s.
- With batch 64 and context 256, in bf16:

  | dim × layers | Parameters without embeddings | ms per step | Peak memory |
  |---|---|---|---|
  | 64 × 2 | 0.10 M | 9 | 0.7 GB |
  | 128 × 4 | 0.79 M | 15 | 1.0 GB |
  | 256 × 4 | 3.2 M | 25 | 1.3 GB |
  | 384 × 6 | 10.7 M | 59 | 2.1 GB |
  | 512 × 8 | about 25 M | out of memory under the 3.2 GB cap | |

  `scaled_dot_product_attention` is twice as fast as the attention of experiment 07.
- After 5 M tokens, the initialization of experiment 07 (embeddings with standard deviation 1, shared with the
  output) leaves the validation loss between 5.4 and 5.9; nanoGPT's (0.02) brings it to between 3.9 and 4.5.
- The best learning rate depends on the size: 3e-3 is better for 64 × 2 (4.18 against 4.52), 1e-3 for
  256 × 4 (3.93 against 4.08).

## Predictions
Written on 2026-12-29, before running:
- **N1:** α is about 0.1.
- **N2:** the law fitted on the 5 smaller sizes predicts the largest one.
- **N6:** initialization explains experiment 08: with standard deviation 0.02 the embeddings move and learn.

## Setup
```bash
uv run --no-sync python -W ignore experiments/09-nanogpt-scaling/run.py            # everything, about 12 min
uv run --no-sync python -W ignore experiments/09-nanogpt-scaling/run.py --only n4  # one question
```
Experiment 06 must have downloaded TinyStories first. N1, N2, N3, N5, N6 and N7 use the best learning rate
that N4 finds, so they run its sweep first if it has not run in the same call. N6 uses the analogies and word
groups of experiment 08.

| File | Content |
|---|---|
| `gpt.py` | The model, the optimizer, the learning-rate schedule, the power-law fits and the compute envelope |
| `run.py` | The seven questions |
| `config.yaml` | Sizes, shapes, tokens per run, learning rates, seeds, the settings of experiment 07 for N6, memory cap |

Every run: batch 64 × context 256 (16,384 tokens per step), bf16 autocast, AdamW with weight decay 0.1 on
matrices only, linear warmup over 5 % of the steps, cosine decay to 10 % of the learning rate. Windows are drawn
at random from the training tokens, so 20 M tokens over the 24.7 M of 100 MB is about 0.8 passes. Validation
loss is measured on the same 50 fixed batches of the validation file for every run, and every 100 steps on 10
of them for the curves of N3. N counts parameters without the token and position embeddings, as Kaplan et al.
do; N3 counts all of them, as Hoffmann et al. do. Heads are 32 wide.

## Result
Run on 2026-12-29, about 13 min on the GPU.

**N4 · The best learning rate falls as the model grows, noisily.** Validation loss after 5 M tokens, seed 0:

| dim × layers | N | lr 3e-4 | lr 1e-3 | lr 3e-3 |
|---|---|---|---|---|
| 64 × 2 | 0.10 M | 5.686 | 4.305 | **4.110** |
| 96 × 3 | 0.34 M | 4.999 | **4.025** | 4.461 |
| 128 × 4 | 0.79 M | 4.561 | 4.322 | **4.148** |
| 192 × 4 | 1.78 M | 4.169 | **3.864** | 4.099 |
| 256 × 4 | 3.16 M | 3.954 | **3.469** | 3.992 |
| 384 × 6 | 10.65 M | 3.751 | **3.475** | 4.267 |

From 192 × 4 up, 1e-3 wins clearly. Below that the sweep is not monotonic: 96 × 3 prefers 1e-3, between two
sizes that prefer 3e-3. One seed and one short run per cell is not enough to settle it, and N1 shows the cost.

**N1 · The loss falls as a power law with α = 0.088.** 20 M tokens per run, each size at its best lr from N4:

| dim × layers | N (all) | lr | Seed 0 | Seed 1 | Mean | Time |
|---|---|---|---|---|---|---|
| 64 × 2 | 0.10 M (0.38 M) | 3e-3 | 2.800 | 2.938 | 2.869 | 13 s |
| 96 × 3 | 0.34 M (0.75 M) | 1e-3 | 2.865 | 3.019 | 2.942 | 16 s |
| 128 × 4 | 0.79 M (1.35 M) | 3e-3 | 2.421 | 2.250 | 2.335 | 21 s |
| 192 × 4 | 1.78 M (2.62 M) | 1e-3 | 2.332 | 2.327 | 2.330 | 30 s |
| 256 × 4 | 3.16 M (4.27 M) | 1e-3 | 2.170 | 2.164 | 2.167 | 35 s |
| 384 × 6 | 10.65 M (12.32 M) | 1e-3 | 1.984 | 1.977 | 1.980 | 77 s |

The fit L = a · N^−α + c puts c at 0, so it is a pure power law: L = 2.433 · (N / 1 M)^−0.088. Kaplan et al.
found 0.076 for models from 10^3 to 10^9 parameters. Two sizes break the curve: 96 × 3 is worse than the smaller
64 × 2, and the two seeds of 128 × 4 differ by 0.17. Both trained at the learning rate the short sweep chose,
which was probably wrong for 96 × 3 and unstable for 128 × 4. The four sizes at 1e-3 alone fall smoothly.

**N2 · The law predicts the largest model.** Fitted on the 5 smaller sizes it gives L = 2.432 · (N / 1 M)^−0.088
again, and predicts 1.974 for 10.65 M parameters; the run measures 1.980, an error of −0.006. A straight line
in log-log through the same points (α = 0.091) predicts 1.941, an error of −0.039.

**N3 · At a fixed compute, the best size grows with it.** C = 6 · N · D with every parameter counted:

| Compute (FLOPs) | Best size | Loss | Tokens per parameter |
|---|---|---|---|
| 3.7e12 | 64 × 2 | 4.756 | 4.3 |
| 3.3e13 | 64 × 2 | 2.958 | 37.9 |
| 5.6e13 | 128 × 4 | 2.975 | 5.1 |
| 9.6e13 | 128 × 4 | 2.549 | 8.8 |
| 1.7e14 | 192 × 4 | 2.600 | 4.0 |
| 2.9e14 | 192 × 4 | 2.334 | 7.0 |
| 4.9e14 | 256 × 4 | 2.161 | 4.5 |
| 1.5e15 | 384 × 6 | 1.967 | 1.6 |

(8 of the 12 budgets; the run prints all of them.) Only the smallest model passes Chinchilla's ~20 tokens per
parameter before a larger one overtakes it, at 38; the others hand over at 4.5 to 9. 96 × 3 never leads, because
of its learning rate. Two things bias this: the points come from the middle of cosine schedules planned for
20 M tokens, where a run is not yet annealed, and every run stops at 20 M tokens, so the largest models never
reach their optimum. The optimum here is fewer tokens per parameter than Chinchilla's, closer to Kaplan's
advice to grow the model first, but the data cannot tell the two apart.

**N5 · Shape matters little, until the model is too deep and narrow.** About 3.16 M parameters, 20 M tokens,
lr 1e-3, seed 0: 512 × 1 reaches 2.118, 256 × 4 2.170 and 128 × 16 2.558, and takes 52 s against 32 s. One
wide layer beats four, as Kaplan et al. found for shapes within a broad range; sixteen layers of width 128 fall
outside it.

**N6 · Initialization explains experiment 08, and much more.** The small model of experiment 07 (128 × 2,
context 128, 1500 steps, constant lr 3e-3, 20 MB), changing only the initialization:

| | Validation loss | Analogies | Groups | Moved from the start | Nearest still those of the start | Seeds 0 and 1 agree |
|---|---|---|---|---|---|---|
| std 1 (experiment 07) | 3.366, 3.333, 3.318 | 0, 0, 0 /29 | 34–37 % | 46 % | 45–47 % | 1 % |
| std 0.02 (nanoGPT) | 2.561, 2.676, 2.666 | 21, 23, 24 /29 | 86–88 % | 483–545 % | 0 % | 58 % |

With PyTorch's default the model reproduces experiment 07 (3.363 there) and experiment 08 (0/29, 46 % moved).
With 0.02 the loss falls by 0.7, and its embeddings get 21 to 24 analogies right: gender 8/8 for every seed,
past tense 5 to 7 of 7, and even 3 or 4 opposites, which word2vec never got. word2vec got 7 to 9 with 58–60 %
groups. The vectors moved five times their starting length and kept none of their starting neighbours. At the
scale of N1, 256 × 4 with the default initialization reaches 4.589 against 2.170.

Why, measured on the untrained model: the embedding is also the output layer, so with standard deviation 1 the
logits have standard deviation 11.4 and each token's own vector dominates its output. The untrained model
predicts the input token itself at every position, and its first loss is 87, against 8.3 for a uniform guess;
with 0.02 the logits have standard deviation 0.23 and the first loss is 8.3. Training starts by undoing that
self-prediction, and in 1500 steps the embeddings do not get much further.

**N7 · Repeating 20 MB four times costs little yet.** 384 × 6, 20 M tokens, seed 0:

| Data | Passes | Train loss | Validation loss | Gap |
|---|---|---|---|---|
| 100 MB | 0.8 | 1.968 | 1.984 | +0.016 |
| 20 MB | 4.1 | 1.857 | 2.012 | +0.156 |

The validation curves are the same until 10 M tokens (2.31 both) and part only at the end (1.97 against 2.00).
The model starts to memorize, ten times the gap, but has not yet paid much for it on new text.

**Predictions against results:**
- **N1:** right in size: α = 0.088, predicted 0.1.
- **N2:** right: the error is −0.006.
- **N6:** right, and the effect is far larger than the question asked: with 0.02 the small model's embeddings
  beat word2vec on the analogies.

**Limits:** two seeds in N1 and one in the other questions. The learning rates come from one short run per
cell, which bent two points of N1. Six sizes cover two orders of magnitude, against seven in Kaplan et al.
Every run uses the same 20 M tokens, so N3 sees only the start of the larger models. The analogies of N6 are the
29 of experiment 08, and words must be single tokens.

## What surprised me
**The initialization, one number that explained two experiments.** N6 was a side question, yet changing the
standard deviation of the embeddings from 1 to 0.02 lowered the loss of experiment 07's model by 0.7 and took
its analogies from 0 to 21–24 of 29, more than word2vec. At the scale of N1 the gap is wider still: 256 × 4
reaches 4.589 against 2.170. With the embeddings shared with the output, standard deviation 1 makes the
untrained model predict its own input token, with a first loss of 87 against 8.3 for a uniform guess, and
training spends its steps undoing that. Experiments 07 and 08 both ran with it, and neither showed anything
wrong: a loss of 3.36 looked reasonable, and embeddings that barely moved looked like a lesson about language
models rather than a bug in the start. The conclusion of experiment 08, that good loss does not mean good
embeddings, was mostly this initialization.

## Proposed exercise
Repeat N1 with three seeds and the learning rate chosen on the full 20 M tokens rather than on 5 M, and see
whether 96 × 3 and 128 × 4 fall back onto the line and α moves.
