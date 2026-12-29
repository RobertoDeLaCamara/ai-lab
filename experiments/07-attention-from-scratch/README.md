# 07 · attention-from-scratch

> Phase: 1 · Status: done · Date: 2026-12-29

## Objective
What does causal self-attention do inside, and what is lost when each of its parts is removed: the mask, the
scaling or the positions? Measure: error against a float64 reference, time and memory, and the validation loss
of a small model trained with and without each part.

## Prerequisites
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) → `papers/queue.md` Phase 1. Section 3.2
  (attention, scaling, heads) before running; 3.5 (positional encoding) before A6.
- [06 · tokenizer](../06-tokenizer/README.md): the 4096-token BPE used by the small model.
- Hardware: RTX 5060 Ti, capped at 20 % of its memory (3.2 GB) because Ollama shares it. About a minute per run.
- Data: TinyStoriesV2, as in experiment 06 (licence CDLA-Sharing-1.0), already in `~/data/ai-lab/tinystories/`.

## Questions
Agreed on 2026-12-29, before writing any code.

| # | Question | Measured with |
|---|---|---|
| A1 | Does my attention give the same output as `scaled_dot_product_attention` and `nn.MultiheadAttention`? | Maximum error against float64, in float32 and bfloat16 |
| A2 | How much do the optimized versions gain as the sequence grows? | Time and memory from 256 to 4096 tokens, for each SDPA backend |
| A3 | What happens without the causal mask? | Whether changing a future token changes the past, and a small model trained with and without it |
| A4 | What is dividing by √d for? | How peaked the softmax is and how large the gradients are, by head dimension |
| A5 | Several small heads or one large one? | The same small model with 1, 4 and 8 heads and the same number of parameters |
| A6 | Without positional encoding, does the model know the order of the tokens? | Permuting the input, and the small model with and without positions |

The small model of A3, A5 and A6 has 2 layers, uses the tokenizer of experiment 06 and trains in about a minute:
a first look at the nanoGPT experiment.

A quick probe came before the questions (batch 1, 8 heads of 64), so these were already known:
- A1: in float32 both are about 1e-6 from float64; in bfloat16 about 1e-2. Mine is no worse.
- A2: with 4096 tokens in bfloat16, mine takes 8.6 ms and 528 MB, SDPA 0.45 ms and 4 MB.

## Predictions
Written on 2026-12-29, before running:
- **A3:** the small model is worse without the causal mask.
- **A4:** without dividing by √d, with heads of 64 dimensions, gradients are about 10 times smaller.
- **A6:** without positional encoding, the loss gets a little worse.

## Setup
```bash
uv run --no-sync python -W ignore experiments/07-attention-from-scratch/run.py            # everything, about 6 min
uv run --no-sync python -W ignore experiments/07-attention-from-scratch/run.py --only a3  # one question
```
Experiment 06 must have downloaded TinyStories first. Several questions in one call (`--only a4 a5 a6`) share
the models they have in common.

| File | Content |
|---|---|
| `attention.py` | Causal attention, a multi-head layer and the small language model |
| `run.py` | The six questions |
| `config.yaml` | Model size, training steps, seeds, memory cap, benchmark sizes |

## Result
Run on 2026-12-29 with PyTorch 2.11 and CUDA 12.8, on the RTX 5060 Ti capped at 3.2 GB.

**The mask is the part that cannot go: without it the model learns to copy the next token, and becomes useless
for generating text. Removing the positions costs a little, and removing the scaling, at this size, nothing.**

The small model has 2 layers, 128 dimensions, 4 heads, 128 tokens of context and 937,472 parameters. It trains
for 1500 steps of 64 windows (about 15 s) on 20 MB of TinyStories, with the 4096-token BPE of experiment 06.
Losses are on the validation file, mean of 3 seeds and the range between them.

| # | Result |
|---|---|
| A1 | **Same output.** Against float64: 1.1e-6 in float32 and 1.5e-2 in bfloat16, against 1.5e-6 and 1.2e-2 for SDPA. The whole layer matches `nn.MultiheadAttention` to 4e-16 |
| A2 | With 4096 tokens, flash attention takes **0.44 ms and 4 MB**; mine 8.6 ms and 532 MB. SDPA's plain "math" backend is twice as slow as mine |
| A3 | Without the mask, validation loss **0.04** if evaluated the same way, and **12.5** with the mask applied. With the mask: 3.36 |
| A4 | Without scaling, the softmax is much more peaked, but gradients are **not smaller**, and the small model trains just as well (3.357 against 3.363) |
| A5 | 1 head 3.389, 4 heads 3.363, 8 heads 3.366. Within the noise between seeds, except perhaps 1 head |
| A6 | Without positions, 3.505 against 3.363: **4 % worse**, more than the noise. The causal mask alone already tells the model something about order |

### A2: where the time goes
| Tokens | Mine | SDPA flash | SDPA memory-efficient | SDPA math |
|---|---|---|---|---|
| 256 | 0.16 ms, 2 MB | 0.07 ms, 0 MB | 0.05 ms, 0 MB | 0.32 ms, 7 MB |
| 1024 | 0.29 ms, 34 MB | 0.06 ms, 1 MB | 0.09 ms, 1 MB | 1.13 ms, 84 MB |
| 4096 | 8.64 ms, 532 MB | 0.44 ms, 4 MB | 0.90 ms, 4 MB | 17.50 ms, 1248 MB |

Batch 1, 8 heads of 64, bfloat16, forward pass only, mean of 20 calls; memory is the extra peak. Mine and "math"
build the whole 4096 × 4096 matrix of scores for each head; flash works in tiles and never stores it, so its
memory grows with the length, not with its square. At 4096 tokens flash is 20 times faster than mine.

### A3: what the mask is for
- With the mask, changing token 20 does not move positions 0 to 19 at all. Without it, it moves them by 0.07.
- Trained without the mask, the model reaches a loss of 0.04: it simply reads the next token, which it can see.
  Evaluated with the mask, as it would be when generating text, its loss is 12.5, worse than guessing among the
  4096 tokens uniformly (8.3). It never learned to predict anything.

### A4: what the scaling is for
Random queries and keys with unit variance, 128 tokens:

| Head dim | Scaled | Weight of the top token | Entropy | Gradient at the softmax input | Gradient at the queries |
|---|---|---|---|---|---|
| 16 | yes | 0.15 | 3.43 | 0.107 | 0.216 |
| 16 | no | 0.60 | 1.29 | 0.154 | 1.206 |
| 64 | yes | 0.15 | 3.43 | 0.216 | 0.217 |
| 64 | no | 0.81 | 0.54 | 0.261 | 2.079 |
| 256 | yes | 0.15 | 3.43 | 0.434 | 0.218 |
| 256 | no | 0.90 | 0.25 | 0.403 | 3.226 |

- Without scaling the softmax concentrates fast: with 64 dimensions the top token takes 81 % of the weight.
- The gradient that reaches the queries is about **10 times larger**, not smaller: dropping the 1/√d also
  removes it from the derivative. At the softmax input it stays about the same up to 256 dimensions.
- The small model trains just as well without it. A likely reason, not measured: with PyTorch's default
  initialization its queries and keys start much smaller than 1, so the softmax is not peaked at the start.
  The paper's argument is about large dimensions and large values, which this model does not reach.

### A6: positions
- Without the mask, attention ignores order: permuting the input only permutes the output (difference 6e-8).
- With the causal mask it does not (difference 0.74): each position sees a different number of tokens, which is
  a signal about where it is. That is why removing the positions costs only 4 %.

### Limits
- One small model and short training. Larger models, longer contexts or other initializations can change A4, A5
  and A6.
- Three seeds. The range between seeds is 0.03 to 0.11, so differences below about 0.05 mean nothing here.
- Times of A2 and A5 are one run each; A5 was timed again alone, with one seed, because the first run overlapped
  with another job: about 15 s for 1, 4 and 8 heads.

### Predictions
- **A3, worse without the mask:** right when evaluated honestly (12.5 against 3.36), but evaluated the way it was
  trained it looks far better (0.04).
- **A4, gradients 10 times smaller:** wrong. About the same at the softmax input, and 10 times *larger* at the
  queries.
- **A6, a little worse:** right, 4 %.

## What surprised me
**Without the mask, the model copied the next token.** It found the shortcut almost at once: its loss fell to
0.04, a number that would look like a great model if nothing else were checked. Nothing in the training said
"predict"; the loss only rewarded getting the next token right, and the next token was in plain sight. The
mask is what turns copying into predicting, and only evaluating the way the model will be used (12.5, worse than
chance) showed that it had learned nothing.

## Proposed exercise
1. **Make the scaling matter.** Initialize the query and key weights with a larger standard deviation, or use
   head dimensions of 256, and train with and without scaling. Predict where the difference appears.
2. **Watch the model cheat.** Without the mask, print the attention weights of one head for one window. Predict
   where the weight concentrates, then check.
