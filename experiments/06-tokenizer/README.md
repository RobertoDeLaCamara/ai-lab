# 06 · tokenizer

> Phase: 1 · Status: done · Date: 2026-12-29

## Objective
How does BPE learn its vocabulary, and what is gained and lost by making it larger? Measure: bytes per token on
text not seen in training, for vocabularies from 512 to 8192 tokens.

## Prerequisites
- [Neural Machine Translation of Rare Words with Subword Units](https://arxiv.org/abs/1508.07909): BPE for text.
- [Language Models are Unsupervised Multitask Learners](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf),
  section 2.2: byte-level BPE and splitting into words first.
- Hardware: CPU only, about a minute per run.
- Data: [TinyStoriesV2](https://huggingface.co/datasets/roneneldan/TinyStories) (GPT-4 version), licence
  CDLA-Sharing-1.0. About 100 MB of the train file for training, the validation file (22 MB) for evaluation.
  Downloaded to `~/data/ai-lab/`, never committed.

## Questions
Agreed on 2026-12-29, before writing any code.

| # | Question | Measured with |
|---|---|---|
| T1 | How much does each vocabulary size compress, and where does it stop paying off? | Bytes per token on held-out text, 512 to 8192 |
| T2 | What does it learn first, and which words end up as a single token? | First merges and frequent words, per size |
| T3 | Does my implementation give the same merges as a reference one? | Hugging Face `tokenizers`, same data and settings |
| T4 | What is splitting into words first for? | Train without that step and look at the merges |
| T5 | What happens with text very unlike the stories? | Python code from this repo and a technical text |
| T6 | What does training cost as the data grows? | Time with 20, 100 and 400 MB |

A quick probe came before the questions (16 MB of the validation file, pure Python), so these were already known:
- T1: 2.4 bytes per token with 512 tokens, 3.15 with 1024, 3.65 with 2048 and 3.95 with 4096.
- T2: the first merges are `" t"`, `"he"`, `" a"`, `" s"`, `" w"` and `" the"`. The space is attached to the start
  of the word.
- T6: 4096 tokens from 16 MB took 7 s.

The tokenizer will be reused by the nanoGPT experiment, so T1 also helps to choose its vocabulary size.

## Predictions
Written on 2026-12-29, before running:
- **T1:** about 4.2 bytes per token with 8192.
- **T3:** almost all merges the same as `tokenizers`.
- **T4:** without splitting into words first, it compresses more.

## Setup
```bash
uv run --no-sync python -W ignore experiments/06-tokenizer/run.py             # everything, about 2.5 min
uv run --no-sync python -W ignore experiments/06-tokenizer/run.py --only t1   # one question
```
The first run downloads 422 MB to `~/data/ai-lab/tinystories/`: the validation file, checked against the
sha256 of the pinned revision, and the first 400 MB of the train file.

| File | Content |
|---|---|
| `bpe.py` | Byte-level BPE: split into words, train, encode, decode. Standard library only |
| `run.py` | Data, the reference implementation, and the six questions |
| `config.yaml` | Data sizes, vocabulary sizes, number of worker processes |

## Result
Run on 2026-12-29 with tokenizers 0.23.3, on the CPU.

**BPE learns the vocabulary of the stories quickly: with 1024 tokens all of the 100 most frequent words are
already one token, and beyond 4096 compression barely improves. My implementation learns the same 7936 tokens
as `tokenizers`; only the order of tied merges differs.**

| # | Result |
|---|---|
| T1 | 2.41 bytes per token with 512 tokens, 3.17 with 1024, 3.68 with 2048, 3.98 with 4096 and **4.10 with 8192** |
| T2 | The first merges are `" t"`, `"he"`, `" a"`, `" s"`, `" w"`, `"nd"` and `" the"`. 95 of the 100 most frequent words are one token with 512, all of them from 1024 |
| T3 | **Same 7936 tokens. 7882 merges are at the same position; the other 54 are ties** that each implementation breaks its own way. Same compression: 4.098 |
| T4 | Without splitting into words, stories compress much more (**6.59 against 4.09**), code less (1.62 against 1.85), and training is 13 times slower |
| T5 | Python code compresses to 1.87 bytes per token and Markdown to 1.98, against 4.10 for stories. About half of their tokens are single bytes |
| T6 | 400 MB in 10.5 s: 6.9 s to count words and 3.6 s to merge. `tokenizers` takes 17.1 s for the same work |

### T1: where it stops paying off
| Vocabulary | Bytes per token | Tokens per word |
|---|---|---|
| 512 | 2.41 | 1.72 |
| 1024 | 3.17 | 1.30 |
| 2048 | 3.68 | 1.12 |
| 4096 | 3.98 | 1.04 |
| 8192 | 4.10 | 1.01 |

Each doubling gains less: +32 %, +16 %, +8 %, +3 %. At 4096 a word is already 1.04 tokens on average, so
there is little left to merge. For the nanoGPT experiment on these stories, **4096 looks like enough**: a
larger vocabulary barely shortens the text and makes the embedding table twice as large.

The same sentence at both ends:
- 512: `u| d|on|'t| have| to| be| sc|ar|ed| of| the| l|ou|d| dog|,| I|'|ll| p|r|ot|ec|t| you|".`
- 8192: `u| don|'t| have| to| be| scared| of| the| loud| dog|,| I|'ll| protect| you|".`

### T3: against the reference
- Splitting into words with Python's `re` gave the same words as the `tokenizers` pre-tokenizer on all 27,630
  validation stories, even though it only approximates GPT-2's pattern.
- The first difference is at merge 1585, counting from 0: `" -"` and `"ass"` had the same count (2427). I break ties by the
  smallest pair of ids, `tokenizers` another way, and from then on the order shifts in 54 places.
- `tokenizers` 1.0 can no longer train a tokenizer, only load and apply one, so the comparison uses 0.23.3.

### T4: what splitting into words is for
Trained on 10 MB with `tokenizers`, 8192 tokens:

| | Split into words | Not split |
|---|---|---|
| Bytes per token, stories | 4.09 | **6.59** |
| Bytes per token, Python code | **1.85** | 1.62 |
| Tokens with a space inside | 0 | 3586 |
| Training time | 3.0 s | 38.3 s |

Without the split, the longest tokens are whole openings of stories:
`"Once upon a time, there was a little boy named Tim. Tim loved to "`. The vocabulary memorizes phrases of its
training text: they compress text like it very well, and anything else worse. The validation stories share
those openings, so 6.59 overstates what it would do on other text.

### T5: text unlike the stories
| Text | 512 | 1024 | 2048 | 4096 | 8192 | Single bytes at 8192 |
|---|---|---|---|---|---|---|
| Stories (validation) | 2.41 | 3.17 | 3.68 | 3.98 | 4.10 | 15 % |
| Python code of this repo | 1.31 | 1.42 | 1.51 | 1.59 | 1.87 | 51 % |
| Markdown of this repo | 1.41 | 1.58 | 1.69 | 1.80 | 1.98 | 55 % |

Nothing fails, because every byte is in the vocabulary, but code takes more than twice as many tokens as
stories. The jump for code between 4096 and 8192 comes from tokens of whitespace, such as two spaces or a newline
followed by a space: indentation. Stories hardly have any, so they are learned late. Tokens learned after 4096 are
17 % of the code's tokens.

### T6: cost
| MB | Distinct words | Count words (s) | My merges (s) | tokenizers (s) |
|---|---|---|---|---|
| 20 | 12,685 | 0.3 | 0.8 | 3.5 |
| 100 | 21,497 | 1.6 | 1.8 | 6.7 |
| 400 | 33,733 | 6.9 | 3.6 | 17.1 |

One run each. Counting grows with the text; merging grows with the distinct words, which grow much more slowly.
Pure Python is not slower here because the stories have few distinct words, and counting runs in 8 processes.
`tokenizers` does both steps with its own threads, so the columns are not a fair race; on varied text, with many
more distinct words, I would expect it to win.

### Limits
- One dataset with a small vocabulary. Text with more distinct words would train more slowly and need more tokens.
- Compression is measured on stories like the training ones, except in T5.
- Times are one run each, on a machine shared with other work.
- T5 uses the files of this repo as git tracked them on 2026-12-29; the numbers move a little as the repo grows.

### Predictions
- **T1, 4.2 with 8192:** close, it was 4.10.
- **T3, almost all merges the same:** right. All the same tokens, 54 in a different order, all ties.
- **T4, more compression without splitting:** right on stories, wrong on code, and at 13 times the training time.

## What surprised me
**Without splitting into words, it memorized whole phrases.** The longest token became the opening of a story,
`"Once upon a time, there was a little boy named Tim. Tim loved to "`, and 3586 tokens contain a space. BPE
has no idea of a word: it merges whatever is frequent. Splitting into words first is a rule imposed from
outside, and without it the vocabulary turns into a store of the training text's phrases. That compresses
those stories very well (6.59 bytes per token against 4.09) and code worse.

## Proposed exercise
1. **Train on code.** Train 4096 tokens on the Python files of this repo, then compare compression on code and
   on stories with the tokenizer trained on stories. Predict both numbers first.
2. **Break the ties the other way.** Change the tie rule in `bpe.train` until it matches `tokenizers` on all
   7936 merges, and find out which rule it uses.
