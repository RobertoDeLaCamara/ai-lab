# 02 · mixed-precision

> Phase: 0 · Status: done · Date: 2026-12-29

## Objective
On the RTX 5060 Ti, how much speed and memory does autocast (bf16 or fp16) save against fp32, and does
it cost accuracy? Does the answer depend on the size of the model?

## Prerequisites
- Experiment 01, exercise 1: autocast adds no non-determinism, and gave no speedup on a small CNN.
- [Automatic Mixed Precision](https://pytorch.org/docs/stable/amp.html) in the PyTorch docs.
- Hardware: RTX 5060 Ti 16 GB. The process is capped at ~3.2 GB because Ollama shares the GPU.
- Data: FashionMNIST (MIT licence), cached in `~/data/ai-lab/torchvision`.

| Format | Exponent bits (range) | Mantissa bits (precision) | Needs loss scaling? |
|---|---|---|---|
| fp32 | 8 | 23 | no |
| bf16 | 8 | 7 | no: same range as fp32 |
| fp16 | 5 | 10 | usually: small gradients can underflow to 0 |

Autocast only changes the type of some operations. The weights and the optimizer stay in fp32.

## Setup
```bash
set -a; . ./.env; set +a
uv run --no-sync python experiments/02-mixed-precision/train.py --set precision=bf16   # one run
./experiments/02-mixed-precision/run_all.sh                                            # all 24
uv run --no-sync python experiments/02-mixed-precision/analyze.py
```
Config: `experiments/02-mixed-precision/config.yaml`. MLflow experiment `ai-lab`, run name
`02-mixed-precision-{model}-{precision}-s{seed}`.

Design: 2 models × 4 precisions × 3 seeds, 3 epochs, batch 256, AdamW. The dataset is preloaded on the
GPU so that the data loader does not hide the speedup. Runs are sequential, the order of the precisions
rotates with the seed, and each run waits for an idle GPU. Speed is the mean of epochs 1 and 2.

## Result
Run on 2026-12-29 (PyTorch 2.11 + CUDA 12.8), n = 3 seeds per row. Accuracy is the final test accuracy,
with the standard deviation between seeds.

**ResNet-18** (3×3 stem, no initial pooling):

| Precision | Images/s (min–max) | Speedup | Peak VRAM | Accuracy (sd) | vs fp32, seeds 0 / 1 / 2 (pp) |
|---|---|---|---|---|---|
| fp32 | 3837 (3836–3838) | 1.00× | 1549 MB | 0.9200 (0.0041) | |
| bf16 | 6956 (6937–6993) | **1.81×** | 980 MB | 0.9195 (0.0051) | +0.07 / +0.08 / -0.32 |
| fp16 + `GradScaler` | 7174 (7137–7206) | **1.87×** | 980 MB | 0.9159 (0.0030) | -0.80 / +0.18 / -0.62 |
| fp16, no scaler | 7459 (7437–7492) | **1.94×** | 980 MB | 0.9142 (0.0057) | -0.39 / -0.64 / -0.73 |

**Small CNN** (the one of experiments 00 and 01):

| Precision | Images/s (min–max) | Speedup | Peak VRAM | Accuracy (sd) | vs fp32, seeds 0 / 1 / 2 (pp) |
|---|---|---|---|---|---|
| fp32 | 89500 (85255–94342) | 1.00× | 427 MB | 0.8918 (0.0011) | |
| bf16 | 83702 (76803–89227) | 0.94× | 343 MB | 0.8926 (0.0039) | -0.12 / +0.43 / -0.06 |
| fp16 + `GradScaler` | 66131 (57105–73549) | 0.74× | 343 MB | 0.8912 (0.0022) | -0.13 / +0.10 / -0.15 |
| fp16, no scaler | 81068 (64491–96986) | 0.91× | 343 MB | 0.8931 (0.0044) | -0.13 / +0.53 / -0.01 |

- **ResNet-18: autocast is 1.8–1.9× faster and uses 37 % less memory.** The speed ranges of the four
  precisions do not overlap.
- **Small CNN: no speedup.** Its epochs last under 1 s, so these speeds are noisy (single epochs range
  from 54k to 112k images/s) and the ratios below 1 are not precise. fp16 with the scaler was slower
  than fp32 for all 3 seeds.
- **Accuracy: bf16 matches fp32 within the noise.** fp16 is 0.4–0.6 pp lower on average on ResNet-18,
  but 3 seeds with a standard deviation of 0.3–0.6 pp cannot settle whether that is real.
- No run diverged, not even fp16 without a scaler.

**Practical choice on this GPU: bf16.** Nearly all of the speedup, all of the memory saving, and no
scaler to manage.

## What surprised me
1. **The same change gives 1.8× or nothing depending on the model.** Experiment 01 found no speedup with
   the small CNN. The data loader was not the only reason: with the data on the GPU there is still none.
   Likely explanation, not measured: with so little work per step, fixed costs such as launching
   operations dominate, and faster arithmetic does not reduce them.
2. **fp16 without a `GradScaler` trained without diverging.** Not diverging is not the same as being
   harmless: underflow makes gradients vanish silently, and it was lower than fp32 for all 3 ResNet-18
   seeds. More seeds are needed to know.
3. **Memory falls by 37 %, not 50 %.** Weights, gradients and optimizer state stay in fp32, and so does
   the preloaded dataset.

## Proposed exercise
1. **Does fp16 really lose accuracy on ResNet-18?** Run fp32 and fp16 (with and without scaler) with 10
   seeds and compare the paired differences with their standard error.
2. **Where does the speedup begin?** Vary the width of the small CNN or the batch size, and find the
   point where bf16 starts to win.
