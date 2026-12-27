# 01 · reproducibility

> Phase: 0 · Status: done · Date: 2026-12-16

## Objective
Answer two questions:
1. With all seeds fixed and cuDNN deterministic, do two runs produce **bit-identical** results?
2. Without deterministic mode, how much variance does cuDNN introduce between runs?

## Prerequisites

### Concepts to study first (1–2 hours)

| Topic | Resource | Time | Notes |
|-------|----------|------|-------|
| PyTorch randomness | https://pytorch.org/docs/stable/notes/randomness.html | 20 min | The official guide. Read fully. |
| cuDNN determinism | https://docs.nvidia.com/deeplearning/cudnn/developer-guide/index.html#reproducibility | 15 min | Why autotuning breaks reproducibility |
| DataLoader workers | https://pytorch.org/docs/stable/data.html#multi-process-data-loading | 15 min | Each worker needs its own seed |
| (Optional) Paper | https://arxiv.org/abs/2102.03349 "On the Reproducibility of Neural Network Predictions" | 30 min | Empirical study of non-determinism sources |

### Key concepts

| Source of randomness | How to fix it |
|----------------------|---------------|
| Python `random` | `random.seed(seed)` |
| NumPy | `np.random.seed(seed)` |
| PyTorch CPU | `torch.manual_seed(seed)` |
| PyTorch CUDA | `torch.cuda.manual_seed_all(seed)` |
| cuDNN autotuning | `torch.backends.cudnn.benchmark = False` |
| cuDNN non-deterministic algos | `torch.backends.cudnn.deterministic = True` |
| Strictest mode | `torch.use_deterministic_algorithms(True)` — raises error if non-det op used |
| DataLoader workers | `worker_init_fn` + `generator` with fixed seed |

### Hardware
- GPU: RTX 5060 Ti 16 GB (any CUDA GPU works; CPU too, slower)
- Expected run time: ~7 sec per run, ~3 min for all 20 runs

### Data
- FashionMNIST (MIT license), auto-downloads to `~/data/ai-lab/torchvision` (~30 MB)

---

## Study guide

Follow this order before running the experiment:

### Day 1: Reading (1.5 hours)

1. **Read the PyTorch randomness guide** (20 min)
   - Understand the difference between `torch.manual_seed` and `torch.cuda.manual_seed_all`
   - Note what `torch.use_deterministic_algorithms(True)` does vs `cudnn.deterministic`
   - Write down: which operations are NOT deterministic even with the flag?

2. **Read the cuDNN determinism section** (15 min)
   - Understand why `cudnn.benchmark = True` breaks reproducibility
   - Note: autotuning picks the fastest algorithm, which may differ between runs

3. **Read DataLoader multi-process docs** (15 min)
   - Understand why each worker has its own random state
   - Learn about `worker_init_fn` and `generator` arguments

4. **Skim the paper** (30 min, optional but valuable)
   - Focus on Section 3 (sources of non-determinism) and Section 5 (results)
   - Note: even with all seeds fixed, hardware differences can cause variance

### Day 1: Understand the code (30 min)

5. **Read `train.py`** in this folder
   - Trace the `set_seed()` function: what does it set?
   - Trace `worker_init_fn`: why is it needed?
   - Understand `model_hash()`: why hash the weights?

6. **Read `config.yaml`**
   - Identify all configurable parameters
   - Understand the `--set` override mechanism

### Day 2: Run the experiment (30 min)

7. **Run a single test** to verify setup:
   ```bash
   set -a; . ./.env; set +a
   uv run python experiments/01-reproducibility/train.py --set train.epochs=1
   ```

8. **Run the fast tests** (no GPU needed):
   ```bash
   uv run pytest experiments/01-reproducibility/ -v -m "not gpu"
   ```

9. **Run all 20 experiments**:
   ```bash
   chmod +x experiments/01-reproducibility/run_all.sh
   ./experiments/01-reproducibility/run_all.sh
   ```

### Day 2: Analyze results (30 min)

10. **Run the analysis script**:
    ```bash
    uv run python experiments/01-reproducibility/analyze.py
    ```

11. **Check MLflow UI** for the runs:
    - Open `$MLFLOW_TRACKING_URI` in browser
    - Filter by `tags.lab_experiment LIKE '01-reproducibility%'`
    - Compare runs with same seed: are metrics identical?

12. **Fill in the Result section** below with your numbers

13. **Fill in "What surprised me"** — this is the most important part

---

## Setup

```bash
# Load environment
set -a; . ./.env; set +a

# Single run (deterministic, seed 0)
uv run python experiments/01-reproducibility/train.py

# Single run (non-deterministic, seed 0)
uv run python experiments/01-reproducibility/train.py --set deterministic=false

# Override seed
uv run python experiments/01-reproducibility/train.py --set seed=42

# All 20 runs
./experiments/01-reproducibility/run_all.sh

# Analyze
uv run python experiments/01-reproducibility/analyze.py
```

Config: `experiments/01-reproducibility/config.yaml`
MLflow: experiment `ai-lab`, run name `01-reproducibility-s{seed}-{det|nondet}`

---

## Experiment design

### Hypothesis
1. With `deterministic=true`, two runs with the same seed produce **identical** metrics and model hashes.
2. With `deterministic=false`, runs with the same seed produce **different** results, with measurable variance.

### Variables

| Variable | Values |
|----------|--------|
| `seed` | 0, 1, 2, 3, 4 |
| `deterministic` | `true`, `false` |
| Model | `SmallCNN` from 00-hello-lab |
| Dataset | FashionMNIST |
| Epochs | 3 |

### Runs

| Group | Seeds | Deterministic | Runs |
|-------|-------|---------------|------|
| A (det, first) | 0–4 | true | 5 |
| A' (det, repeat) | 0–4 | true | 5 |
| B (non-det, first) | 0–4 | false | 5 |
| B' (non-det, repeat) | 0–4 | false | 5 |

Total: 20 runs (~3 min on GPU)

### Metrics to compare
- `test_accuracy` at epoch 2
- `test_loss` at epoch 2
- `model_hash` (SHA256 of the raw weight tensors) and `hash_version` (how it was computed)

### Expected results

| Comparison | Expected |
|------------|----------|
| A vs A' (same seed, det) | Identical (hash match, Δacc = 0) |
| B vs B' (same seed, non-det) | Different (hash differs, Δacc > 0) |

---

## Result

Run on 2026-12-16 on one RTX 5060 Ti 16 GB (PyTorch 2.11 + CUDA 12.8), 20 runs total
(MLflow experiment `ai-lab`, filter `tags.lab_experiment LIKE '01-reproducibility%'`, `epochs=3`):

> The hashes below are `hash_version` 1: SHA256 of the `torch.save()` bytes. `train.py` now uses
> version 2 (raw tensor bytes, independent of PyTorch's serialization format), so new runs give
> different hash strings for the same weights. Reproduce this table with
> `analyze.py --hash-version 1`; `analyze.py` never mixes versions.

**Deterministic mode:**
| Seed | Run 1 acc | Run 2 acc | Hash match? |
|------|-----------|-----------|-------------|
| 0 | 0.8957 | 0.8957 | YES (`d945304b7290a568`) |
| 1 | 0.8979 | 0.8979 | YES (`d15f965becf0f882`) |
| 2 | 0.8755 | 0.8755 | YES (`30b09d561b3bc49b`) |
| 3 | 0.8824 | 0.8824 | YES (`fd32e70f73450871`) |
| 4 | 0.8956 | 0.8956 | YES (`c97673fb5920c82f`) |

**Non-deterministic mode:**
| Seed | Run 1 acc | Run 2 acc | Δ acc |
|------|-----------|-----------|-------|
| 0 | 0.8962 | 0.8957 | 0.000500 |
| 1 | 0.8991 | 0.8992 | 0.000100 |
| 2 | 0.8764 | 0.8766 | 0.000200 |
| 3 | 0.8831 | 0.8844 | 0.001300 |
| 4 | 0.8947 | 0.8946 | 0.000100 |

**Summary:**
- Deterministic mode: all hashes identical? **YES** (5/5 bit-identical, `Δ acc = 0.000000`)
- Non-deterministic mode: mean `|Δacc|` = **0.000440**, std = **0.000508** (2/2 unique weight hashes on every seed)
- Performance overhead of deterministic mode: **-22.6%** (13.11 s deterministic vs 16.94 s non-deterministic — deterministic was *faster* at this scale; cause not yet isolated, see below)

MLflow runs: `ai-lab` experiment, filter `tags.lab_experiment LIKE '01-reproducibility%'`
Plot and raw CSV: `outputs/variance_comparison.png`, `outputs/results.csv`

---

## What surprised me

1. **Deterministic mode was 22.6% *faster* than non-deterministic (13.11 s vs 16.94 s).**
   *Hypothesis, not yet tested:* with only 3 epochs, `cudnn.benchmark = True` spends seconds
   autotuning convolution kernels (including the final partial batch of size `60000 % 256 = 96`),
   and that cost outweighs any per-step speedup. The non-deterministic mode changes two things at
   once, `cudnn.benchmark = True` and `use_deterministic_algorithms(False)`, so this run cannot
   tell which one causes the difference. Exercise 4 below isolates it.

2. **Between-seed variance is ~50× larger than cuDNN non-determinism.**
   Changing the seed from 2 (`0.8755`) to 1 (`0.8979`) moves accuracy by **2.24 percentage points**,
   whereas cuDNN non-determinism on a fixed seed averages only **0.044 pp** (max `0.13 pp`). Fixing
   cuDNN determinism makes debugging exact (identical SHA-256 weight hashes), but reporting a single
   seed is still meaningless.

3. **Zero `CUBLAS_WORKSPACE_CONFIG` error in strict mode.**
   `torch.use_deterministic_algorithms(True, warn_only=False)` ran cleanly on the RTX 5060 Ti
   (PyTorch 2.11 + CUDA 12.8) for this Conv2d + MaxPool2d + Linear stack without needing extra env
   vars, and produced 5/5 bit-identical `state_dict` hashes.

4. **Accuracy is ~2.2 pp higher than in `00-hello-lab`, maybe because of input normalization.**
   With the same `SmallCNN` and 3 epochs, the mean over the 5 seeds here is `0.889` (range
   `0.876`–`0.898`) against `0.868` in `00-hello-lab`. The most visible change is
   `transforms.Normalize((0.2860,), (0.3530,))`, but this is *not* a controlled comparison:
   `00-hello-lab` is a single run (seed 42) of a different script that only calls
   `torch.manual_seed` (no seeded DataLoader generator or `worker_init_fn`, `pin_memory=True`). Attributing the gain to normalization needs exercise 5 below.

---

## Proposed exercise

After completing the experiment, try these (< 1 hour each):

1. **Mixed precision**: Does `torch.autocast` introduce additional non-determinism?
   Run with `--set mixed_precision=true` and compare.

2. **Different GPUs**: If you have access to another NVIDIA GPU, run the same seed
   on both. Are the results identical?

3. **CPU vs GPU**: Run with `--set device=cpu`. Is CPU more deterministic than GPU?

4. **Why was deterministic mode faster?** Add a third variant: non-deterministic algorithms with
   `cudnn.benchmark = False`. If it is as fast as deterministic mode, the autotuning cost explains
   the gap; if it is as slow as non-deterministic mode, something else does.

5. **Does normalization explain the ~2.2 pp over `00-hello-lab`?** In *this* script, run the 5
   seeds with and without `transforms.Normalize`, everything else fixed, and compare the means
   against the between-seed spread.

---

## Troubleshooting

### `RuntimeError: Deterministic behavior was enabled with either...`

Some operations don't have deterministic implementations. Options:
- Use `torch.use_deterministic_algorithms(True, warn_only=True)` to get warnings instead of errors
- Identify the operation and find an alternative

### Results differ even in deterministic mode

Check:
- Same PyTorch version?
- Same CUDA version?
- Same GPU model?
- Did you set ALL seeds (Python, NumPy, PyTorch, CUDA)?
- Did you set `worker_init_fn` in DataLoader?

### MLflow connection errors

```bash
# Check the URI is set
echo $MLFLOW_TRACKING_URI

# Test connection
curl -s $MLFLOW_TRACKING_URI/api/2.0/mlflow/experiments/list | head
```
