# 01 · reproducibility

> Phase: 0 · Status: draft · Date: 2026-12-15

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
- `model_hash` (SHA256 of `state_dict`)

### Expected results

| Comparison | Expected |
|------------|----------|
| A vs A' (same seed, det) | Identical (hash match, Δacc = 0) |
| B vs B' (same seed, non-det) | Different (hash differs, Δacc > 0) |

---

## Result

<!-- Fill this after running the experiment -->

**Deterministic mode:**
| Seed | Run 1 acc | Run 2 acc | Hash match? |
|------|-----------|-----------|-------------|
| 0 | | | |
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |

**Non-deterministic mode:**
| Seed | Run 1 acc | Run 2 acc | Δ acc |
|------|-----------|-----------|-------|
| 0 | | | |
| 1 | | | |
| 2 | | | |
| 3 | | | |
| 4 | | | |

**Summary:**
- Deterministic mode: all hashes identical? _____
- Non-deterministic mode: mean |Δacc| = _____, std = _____
- Performance overhead of deterministic mode: _____% slower

MLflow runs: `ai-lab` experiment, filter `tags.lab_experiment LIKE '01-reproducibility%'`

---

## What surprised me

<!-- Fill this right after running — the most valuable section -->

1. 

2. 

3. 

---

## Proposed exercise

After completing the experiment, try these (< 1 hour each):

1. **Mixed precision**: Does `torch.autocast` introduce additional non-determinism?
   Run with `--set mixed_precision=true` and compare.

2. **Different GPUs**: If you have access to another NVIDIA GPU, run the same seed
   on both. Are the results identical?

3. **CPU vs GPU**: Run with `--set device=cpu`. Is CPU more deterministic than GPU?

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
