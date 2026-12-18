# 00 · hello-lab

> Phase: 0 · Status: done · Date: 2026-12-04

## Objective
Prove the whole chain works before any real experiment: code → GPU → MLflow (params, metrics)
→ artifact store. If this run shows up in MLflow with its artifacts, the lab is ready.

## Prerequisites
- `uv sync --group gpu` (PyTorch 2.11 + CUDA 12.8; the RTX 5060 Ti is Blackwell, compute
  capability 12.0, so older CUDA 12.1/12.4 wheels do not support it).
- Nothing else: without a `.env`, runs go to the local `./mlruns` folder. Optional: an MLflow
  server and S3 artifact store, configured in `.env` (see `.env.example`).
- FashionMNIST (MIT licence) downloads itself to `~/data/ai-lab/torchvision` (~30 MB).

## Setup
```bash
set -a; . ./.env; set +a
uv run python experiments/00-hello-lab/train.py            # 3 epochs, ~10 s on the GPU
uv run python experiments/00-hello-lab/train.py --set device=cpu --set train.epochs=1
uv run pytest -m gpu                                       # CUDA smoke test
```
Model: two conv blocks + MLP (`SmallCNN`, 32 channels), AdamW lr 1e-3, batch 256.

## Result
First run, 2026-12-04, MLflow experiment `ai-lab` (id 13), run `8555c778`:

| epoch | test accuracy |
|---|---|
| 0 | 0.8529 |
| 1 | 0.8745 |
| 2 | 0.8679 |

Training time 7.4 s for 3 epochs on the RTX 5060 Ti. Artifacts in the S3 artifact store: `config.yaml`,
`model.pt`, `nvidia-smi.txt`.

## What surprised me
- Accuracy went *down* at epoch 2 (0.8745 → 0.8679): three epochs is already enough to see noise
  between epochs, so one number per run is not a result. Experiment 01 should repeat seeds.
- The first attempt failed after training had started: my MLflow server does not proxy
  artifacts, the client writes straight to the S3 bucket. Credentials are
  checked at the first artifact upload, not when the run starts.
- At this size the data loader, not the GPU, dominates the 7 s.

## Proposed exercise
Run it 5 times with seeds 0–4 and the same config, once on `cuda` and once on `cpu`.
Report mean ± std of the final accuracy and the speedup. Is the GPU worth it at this model size?
