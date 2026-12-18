# __NN__ · __NAME__

> Phase: _(0–8, see docs/roadmap.md)_ · Status: draft · Date: __DATE__

## Objective
What question does this experiment answer? One or two sentences, measurable if possible.

## Prerequisites
- Concepts I need to know first (with links to notes/ or papers/).
- Paper: [Title](https://arxiv.org/abs/XXXX.XXXXX) → `papers/queue.md` Phase N _(if applicable)_
- Hardware: CPU only / GPU (RTX 5060 Ti 16 GB). Expected run time.
- Data: dataset, licence, where it lives (never commit data).

## Setup
```bash
set -a; . ./.env; set +a
uv run python experiments/__NN__-__NAME__/run.py --set key=value
```
Config: `experiments/__NN__-__NAME__/config.yaml`. MLflow experiment `ai-lab`, run name `__NN__-__NAME__`.

## Result
Numbers, plots and the MLflow run link. What worked, what did not.

## What surprised me
The thing I did not expect. This is the most valuable section: write it right after the run.

## Proposed exercise
A small follow-up I (or a reader) can do in under an hour to check understanding.
