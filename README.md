# ai-lab

A laboratory for learning AI/ML by doing: one experiment per folder, each written up as a
short lesson (objective → setup → result → *what surprised me* → *build on it* → exercise), with versioned
YAML configs and every run tracked in MLflow.

It is my own self-study path, published so you can follow it, fork it as the skeleton for
yours, or just steal the lesson format. The results are real runs on my hardware, including
the ones that went wrong.

**Scope:** general AI/ML only, public datasets with a clear licence (Hugging Face,
torchvision, UCI, OpenML).

What the experiments have found so far, one line each and linked to its lesson:
[`docs/findings.md`](docs/findings.md).

## The path
[`docs/roadmap.md`](docs/roadmap.md) has the phases, each a checklist of experiments:

| Phase | Topic |
|---|---|
| 0 | Set up the lab: tracking, reproducibility, seeds and cuDNN non-determinism |
| 1 | LLMs from the inside: tokenizer, attention, KV cache |
| 2 | Fine-tuning and PEFT |
| 3 | Interpretability |
| 4 | Agents |
| 5 | New architectures |
| 6 | Modern classical ML |
| 7 | World models |
| 8 | Ontologies and knowledge graphs |

Done so far: [`00-hello-lab`](experiments/00-hello-lab/README.md),
[`01-reproducibility`](experiments/01-reproducibility/README.md).

## Quick start
You need Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/). A GPU is optional for the
early phases.

```bash
git clone https://github.com/RobertoDeLaCamara/ai-lab.git && cd ai-lab
uv sync                      # core + dev + viz tools (what CI installs)
uv sync --group gpu          # + PyTorch with CUDA 12.8 wheels (works on CPU too)
uv run pre-commit install

uv run python experiments/00-hello-lab/train.py --set device=cpu --set train.epochs=1
uv run pytest                # fast tests
```

Runs go to a local MLflow store in `./mlruns`; browse it with `just mlflow`
(http://127.0.0.1:5000). To use your own MLflow server and an S3-compatible artifact store
instead, copy `.env.example` to `.env` and fill it in.

With [just](https://github.com/casey/just):
```bash
just sync / just sync-gpu    # install deps
just test                    # fast tests
just lint                    # pre-commit on all files
just new 04 attention        # create experiments/04-attention/ from the template
just run 00-hello-lab        # run an experiment
just experiments             # list experiments with status
just mlflow                  # MLflow UI on ./mlruns
```

## Use it for your own path
1. Fork or clone it, then delete or keep my experiments as worked examples.
2. Edit `docs/roadmap.md` to your own phases.
3. `just new NN name` for each experiment; fill in the README as you go.
4. An experiment is **done** only when *Result*, *What surprised me* and *Build on it* are
   written. *What surprised me* is the point of the exercise; *Build on it* asks whether it
   could become software worth sharing.
5. Optional: tune `configs/papers.yaml` (keywords per phase) and run `just papers-digest`
   weekly to get a reading list from HF Daily Papers + arXiv in `papers/inbox/`.

## Structure
```
experiments/NN-name/   one experiment per folder: README (lesson), config.yaml, code, tests
templates/experiment/  lesson template used by scripts/new-experiment
docs/roadmap.md        phases with planned experiments as checklists
docs/findings.md       one line per finding, generated from the curriculum ontology
papers/inbox/          weekly digest YYYY-WW.md written by scripts/papers_digest.py
papers/queue.md        reading queue with phase tags, curated from the inbox
notes/                 free-form notes and concept summaries
configs/               shared YAML configs (papers.yaml: keywords per roadmap phase)
src/ailab/             helpers: config loader, MLflow wrapper, visualization
scripts/               new-experiment, papers_digest.py, findings_page.py
Jenkinsfile, jenkins/  optional CI examples (lint + tests, weekly papers digest)
```

## Conventions
- **Config:** each experiment reads its `config.yaml`; override with `--set train.epochs=1`.
- **Tracking:** MLflow experiment `ai-lab`, run name = experiment folder, config logged as an
  artifact and the git SHA as a tag. The client is pinned `<3` to match an MLflow 2.22 server.
- **Data:** never in git. Local cache under `~/data/ai-lab/`.
- **Tests:** `pytest -m "not gpu and not slow and not integration"` is what CI runs.
- **Papers:** tag each entry in `papers/queue.md` with `[Phase N]` to link reading to experiments.

## Licence
[MIT](LICENSE). Issues and suggestions for the path are welcome.
