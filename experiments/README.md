# Experiments

Each subfolder `NN-name/` is a self-contained lesson. Create new experiments with:

```bash
scripts/new-experiment 04 attention-from-scratch
```

## Folder structure

```
experiments/
├── 00-hello-lab/
│   ├── README.md        ← the lesson: objective, setup, result, what surprised me
│   ├── config.yaml      ← versioned hyperparameters (committed)
│   ├── train.py         ← main script (or run.py, eval.py, etc.)
│   └── test_hello_lab.py← fast tests (pytest picks up test_*.py)
└── ...
```

## README sections

Every experiment README must have these sections (see `templates/experiment/README.md`):

| Section | Content |
|---------|---------|
| **Objective** | One measurable question the experiment answers |
| **Prerequisites** | Concepts, hardware, data (with licences) |
| **Setup** | Copy-pasteable commands to run the experiment |
| **Result** | Numbers, plots, MLflow run link. What worked, what didn't |
| **What surprised me** | The unexpected insight — the most valuable section |
| **Build on it** | Could it become software worth sharing? One idea per line, or "Nothing yet" |
| **Proposed exercise** | A follow-up task (< 1 hour) to check understanding |

An experiment is **done** when *Result*, *What surprised me* and, from experiment 10 on, *Build on it*
are filled in. Only then mark it complete in `docs/roadmap.md`.

## Conventions

- **Naming:** `NN-kebab-case`, where `NN` is a two-digit number. Numbers are unique across
  all phases; they don't reset per phase.
- **Config:** each experiment reads its own `config.yaml`. Override values with `--set key.sub=value`.
- **Tracking:** MLflow experiment `ai-lab`, run name = folder name, config logged as artifact.
- **Data:** never committed. Local cache in `~/data/ai-lab/`, optionally shared data in an S3 bucket.
- **Tests:** `test_*.py` files are picked up by pytest. Mark slow/GPU/integration tests with
  `@pytest.mark.slow`, `@pytest.mark.gpu`, `@pytest.mark.integration`.

## Linking to papers

If the experiment implements or replicates a paper, add a line in the README's *Prerequisites*:

```markdown
- Paper: [Attention Is All You Need](https://arxiv.org/abs/1706.03762) → `papers/queue.md` Phase 1
```

This keeps the connection between reading and doing explicit.
