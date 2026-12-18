"""MLflow helpers: one MLflow experiment per repo, one run per experiment execution.

The tracking URI comes from `MLFLOW_TRACKING_URI` (see `.env.example`). When it is not set,
runs go to a local file store in `<repo>/mlruns` (browse it with `just mlflow`). With a remote
server whose artifact store is S3, the S3 variables must be set when logging artifacts.
"""

from __future__ import annotations

import contextlib
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import mlflow
import yaml

REPO_EXPERIMENT = "ai-lab"
LOCAL_STORE = Path(__file__).resolve().parents[2] / "mlruns"


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def flatten(cfg: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested config into `a.b` keys for mlflow.log_params."""
    flat: dict[str, Any] = {}
    for key, value in cfg.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{name}."))
        else:
            flat[name] = value
    return flat


def tracking_uri() -> str:
    """`MLFLOW_TRACKING_URI` if set, else the local file store `<repo>/mlruns`."""
    return os.environ.get("MLFLOW_TRACKING_URI") or LOCAL_STORE.as_uri()


@contextlib.contextmanager
def start_run(lab_experiment: str, cfg: dict[str, Any], **tags: str) -> Iterator[Any]:
    """Start an MLflow run in the repo experiment, tagged with the lab experiment folder."""
    mlflow.set_tracking_uri(tracking_uri())
    mlflow.set_experiment(REPO_EXPERIMENT)
    with mlflow.start_run(run_name=lab_experiment) as run:
        mlflow.set_tags({"lab_experiment": lab_experiment, "git_sha": _git_sha(), **tags})
        mlflow.log_params(flatten(cfg))
        mlflow.log_text(yaml.safe_dump(cfg, sort_keys=False), "config.yaml")
        yield run
