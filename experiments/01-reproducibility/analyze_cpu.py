#!/usr/bin/env python3
"""Exercise 3: list the weight hashes of the CPU runs, by mode and by number of threads.

Usage:
    uv run --no-sync python experiments/01-reproducibility/analyze_cpu.py
"""

from __future__ import annotations

import mlflow

from ailab.tracking import tracking_uri


def main() -> None:
    mlflow.set_tracking_uri(tracking_uri())
    runs = mlflow.search_runs(
        experiment_names=["ai-lab"],
        filter_string="params.exercise = '3'",
        max_results=1000,
        output_format="list",
    )
    groups: dict[tuple[int, int, int, str], list[tuple[str, float]]] = {}
    for run in runs:
        p = run.data.params
        if run.info.status != "FINISHED":
            continue
        key = (int(p["train.epochs"]), int(p["num_threads"]), int(p["seed"]), p["deterministic"])
        groups.setdefault(key, []).append((p["model_hash"], run.data.metrics["test_accuracy"]))

    if not groups:
        print("No matching runs found. Run run_cpu.sh first.")
        return

    print("epochs  threads  seed  det    runs  accuracy  hashes")
    for (epochs, threads, seed, det), rows in sorted(groups.items()):
        hashes = " ".join(sorted({h for h, _ in rows}))
        accs = "/".join(f"{a:.4f}" for a in sorted({a for _, a in rows}))
        print(f"{epochs:>6}  {threads:>7}  {seed:>4}  {det:<5}  {len(rows):>4}  {accs}    {hashes}")


if __name__ == "__main__":
    main()
