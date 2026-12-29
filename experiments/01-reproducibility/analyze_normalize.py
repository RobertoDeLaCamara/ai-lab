#!/usr/bin/env python3
"""Exercise 5: paired comparison of test accuracy with and without transforms.Normalize.

The same seed gives the same initial weights and batch order in both arms, so the difference is
computed per seed. Only the latest run of each (seed, normalize) pair is used.

Usage:
    uv run --no-sync python experiments/01-reproducibility/analyze_normalize.py
"""

from __future__ import annotations

import statistics

import mlflow

from ailab.tracking import tracking_uri


def main() -> None:
    mlflow.set_tracking_uri(tracking_uri())
    runs = mlflow.search_runs(
        experiment_names=["ai-lab"],
        filter_string="params.exercise = '5'",
        max_results=1000,
        output_format="list",
    )
    acc: dict[bool, dict[int, float]] = {True: {}, False: {}}
    hashes: dict[int, str] = {}
    for run in sorted(runs, key=lambda r: r.info.start_time):
        params = run.data.params
        if run.info.status != "FINISHED" or params.get("train.epochs") != "3":
            continue
        normalize = params["data.normalize"] == "True"
        acc[normalize][int(params["seed"])] = run.data.metrics["test_accuracy"]
        if normalize:
            hashes[int(params["seed"])] = params["model_hash"]

    seeds = sorted(acc[True].keys() & acc[False].keys())
    if len(seeds) < 2:
        print("Not enough paired runs found. Run run_normalize.sh first.")
        return

    print("seed   normalized   raw      diff (pp)   hash (normalized)")
    for s in seeds:
        diff = (acc[True][s] - acc[False][s]) * 100
        print(
            f"{s:>4}   {acc[True][s]:.4f}       {acc[False][s]:.4f}   {diff:+.2f}       {hashes[s]}"
        )
    for label, arm in (("normalized", acc[True]), ("raw", acc[False])):
        values = [arm[s] for s in seeds]
        print(f"{label}: mean {statistics.mean(values):.4f}, sd {statistics.stdev(values):.4f}")
    diffs = [(acc[True][s] - acc[False][s]) * 100 for s in seeds]
    sem = statistics.stdev(diffs) / len(diffs) ** 0.5
    print(f"paired difference: {statistics.mean(diffs):+.2f} pp (standard error {sem:.2f})")


if __name__ == "__main__":
    main()
