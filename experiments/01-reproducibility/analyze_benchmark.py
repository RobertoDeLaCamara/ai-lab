#!/usr/bin/env python3
"""Exercise 4: compare training time across deterministic x cudnn_benchmark.

If autotuning explains the gap, the variants with cudnn_benchmark=True are slower and the extra
time is concentrated in epoch 0, where cuDNN sees each input shape for the first time.

Usage:
    uv run --no-sync python experiments/01-reproducibility/analyze_benchmark.py
"""

from __future__ import annotations

import statistics

import mlflow

from ailab.tracking import tracking_uri


def main() -> None:
    mlflow.set_tracking_uri(tracking_uri())
    client = mlflow.MlflowClient()
    runs = mlflow.search_runs(
        experiment_names=["ai-lab"],
        filter_string="tags.lab_experiment LIKE '01-reproducibility%'",
        max_results=1000,
        output_format="list",
    )

    groups: dict[tuple[str, str], list[tuple[float, list[float], float]]] = {}
    for run in runs:
        params, metrics = run.data.params, run.data.metrics
        if (
            run.info.status != "FINISHED"
            or params.get("cudnn_benchmark", "None") == "None"
            or params.get("train.epochs") != "3"
            or params.get("mixed_precision") != "False"
            or params.get("device") != "cuda"
        ):
            continue
        history = client.get_metric_history(run.info.run_id, "epoch_time_sec")
        epochs = [m.value for m in sorted(history, key=lambda m: m.step)]
        key = (params["deterministic"], params["cudnn_benchmark"])
        groups.setdefault(key, []).append(
            (metrics["training_time_sec"], epochs, metrics["test_accuracy"])
        )

    if not groups:
        print("No matching runs found. Run run_benchmark.sh first.")
        return

    print("det    bench   n   total s (sd)     epoch 0   epoch 1   epoch 2   mean acc")
    for (det, bench), rows in sorted(groups.items()):
        totals = [r[0] for r in rows]
        sd = statistics.stdev(totals) if len(totals) > 1 else 0.0
        per_epoch = "   ".join(
            f"{statistics.mean(e):7.2f}" for e in zip(*(r[1] for r in rows), strict=True)
        )
        acc = statistics.mean(r[2] for r in rows)
        print(
            f"{det:<6} {bench:<6} {len(rows):>2}   {statistics.mean(totals):6.2f} ({sd:.2f})   "
            f"{per_epoch}   {acc:.4f}"
        )


if __name__ == "__main__":
    main()
