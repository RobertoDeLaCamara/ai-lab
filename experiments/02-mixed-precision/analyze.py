#!/usr/bin/env python3
"""Summarize the 02-mixed-precision runs: speed, memory and accuracy against fp32.

Speed ignores epoch 0 (CUDA start-up). Accuracy differences are paired by seed: the same seed gives
the same initial weights and batch order. Only the latest run of each configuration is used.

Usage:
    uv run --no-sync python experiments/02-mixed-precision/analyze.py
"""

from __future__ import annotations

import statistics

import mlflow

from ailab.tracking import tracking_uri

PRECISIONS = ["fp32", "bf16", "fp16", "fp16-noscaler"]


def main() -> None:
    mlflow.set_tracking_uri(tracking_uri())
    client = mlflow.MlflowClient()
    runs = mlflow.search_runs(
        experiment_names=["ai-lab"],
        filter_string="tags.lab_experiment LIKE '02-mixed-precision%'",
        max_results=1000,
        output_format="list",
    )
    data: dict[tuple[str, str], dict[int, dict]] = {}
    for run in sorted(runs, key=lambda r: r.info.start_time):
        p = run.data.params
        if run.info.status != "FINISHED" or p["train.epochs"] != "3":
            continue
        history = client.get_metric_history(run.info.run_id, "images_per_sec")
        data.setdefault((p["model.name"], p["precision"]), {})[int(p["seed"])] = {
            **run.data.metrics,
            "speed": statistics.mean(m.value for m in history if m.step > 0),
        }
    if not data:
        print("No matching runs found. Run run_all.sh first.")
        return

    print("model     precision      n  images/s (min-max)      speedup  VRAM MB  accuracy (sd)")
    for model in sorted({m for m, _ in data}):
        base = data.get((model, "fp32"), {})
        for precision in PRECISIONS:
            by_seed = data.get((model, precision))
            if not by_seed:
                continue
            rows = list(by_seed.values())
            speeds = [r["speed"] for r in rows]
            accs = [r["test_accuracy"] for r in rows]
            sd = statistics.stdev(accs) if len(accs) > 1 else 0.0
            fp32_speed = statistics.mean(r["speed"] for r in base.values()) if base else 0
            speedup = f"{statistics.mean(speeds) / fp32_speed:.2f}x" if fp32_speed else "-"
            print(
                f"{model:<9} {precision:<13} {len(rows):>2}  {statistics.mean(speeds):>6.0f} "
                f"({min(speeds):.0f}-{max(speeds):.0f})  {speedup:>8}  "
                f"{statistics.mean(r['peak_vram_mb'] for r in rows):>7.0f}  "
                f"{statistics.mean(accs):.4f} ({sd:.4f})"
            )
            diffs = {
                s: (r["test_accuracy"] - base[s]["test_accuracy"]) * 100
                for s, r in by_seed.items()
                if s in base
            }
            if precision != "fp32" and diffs:
                text = " ".join(f"s{s}:{d:+.2f}" for s, d in sorted(diffs.items()))
                extra = f"  diverged runs: {sum(r['diverged'] for r in rows):.0f}"
                if "loss_scale" in rows[0]:
                    extra += f"  final loss scale: {[int(r['loss_scale']) for r in rows]}"
                print(f"          vs fp32 (pp): {text}{extra}")


if __name__ == "__main__":
    main()
