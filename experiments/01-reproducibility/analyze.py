#!/usr/bin/env python3
"""Analyze reproducibility experiment results from MLflow.

This script:
1. Fetches finished runs tagged with '01-reproducibility%' for the target epoch count
2. Groups by seed and deterministic mode
3. Checks if deterministic runs are bit-identical (same model hash)
4. Measures within-seed variance in non-deterministic runs
5. Generates a summary report, CSV, and comparison plot under outputs/

Usage:
    uv run --no-sync python experiments/01-reproducibility/analyze.py \
        [--epochs 3] [--hash-version 2] [--mixed-precision]

Runs are compared only within one hash version (see HASH_VERSION in train.py): the results in
the README were recorded with version 1, reproduce them with --hash-version 1.
"""

from __future__ import annotations

import argparse
import csv
import statistics
import sys
from pathlib import Path
from typing import Any

import mlflow

from ailab import viz
from ailab.tracking import tracking_uri


def fetch_runs(
    epochs: int = 3, hash_version: str = "2", mixed_precision: bool = False
) -> list[dict[str, Any]]:
    """Fetch finished reproducibility runs from MLflow without requiring pandas."""
    mlflow.set_tracking_uri(tracking_uri())

    runs = mlflow.search_runs(
        experiment_names=["ai-lab"],
        filter_string="tags.lab_experiment LIKE '01-reproducibility%'",
        max_results=200,
        output_format="list",
    )

    records: list[dict[str, Any]] = []
    for run in runs:
        if run.info.status != "FINISHED":
            continue
        params = run.data.params
        metrics = run.data.metrics
        if params.get("train.epochs") != str(epochs):
            continue
        # Runs logged before hash_version existed used version 1 (torch.save bytes)
        if params.get("hash_version", "1") != hash_version:
            continue
        # Runs logged before mixed_precision existed were all float32
        if params.get("mixed_precision", "False") != str(mixed_precision):
            continue
        # Exercise 4 runs set cudnn_benchmark explicitly: see analyze_benchmark.py
        if params.get("cudnn_benchmark", "None") != "None":
            continue
        # Side studies (exercise 5: analyze_normalize.py) label their runs
        if params.get("exercise", "None") != "None":
            continue
        if "seed" not in params or "deterministic" not in params:
            continue
        records.append(
            {
                "run_id": run.info.run_id,
                "seed": int(params["seed"]),
                "deterministic": params["deterministic"] == "True",
                "model_hash": params.get("model_hash", ""),
                "test_acc": metrics.get("test_accuracy"),
                "test_loss": metrics.get("test_loss"),
                "time_sec": metrics.get("training_time_sec"),
                "start_time": run.info.start_time,
            }
        )

    records.sort(key=lambda r: r["start_time"])
    return records


def analyze_mode(records: list[dict[str, Any]], deterministic: bool) -> dict[int, dict[str, Any]]:
    """Group runs by seed for a given mode and compute within-seed differences."""
    subset = [r for r in records if r["deterministic"] is deterministic]
    by_seed: dict[int, list[dict[str, Any]]] = {}
    for row in subset:
        by_seed.setdefault(row["seed"], []).append(row)

    results: dict[int, dict[str, Any]] = {}
    for seed in sorted(by_seed):
        seed_runs = sorted(by_seed[seed], key=lambda r: r["start_time"])
        hashes = [r["model_hash"] for r in seed_runs]
        accs = [r["test_acc"] for r in seed_runs if r["test_acc"] is not None]
        results[seed] = {
            "hashes": hashes,
            "unique_hashes": len(set(hashes)),
            "hash_match": len(hashes) >= 2 and len(set(hashes)) == 1,
            "accuracies": accs,
            "acc_diff": max(accs) - min(accs) if len(accs) > 1 else 0.0,
        }
    return results


def print_report(
    records: list[dict[str, Any]],
    det_results: dict[int, dict[str, Any]],
    nondet_results: dict[int, dict[str, Any]],
) -> None:
    """Print a formatted analysis report."""
    det_rows = [r for r in records if r["deterministic"]]
    nondet_rows = [r for r in records if not r["deterministic"]]

    print("=" * 72)
    print("REPRODUCIBILITY EXPERIMENT ANALYSIS")
    print("=" * 72)
    print(f"Total runs: {len(records)} (det={len(det_rows)}, non-det={len(nondet_rows)})\n")

    print("-" * 72)
    print("DETERMINISTIC MODE (should be bit-identical)")
    print("-" * 72)
    if not det_results:
        print("  No deterministic runs found.")
    else:
        hdr = (
            f"{'Seed':>6} | {'Run 1 acc':>10} | {'Run 2 acc':>10} "
            f"| {'Δ acc':>10} | {'Hash match':>10}"
        )
        print(hdr)
        print("-" * len(hdr))
        all_match = True
        for seed, res in sorted(det_results.items()):
            accs = res["accuracies"]
            acc1 = f"{accs[0]:.4f}" if len(accs) > 0 else "N/A"
            acc2 = f"{accs[1]:.4f}" if len(accs) > 1 else "N/A"
            match = "YES" if res["hash_match"] else "NO"
            if not res["hash_match"]:
                all_match = False
            print(f"{seed:>6} | {acc1:>10} | {acc2:>10} | {res['acc_diff']:>10.6f} | {match:>10}")
        print(f"\n  All hashes identical: {'YES' if all_match else 'NO'}")

    print()
    print("-" * 72)
    print("NON-DETERMINISTIC MODE (expect variance)")
    print("-" * 72)
    if not nondet_results:
        print("  No non-deterministic runs found.")
    else:
        hdr = (
            f"{'Seed':>6} | {'Run 1 acc':>10} | {'Run 2 acc':>10} "
            f"| {'Δ acc':>10} | {'Unique hashes':>14}"
        )
        print(hdr)
        print("-" * len(hdr))
        diffs: list[float] = []
        for seed, res in sorted(nondet_results.items()):
            accs = res["accuracies"]
            acc1 = f"{accs[0]:.4f}" if len(accs) > 0 else "N/A"
            acc2 = f"{accs[1]:.4f}" if len(accs) > 1 else "N/A"
            diffs.append(res["acc_diff"])
            print(
                f"{seed:>6} | {acc1:>10} | {acc2:>10} "
                f"| {res['acc_diff']:>10.6f} | {res['unique_hashes']:>14}"
            )
        mean_diff = statistics.mean(diffs) if diffs else 0.0
        std_diff = statistics.stdev(diffs) if len(diffs) > 1 else 0.0
        print(f"\n  Mean |Δacc|: {mean_diff:.6f} (std: {std_diff:.6f})")

    print()
    print("-" * 72)
    print("PERFORMANCE COMPARISON")
    print("-" * 72)
    det_times = [r["time_sec"] for r in det_rows if r["time_sec"] is not None]
    nondet_times = [r["time_sec"] for r in nondet_rows if r["time_sec"] is not None]
    if det_times and nondet_times:
        det_mean = statistics.mean(det_times)
        nondet_mean = statistics.mean(nondet_times)
        overhead = (det_mean - nondet_mean) / nondet_mean * 100
        print(f"  Deterministic mean time:     {det_mean:.2f}s")
        print(f"  Non-deterministic mean time: {nondet_mean:.2f}s")
        print(f"  Deterministic overhead:      {overhead:+.1f}%")
    else:
        print("  Insufficient timing data.")
    print("=" * 72)


def save_plot(
    det_results: dict[int, dict[str, Any]],
    nondet_results: dict[int, dict[str, Any]],
    output_path: Path,
) -> None:
    """Save bar chart comparing mean within-seed |Δacc| in percentage points."""
    det_pp = (
        statistics.mean(r["acc_diff"] for r in det_results.values()) * 100 if det_results else 0
    )
    nondet_pp = (
        statistics.mean(r["acc_diff"] for r in nondet_results.values()) * 100
        if nondet_results
        else 0
    )

    fig = viz.metrics_bar(
        {
            "Deterministic\n(within-seed)": det_pp,
            "Non-deterministic\n(within-seed)": nondet_pp,
        },
        title="Mean Within-Seed |Δ Test Accuracy| (percentage points)",
        ylabel="Mean |Δ accuracy| (pp)",
        color="steelblue",
    )
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot: {output_path}")


def save_csv(records: list[dict[str, Any]], csv_path: Path) -> None:
    """Write raw run records to CSV."""
    if not records:
        return
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)
    print(f"Saved data: {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze 01-reproducibility MLflow runs")
    parser.add_argument("--epochs", type=int, default=3, help="Filter runs by train.epochs")
    parser.add_argument(
        "--hash-version",
        default="2",
        help="Only compare runs hashed this way (1 = README results, 2 = current train.py)",
    )
    parser.add_argument(
        "--mixed-precision",
        action="store_true",
        help="Analyze the autocast runs instead of the float32 ones",
    )
    args = parser.parse_args()

    print(
        f"Fetching runs (epochs={args.epochs}, hash_version={args.hash_version}, "
        f"mixed_precision={args.mixed_precision}) "
        f"from {tracking_uri()}..."
    )
    records = fetch_runs(
        epochs=args.epochs,
        hash_version=args.hash_version,
        mixed_precision=args.mixed_precision,
    )

    if not records:
        print("No matching runs found. Run the experiment first:")
        print("  ./experiments/01-reproducibility/run_all.sh")
        sys.exit(1)

    det_results = analyze_mode(records, deterministic=True)
    nondet_results = analyze_mode(records, deterministic=False)
    print_report(records, det_results, nondet_results)

    output_dir = Path(__file__).parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    suffix = "_amp" if args.mixed_precision else ""
    save_plot(det_results, nondet_results, output_dir / f"variance_comparison{suffix}.png")
    save_csv(records, output_dir / f"results{suffix}.csv")


if __name__ == "__main__":
    main()
