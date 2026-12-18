#!/usr/bin/env python3
"""Analyze reproducibility experiment results from MLflow.

This script:
1. Fetches all runs tagged with '01-reproducibility'
2. Groups by seed and deterministic mode
3. Checks if deterministic runs are bit-identical (same model hash)
4. Measures variance in non-deterministic runs
5. Generates a summary and comparison plot

Usage:
    uv run python experiments/01-reproducibility/analyze.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import mlflow
import pandas as pd

# Add src to path for ailab imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from ailab import viz
from ailab.tracking import tracking_uri


def fetch_runs() -> pd.DataFrame:
    """Fetch all reproducibility runs from MLflow."""
    mlflow.set_tracking_uri(tracking_uri())

    runs = mlflow.search_runs(
        experiment_names=["ai-lab"],
        filter_string="tags.lab_experiment LIKE '01-reproducibility%'",
        max_results=100,
    )

    if runs.empty:
        return runs

    # Select and rename relevant columns
    cols = {
        "params.seed": "seed",
        "params.deterministic": "deterministic",
        "params.model_hash": "model_hash",
        "metrics.test_accuracy": "test_acc",
        "metrics.test_loss": "test_loss",
        "metrics.training_time_sec": "time_sec",
        "start_time": "start_time",
    }

    df = runs[[c for c in cols if c in runs.columns]].copy()
    df.columns = [cols[c] for c in df.columns]

    # Convert types
    df["seed"] = df["seed"].astype(int)
    df["deterministic"] = df["deterministic"] == "True"

    # Sort by start time to identify first vs repeat runs
    df = df.sort_values("start_time").reset_index(drop=True)

    return df


def analyze_deterministic(df: pd.DataFrame) -> dict:
    """Analyze deterministic runs: check if hashes match for same seed."""
    det_df = df[df["deterministic"]].copy()

    if det_df.empty:
        return {"empty": True}

    results = {}
    for seed in sorted(det_df["seed"].unique()):
        seed_runs = det_df[det_df["seed"] == seed].sort_values("start_time")
        hashes = seed_runs["model_hash"].tolist()
        accs = seed_runs["test_acc"].tolist()

        results[seed] = {
            "hashes": hashes,
            "hash_match": len(set(hashes)) == 1,
            "accuracies": accs,
            "acc_diff": max(accs) - min(accs) if len(accs) > 1 else 0,
        }

    return results


def analyze_nondeterministic(df: pd.DataFrame) -> dict:
    """Analyze non-deterministic runs: measure variance for same seed."""
    nondet_df = df[~df["deterministic"]].copy()

    if nondet_df.empty:
        return {"empty": True}

    results = {}
    for seed in sorted(nondet_df["seed"].unique()):
        seed_runs = nondet_df[nondet_df["seed"] == seed].sort_values("start_time")
        hashes = seed_runs["model_hash"].tolist()
        accs = seed_runs["test_acc"].tolist()

        results[seed] = {
            "hashes": hashes,
            "unique_hashes": len(set(hashes)),
            "accuracies": accs,
            "acc_mean": sum(accs) / len(accs) if accs else 0,
            "acc_diff": max(accs) - min(accs) if len(accs) > 1 else 0,
        }

    return results


def print_report(df: pd.DataFrame, det_results: dict, nondet_results: dict) -> None:
    """Print a formatted analysis report."""
    print("=" * 70)
    print("REPRODUCIBILITY EXPERIMENT ANALYSIS")
    print("=" * 70)
    print()

    # Summary stats
    det_df = df[df["deterministic"]]
    nondet_df = df[~df["deterministic"]]

    print(f"Total runs: {len(df)}")
    print(f"  Deterministic: {len(det_df)}")
    print(f"  Non-deterministic: {len(nondet_df)}")
    print()

    # Deterministic results
    print("-" * 70)
    print("DETERMINISTIC MODE (should be bit-identical)")
    print("-" * 70)

    if det_results.get("empty"):
        print("  No deterministic runs found.")
    else:
        print(
            f"{'Seed':>6} | {'Run 1 acc':>10} | {'Run 2 acc':>10} | {'Δ acc':>10} "
            f"| {'Hash match':>10}"
        )
        print("-" * 60)

        all_match = True
        for seed, r in sorted(det_results.items()):
            accs = r["accuracies"]
            acc1 = f"{accs[0]:.4f}" if len(accs) > 0 else "N/A"
            acc2 = f"{accs[1]:.4f}" if len(accs) > 1 else "N/A"
            diff = f"{r['acc_diff']:.6f}"
            match = "✓ YES" if r["hash_match"] else "✗ NO"
            if not r["hash_match"]:
                all_match = False
            print(f"{seed:>6} | {acc1:>10} | {acc2:>10} | {diff:>10} | {match:>10}")

        print()
        print(f"  All hashes identical: {'✓ YES' if all_match else '✗ NO'}")

    print()

    # Non-deterministic results
    print("-" * 70)
    print("NON-DETERMINISTIC MODE (expect variance)")
    print("-" * 70)

    if nondet_results.get("empty"):
        print("  No non-deterministic runs found.")
    else:
        print(
            f"{'Seed':>6} | {'Run 1 acc':>10} | {'Run 2 acc':>10} | {'Δ acc':>10} "
            f"| {'Unique hashes':>14}"
        )
        print("-" * 65)

        diffs = []
        for seed, r in sorted(nondet_results.items()):
            accs = r["accuracies"]
            acc1 = f"{accs[0]:.4f}" if len(accs) > 0 else "N/A"
            acc2 = f"{accs[1]:.4f}" if len(accs) > 1 else "N/A"
            diff = r["acc_diff"]
            diffs.append(diff)
            print(f"{seed:>6} | {acc1:>10} | {acc2:>10} | {diff:>10.6f} | {r['unique_hashes']:>14}")

        print()
        mean_diff = sum(diffs) / len(diffs) if diffs else 0
        print(f"  Mean |Δacc|: {mean_diff:.6f}")

    print()

    # Timing comparison
    print("-" * 70)
    print("PERFORMANCE COMPARISON")
    print("-" * 70)

    if "time_sec" in df.columns and df["time_sec"].notna().any():
        det_time = det_df["time_sec"].mean() if not det_df.empty else 0
        nondet_time = nondet_df["time_sec"].mean() if not nondet_df.empty else 0

        if det_time > 0 and nondet_time > 0:
            overhead = (det_time - nondet_time) / nondet_time * 100
            print(f"  Deterministic mean time: {det_time:.2f}s")
            print(f"  Non-deterministic mean time: {nondet_time:.2f}s")
            print(f"  Deterministic overhead: {overhead:+.1f}%")
        else:
            print("  Insufficient timing data.")
    else:
        print("  No timing data available.")

    print()
    print("=" * 70)


def save_plot(df: pd.DataFrame, output_path: Path) -> None:
    """Generate and save a comparison plot."""
    det_std = df[df["deterministic"]]["test_acc"].std()
    nondet_std = df[~df["deterministic"]]["test_acc"].std()

    fig = viz.metrics_bar(
        {
            "Deterministic\n(should be 0)": det_std,
            "Non-deterministic": nondet_std,
        },
        title="Accuracy Standard Deviation by Mode",
        ylabel="Std of test_accuracy",
        color="steelblue",
    )

    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"Saved plot: {output_path}")


def main():
    print(f"Fetching runs from {tracking_uri()}...")
    df = fetch_runs()

    if df.empty:
        print("No runs found. Run the experiment first:")
        print("  ./experiments/01-reproducibility/run_all.sh")
        sys.exit(1)

    det_results = analyze_deterministic(df)
    nondet_results = analyze_nondeterministic(df)

    print_report(df, det_results, nondet_results)

    # Save plot
    output_dir = Path(__file__).parent
    save_plot(df, output_dir / "variance_comparison.png")

    # Save raw data
    csv_path = output_dir / "results.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved data: {csv_path}")


if __name__ == "__main__":
    main()
