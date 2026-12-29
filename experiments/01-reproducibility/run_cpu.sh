#!/usr/bin/env bash
# Exercise 3: is the CPU more deterministic than the GPU?
#
#   Modes:   seeds 0-4, deterministic true/false, 4 threads, 3 epochs (10 runs)
#   Threads: seed 0, deterministic, 1/2/4/8 threads x 2 repeats, 1 epoch (8 runs)
#
# Runs go in parallel (JOBS, default 4), so ignore their timings.
#
# After running, analyze with:
#   uv run --no-sync python experiments/01-reproducibility/analyze_cpu.py

set -euo pipefail

cd "$(dirname "$0")/../.."

if [[ -f .env ]]; then
    set -a
    # shellcheck source=/dev/null
    . ./.env
    set +a
fi

{
    for seed in 0 1 2 3 4; do
        echo "$seed true 4 3"
        echo "$seed false 4 3"
    done
    for threads in 1 2 4 8; do
        echo "0 true $threads 1"
        echo "0 true $threads 1"
    done
} | xargs -P "${JOBS:-4}" -L 1 bash -c '
    uv run --no-sync python experiments/01-reproducibility/train.py \
        --set exercise=3 --set device=cpu --set seed="$0" --set deterministic="$1" \
        --set num_threads="$2" --set train.epochs="$3"'
