#!/usr/bin/env bash
# Exercise 5: does transforms.Normalize explain the accuracy gap with 00-hello-lab?
#
# Seeds 0-4 plus 42 (the 00-hello-lab seed), with and without Normalize, deterministic mode.
# Runs go in parallel (JOBS, default 4): this only compares accuracy, so ignore their timings.
#
# After running, analyze with:
#   uv run --no-sync python experiments/01-reproducibility/analyze_normalize.py

set -euo pipefail

cd "$(dirname "$0")/../.."

if [[ -f .env ]]; then
    set -a
    # shellcheck source=/dev/null
    . ./.env
    set +a
fi

for seed in 0 1 2 3 4 42; do
    for normalize in true false; do
        echo "$seed $normalize"
    done
done | xargs -P "${JOBS:-4}" -L 1 bash -c '
    uv run --no-sync python experiments/01-reproducibility/train.py \
        --set exercise=5 --set seed="$0" --set data.normalize="$1"'
