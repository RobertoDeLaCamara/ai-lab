#!/usr/bin/env bash
# Exercise 4: does cuDNN autotuning explain why deterministic mode was faster?
#
# 2x2 design (deterministic x cudnn_benchmark) x 5 seeds = 20 runs. The variants are interleaved
# and their order rotates with the seed, so slow drifts of the machine do not favour any variant.
#
# After running, analyze with:
#   uv run --no-sync python experiments/01-reproducibility/analyze_benchmark.py

set -euo pipefail

cd "$(dirname "$0")/../.."

if [[ -f .env ]]; then
    set -a
    # shellcheck source=/dev/null
    . ./.env
    set +a
fi

variants=("true false" "false true" "false false" "true true")

for seed in 0 1 2 3 4; do
    for i in 0 1 2 3; do
        read -r deterministic benchmark <<< "${variants[$(((i + seed) % 4))]}"
        echo "[$((seed * 4 + i + 1))/20] seed=$seed deterministic=$deterministic benchmark=$benchmark"
        uv run --no-sync python experiments/01-reproducibility/train.py \
            --set seed="$seed" \
            --set deterministic="$deterministic" \
            --set cudnn_benchmark="$benchmark"
    done
done
