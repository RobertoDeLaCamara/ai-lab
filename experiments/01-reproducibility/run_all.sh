#!/usr/bin/env bash
# Run all 20 experiments for the reproducibility study.
#
# Groups:
#   A  (deterministic, first run):  seeds 0-4, deterministic=true
#   A' (deterministic, repeat):     seeds 0-4, deterministic=true
#   B  (non-deterministic, first):  seeds 0-4, deterministic=false
#   B' (non-deterministic, repeat): seeds 0-4, deterministic=false
#
# Extra arguments go to every train.py call, e.g. exercise 1:
#   ./experiments/01-reproducibility/run_all.sh --set mixed_precision=true
#
# After running, analyze with:
#   uv run python experiments/01-reproducibility/analyze.py

set -euo pipefail

cd "$(dirname "$0")/../.."

# Load environment (MLflow URI, S3 keys)
if [[ -f .env ]]; then
    set -a
    # shellcheck source=/dev/null
    . ./.env
    set +a
fi

echo "=== Reproducibility Experiment ==="
echo "Running 20 experiments: 2 modes × 5 seeds × 2 repetitions"
echo "MLflow: ${MLFLOW_TRACKING_URI:-local ./mlruns}"
echo ""

total=20
current=0

for deterministic in true false; do
    mode_name=$( [[ $deterministic == true ]] && echo "deterministic" || echo "non-deterministic" )

    for repeat in 1 2; do
        for seed in 0 1 2 3 4; do
            current=$((current + 1))
            echo "[$current/$total] seed=$seed, $mode_name, run $repeat"

            uv run --no-sync python experiments/01-reproducibility/train.py \
                --set seed="$seed" \
                --set deterministic="$deterministic" \
                "$@"

            echo ""
        done
    done
done

echo "=== All runs complete ==="
echo "Analyze with: uv run python experiments/01-reproducibility/analyze.py"
