#!/usr/bin/env bash
# 2 models x 4 precisions x 3 seeds = 24 runs, about 12 min on the RTX 5060 Ti.
#
# Sequential on purpose: parallel runs would share the GPU and spoil the speed numbers. The order of
# the precisions rotates with the seed. Before each run it waits until nobody (Ollama) uses the GPU.
#
# After running, analyze with:
#   uv run --no-sync python experiments/02-mixed-precision/analyze.py

set -euo pipefail

cd "$(dirname "$0")/../.."

if [[ -f .env ]]; then
    set -a
    # shellcheck source=/dev/null
    . ./.env
    set +a
fi

wait_for_idle_gpu() {
    local idle=0 waited=0
    while ((idle < 3)); do
        if (($(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits) < 10)); then
            idle=$((idle + 1))
        else
            idle=0
        fi
        sleep 1
        waited=$((waited + 1))
        if ((waited > 600)); then
            echo "GPU still busy after 10 min, giving up" >&2
            exit 1
        fi
    done
}

precisions=(fp32 bf16 fp16 fp16-noscaler)

for model in resnet18 small; do
    for seed in 0 1 2; do
        for i in 0 1 2 3; do
            wait_for_idle_gpu
            uv run --no-sync python experiments/02-mixed-precision/train.py \
                --set model.name="$model" --set seed="$seed" \
                --set precision="${precisions[$(((i + seed) % 4))]}"
        done
    done
done
