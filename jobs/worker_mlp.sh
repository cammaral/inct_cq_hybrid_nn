#!/bin/bash

set -euo pipefail

cd "$1"

PYTHON_BIN="$2"
slot="$3"
output="$4"
epochs="$5"

shift 5
seeds=("$@")

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2

echo "Worker $slot | Host: $(hostname) | Start: $(date)"

for ((i=slot; i<${#seeds[@]}; i+=3)); do

    seed="${seeds[$i]}"

    if [[ -f "$output/mlp/seed_$seed/metrics.json" ]]; then
        echo "Seed $seed já concluída"
        continue
    fi

    args=(
        --config config.yaml
        --device cpu
        --seed "$seed"
        --output "$output"
        --no-summary
    )

    [[ -z "$epochs" ]] || args+=(--epochs "$epochs")

    "$PYTHON_BIN" -u run.py "${args[@]}"

done
