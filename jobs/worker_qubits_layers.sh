#!/bin/bash
set -euo pipefail

cd "$1"

PYTHON_BIN=$2
slot=$3

shift 3

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1

seeds_text=$("$PYTHON_BIN" -c '
import yaml
print(*yaml.safe_load(
    open("config_qpinn_noinf.yaml")
)["seeds"])
')

read -ra seeds <<< "$seeds_text"

index=0

for tag in "$@"; do

    config="configs/qubits_layers/${tag}.yaml"
    output="results/benchmark_qubits_layers/${tag}"

    for seed in "${seeds[@]}"; do

        owner=$((index % 3))
        index=$((index + 1))

        [[ "$owner" == "$slot" ]] || continue

        run_dir="$output/qpinn_mapc/degree_3/seed_$seed"

        # Skip completed runs
        if [[ -s "$run_dir/metrics.json" &&
              -s "$run_dir/history.csv" &&
              -s "$run_dir/prediction.npz" &&
              -s "$run_dir/checkpoint.pt" ]]; then

            echo "SKIP $tag seed=$seed (completed)"
            continue

        fi

        # Preserve interrupted runs
        if [[ -d "$run_dir" ]]; then

            archive="$output/qpinn_mapc/degree_3/_incomplete"

            mkdir -p "$archive"

            mv "$run_dir" \
                "$(mktemp -d "$archive/seed_${seed}.XXXXXX")/run"

        fi

        echo "START $tag seed=$seed host=$(hostname) date=$(date)"

        "$PYTHON_BIN" run.py \
            --config "$config" \
            --degree 3 \
            --device cpu \
            --seed "$seed" \
            --no-summary

        echo "DONE $tag seed=$seed date=$(date)"

    done

done
