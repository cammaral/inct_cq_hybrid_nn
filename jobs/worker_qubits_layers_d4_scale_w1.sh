#!/bin/bash

set -euo pipefail

slot=${1:?Missing worker slot}

if [[ "$slot" != "0" && "$slot" != "1" ]]; then
    echo "Invalid worker slot: $slot"
    exit 1
fi

PYTHON_BIN="$HOME/miniforge3/envs/mpc/bin/python"

RUNNER="qubits_layers_d4_scale_w1/run.py"

CONFIG_ROOT="configs/qubits_layers_d4_scale_w1"

RESULT_ROOT="results/benchmark_qubits_layers_d4_scale_w1"

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1

seeds_text=$("$PYTHON_BIN" -c '
import yaml
print(*yaml.safe_load(
    open("config_qpinn_scale_noinf.yaml")
)["seeds"])
')

read -ra seeds <<< "$seeds_text"

for q in 4 8 12; do

    for l in 1 6 12; do

        tag="q${q}_l${l}"

        config="$CONFIG_ROOT/${tag}.yaml"

        root="$RESULT_ROOT/${tag}/qpinn_mapc/degree_4"

        expected_params=$((3297 + 2*q*l + 4))

        for i in "${!seeds[@]}"; do

            owner=$((i % 2))

            [[ "$owner" == "$slot" ]] || continue

            seed="${seeds[$i]}"

            run_dir="$root/seed_$seed"

            # Check completed training

            if [[ -s "$run_dir/metrics.json" &&
                  -s "$run_dir/history.csv" &&
                  -s "$run_dir/prediction.npz" &&
                  -s "$run_dir/checkpoint.pt" &&
                  -s "$run_dir/config.yaml" ]]; then

                if "$PYTHON_BIN" - \
                    "$run_dir" \
                    "$expected_params" \
                    "$config" <<'PY'
import sys
import json
import math
import yaml
from pathlib import Path

root = Path(sys.argv[1])
expected = int(sys.argv[2])
target = yaml.safe_load(
    Path(sys.argv[3]).read_text()
)

try:

    m = json.loads(
        (root/'metrics.json').read_text()
    )

    saved = yaml.safe_load(
        (root/'config.yaml').read_text()
    )

    model = saved['model']

    assert m['params'] == expected
    assert math.isfinite(m['rmse'])

    assert model['degree'] == 4
    assert model['trainable_obs_scale']
    assert model['lambda_inf'] == 0

    for key in ('model', 'problem', 'training', 'data'):
        assert saved[key] == target[key]

except Exception:

    sys.exit(1)

sys.exit(0)
PY
                then

                    echo "SKIP $tag seed=$seed"
                    continue

                fi

            fi

            # Preserve incomplete or invalid training

            if [[ -d "$run_dir" ]]; then

                mkdir -p "$root/_incomplete"

                mv "$run_dir" \
                    "$(mktemp -d "$root/_incomplete/seed_${seed}.XXXXXX")/run"

            fi

            echo "======================================"
            echo "START $tag seed=$seed"
            echo "Expected parameters: $expected_params"
            echo "Worker: $slot"
            echo "Host: $(hostname)"
            echo "Date: $(date)"
            echo "======================================"

            "$PYTHON_BIN" "$RUNNER" \
                --config "$config" \
                --degree 4 \
                --seed "$seed" \
                --device cpu \
                --no-summary

            # Verify parameter count

            "$PYTHON_BIN" - \
                "$run_dir/metrics.json" \
                "$expected_params" <<'PY'
import sys
import json
import math

m = json.load(open(sys.argv[1]))
expected = int(sys.argv[2])

assert m['params'] == expected, (
    f'Expected {expected} parameters, '
    f'found {m["params"]}'
)

assert math.isfinite(m['rmse'])

print(
    f'Validated: params={m["params"]}, '
    f'RMSE={m["rmse"]:.6e}'
)
PY

            echo "DONE $tag seed=$seed $(date)"

        done

    done

done

