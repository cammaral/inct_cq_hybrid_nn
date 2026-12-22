#!/bin/bash

set -e

cd "$HOME/inct_cq_hybrid_nn"

source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda activate mpc

for FAMILY in mlp mapc qpinn; do
    for SLOT in 0 1; do

        NAME="w02_${FAMILY}${SLOT}"

        ACTIVE=$(qstat -u "$USER")

        if printf '%s\n' "$ACTIVE" | awk -v name="$NAME" '$4 == name {found=1} END {exit !found}'; then
            echo "SKIP | $NAME | Already submitted"
            continue
        fi

        PENDING=$(python regime_study/run_final_w02.py --family "$FAMILY" --slot "$SLOT" --pending)

        if [ "$PENDING" -eq 0 ]; then
            echo "SKIP | $NAME | Completed"
            continue
        fi

        STAMP=$(date +%Y%m%d_%H%M%S)

        qsub -N "$NAME" \
            -v FAMILY="$FAMILY",SLOT="$SLOT" \
            -o "$PWD/logs/benchmark_regimes_w02/${NAME}_${STAMP}.log" \
            jobs/final_w02.pbs

    done
done

qstat -n -u "$USER"
