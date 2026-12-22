#!/bin/bash

set -e

cd "$HOME/inct_cq_hybrid_nn"

mkdir -p logs/loss_ablation_3seeds

for SLOT in 0 1; do

    qsub \
        -N "loss_abl_${SLOT}" \
        -v SLOT="$SLOT" \
        -o "$PWD/logs/loss_ablation_3seeds/worker_${SLOT}.log" \
        jobs/loss_ablation_3seeds.pbs

done
