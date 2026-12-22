#!/bin/bash

cd /home/camaral/inct_cq_hybrid_nn

echo "===== JOBS ATIVOS ====="
qstat -n -u "$USER"

echo "===== LOGS ATUAIS ====="

shopt -s nullglob

while read -r job; do
    id=${job%%.*}

    for f in hardware_study_v2/logs/noisy_*_"$id".*.log; do
        echo "========== $f =========="
        tail -n 15 "$f"
    done

done < hardware_study_v2/jobs/noisy_current_ids.txt

echo "===== CONCLUIDOS ====="

find results/hardware_study_v2/noisy_training \
    -name complete.json 2>/dev/null

n=$(find results/hardware_study_v2/noisy_training \
    -name complete.json 2>/dev/null | wc -l)

echo "$n/7 concluidos"
