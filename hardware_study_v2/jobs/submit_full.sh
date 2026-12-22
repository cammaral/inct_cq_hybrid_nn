#!/bin/bash

set -euo pipefail

cd /home/camaral/inct_cq_hybrid_nn

JOB="$PWD/hardware_study_v2/jobs/worker.pbs"
LOG="$PWD/hardware_study_v2/logs"

for ARCH in q4_l1 q8_l6; do

    for PERIOD in 0 10 50 100 250 500; do

        for SLOT in 0 1; do

            qsub \
                -N "f_${ARCH}_${PERIOD}_${SLOT}" \
                -o "$LOG/full_${ARCH}_${PERIOD}_${SLOT}.log" \
                -v "MODE=periodic,ARCH=$ARCH,PERIOD=$PERIOD,SLOT=$SLOT" \
                "$JOB"

        done

    done

done
