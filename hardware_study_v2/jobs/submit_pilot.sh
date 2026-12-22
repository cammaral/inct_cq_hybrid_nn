#!/bin/bash

set -euo pipefail

cd /home/camaral/inct_cq_hybrid_nn

JOB="$PWD/hardware_study_v2/jobs/worker.pbs"
LOG="$PWD/hardware_study_v2/logs"

for ARCH in q4_l1 q8_l6; do

    echo "===== INFERENCE: $ARCH ====="

    qsub \
        -N "inf_${ARCH}" \
        -o "$LOG/inference_${ARCH}.log" \
        -v "MODE=inference,ARCH=$ARCH" \
        "$JOB"

    echo "===== PERIODIC SMOKE: $ARCH ====="

    TEST_ID=$(qsub \
        -N "test_${ARCH}" \
        -o "$LOG/test_${ARCH}.log" \
        -v "MODE=periodic_smoke,ARCH=$ARCH" \
        "$JOB")

    echo "Smoke test job: $TEST_ID"

    for PERIOD in 0 10 50 100 250 500; do

        qsub \
            -N "p_${ARCH}_${PERIOD}" \
            -W "depend=afterok:$TEST_ID" \
            -o "$LOG/pilot_${ARCH}_${PERIOD}.log" \
            -v "MODE=periodic,ARCH=$ARCH,PERIOD=$PERIOD,SLOT=pilot" \
            "$JOB"

    done

done
