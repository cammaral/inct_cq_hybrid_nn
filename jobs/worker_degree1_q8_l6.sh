#!/bin/bash

set -eo pipefail

cd /home/camaral/inct_cq_hybrid_nn

source /home/camaral/miniforge3/etc/profile.d/conda.sh
conda activate mpc

SLOT="$1"

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=""

LOG="jobs/logs/degree1_q8_l6_slot${SLOT}_${PBS_JOBID}.log"

{
    echo "Host: $(hostname)"
    echo "Slot: $SLOT"
    echo "Started: $(date)"
    echo "Python: $(which python)"
    echo "Git: $(git rev-parse HEAD)"
    echo ""

    python -u jobs/run_degree1_q8_l6.py \
        --slot "$SLOT"

    echo ""
    echo "Finished: $(date)"

} 2>&1 | tee "$LOG"

