#!/bin/bash

echo "===== EXECUTOR LOSS WEIGHTS ====="
cat regime_study/run_loss_weights.py

echo "===== EXECUTOR REGIMES ====="
cat regime_study/run_regimes.py

echo "===== TREINAMENTO ====="
cat regime_study/mpc/train.py

echo "===== CONFIG MLP ====="
cat configs/loss_weights/w1/R1/mlp.yaml

echo "===== CONFIG QPINN ====="
cat configs/loss_weights/w1/R1/qpinn.yaml

echo "===== CONFIG R2 ====="
cat configs/regimes/R2/qpinn.yaml

echo "===== CONFIG R3 ====="
cat configs/regimes/R3/qpinn.yaml

echo "===== CONFIG R4 ====="
cat configs/regimes/R4/qpinn.yaml

echo "===== SCRIPTS PBS ====="
find . -type f \( -name "*.pbs" -o -name "*.sh" \) \
    | grep -Ei 'regime|loss_weight|worker'

echo "===== CONFIG SALVA ====="
cat results/benchmark_loss_weights/w1/R1/qpinn/seed_1924/config.yaml

echo "===== METRICAS SALVAS ====="
cat results/benchmark_loss_weights/w1/R1/qpinn/seed_1924/metrics.json

echo "===== JOBS ====="
qstat -n -u "$USER"

