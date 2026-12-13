#!/bin/bash
# Step 2b (2026-12): stone-relative hits ("which stone to hit") vs the grid hits of run A.
# Same pool, evaluation, PPO settings and budget as A (to 1500 iterations); only the action set differs.
# Run from dc4_rl/:  nohup scripts/run_step2_stone.sh > runs/last_shot/ls_S_stone.log 2>&1 &
set -eu
PY=${PY:-python}
$PY scripts/train_last_shot.py --name ls_S_stone --actions stone \
  --pool runs/pool/last_shot_train.npz --eval runs/analysis/last_shot/v3_vs_heuristic --iters 1500 --batch 4096 \
  --minibatch 1024 --eval-every 20 --eval-samples 32 --threads 124 --torch-threads 16 --decode-workers 120
