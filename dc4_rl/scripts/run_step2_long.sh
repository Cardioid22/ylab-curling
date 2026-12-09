#!/bin/bash
# Step 2 continued (2026-12-09): run A (from scratch) for 1200 more iterations from its 300-iteration weights,
# same settings, to see where the current action representation levels off. Uses the whole machine.
# Run from dc4_rl/:  nohup scripts/run_step2_long.sh > runs/last_shot/ls_A_long.log 2>&1 &
set -eu
PY=${PY:-python}
$PY scripts/train_last_shot.py --name ls_A_long --init runs/last_shot/ls_A_scratch/final.pt --start-iter 300 \
  --pool runs/pool/last_shot_train.npz --eval runs/analysis/last_shot/v3_vs_heuristic --iters 1200 --batch 4096 \
  --minibatch 1024 --eval-every 20 --eval-samples 32 --threads 124 --torch-threads 16 --decode-workers 120
