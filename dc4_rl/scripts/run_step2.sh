#!/bin/bash
# Step 2 (2026-12-09): last-shot-only PPO, three runs that differ in one point each.
#   A: from scratch                      (can the network / action representation learn the last shot?)
#   B: initialised from bear_v3          (can extra last-shot training fix v3's last shot?)
#   C: from scratch, small initial std   (is the exploration noise of the aim too large for precise shots?)
# Run from dc4_rl/:  nohup scripts/run_step2.sh > runs/last_shot/step2.log 2>&1 &
set -eu
PY=${PY:-python}
mkdir -p runs/pool runs/last_shot
POOL=runs/pool/last_shot_train.npz
if [ ! -f "$POOL" ]; then
  echo "== pool ($(date -Is))"
  $PY scripts/make_last_shot_pool.py --ends 20000 --seed 100 --workers 120 --out "$POOL" --pairs \
    "ppo:runs/ppo/bear_v3/final.pt:sample|heuristic;heuristic|heuristic;ppo:runs/ppo/bear_v1/final.pt:sample|ppo:runs/ppo/bear_v2/final.pt:sample;ppo:runs/ppo/bear_v3/final.pt:sample|ppo:runs/ppo/bear_v3/final.pt:sample"
fi
COMMON="--pool $POOL --eval runs/analysis/last_shot/v3_vs_heuristic --iters 300 --batch 4096 --minibatch 1024 --eval-every 20 --eval-samples 32 --threads 40 --torch-threads 4"
echo "== train A, B, C ($(date -Is))"
$PY scripts/train_last_shot.py --name ls_A_scratch $COMMON > runs/last_shot/ls_A_scratch.log 2>&1 &
$PY scripts/train_last_shot.py --name ls_B_init_v3 --init runs/ppo/bear_v3/final.pt $COMMON > runs/last_shot/ls_B_init_v3.log 2>&1 &
$PY scripts/train_last_shot.py --name ls_C_small_std --init-log-std -1.6 $COMMON > runs/last_shot/ls_C_small_std.log 2>&1 &
wait
echo "== done ($(date -Is))"
