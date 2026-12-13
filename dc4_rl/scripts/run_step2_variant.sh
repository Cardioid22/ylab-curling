#!/bin/bash
# Step 2b companions (2026-12): run on the other lab machines in parallel with ls_S_stone (bear).
#   A_anneal : grid hits,  learning rate decayed to 0     (jaguar)  is A's plateau caused by too-large late updates?
#   S_anneal : stone hits, learning rate decayed to 0     (lion)    does the action effect survive the lr schedule?
#   S_seed1  : stone hits, constant lr, another seed      (tiger)   seed spread of S
# Same pool, evaluation, PPO settings and budget (1500 iterations) as A / S; one point changed each.
# Run from dc4_rl/:  nohup scripts/run_step2_variant.sh <variant> > runs/last_shot/ls_<variant>.log 2>&1 &
set -eu
PY=${PY:-python}
V=$1
N=$(nproc)
COMMON="--pool runs/pool/last_shot_train.npz --eval runs/analysis/last_shot/v3_vs_heuristic --iters 1500 --batch 4096
  --minibatch 1024 --eval-every 20 --eval-samples 32 --threads $((N - 4)) --torch-threads 16 --decode-workers $((N - 8))"
case "$V" in
  A_anneal) $PY scripts/train_last_shot.py --name ls_A_anneal --actions grid --anneal-lr $COMMON ;;
  S_anneal) $PY scripts/train_last_shot.py --name ls_S_anneal --actions stone --anneal-lr $COMMON ;;
  S_seed1)  $PY scripts/train_last_shot.py --name ls_S_seed1 --actions stone --seed 1 $COMMON ;;
  *) echo "unknown variant $V"; exit 1 ;;
esac
