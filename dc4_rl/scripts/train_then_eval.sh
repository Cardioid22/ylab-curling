#!/bin/bash
# Train a PPO run, then run the fixed final evaluation of its final.pt (seed 7).
#
#   scripts/train_then_eval.sh <name> <workers> "<eval opponents, comma separated>" [train_ppo.py args ...]
#
# Run from dc4_rl/. Per-end evaluation: 1000 ends against each opponent. Games: 200 against the
# heuristic, the first 20 saved as viewer logs. Everything goes to runs/eval/, the log to
# runs/ppo/<name>.log (when started as: nohup scripts/train_then_eval.sh ... > runs/ppo/<name>.log 2>&1 &).
set -eu
name=$1; workers=$2; opps=$3; shift 3
PY=${PY:-python}
echo "== train $name ($(date -Is))"
$PY scripts/train_ppo.py --name "$name" --workers "$workers" "$@"
model="ppo:runs/ppo/$name/final.pt"
IFS=',' read -ra list <<< "$opps"
for b in "${list[@]}"; do
  echo "== eval $name vs $b ($(date -Is))"
  $PY scripts/evaluate.py --a "$model" --b "$b" --ends 1000 --seed 7 --workers "$workers"
done
echo "== games $name vs heuristic ($(date -Is))"
$PY scripts/evaluate.py --a "$model" --b heuristic --games 200 --seed 7 --logs 20 --workers "$workers"
echo "== done ($(date -Is))"
