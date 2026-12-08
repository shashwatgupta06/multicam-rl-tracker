#!/usr/bin/env bash
# RL study: train every arm on the dev scenes (006, 007, 012; all frames) and score it on val (020, 021, 022).
# Needs the cached frames from tools/sqid_frames.py in runs/frames/sqid/. One run per arm (seed 0).
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
TRAIN=runs/frames/sqid/Warehouse_006.pkl,runs/frames/sqid/Warehouse_007.pkl,runs/frames/sqid/Warehouse_012.pkl
EVAL=runs/frames/sqid/Warehouse_020.pkl,runs/frames/sqid/Warehouse_021.pkl,runs/frames/sqid/Warehouse_022.pkl
O=runs/rlstudy/main
mkdir -p logs
"$PY" tools/rl_study.py imitation --train $TRAIN --eval $EVAL --out $O/imitation > logs/rlstudy_imitation.log 2>&1
for A in hand dagger r1 r2 r3 r4 r5; do
  OMP_NUM_THREADS=2 "$PY" tools/rl_study.py $A --train $TRAIN --eval $EVAL --out $O/$A > logs/rlstudy_$A.log 2>&1 &
done
wait
for A in hand imitation dagger r1 r2 r3 r4 r5; do
  for S in 020 021 022; do
    tools/score.sh runs/gt/w${S}_gt.txt $O/$A/Warehouse_$S.txt runs/gt/w${S}_scene.json runs/scorer_check/rl_${A}_$S > /dev/null
  done
  echo "$A done"
done
