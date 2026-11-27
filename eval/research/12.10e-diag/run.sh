#!/usr/bin/env bash
# 12.10e-diag (reviewer, pre-registered 2026-11-03 in ARCHITECTURE_IMPLEMENTATION 12.10d, before 12.10d
# existed). The pick + shipped search with arm B's members (self:2, EXP1:1, s40a2:1) in posterior mode
# log: decisions are the fixed-mix search's, the posterior is only measured. 20 games each against
# EXP2 and the pick + search (lockstep, seed 8), ERHEA_PI and Thunder2021 (input-synced, seed 8).
# Deviation, recorded in the ticket before launch: eval_bridge writes only the --weights side's rows,
# so the arm is P1 in all 20 lockstep games rather than 10 per order. VM, one cell per tree.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
STEP=0000000099614720
PICK=$CK/s39d-gen2-d14-s77/0000000299892736.bin
EXP1=$CK/s34a2-exp-shipsearch-s95/$STEP.bin
S40A2=$CK/s40a2-exp-picksearch-frompick-s99/$STEP.bin
EXP2=$CK/s40b2-exp-picksearch-fromexp1-s99/$STEP.bin
OUT=$ROOT/eval/research/12.10e-diag
CELLS=${CELLS:?set CELLS to a scratch directory}
PY=.venv/bin/python
B="self:2,$EXP1:1,$S40A2:1"
ARM=(--weights "$PICK" --search 3,4,16 --search-opponent-models "$B" --search-opponent-posterior log)
mkdir -p "$OUT/ck" "$CELLS"
tree() {  # fresh hardlinked copy; log/ (fixture lock, replays) and ERHEA_PI's state are per tree
  t=$CELLS/$1; rm -rf "${t:?}"; cp -al "$ROOT" "$t"
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/third_party/FightingICE7.1/data/aiData/ERHEA_PI"
}
cell() {  # cell name port args...
  name=$1; port=$2; shift 2; tree "$name"
  ( cd "$CELLS/$name" && echo "== $name start $(date -u +%FT%TZ) port $port" \
    && PYTHONPATH=$PWD $PY tools/eval_bridge.py --games 20 --seed 8 --port $port \
         --checkpoint-dir "$OUT/ck/$name" "$@" > "$OUT/ck/$name.log" 2>&1; echo "exit $? $name"
    echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
}
cell exp2 33300 "${ARM[@]}" --honest 4 --search-threads 4 --search-lead 1 --opponent-weights "$EXP2"
cell pick 33302 "${ARM[@]}" --honest 4 --search-threads 4 --search-lead 1 \
  --opponent-weights "$PICK" --opponent-search 3,4,16
cell ERHEA_PI 33304 --opponents ERHEA_PI "${ARM[@]}" --honest 4 --search-threads 2 --search-lead 1
cell Thunder2021 33306 --opponents Thunder2021 "${ARM[@]}" --honest 4 --search-threads 2 --search-lead 1
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
