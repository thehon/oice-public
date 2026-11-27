#!/usr/bin/env bash
# 11.3 (reviewer, VM): exact-opponent ceiling. The ship with the shipped
# search (3,4,16, honest 4, T4, lead 1), its opponent model either our own
# weights (self, the shipped behaviour) or the true opponent's (exact),
# against the three held-out panel v4 members the ship's greedy panel cells
# rank lowest. Lockstep, both orders, 100 games per cell, seed 1.
set -u
cd "$(dirname "$0")/../../.."
CK=eval/bridge_checkpoints
SHIP=$CK/s23-gen2-d8-s77/0000000299892736.bin
OUT=eval/research/11.3
PY=.venv/bin/python
export PYTHONPATH=$PWD
SA="--honest 4 --search-threads 4 --search-lead 1"
cell() { name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; $PY tools/eval_bridge.py --seed 1 --games 100 --checkpoint-dir $OUT/ck/$name "$@" 2>&1 | grep -v "^warning" | tail -3; }
for opp in s8-mix50-d8-s77 s6-exp-s75-s93 s7-league-d8-s78; do
  O=$CK/$opp/0000000099614720.bin
  cell $opp-self-p1  --weights $SHIP --search 3,4,16 $SA --opponent-weights $O
  cell $opp-exact-p1 --weights $SHIP --search 3,4,16 $SA --search-opponent-model $O --opponent-weights $O
  cell $opp-self-p2  --weights $O --opponent-weights $SHIP --opponent-search 3,4,16 $SA
  cell $opp-exact-p2 --weights $O --opponent-weights $SHIP --opponent-search 3,4,16 $SA --opponent-search-opponent-model $O
done
echo "== done $(date -u +%FT%TZ)"
