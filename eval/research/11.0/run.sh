#!/usr/bin/env bash
# 11.0 (reviewer, VM): does the shipped search close the s32 hole?
# Ship s23-gen2-d8-s77 (sampled sidecar) with and without the shipped search
# (3,4,16, honest 4, T4, lead 1) against s32-exp-ship-s94, lockstep, both
# orders, 200 games per cell, seed 1. Same harness as 9.0r.
set -u
cd "$(dirname "$0")/../../.."
CK=eval/bridge_checkpoints
SHIP=$CK/s23-gen2-d8-s77/0000000299892736.bin
S32=$CK/s32-exp-ship-s94/0000000099614720.bin
OUT=eval/research/11.0
PY=.venv/bin/python
export PYTHONPATH=$PWD
SA="--honest 4 --search-threads 4 --search-lead 1"
cell() { name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; $PY tools/eval_bridge.py --seed 1 --checkpoint-dir $OUT/ck/$name "$@" 2>&1 | grep -v "^warning" | tail -3; }
cell search-p1 --weights $SHIP --search 3,4,16 $SA --opponent-weights $S32 --games 200
cell search-p2 --weights $S32 --opponent-weights $SHIP --opponent-search 3,4,16 $SA --games 200
cell greedy-p1 --weights $SHIP --opponent-weights $S32 --games 200
cell greedy-p2 --weights $S32 --opponent-weights $SHIP --games 200
echo "== done $(date -u +%FT%TZ)"
