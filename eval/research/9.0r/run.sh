#!/usr/bin/env bash
# 9.0r: s19-pfsp300m-d8-s76 with search against greedy s23-s77, lockstep, 200 games per order,
# seed 1, T = 4, L = 1. Same harness as 8.10e's ship test (eval/research/8.10e/ship/run.sh).
set -u
cd "$(dirname "$0")/../../.."
CK=eval/bridge_checkpoints
S=$CK/s19-pfsp300m-d8-s76/0000000299892736.bin
G=$CK/s23-s77-argmax/0000000299892736.bin
OUT=eval/research/9.0r
PY=.venv/bin/python
export PYTHONPATH=$PWD
SEARCH="--search 3,4,16 --honest 4 --search-threads 4 --search-lead 1"
cell() { name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; $PY tools/eval_bridge.py --seed 1 --checkpoint-dir $OUT/ck/$name "$@" 2>&1 | grep -v "^warning" | tail -3; }
cell s19search-p1 --weights $S $SEARCH --opponent-weights $G --games 200
cell s19search-p2 --weights $G --opponent-weights $S --opponent-search 3,4,16 --honest 4 --search-threads 4 --search-lead 1 --games 200
echo "== done $(date -u +%FT%TZ)"
