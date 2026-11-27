#!/usr/bin/env bash
# 8.10e review: the deploy test at search lead L = 1. Lockstep (input sync),
# T = 4, 200 games per order against greedy, then MCTS non-inferiority.
set -u
cd "$(dirname "$0")/../../../.."
CK=eval/bridge_checkpoints
S=$CK/s19-pfsp300m-d8-s76/0000000299892736.bin
G=$CK/s19-s76-argmax/0000000299892736.bin
OUT=eval/research/8.10e/deploy
PY=.venv/bin/python
export PYTHONPATH=$PWD
SEARCH="--search 3,4,16 --honest 4 --search-threads 4 --search-lead 1"
cell() { name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; $PY tools/eval_bridge.py --seed 1 --checkpoint-dir $OUT/ck/$name "$@" 2>&1 | grep -v "^warning" | tail -3; }
cell h2h-search-p1 --weights $S $SEARCH --opponent-weights $G --games 200
cell h2h-search-p2 --weights $G --opponent-weights $S --opponent-search 3,4,16 --honest 4 --search-threads 4 --search-lead 1 --games 200
cell search-vs-MctsAi23i --weights $S $SEARCH --opponents MctsAi23i --games 50
cell search-vs-MctsAiZoning --weights $S $SEARCH --opponents MctsAiZoning --games 50
echo "== done $(date -u +%FT%TZ)"
