#!/usr/bin/env bash
# Experiment 8.10r (pre-registered in ARCHITECTURE_IMPLEMENTATION.md). Real game
# through the bridge. Lockstep cells first, real-time cell last (needs a quiet VM).
set -u
cd "$(dirname "$0")/../../.."
CK=${CK:?checkpoint dir}
S=$CK/s19-pfsp300m-d8-s76/0000000299892736.bin
G=$CK/s19-s76-argmax/0000000299892736.bin
OUT=eval/research/8.10r
PY=.venv/bin/python
export PYTHONPATH=$PWD
SRCH="--search 3,4,16 --honest 4"
cell() { name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; $PY tools/eval_bridge.py --seed 1 --checkpoint-dir $OUT/ck/$name "$@" 2>&1 | grep -v "^warning" | tail -3; }
cell h2h-search-p1  --weights $S $SRCH --search-threads 4 --opponent-weights $G --games 100
cell h2h-search-p2  --weights $G --opponent-weights $S --opponent-search 3,4,16 --honest 4 --search-threads 4 --games 100
cell mcts-search    --weights $S $SRCH --search-threads 4 --opponents MctsAi23i,MctsAiZoning --games 50
cell mcts-greedy    --weights $G --opponents MctsAi23i,MctsAiZoning --games 50
for t in 1 2 4; do
  cell rt-T$t --no-input-sync --weights $S $SRCH --search-threads $t --opponents MctsAi23i --games 10
done
echo "== done $(date -u +%FT%TZ)"
