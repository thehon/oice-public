#!/usr/bin/env bash
# 8.10c review: 8.10r's two head-to-head orders after the catch-up lookup
# fix (honest_rebuild keyed records by the view's frame label; the real
# game's label is one frame ahead of the simulator's, so every lookup
# missed). Then one re-recorded game for make diag-810c-parity.
set -u
cd "$(dirname "$0")/../../../.."
CK=eval/bridge_checkpoints
S=$CK/s19-pfsp300m-d8-s76/0000000299892736.bin
G=$CK/s19-s76-argmax/0000000299892736.bin
OUT=eval/research/8.10c/rerun
PY=.venv/bin/python
export PYTHONPATH=$PWD
cell() { name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; $PY tools/eval_bridge.py --seed 1 --checkpoint-dir $OUT/ck/$name "$@" 2>&1 | grep -v "^warning" | tail -3; }
cell h2h-search-p1 --weights $S --search 3,4,16 --honest 4 --search-threads 4 --opponent-weights $G --games 100
cell h2h-search-p2 --weights $G --opponent-weights $S --opponent-search 3,4,16 --honest 4 --search-threads 4 --games 100
echo "== record gate-fixed $(date -u +%FT%TZ)"
$PY tools/bridge_record.py --out eval/research/8.10c/gate-fixed --seat 0 --seeds 1 2>&1 | tail -2
echo "== done $(date -u +%FT%TZ)"
