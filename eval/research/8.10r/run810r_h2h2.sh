#!/usr/bin/env bash
# 8.10r h2h cells rerun after 92b31b8 (per-match search seed). The first pair
# (ck/h2h-search-p1, -p2) replayed one match 100 times.
set -u
cd "$(dirname "$0")/../../.."
until grep -q "^== done" eval/research/8.10r/driver.log; do sleep 60; done
CK=${CK:?checkpoint dir}
S=$CK/s19-pfsp300m-d8-s76/0000000299892736.bin
G=$CK/s19-s76-argmax/0000000299892736.bin
OUT=eval/research/8.10r
PY=.venv/bin/python
export PYTHONPATH=$PWD
cell() { name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; $PY tools/eval_bridge.py --seed 1 --checkpoint-dir $OUT/ck/$name "$@" 2>&1 | grep -v "^warning" | tail -3; }
cell h2h2-search-p1 --weights $S --search 3,4,16 --honest 4 --search-threads 4 --opponent-weights $G --games 100
cell h2h2-search-p2 --weights $G --opponent-weights $S --opponent-search 3,4,16 --honest 4 --search-threads 4 --games 100
echo "== done $(date -u +%FT%TZ)"
