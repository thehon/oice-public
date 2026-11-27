#!/usr/bin/env bash
# s30 boss pick (9.3w spec, pre-registered): s30b-warm-distil-h32e8o-100m-d8-s75 @99614720.
# 1. Second question: the distilled policy at argmax against s23-s77 with the 8.10e search
#    (3,4,16, P 4, L 1, T 4), 200 games per order, seed 1. Same harness as 8.10e/ship.
#    W lower bound above 0.50 in both orders = the policy has absorbed the search.
# 2. BlackMamba once, 30 games per arm, seed 1, sampled sidecar, search and no search, pinned
#    exactly as 9.4c/search (our process cores 0-1, the game JVM cores 2-3, T = 2).
set -u
cd "$(dirname "$0")/../../.."
CK=eval/bridge_checkpoints
D=$CK/s30b-warm-distil-h32e8o-100m-d8-s75/0000000099614720.bin
DG=$CK/s30b-s75-argmax/0000000099614720.bin
S=$CK/s23-gen2-d8-s77/0000000299892736.bin
OUT=eval/research/s30-boss
PY=.venv/bin/python
export PYTHONPATH=$PWD
SEARCH="--search 3,4,16 --honest 4 --search-threads 4 --search-lead 1"
cell() { name=$1; shift; echo "== $name $(date -u +%FT%TZ)"; $PY tools/eval_bridge.py --seed 1 --checkpoint-dir $OUT/ck/$name "$@" 2>&1 | grep -v "^warning" | tail -3; }
[ -n "${SKIP_P1:-}" ] || cell h2h-distil-p1 --weights $DG --opponent-weights $S --opponent-search 3,4,16 --honest 4 --search-threads 4 --search-lead 1 --games 200
cell h2h-distil-p2 --weights $S $SEARCH --opponent-weights $DG --games 200
pin_java() {
  while kill -0 "$1" 2>/dev/null; do
    for pid in $(pgrep -f "FightingICE.jar" ); do
      p=$pid; while [ "$p" -gt 1 ]; do
        if [ "$p" = "$1" ]; then taskset -a -p -c 2,3 "$pid" >/dev/null 2>&1; break; fi
        p=$(ps -o ppid= -p "$p" | tr -d ' '); [ -n "$p" ] || break
      done
    done
    sleep 2
  done
}
bm() {
  name=$1; shift
  echo "== bm-$name $(date -u +%FT%TZ)"
  taskset -c 0,1 $PY tools/eval_bridge.py --opponents BlackMamba --games 30 --seed 1 \
    --weights $D --checkpoint-dir $OUT/bm/$name "$@" > $OUT/bm-$name.log 2>&1 &
  bp=$!; pin_java $bp & wp=$!
  wait $bp; echo "exit $?"; wait $wp
  grep "EVAL BRIDGE" $OUT/bm-$name.log
}
bm search --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1
bm greedy
echo "== done $(date -u +%FT%TZ)"
