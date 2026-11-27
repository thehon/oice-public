#!/usr/bin/env bash
# Control: the same pinning, no search, Thunder2021 only, to separate search from the two-core pin.
# 9.4d review: s23-s77 vs Thunder2021 and ERHEA_PI (fresh), 8.10e search (3,4,16, P 4, L 1) against greedy-sampled,
# 30 games each, seed 1. Our process on cores 0-1 (search T = 2), the game JVM (and so
# BlackMamba) re-pinned to cores 2-3 by a watcher, so search threads do not take the jar's
# think time. Both arms pinned the same way; the 9.4c -616 row was unpinned.
set -u
cd "$(dirname "$0")/../../../.."
CK=eval/bridge_checkpoints
S=$CK/s23-gen2-d8-s77/0000000299892736.bin
OUT=eval/research/9.4d/search
export PYTHONPATH=$PWD
pin_java() {  # re-pin every java descendant of $1 to cores 2-3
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
cell() {
  name=$1; shift
  echo "== $name $(date -u +%FT%TZ)"
  taskset -c 0,1 .venv/bin/python tools/eval_bridge.py --opponents Thunder2021 --games 30 --seed 1 \
    --weights $S --checkpoint-dir $OUT/$name "$@" > $OUT/$name.log 2>&1 &
  bp=$!; pin_java $bp & wp=$!
  wait $bp; echo "exit $?"; wait $wp
  grep "EVAL BRIDGE" $OUT/$name.log
}
cell nosearch

echo "== done $(date -u +%FT%TZ)"
