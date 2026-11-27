#!/usr/bin/env bash
# 11.4 review: ship (s23-s77 @299892736, sampled) vs ERHEA_PI (fresh) and Thunder2021,
# {search 3,4,16 P4 L1, no search} x 100 games, seed 1, we are P1, input sync on.
# The 9.4d harness: our process on cores 0-1 (search T = 2), the game JVM re-pinned to
# cores 2-3 so ERHEA_PI's clocked planner does not share our cores. Games 1-30 repeat 9.4d.
# Each cell's start/end stamps go to driver.log so replays can be assigned to cells.
set -u
cd "$(dirname "$0")/../../.."
CK=eval/bridge_checkpoints
S=$CK/s23-gen2-d8-s77/0000000299892736.bin
OUT=eval/research/11.4/ck
mkdir -p $OUT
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
  name=$1; opp=$2; shift 2
  echo "== $name $opp start $(date -u +%Y.%m.%d-%H.%M.%S)"
  taskset -c 0,1 .venv/bin/python tools/eval_bridge.py --opponents $opp --games 100 --seed 1 \
    --weights $S --checkpoint-dir $OUT/$name "$@" > $OUT/$name-$opp.log 2>&1 &
  bp=$!; pin_java $bp & wp=$!
  wait $bp; echo "exit $?"; wait $wp
  echo "== $name $opp end $(date -u +%Y.%m.%d-%H.%M.%S)"
  grep "EVAL BRIDGE" $OUT/$name-$opp.log
}
cell nosearch Thunder2021
cell search Thunder2021 --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1
cell nosearch ERHEA_PI
cell search ERHEA_PI --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1
echo "== done $(date -u +%FT%TZ)"
