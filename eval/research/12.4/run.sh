#!/usr/bin/env bash
# 12.4 screens 1-3 (reviewer), every cell at once on one rented box, each in its own hardlinked
# tree, port and physical cores (as eval/research/11.7/box.sh and 12.3/run.sh).
#   Screen 1: defender+search vs EXP1 plain, lockstep, 200 per order, seed 1 (control reported).
#   Screen 2: defender+search vs ship+search, lockstep, 200 per order, seed 1 (control reported).
#   Screen 3: defender+search, control+search and the ship's search vs ERHEA_PI and Thunder2021,
#             100 games each, seed 1, the 11.4 harness (ours on one physical core at T2, the game
#             JVM re-pinned to another), all in this batch.
# Search everywhere is the shipped config: 3,4,16, honest 4, lead 1 (T4 lockstep, T2 bot cells).
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
STEP=0000000099614720
SHIP=$CK/s23-gen2-d8-s77/0000000299892736.bin
EXP1=$CK/s34a2-exp-shipsearch-s95/$STEP.bin
DEF=$CK/s35-def-exp1-d8-s75/$STEP.bin
CTL=$CK/s35c-ctl-d8-s75/$STEP.bin
OUT=$ROOT/eval/research/12.4
PY=.venv/bin/python
mkdir -p "$OUT/ck" /root/cells
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
echo "physical cores: ${#CORES[@]}"
[ ${#CORES[@]} -ge 30 ] || { echo "need 30 physical cores"; exit 1; }
next=0
tree() {  # fresh hardlinked copy; log/ (fixture lock, replays) and ERHEA_PI's state are per tree
  t=/root/cells/$1; rm -rf "${t:?}"; cp -al "$ROOT" "$t"
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/third_party/FightingICE7.1/data/aiData/ERHEA_PI"
}
pin_java() {  # pin_java bridge_pid cpus
  while kill -0 "$1" 2>/dev/null; do
    for pid in $(pgrep -f "[F]ightingICE.jar"); do
      p=$pid; while [ "$p" -gt 1 ]; do
        if [ "$p" = "$1" ]; then taskset -a -p -c "$2" "$pid" >/dev/null 2>&1; break; fi
        p=$(ps -o ppid= -p "$p" | tr -d ' '); [ -n "$p" ] || break
      done
    done
    sleep 2
  done
}
h2h() {  # h2h name args...   (lockstep, 2 physical cores)
  name=$1; shift; tree "$name"
  a=${CORES[$next]}; b=${CORES[$((next+1))]}; port=$((32000 + next)); next=$((next+2))
  ( cd /root/cells/$name && echo "== $name start $(date -u +%FT%TZ) cpus $a,$b port $port" \
    && PYTHONPATH=$PWD taskset -c $a,$b $PY tools/eval_bridge.py --seed 1 --games 200 --port $port \
         --honest 4 --search-threads 4 --search-lead 1 --checkpoint-dir "$OUT/ck/$name" "$@" \
         > "$OUT/ck/$name.log" 2>&1; echo "exit $? $name"; echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
}
bot() {  # bot name opp weights   (11.4 harness: ours on one physical core, JVM on another)
  name=$1; opp=$2; w=$3; id=$name-$opp; tree "$id"
  ours=${CORES[$next]}; jvm=${CORES[$((next+1))]}; port=$((32000 + next)); next=$((next+2))
  ( cd /root/cells/$id || exit 1
    echo "== $id start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port"
    PYTHONPATH=$PWD taskset -c $ours $PY tools/eval_bridge.py --opponents $opp --games 100 --seed 1 \
      --port $port --weights "$w" --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1 \
      --checkpoint-dir "$OUT/ck/$name" > "$OUT/ck/$id.log" 2>&1 &
    bp=$!; pin_java $bp $jvm & wait $bp; echo "exit $? $id"; wait
    echo "== $id end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
}
S="--search 3,4,16"
# Screen 1 (and control): the searcher is P1 in p1 and P2 in p2; EXP1 plays plain.
for who in def ctl; do w=$DEF; [ $who = ctl ] && w=$CTL
  h2h "$who-exp1-p1" --weights "$w" $S --opponent-weights "$EXP1"
  h2h "$who-exp1-p2" --weights "$EXP1" --opponent-weights "$w" --opponent-search 3,4,16
done
# Screen 2 (and control): both sides search.
for who in def ctl; do w=$DEF; [ $who = ctl ] && w=$CTL
  h2h "$who-ship-p1" --weights "$w" $S --opponent-weights "$SHIP" --opponent-search 3,4,16
  h2h "$who-ship-p2" --weights "$SHIP" $S --opponent-weights "$w" --opponent-search 3,4,16
done
# Screen 3: the ship's search rerun in this batch, beside the defender and the control.
for opp in ERHEA_PI Thunder2021; do
  bot ship "$opp" "$SHIP"; bot def "$opp" "$DEF"; bot ctl "$opp" "$CTL"
done
echo "launched on $next physical cores"
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
