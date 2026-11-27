#!/usr/bin/env bash
# 12.9 (reviewer): the s40 exploiters (plain) against the 12.7 pick + shipped search, lockstep
# (timing-free), 200 per order. MODE=screen (seed 1, both arms, plus diagnostics vs the pick plain and
# vs ship+search) or MODE=confirm ARM=<run id> (seed 2, 200 new games per order vs pick+search only).
# One rented box, every cell at once, each on its own tree, port and two physical cores.
# Search everywhere is the shipped config: 3,4,16, honest 4, lead 1 (T4 lockstep, T2 bot cells).
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
STEP=0000000099614720
SHIP=$CK/s23-gen2-d8-s77/0000000299892736.bin
EXP1=$CK/s34a2-exp-shipsearch-s95/$STEP.bin
PICK=$CK/s39d-gen2-d14-s77/0000000299892736.bin
OUT=$ROOT/eval/research/12.9
MODE=${MODE:-screen}; SEED=1; [ "$MODE" = confirm ] && SEED=2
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
next=${CORE0:-0}
[ ${#CORES[@]} -ge $((next + 8)) ] || { echo "need CORE0 + 8 physical cores"; exit 1; }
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
    && PYTHONPATH=$PWD taskset -c $a,$b $PY tools/eval_bridge.py --seed $SEED --games 200 --port $port \
         --honest 4 --search-threads 4 --search-lead 1 --checkpoint-dir "$OUT/ck/$name" "$@" \
         > "$OUT/ck/$name.log" 2>&1; echo "exit $? $name"; echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
}
if [ "$MODE" = confirm ]; then
  A=${ARM:?ARM=<run id>}; w=$CK/$A/$STEP.bin
  h2h "confirm-$A-p1" --weights "$w" --opponent-weights "$PICK" --opponent-search 3,4,16
  h2h "confirm-$A-p2" --weights "$PICK" --search 3,4,16 --opponent-weights "$w"
  # 12.8's proxy check on the same fresh games: ship+search against the confirmed arm.
  h2h "confirm-$A-ship-p1" --weights "$w" --opponent-weights "$SHIP" --opponent-search 3,4,16
  h2h "confirm-$A-ship-p2" --weights "$SHIP" --search 3,4,16 --opponent-weights "$w"
else
  for A in s40a2-exp-picksearch-frompick-s99 s40b2-exp-picksearch-fromexp1-s99; do w=$CK/$A/$STEP.bin
    # Screen: the exploiter is P1 in p1 and P2 in p2; the pick searches.
    h2h "$A-p1" --weights "$w" --opponent-weights "$PICK" --opponent-search 3,4,16
    h2h "$A-p2" --weights "$PICK" --search 3,4,16 --opponent-weights "$w"
    # Diagnostics: vs the pick plain, and vs ship+search.
    h2h "$A-pickplain-p1" --weights "$w" --opponent-weights "$PICK"
    h2h "$A-pickplain-p2" --weights "$PICK" --opponent-weights "$w"
    h2h "$A-ship-p1" --weights "$w" --opponent-weights "$SHIP" --opponent-search 3,4,16
    h2h "$A-ship-p2" --weights "$SHIP" --search 3,4,16 --opponent-weights "$w"
  done
fi
echo "launched through physical core $next"
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
