#!/usr/bin/env bash
# 12.11 screen (reviewer, pre-registered 2026-11-03 in ARCHITECTURE_IMPLEMENTATION 12.11): the defender
# s41a (pool + EXP2) and its matched control s41c, each with the shipped search, against the pick +
# search rerun in the same batch (ref). One box, one batch, 16 cells, two physical cores each.
#   Against EXP2: lockstep, 200 per order, seed 10 (EXP2 is P1 in p1, P2 in p2; rows from P1's side).
#   Bots: ERHEA_PI and Thunder2021, 100 each, seed 11, input-synced (11.4 harness).
#   Head to head: candidate + search against the pick + search, lockstep, 200 per order, seed 10
#   (the candidate is P1 in p1, P2 in p2).
# Screen 4 (plain panel v4) is read from the run branches, not run here.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
STEP=0000000099614720
PICK=$CK/s39d-gen2-d14-s77/0000000299892736.bin
EXP2=$CK/s40b2-exp-picksearch-fromexp1-s99/$STEP.bin
S41A=$CK/s41a-def-exp2-d14-s101/$STEP.bin
S41C=$CK/s41c-ctl-d14-s101/$STEP.bin
OUT=$ROOT/eval/research/12.11
SEED=10
PY=.venv/bin/python
for f in "$PICK" "$EXP2" "$S41A" "$S41C"; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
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
W=${W:-2}    # physical cores per lockstep cell against EXP2 (one side searches)
WH=${WH:-8}  # per head-to-head cell (both sides search: 12.10c ran ~4 games/10 min on 2 and relaunched on 8)
need=$((6 * W + 4 * WH + 12))
[ ${#CORES[@]} -ge $((next + need)) ] || { echo "need CORE0 + $need physical cores"; exit 1; }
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
h2h() {  # h2h name args...   (lockstep; W physical cores, WH for head to head)
  name=$1; shift; tree "$name"
  w=$W; case $name in h2h*) w=$WH;; esac
  cpus=$(IFS=,; echo "${CORES[*]:$next:$w}"); port=$((32000 + next)); next=$((next+w))
  ( cd /root/cells/$name && echo "== $name start $(date -u +%FT%TZ) cpus $cpus port $port" \
    && PYTHONPATH=$PWD taskset -c $cpus $PY tools/eval_bridge.py --seed $SEED --games 200 --port $port \
         --honest 4 --search-threads 4 --search-lead 1 --checkpoint-dir "$OUT/ck/$name" "$@" \
         > "$OUT/ck/$name.log" 2>&1; echo "exit $? $name"; echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
}
bot() {  # bot name opp weights [search...]  (11.4 harness: ours on one physical core, JVM on another)
  name=$1; opp=$2; w=$3; shift 3; id=$name-$opp; tree "$id"
  ours=${CORES[$next]}; jvm=${CORES[$((next+1))]}; port=$((32000 + next)); next=$((next+2))
  ( cd /root/cells/$id || exit 1
    echo "== $id start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port"
    PYTHONPATH=$PWD taskset -c $ours $PY tools/eval_bridge.py --opponents $opp --games 100 --seed 11 \
      --port $port --weights "$w" "$@" \
      --checkpoint-dir "$OUT/ck/$name" > "$OUT/ck/$id.log" 2>&1 &
    bp=$!; pin_java $bp $jvm & wait $bp; echo "exit $? $id"; wait
    echo "== $id end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
}

S="--search 3,4,16"
SB="--search 3,4,16 --honest 4 --search-threads 2 --search-lead 1"
for M in ref s41a s41c; do
  case $M in ref) W8=$PICK;; s41a) W8=$S41A;; s41c) W8=$S41C;; esac
  h2h "$M-p1" --weights "$EXP2" --opponent-weights "$W8" --opponent-search 3,4,16
  h2h "$M-p2" --weights "$W8" $S --opponent-weights "$EXP2"
  for opp in ERHEA_PI Thunder2021; do bot "b$M" "$opp" "$W8" $SB; done
  [ "$M" = ref ] && continue
  h2h "h2h$M-p1" --weights "$W8" $S --opponent-weights "$PICK" --opponent-search 3,4,16
  h2h "h2h$M-p2" --weights "$PICK" $S --opponent-weights "$W8" --opponent-search 3,4,16
done
echo "launched through physical core $next"
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
