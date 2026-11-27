#!/usr/bin/env bash
# 12.10c (reviewer, pre-registered 2026-11-02 in ARCHITECTURE_IMPLEMENTATION 12.10): the 12.10b
# population opponent model against EXP2, the bots and today's pick + search, one box, one batch.
#   self - the shipped search (no flag; bit-identical to self:1)
#   A    - --search-opponent-models self:1,EXP1:1
#   B    - --search-opponent-models self:2,EXP1:1,s40a2:1
# EXP2 is never a member. Against EXP2: lockstep, 200 per order, seed 4. Bots: ERHEA_PI and
# Thunder2021, 100 each, seed 6. Head to head: A and B against the pick + search (self), lockstep,
# 200 per order, seed 4. 16 cells, two physical cores each: needs 32 physical cores. The head-to-head
# cells (both sides search) ran at ~4 games per 10 min on two cores; they were relaunched from zero
# with ONLY=h2h W=8 CORE0=32 on the same box (lockstep: the core count does not change the games).
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
STEP=0000000099614720
SHIP=$CK/s23-gen2-d8-s77/0000000299892736.bin
EXP1=$CK/s34a2-exp-shipsearch-s95/$STEP.bin
PICK=$CK/s39d-gen2-d14-s77/0000000299892736.bin
OUT=$ROOT/eval/research/12.10c
SEED=4
EXP2=$CK/s40b2-exp-picksearch-fromexp1-s99/$STEP.bin
S40A2=$CK/s40a2-exp-picksearch-frompick-s99/$STEP.bin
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
ONLY=${ONLY:-all}  # h2h: only the four head-to-head cells, W physical cores each (relaunch, 2026-11-03)
W=${W:-2}
need=32; [ "$ONLY" = h2h ] && need=$((4 * W))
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
h2h() {  # h2h name args...   (lockstep, 2 physical cores)
  name=$1; shift; tree "$name"
  w=2; [ "$ONLY" = h2h ] && w=$W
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
    PYTHONPATH=$PWD taskset -c $ours $PY tools/eval_bridge.py --opponents $opp --games 100 --seed 6 \
      --port $port --weights "$w" "$@" \
      --checkpoint-dir "$OUT/ck/$name" > "$OUT/ck/$id.log" 2>&1 &
    bp=$!; pin_java $bp $jvm & wait $bp; echo "exit $? $id"; wait
    echo "== $id end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
}

S="--search 3,4,16"
SB="--search 3,4,16 --honest 4 --search-threads 2 --search-lead 1"
A="self:1,$EXP1:1"
B="self:2,$EXP1:1,$S40A2:1"
for M in self A B; do
  # oa/ob, not a/b: h2h sets a and b (its cores) as globals.
  case $M in self) oa=(); ob=();;
             A) oa=(--opponent-search-opponent-models "$A"); ob=(--search-opponent-models "$A");;
             B) oa=(--opponent-search-opponent-models "$B"); ob=(--search-opponent-models "$B");; esac
  # Against EXP2: EXP2 is P1 in p1 and P2 in p2; the pick searches. Rows are from P1's side.
  if [ "$ONLY" != h2h ]; then
  h2h "$M-p1" --weights "$EXP2" --opponent-weights "$PICK" --opponent-search 3,4,16 "${oa[@]}"
  h2h "$M-p2" --weights "$PICK" $S "${ob[@]}" --opponent-weights "$EXP2"
  for opp in ERHEA_PI Thunder2021; do bot "b$M" "$opp" "$PICK" $SB "${ob[@]}"; done
  fi
  [ "$M" = self ] && continue
  # Head to head: the arm is P1 in p1 and P2 in p2; the other side is the pick + search (self).
  h2h "h2h$M-p1" --weights "$PICK" $S "${ob[@]}" --opponent-weights "$PICK" --opponent-search 3,4,16
  h2h "h2h$M-p2" --weights "$PICK" $S --opponent-weights "$PICK" --opponent-search 3,4,16 "${oa[@]}"
done
echo "launched through physical core $next"
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
