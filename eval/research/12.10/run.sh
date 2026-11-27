#!/usr/bin/env bash
# 12.10a (reviewer): does the search's model of the opponent matter against EXP2? The 12.7 pick with
# the shipped search (3,4,16, honest 4, lead 1) against EXP2 (s40b2, plain), lockstep (timing-free),
# 200 per order, seed 3 (fresh: 12.9 used 1 and 2), three opponent models in the same batch:
#   self  - the shipped search (the pick models EXP2 as itself)
#   exact - --search-opponent-model EXP2 (the ceiling: not allowed against BlackMamba)
#   exp1  - --search-opponent-model EXP1 (a different exploiter: does an outside model transfer?)
# Bot diagnostics: pick+search self vs exp1 model against ERHEA_PI and Thunder2021, 100 each, seed 5.
# One rented box, every cell at once, each on its own tree, port and two physical cores.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
STEP=0000000099614720
SHIP=$CK/s23-gen2-d8-s77/0000000299892736.bin
EXP1=$CK/s34a2-exp-shipsearch-s95/$STEP.bin
PICK=$CK/s39d-gen2-d14-s77/0000000299892736.bin
OUT=$ROOT/eval/research/12.10
SEED=3
EXP2=$CK/s40b2-exp-picksearch-fromexp1-s99/$STEP.bin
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
ONLY=${ONLY:-all}  # p2: only the three p2 cells (rerun of 2026-11-02 after the a/b clobber), 6 cores
need=20; [ "$ONLY" = p2 ] && need=6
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
  a=${CORES[$next]}; b=${CORES[$((next+1))]}; port=$((32000 + next)); next=$((next+2))
  ( cd /root/cells/$name && echo "== $name start $(date -u +%FT%TZ) cpus $a,$b port $port" \
    && PYTHONPATH=$PWD taskset -c $a,$b $PY tools/eval_bridge.py --seed $SEED --games 200 --port $port \
         --honest 4 --search-threads 4 --search-lead 1 --checkpoint-dir "$OUT/ck/$name" "$@" \
         > "$OUT/ck/$name.log" 2>&1; echo "exit $? $name"; echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
}
bot() {  # bot name opp weights [search...]  (11.4 harness: ours on one physical core, JVM on another)
  name=$1; opp=$2; w=$3; shift 3; id=$name-$opp; tree "$id"
  ours=${CORES[$next]}; jvm=${CORES[$((next+1))]}; port=$((32000 + next)); next=$((next+2))
  ( cd /root/cells/$id || exit 1
    echo "== $id start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port"
    PYTHONPATH=$PWD taskset -c $ours $PY tools/eval_bridge.py --opponents $opp --games 100 --seed 5 \
      --port $port --weights "$w" "$@" \
      --checkpoint-dir "$OUT/ck/$name" > "$OUT/ck/$id.log" 2>&1 &
    bp=$!; pin_java $bp $jvm & wait $bp; echo "exit $? $id"; wait
    echo "== $id end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
}

S="--search 3,4,16"
SB="--search 3,4,16 --honest 4 --search-threads 2 --search-lead 1"
for M in self exact exp1; do
  case $M in self) oa=(); ob=();; exact) oa=(--opponent-search-opponent-model "$EXP2"); ob=(--search-opponent-model "$EXP2");;
             exp1) oa=(--opponent-search-opponent-model "$EXP1"); ob=(--search-opponent-model "$EXP1");; esac
  # oa/ob, not a/b: h2h sets a and b (its cores) as globals.
  # EXP2 is P1 in p1 and P2 in p2; the pick searches. Rows are from P1's side.
  [ "$ONLY" = p2 ] || h2h "$M-p1" --weights "$EXP2" --opponent-weights "$PICK" --opponent-search 3,4,16 "${oa[@]}"
  h2h "$M-p2" --weights "$PICK" $S "${ob[@]}" --opponent-weights "$EXP2"
done
for opp in ERHEA_PI Thunder2021; do
  [ "$ONLY" = p2 ] && break
  bot bself "$opp" "$PICK" $SB; bot bexp1 "$opp" "$PICK" $SB --search-opponent-model "$EXP1"
done
echo "launched through physical core $next"
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
