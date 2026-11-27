#!/usr/bin/env bash
# 16.5 search guard and CRN: the cells of the DRAFT rule in ARCHITECTURE_IMPLEMENTATION.md (16.5), nothing else.
# Every arm plays the ship s41c@99614720 (v3, 42 wide) with the ship's search contract
# --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1. Seed 165 throughout.
#   S  none                       the control
#   C  --search-crn 1             diagnostic only, never selectable
#   G  --search-crn 1 --search-guard 1   the one candidate
#   PHASE=sim     simulator, the 8 s43 finals, both seats, 200 games per cell, S, C and G (rule item 1). The first
#                 DETECT games of every cell run the 16.0a detector (block rate, in-reaction HP, guard share).
#   PHASE=rt      Java, real time (--no-input-sync), p1, 100 games per cell, S and G against Thunder2021 and
#                 ERHEA_PI (items 2 and 3). The four cells run at once, each on its own 8 physical cores (ours 4,
#                 JVM 4), in hardlinked trees without BlackMamba, as 14.7b did. The report JSON (latency) is kept.
#   PHASE=h2h     Java, input-synced, G against S both searched, both orders, 200 games per order (item 4).
# DRY=1 lists the cells. EPISODES, FAMS, MODES, DETECT shrink a run for a smoke test and are never set for the real
# one (score.py reports a shrunk run as PARTIAL and gives no verdict). Refuses an output directory with output.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
PY=.venv/bin/python
PHASE=${PHASE:?PHASE=sim, rt or h2h}
OUT=${EVAL_OUT:-$ROOT/eval/research/16.5/$PHASE}
DRY=${DRY:-0}
SEED=165
EPISODES=${EPISODES:-}
DETECT=${DETECT:-10}
PORT0=${PORT0:-26000}
SHIP=$CK/s41c-ctl-d14-s101/0000000099614720.bin
SX="--honest 4 --search-threads 2 --search-lead 1"
SEARCH="--search 3,4,16"
FAMS=${FAMS:-"s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118"}
MODES=${MODES:-"S C G"}
armflags() { case "$1" in S) echo "";; C) echo "--search-crn 1";; G) echo "--search-crn 1 --search-guard 1";; esac; }
queue=()
if [ "$PHASE" = sim ]; then
  N=${EPISODES:-200}
  for arm in $MODES; do
    for run in $FAMS; do
      fam=${run%%-*}
      for seat in 0 1; do
        queue+=("$arm-$fam-p$((seat + 1))|--weights $SHIP --opponent-weights $CK/$run/0000000099614720.bin --seat $seat --episodes $N --seed $SEED $SEARCH $SX --detector $DETECT $(armflags "$arm")")
      done
    done
  done
  KIND=sim
elif [ "$PHASE" = rt ]; then
  N=${EPISODES:-100}
  for bot in Thunder2021 ERHEA_PI; do
    for arm in S G; do
      queue+=("$arm-$bot|8|--games $N --weights $SHIP $SEARCH $SX --no-input-sync $(armflags "$arm") --opponents $bot")
    done
  done
  KIND=bridge
elif [ "$PHASE" = h2h ]; then
  N=${EPISODES:-200}
  G="--search-crn 1 --search-guard 1"
  queue+=("H2H-p1|4|--games $N --weights $SHIP $SEARCH $SX $G --opponent-weights $SHIP --opponent-search 3,4,16")
  queue+=("H2H-p2|4|--games $N --weights $SHIP $SEARCH $SX --opponent-weights $SHIP --opponent-search 3,4,16 --opponent-search-guard 1 --opponent-search-crn 1")
  KIND=bridge
else
  echo "PHASE must be sim, rt or h2h"; exit 1
fi
if [ "$DRY" = 1 ]; then printf '%s\n' "${queue[@]}"; echo "cells ${#queue[@]} out $OUT"; exit 0; fi
if [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then echo "refusing: $OUT already has output"; exit 1; fi
for spec in "${queue[@]}"; do
  for w in $(grep -o -- '--\(opponent-\)\?weights [^ ]*' <<< "$spec" | awk '{print $2}'); do
    [ -s "$w" ] || { echo "missing $w"; exit 1; }
  done
done
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
echo "physical cores: ${#CORES[@]} cells: ${#queue[@]}"
mkdir -p "$OUT/ck"

if [ "$KIND" = sim ]; then
  SLOTS=${SLOTS:-$(( ${#CORES[@]} / 2 ))}; [ "$SLOTS" -ge 1 ] || SLOTS=1
  $PY -c "import sys; sys.path.insert(0,'tools'); import eval_cell; eval_cell.ensure_binary()" || exit 1
  COUNTER=$OUT/.next; echo 0 > "$COUNTER"
  next_cell() {
    exec 9>"$COUNTER.lock"; flock 9
    n=$(cat "$COUNTER"); echo $((n + 1)) > "$COUNTER"
    flock -u 9; exec 9>&-
    [ "$n" -lt ${#queue[@]} ] && echo "$n"
  }
  worker() {
    slot=$1; cpus=$(IFS=,; echo "${CORES[*]:$((2 * slot)):2}")
    while i=$(next_cell) && [ -n "$i" ]; do
      spec=${queue[$i]}; name=${spec%%|*}; args=${spec#*|}
      dest=$OUT/ck/$name; rm -rf "$dest"
      echo "== $name start $(date -u +%FT%TZ) slot $slot cpus $cpus" >> "$OUT/driver.log"
      ( cd "$ROOT" && taskset -c "$cpus" $PY tools/eval_cell.py --out "$dest" $args > "$OUT/ck/$name.log" 2>&1 )
      rc=$?
      { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
    done
  }
  for ((s = 0; s < SLOTS; s++)); do worker "$s" & done
  wait
  echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  exit 0
fi

# bridge cells. rt: all four at once, each on its own 8 physical cores. h2h: in waves that fit the cores.
mkdir -p "$OUT/reports" /root/cells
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
run_cell() {  # run_cell spec first_core index
  spec=$1; c0=$2; idx=$3
  name=${spec%%|*}; r=${spec#*|}; n=${r%%|*}; args=${r#*|}
  port=$((PORT0 + 2 * idx)); half=$((n / 2))
  ours=$(IFS=,; echo "${CORES[*]:$c0:$half}"); jvm=$(IFS=,; echo "${CORES[*]:$((c0 + half)):$half}")
  t=/root/cells/$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t"
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/eval/reports" "$t/third_party/FightingICE7.1/data/aiData/ERHEA_PI" \
    "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$t/third_party/FightingICE7.1/data/ai/BlackMamba.jar" "$t/third_party/FightingICE7.1/data/ai/BlackMamba"
  echo "== $name start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port" >> "$OUT/driver.log"
  ( cd "$t" && PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py --seed "$SEED" \
      --port "$port" --checkpoint-dir "$OUT/ck/$name" $args > "$OUT/ck/$name.log" 2>&1 ) &
  bp=$!; pin_java "$bp" "$jvm" & wait "$bp"; rc=$?; wait
  k=0; for f in "$t"/eval/reports/*.json; do [ -e "$f" ] || continue; cp "$f" "$OUT/reports/$name.json"; k=$((k + 1)); done
  [ "$k" = 1 ] || { echo "report count $k $name" >> "$OUT/driver.log"; rc=99; }
  rm -rf "$t"
  { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
}
c0=0; i=0; wave=1
for spec in "${queue[@]}"; do
  r=${spec#*|}; n=${r%%|*}
  [ "$n" -le ${#CORES[@]} ] || { echo "cell needs $n cores"; exit 1; }
  if [ $((c0 + n)) -gt ${#CORES[@]} ]; then
    wait; wave=$((wave + 1)); c0=0
    echo "== wave $wave $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  fi
  run_cell "$spec" $c0 $i &
  c0=$((c0 + n)); i=$((i + 1))
done
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
