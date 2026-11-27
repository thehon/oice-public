#!/usr/bin/env bash
# 16.0b guard-wrapper screen driver (runner prepares, reviewer measures), frozen in
# the ticket. Ship s41c@99614720. Arms: G0 (the ship, mismatch log only), G1 and G2
# at margin M in {0, 40}. Written before any game; nothing here has been run on a box.
#   PHASE=sim       simulator, plain and searched (3,4,16 / honest 4 / threads 2 / lead 1),
#                   5 arms x the 8 s43 finals x both seats, 100 games per cell, seed 160.
#   PHASE=bridge    Java bridge, input-synced, searched only, p1: 5 arms against
#                   Thunder2021 and ERHEA_PI, 100 games, seed 160, one batch on one box.
#   PHASE=scripted  engine/build/guard_scripted: poke spam, throw spam, jump-in sweep and
#                   the poke -> DFB string against each wrapper (no games, no rule).
# DRY=1 lists the cells. EPISODES, FAMS and MODES shrink a run for a smoke test and
# are never set for the real one (the scorer reports a shrunk run as PARTIAL).
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
PY=.venv/bin/python
PHASE=${PHASE:?PHASE=sim, bridge or scripted}
OUT=${EVAL_OUT:-$ROOT/eval/research/16.0b/$PHASE}
DRY=${DRY:-0}
SEED=160
EPISODES=${EPISODES:-100}
MODES=${MODES:-"plain search"}
PORT0=${PORT0:-22000}
SHIP=$CK/s41c-ctl-d14-s101/0000000099614720.bin
FAMS=${FAMS:-"s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118"}
# name|wrapper|margin
ARMS=("G0|G0|0" "G1M0|G1|0" "G1M40|G1|40" "G2M0|G2|0" "G2M40|G2|40")
SEARCH="--search 3,4,16"
if [ "$DRY" != 1 ] && [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then
  echo "refusing: $OUT already has output"; exit 1
fi
queue=()
wflags() {  # wflags wrapper margin -> flags (no margin for G0)
  if [ "$1" = G0 ]; then echo "--guard-wrapper G0"; else echo "--guard-wrapper $1 --guard-range-margin $2"; fi
}
if [ "$PHASE" = scripted ]; then
  if [ "$DRY" = 1 ]; then echo "engine/build/guard_scripted > $OUT/scripted.json"; exit 0; fi
  make -C engine build/guard_scripted >/dev/null || exit 1
  mkdir -p "$OUT"
  engine/build/guard_scripted third_party/FightingICE7.1/data/characters > "$OUT/scripted.json"
  echo "wrote $OUT/scripted.json"; exit $?
elif [ "$PHASE" = sim ]; then
  for mode in $MODES; do
    for arm in "${ARMS[@]}"; do
      IFS='|' read -r name wrapper margin <<< "$arm"
      for run in $FAMS; do
        F=$CK/$run/0000000099614720.bin; fam=${run%%-*}
        for seat in 0 1; do
          x="--weights $SHIP --opponent-weights $F --seat $seat --episodes $EPISODES --seed $SEED $(wflags "$wrapper" "$margin")"
          [ "$mode" = search ] && x="$x $SEARCH --honest 4 --search-threads 2 --search-lead 1"
          queue+=("$name-$mode-$fam-p$((seat + 1))|$x")
        done
      done
    done
  done
elif [ "$PHASE" = bridge ]; then
  T=${T:-2}
  SX="--honest 4 --search-threads $T --search-lead 1"
  C=$(( T > 2 ? T : 2 ))
  for arm in "${ARMS[@]}"; do
    IFS='|' read -r name wrapper margin <<< "$arm"
    for bot in Thunder2021 ERHEA_PI; do
      queue+=("bot|$name-$bot-p1|$((2 * C))|--games $EPISODES --weights $SHIP $SEARCH $SX --opponents $bot $(wflags "$wrapper" "$margin") --guard-log $OUT/guard/$name-$bot-p1.jsonl")
    done
  done
else
  echo "PHASE must be sim, bridge or scripted"; exit 1
fi
if [ "$DRY" = 1 ]; then printf '%s\n' "${queue[@]}"; echo "cells ${#queue[@]}"; exit 0; fi
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
mkdir -p "$OUT/ck" "$OUT/guard"

if [ "$PHASE" = sim ]; then
  SLOTS=${SLOTS:-$(( ${#CORES[@]} / 2 ))}
  echo "physical cores: ${#CORES[@]} slots: $SLOTS cells: ${#queue[@]}"
  $PY -c "import sys; sys.path.insert(0,'tools'); import eval_cell; eval_cell.ensure_binary()"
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

# bridge: each cell in a hardlinked tree without BlackMamba, in waves that fit the
# physical cores (half ours, half the JVM). Input-synced results do not depend on timing.
mkdir -p /root/cells
tree() {
  t=/root/cells/$1; rm -rf "${t:?}"; cp -al "$ROOT" "$t"
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/third_party/FightingICE7.1/data/aiData/ERHEA_PI" \
    "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$t/third_party/FightingICE7.1/data/ai/BlackMamba.jar" "$t/third_party/FightingICE7.1/data/ai/BlackMamba"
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
run_cell() {  # run_cell spec first_core index
  spec=$1; c0=$2; idx=$3
  r=${spec#*|}; name=${r%%|*}; r=${r#*|}; n=${r%%|*}; args=${r#*|}
  port=$((PORT0 + 2 * idx)); half=$((n / 2))
  ours=$(IFS=,; echo "${CORES[*]:$c0:$half}"); jvm=$(IFS=,; echo "${CORES[*]:$((c0 + half)):$half}")
  tree "$name"; rm -f "$OUT/guard/$name.jsonl"
  echo "== $name start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port" >> "$OUT/driver.log"
  ( cd /root/cells/"$name" && PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py --seed "$SEED" \
      --port "$port" --checkpoint-dir "$OUT/ck/$name" $args > "$OUT/ck/$name.log" 2>&1 ) &
  bp=$!; pin_java "$bp" "$jvm" & wait "$bp"; rc=$?; wait
  rm -rf "/root/cells/$name"
  { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
}
c0=0; i=0; wave=1
for spec in "${queue[@]}"; do
  r=${spec#*|}; r=${r#*|}; n=${r%%|*}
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
