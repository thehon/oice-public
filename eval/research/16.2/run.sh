#!/usr/bin/env bash
# 16.2 evaluation driver (runner prepares, reviewer measures). It runs exactly the cells of the frozen rule in
# ARCHITECTURE_IMPLEMENTATION.md "16.2 RULE: FROZEN 2026-11-15" and nothing else. The checkpoints are the final
# scheduled ones (warm 99614720, scratch 299892736): no picking. The search contract is the ship's, unchanged
# (--search 3,4,16 --honest 4 --search-threads 2 --search-lead 1; no 14.4d extension).
#   STAGE=1                  simulator screen, all 20 s46 arms x the 8 s43 finals x both seats, 100 games per
#                            cell, seed 162, plain and searched. Searched cells also run the 16.0a detector on
#                            their first DETECT games (block rate, in-reaction HP, hold-action share).
#   STAGE=2 PART=sim CAND=<s46 arm id>
#                            the ship's own cells (plain, searched + detector) for item 1 and the reported
#                            numbers. The candidate's and its control's cells are stage 1's: no reruns.
#   STAGE=2 PART=bridge CAND=<id>
#                            Java bridge, input-synced: the candidate, its paired control and the ship, searched
#                            T = 2, p1, 100 games, seed 162, against Thunder2021 and ERHEA_PI (item 2); and the
#                            head to head (item 4), both searched, both orders, 200 games per order, seed 162.
#   STAGE=2 PART=atk CAND=<id>
#                            after the exploitability attackers (sweeps/s48-<arm>.json, made by
#                            `tools/repeat_prep.py --exploit <id>`) have trained: each attacker's final
#                            checkpoint against the plain candidate, both seats, 200 games per seat, seed 16
#                            (item 3, scored like s47).
# DRY=1 lists the cells. EPISODES, FAMS, MODES, ARMS_ONLY and DETECT shrink a run for a smoke test and are
# never set for the real one (score.py reports a shrunk run as PARTIAL and gives no verdict).
# Refuses an output directory that already has output. Nothing here has been run on a box.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
PY=.venv/bin/python
STAGE=${STAGE:?STAGE=1 or 2}
PART=${PART:-}
DRY=${DRY:-0}
SEED=162
EPISODES=${EPISODES:-100}
DETECT=${DETECT:-10}
MODES=${MODES:-"plain search"}
PORT0=${PORT0:-24000}
WARM=0000000099614720
SCRATCH=0000000299892736
SHIP=$CK/s41c-ctl-d14-s101/$WARM.bin
SEARCH="--search 3,4,16"
FAMS=${FAMS:-"s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118"}
step_of() { case "$1" in *scratch*) echo "$SCRATCH";; *) echo "$WARM";; esac; }
OUT=${EVAL_OUT:-$ROOT/eval/research/16.2/stage$STAGE${PART:+-$PART}}
[ "$STAGE" = 2 ] && [ -n "${CAND:-}" ] && OUT=${EVAL_OUT:-$ROOT/eval/research/16.2/stage2-${CAND%%-*}-${PART}}

queue=()   # sim: name|args    bridge: kind|name|cores|args
KIND=sim
sim_cells() {  # sim_cells arm weights detect(0/1)
  local arm=$1 w=$2 det=$3 mode run fam seat x
  for mode in $MODES; do
    for run in $FAMS; do
      fam=${run%%-*}
      for seat in 0 1; do
        x="--weights $w --opponent-weights $CK/$run/$WARM.bin --seat $seat --episodes $EPISODES --seed $SEED"
        [ "$mode" = search ] && { x="$x $SEARCH --honest 4 --search-threads 2 --search-lead 1"
                                  [ "$det" = 1 ] && x="$x --detector $DETECT"; }
        queue+=("$arm-$mode-$fam-p$((seat + 1))|$x")
      done
    done
  done
}
if [ "$STAGE" = 1 ]; then
  mapfile -t ARMS < <($PY -c "
import json, sys
for a in json.load(open('sweeps/s46.json'))['arms']: print(a['id'])")
  [ "${#ARMS[@]}" = 20 ] || { echo "sweeps/s46.json does not have 20 arms"; exit 1; }
  for arm in "${ARMS[@]}"; do
    [ -n "${ARMS_ONLY:-}" ] && ! grep -qw "$arm" <<< "$ARMS_ONLY" && continue
    sim_cells "$arm" "$CK/$arm/$(step_of "$arm").bin" 1
  done
  # searched cells first: they are the slow ones
  mapfile -t queue < <(printf '%s\n' "${queue[@]}" | grep -- '-search-'; printf '%s\n' "${queue[@]}" | grep -- '-plain-')
elif [ "$STAGE" = 2 ]; then
  CAND=${CAND:?CAND=<s46 arm id of the candidate>}
  S=$(step_of "$CAND"); CW=$CK/$CAND/$S.bin
  [ -n "${CAND##*ctl*}" ] || { echo "the candidate is a hold arm, not a control"; exit 1; }
  CTL=$($PY -c "
import json, sys
cand = sys.argv[1]; seed = cand.rsplit('-s', 1)[1]; line = 'scratch' if 'scratch' in cand else 'warm'
for a in json.load(open('sweeps/s46.json'))['arms']:
    if '-ctl-' + line in a['id'] and a['id'].endswith('-s' + seed): print(a['id'])" "$CAND")
  [ -n "$CTL" ] || { echo "no paired control for $CAND"; exit 1; }
  CC=$CK/$CTL/$S.bin
  SX="--honest 4 --search-threads 2 --search-lead 1"
  case "$PART" in
    sim)
      sim_cells ship "$SHIP" 1 ;;
    bridge)
      KIND=bridge
      for who in cand:"$CW" ctl:"$CC" ship:"$SHIP"; do
        for bot in Thunder2021 ERHEA_PI; do
          queue+=("bot|${who%%:*}-$bot-p1|4|--games $EPISODES --weights ${who#*:} $SEARCH $SX --opponents $bot")
        done
      done
      queue+=("ck|H2H-p1|4|--games 200 --weights $CW $SEARCH $SX --opponent-weights $SHIP --opponent-search 3,4,16")
      queue+=("ck|H2H-p2|4|--games 200 --weights $SHIP $SEARCH $SX --opponent-weights $CW --opponent-search 3,4,16") ;;
    atk)
      SW=$ROOT/sweeps/s48-${CAND%%-*}.json
      [ -s "$SW" ] || { echo "missing $SW (tools/repeat_prep.py --exploit $CAND)"; exit 1; }
      mapfile -t ATK < <($PY -c "
import json, sys
for a in json.load(open(sys.argv[1]))['arms']: print(a['id'])" "$SW")
      for a in "${ATK[@]}"; do for seat in 0 1; do
        queue+=("${a%%-*}-p$((seat + 1))|--weights $CK/$a/$WARM.bin --opponent-weights $CW --seat $seat --episodes ${ATK_EPISODES:-200} --seed 16")
      done; done ;;
    *) echo "STAGE=2 needs PART=sim, bridge or atk"; exit 1 ;;
  esac
else
  echo "STAGE must be 1 or 2"; exit 1
fi
if [ "$DRY" = 1 ]; then printf '%s\n' "${queue[@]}"; echo "cells ${#queue[@]} out $OUT"; exit 0; fi
if [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then echo "refusing: $OUT already has output"; exit 1; fi
for spec in "${queue[@]}"; do   # every weights file must exist before the first game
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
mkdir -p "$OUT/ck"

if [ "$KIND" = sim ]; then
  SLOTS=${SLOTS:-$(( ${#CORES[@]} / 2 ))}; [ "$SLOTS" -ge 1 ] || SLOTS=1
  echo "physical cores: ${#CORES[@]} slots: $SLOTS cells: ${#queue[@]}"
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

# bridge: each cell in a hardlinked tree without BlackMamba, in waves that fit the physical cores
# (half ours, half the JVM). Input-synced results do not depend on timing.
mkdir -p /root/cells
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
  t=/root/cells/$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t"
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/third_party/FightingICE7.1/data/aiData/ERHEA_PI" \
    "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$t/third_party/FightingICE7.1/data/ai/BlackMamba.jar" "$t/third_party/FightingICE7.1/data/ai/BlackMamba"
  echo "== $name start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port" >> "$OUT/driver.log"
  ( cd "$t" && PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py --seed "$SEED" \
      --port "$port" --checkpoint-dir "$OUT/ck/$name" $args > "$OUT/ck/$name.log" 2>&1 ) &
  bp=$!; pin_java "$bp" "$jvm" & wait "$bp"; rc=$?; wait
  rm -rf "$t"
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
