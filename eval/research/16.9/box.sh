#!/usr/bin/env bash
# 16.9 defend against the DFB. Runner prepares, reviewer runs on Henry's go, after 16.8. The ship is
# s41c@99614720 with its contract --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1; our agent is p1
# in every Java cell. S = the ship (plus --search-deadline-ms SD if 16.8 was adopted); F = S + --search-dfb with
# the table TABLE (tools/dfb_context.py predicate's .p96.txt, written by the reviewer after step 1).
#   PHASE=exp1logs  step 1 data: S against EXP1 (s34a2, plain), input-synced, 200 games, seed 1169, Java logs kept.
#   PHASE=sim1      item 1: simulator, EXP1 plain, both seats, 200 games per cell, seed 169. S and F.
#   PHASE=sim2      item 2: simulator, the 8 s43 attackers, both seats, 200 per cell, seed 168. S and F.
#   PHASE=rt        item 3: Java real time, p1, 100 games, Thunder2021 seed 9165 and ERHEA_PI seed 10165. S and F.
#   PHASE=h2h       item 4: F against S, both searched, input-synced, both orders, 200 games each, seed 169.
#   PHASE=bm        report only (BlackMamba, on Henry's go): S and F, input-synced seed 11167 and real time seed
#                   12171, 200 games each, Java logs kept for the DFB-HP table.
# TABLE is required for sim1, sim2, rt, h2h and bm. SD (whole ms) is the 16.8 deadline, set only if it was adopted.
# BlackMamba cells need BM_JAR (sha256-checked) and BM_DATA, copied into the cell's own tree only.
# DRY=1 lists the cells. EPISODES, CELL_CORES, FAMS shrink a run for a smoke test and are never set for the real
# one. Refuses an output directory with output.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
PY=.venv/bin/python
PHASE=${PHASE:?PHASE=exp1logs, sim1, sim2, rt, h2h or bm}
OUT=${EVAL_OUT:-$ROOT/eval/research/16.9/$PHASE}
DRY=${DRY:-0}
TABLE=${TABLE:-}
SD=${SD:-}
EPISODES=${EPISODES:-}
CELL_CORES=${CELL_CORES:-8}
PORT0=${PORT0:-29000}
CELLS=${CELLS:-/root/cells}
SHIP=$CK/s41c-ctl-d14-s101/0000000099614720.bin
EXP1=$CK/s34a2-exp-shipsearch-s95/0000000099614720.bin
SX="--search 3,4,16 --honest 4 --search-threads 2 --search-lead 1"
FAMS=${FAMS:-"s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118"}
case "$PHASE" in exp1logs | sim1 | sim2 | rt | h2h | bm) ;; *) echo "PHASE must be exp1logs, sim1, sim2, rt, h2h or bm"; exit 1 ;; esac
if [ -n "$SD" ] && ! [[ "$SD" =~ ^[0-9]+$ ]]; then echo "SD is a whole number of ms"; exit 1; fi
if [ "$PHASE" != exp1logs ]; then
  [ -n "$TABLE" ] || { echo "refusing: PHASE=$PHASE needs TABLE (the .p96.txt the reviewer wrote after step 1)"; exit 1; }
fi
if [ "$DRY" != 1 ] && [ "$PHASE" != exp1logs ] && ! { [ -s "$TABLE" ] && [ "$(wc -w < "$TABLE")" = 96 ]; }; then
  echo "TABLE $TABLE is not 96 numbers"; exit 1
fi
dl=""; [ -n "$SD" ] && dl="--search-deadline-ms $SD"
# queue entry: name|kind|keep logs|args   (kind: sim, plain, same)
queue=()
arm_flags() { [ "$1" = F ] && echo "--search-dfb-table $TABLE" || echo ""; }
sim_flags() { [ "$1" = F ] && echo "--dfb-table $TABLE" || echo ""; }
case "$PHASE" in
  exp1logs)
    queue+=("X1-S|plain|1|--seed 1169 --games ${EPISODES:-200} --weights $SHIP $SX $dl --opponent-weights $EXP1") ;;
  sim1)
    for arm in S F; do for seat in 0 1; do
      queue+=("E1-$arm-p$((seat + 1))|sim|0|--weights $SHIP --opponent-weights $EXP1 --seat $seat --episodes ${EPISODES:-200} --seed 169 $SX $dl $(sim_flags $arm)")
    done; done ;;
  sim2)
    for arm in S F; do for run in $FAMS; do fam=${run%%-*}; for seat in 0 1; do
      queue+=("A-$arm-$fam-p$((seat + 1))|sim|0|--weights $SHIP --opponent-weights $CK/$run/0000000099614720.bin --seat $seat --episodes ${EPISODES:-200} --seed 168 $SX $dl $(sim_flags $arm)")
    done; done; done ;;
  rt)
    for pair in "Thunder2021 9165" "ERHEA_PI 10165"; do set -- $pair
      for arm in S F; do
        queue+=("R-$arm-$1|plain|0|--seed $2 --games ${EPISODES:-100} --weights $SHIP $SX $dl --no-input-sync $(arm_flags $arm) --opponents $1")
      done
    done ;;
  h2h)
    odl=""; [ -n "$SD" ] && odl="--opponent-search-deadline-ms $SD"
    queue+=("H-F-p1|plain|0|--seed 169 --games ${EPISODES:-200} --weights $SHIP $SX $dl $(arm_flags F) --opponent-weights $SHIP --opponent-search 3,4,16 $odl")
    queue+=("H-F-p2|plain|0|--seed 169 --games ${EPISODES:-200} --weights $SHIP $SX $dl --opponent-weights $SHIP --opponent-search 3,4,16 $odl --opponent-search-dfb-table $TABLE") ;;
  bm)
    for arm in S F; do
      queue+=("B-$arm-sync|plain|1|--seed 11167 --games ${EPISODES:-200} --weights $SHIP $SX $dl $(arm_flags $arm) --opponents BlackMamba")
      queue+=("B-$arm-rt|plain|1|--seed 12171 --games ${EPISODES:-200} --weights $SHIP $SX $dl --no-input-sync $(arm_flags $arm) --opponents BlackMamba")
    done ;;
esac
if [ -n "${ONLY:-}" ]; then  # a smoke test runs a subset: ONLY="name name"
  keep=()
  for spec in "${queue[@]}"; do for n in $ONLY; do [ "${spec%%|*}" = "$n" ] && keep+=("$spec"); done; done
  queue=("${keep[@]}")
fi
if [ "$DRY" = 1 ]; then printf '%s\n' "${queue[@]}" | cut -c1-250; echo "cells ${#queue[@]} out $OUT"; exit 0; fi
if [ "$PHASE" = bm ]; then
  [ -n "${BM_JAR:-}" ] && [ -s "$BM_JAR" ] || { echo "refusing: PHASE=bm needs BM_JAR"; exit 1; }
  want=$(grep ' comp_ais/BlackMamba.jar$' third_party/comp_ais.sha256 | awk '{print $1}')
  have=$(sha256sum "$BM_JAR" | awk '{print $1}')
  [ -n "$want" ] && [ "$want" = "$have" ] || { echo "BM_JAR sha256 $have is not the pinned $want"; exit 1; }
  BM_DATA=${BM_DATA:-$(dirname "$BM_JAR")/BlackMamba}
  [ -d "$BM_DATA" ] || { echo "missing BM_DATA $BM_DATA"; exit 1; }
fi
if [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then echo "refusing: $OUT already has output"; exit 1; fi
for spec in "${queue[@]}"; do
  for w in $(grep -o -- '--\(opponent-\)\?weights [^ ]*' <<< "$spec" | awk '{print $2}'); do
    [ -s "$w" ] || { echo "missing $w"; exit 1; }
  done
done
mkdir -p "$OUT/ck" "$OUT/reports" "$OUT/logs" "$CELLS" || exit 1
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
echo "physical cores: ${#CORES[@]} cells: ${#queue[@]}"

if [[ "${queue[0]}" == *"|sim|"* ]]; then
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
      spec=${queue[$i]}; name=${spec%%|*}; args=${spec##*|}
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

# bridge cells: in waves that fit the cores, each cell on its own cores with its own tree and port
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
  name=${spec%%|*}; r=${spec#*|}; r=${r#*|}; keep=${r%%|*}; args=${r#*|}
  half=$((CELL_CORES / 2)); port=$((PORT0 + 2 * idx))
  ours=$(IFS=,; echo "${CORES[*]:$c0:$half}"); jvm=$(IFS=,; echo "${CORES[*]:$((c0 + half)):$half}")
  t=$CELLS/$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t" || { echo "cp -al failed $name" >> "$OUT/driver.log"; return; }
  ai=$t/third_party/FightingICE7.1/data
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/eval/reports" "$ai/aiData/ERHEA_PI" \
    "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$ai/ai/BlackMamba.jar" "$ai/ai/BlackMamba" "$ai/aiData/BlackMamba"
  if [[ "$args" == *BlackMamba ]]; then
    cp "$BM_JAR" "$ai/ai/BlackMamba.jar" && cp -r "$BM_DATA" "$ai/aiData/BlackMamba" || { echo "BM staging failed $name" >> "$OUT/driver.log"; return; }
  fi
  echo "== $name start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port" >> "$OUT/driver.log"
  ( cd "$t" && PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py \
      --port "$port" --checkpoint-dir "$OUT/ck/$name" $args > "$OUT/ck/$name.log" 2>&1 ) &
  bp=$!; pin_java "$bp" "$jvm" & wait "$bp"; rc=$?; wait
  k=0; for f in "$t"/eval/reports/*.json; do [ -e "$f" ] || continue; cp "$f" "$OUT/reports/$name.json"; k=$((k + 1)); done
  [ "$k" = 1 ] || { echo "report count $k $name" >> "$OUT/driver.log"; rc=99; }
  if [ "$keep" = 1 ]; then
    mkdir -p "$OUT/logs/$name"; g=0
    for f in $(ls "$t"/third_party/FightingICE7.1/log/replay/*.json 2>/dev/null | sort); do
      g=$((g + 1)); gzip -c "$f" > "$OUT/logs/$name/game-$(printf %03d $g).json.gz"
    done
    echo "replay logs $g $name" >> "$OUT/driver.log"
  fi
  rm -rf "$t"
  { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
}
c0=0; i=0; wave=1
for spec in "${queue[@]}"; do
  [ "$CELL_CORES" -le ${#CORES[@]} ] || { echo "cell needs $CELL_CORES cores"; exit 1; }
  if [ $((c0 + CELL_CORES)) -gt ${#CORES[@]} ]; then
    wait; wave=$((wave + 1)); c0=0
    echo "== wave $wave $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  fi
  run_cell "$spec" $c0 $i &
  c0=$((c0 + CELL_CORES)); i=$((i + 1))
done
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
