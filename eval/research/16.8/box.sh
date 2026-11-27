#!/usr/bin/env bash
# 16.8 cut the ship's real-time lateness. Runner prepares, reviewer runs on Henry's go. The ship is
# s41c@99614720 with its contract --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1; our agent is p1.
#   PHASE=m1     timing diagnosis (BlackMamba on Henry's go): ship, real time, --timing-log on.
#                BlackMamba and Thunder2021, two placements each: a = our cores and the JVM's on one L3 domain
#                (16.7's), b = the JVM on another. Seeds 1171/2171 (BlackMamba) and 1165/2165 (Thunder2021).
#   PHASE=m2     the frozen development rule, real time, p1, 100 games: S = ship, T = ship + --search-deadline-ms D.
#                quiet Thunder2021 3165 and ERHEA_PI 4165; loaded (tools/cpu_load.py on the SMT siblings of the
#                cell's cores, ours and the JVM's pinned to one hardware thread per core) 5165 and 6165.
#   PHASE=m2sim  the simulator part of M2: S and T against the 8 s43 attackers, both seats, 200 games, seed 168.
#   PHASE=m3     report only (BlackMamba on Henry's go): S and T, real time, seeds 7171 and 8171, 100 games each.
# D (ms) is required for m2, m2sim and m3 and is the value the reviewer recorded in the ticket from M1.
# BlackMamba cells need BM_JAR (sha256-checked against third_party/comp_ais.sha256) and BM_DATA, copied into the
# cell's own tree only, as 16.7 does. ONLY="name name" keeps a subset of the cells (smoke tests). DRY=1 lists the cells. EPISODES, CELL_CORES, FAMS and the seed lists shrink a
# run for a smoke test and are never set for the real one. Refuses an output directory with output.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
PY=.venv/bin/python
PHASE=${PHASE:?PHASE=m1, m2, m2sim or m3}
OUT=${EVAL_OUT:-$ROOT/eval/research/16.8/$PHASE}
DRY=${DRY:-0}
D=${D:-}
EPISODES=${EPISODES:-}
CELL_CORES=${CELL_CORES:-8}
PORT0=${PORT0:-28000}
CELLS=${CELLS:-/root/cells}
LOAD_SECONDS=${LOAD_SECONDS:-21600}
SHIP=$CK/s41c-ctl-d14-s101/0000000099614720.bin
SX="--search 3,4,16 --honest 4 --search-threads 2 --search-lead 1"
FAMS=${FAMS:-"s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118"}
case "$PHASE" in m1 | m2 | m2sim | m3) ;; *) echo "PHASE must be m1, m2, m2sim or m3"; exit 1 ;; esac
if [ "$PHASE" != m1 ]; then
  [[ "$D" =~ ^[0-9]+$ ]] && [ "$D" -ge 1 ] || { echo "refusing: PHASE=$PHASE needs D, a whole number of ms from M1"; exit 1; }
fi
# queue entry: name|kind|loaded|extra args (kind: plain, same or split; loaded 0 or 1)
queue=()
bridge_cell() {  # name kind loaded seed games arm opponent [timing]
  local arm_args=""
  [ "$6" = T ] && arm_args="--search-deadline-ms $D"
  local timing=""
  [ -n "${8:-}" ] && timing="--timing-log $OUT/timing/$1.jsonl.gz"
  queue+=("$1|$2|$3|--seed $4 --games ${EPISODES:-$5} --weights $SHIP $SX --no-input-sync $arm_args $timing --opponents $7")
}
if [ "$PHASE" = m1 ]; then
  for pair in "BlackMamba 1171 2171" "Thunder2021 1165 2165"; do
    set -- $pair
    bridge_cell "M1-$1-a" same 0 "$2" 100 S "$1" t
    bridge_cell "M1-$1-b" split 0 "$3" 100 S "$1" t
  done
elif [ "$PHASE" = m2 ]; then
  for spec in "quiet 0 Thunder2021 3165" "quiet 0 ERHEA_PI 4165" "loaded 1 Thunder2021 5165" "loaded 1 ERHEA_PI 6165"; do
    set -- $spec
    for arm in S T; do bridge_cell "M2-$1-$arm-$3" plain "$2" "$4" 100 "$arm" "$3"; done
  done
elif [ "$PHASE" = m3 ]; then
  for seed in 7171 8171; do
    for arm in S T; do bridge_cell "M3-$arm-$seed" plain 0 "$seed" 100 "$arm" BlackMamba; done
  done
else
  for arm in S T; do
    for run in $FAMS; do
      fam=${run%%-*}
      for seat in 0 1; do
        extra=""; [ "$arm" = T ] && extra="--search-deadline-ms $D"
        queue+=("M2sim-$arm-$fam-p$((seat + 1))|sim|0|--weights $SHIP --opponent-weights $CK/$run/0000000099614720.bin --seat $seat --episodes ${EPISODES:-200} --seed 168 $SX $extra")
      done
    done
  done
fi
if [ -n "${ONLY:-}" ]; then  # a smoke test runs a subset: ONLY="name name"
  keep=()
  for spec in "${queue[@]}"; do for n in $ONLY; do [ "${spec%%|*}" = "$n" ] && keep+=("$spec"); done; done
  queue=("${keep[@]}")
fi
if [ "$DRY" = 1 ]; then printf '%s\n' "${queue[@]}" | cut -c1-260; echo "cells ${#queue[@]} out $OUT"; exit 0; fi
if printf '%s\n' "${queue[@]}" | grep -q 'opponents BlackMamba$'; then
  [ -n "${BM_JAR:-}" ] || { echo "refusing: PHASE=$PHASE plays BlackMamba, which is staged only on request (BM_JAR)"; exit 1; }
fi
if [ -n "${BM_JAR:-}" ]; then
  [ -s "$BM_JAR" ] || { echo "missing BM_JAR $BM_JAR"; exit 1; }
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
mkdir -p "$OUT/ck" "$OUT/reports" "$OUT/timing" "$OUT/logs" "$CELLS" || exit 1

# ---- simulator cells (m2sim): the 16.5 worker scheme, two physical cores per slot
if [ "$PHASE" = m2sim ]; then
  mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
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

# ---- bridge cells: every cell at once, each on its own cores; the placement is fixed before any game
n=$((CELL_CORES / 2))
plan_args=()
for spec in "${queue[@]}"; do
  name=${spec%%|*}; rest=${spec#*|}; kind=${rest%%|*}
  plan_args+=("$name:$kind:$n")
done
smt=""; [ "$PHASE" = m2 ] && smt="--smt-split"
PLAN=$($PY eval/research/16.8/placement.py $smt "${plan_args[@]}") || { echo "placement failed"; exit 1; }
echo "$PLAN" > "$OUT/placement.txt"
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
run_cell() {  # run_cell spec index
  spec=$1; idx=$2
  name=${spec%%|*}; r=${spec#*|}; kind=${r%%|*}; r=${r#*|}; loaded=${r%%|*}; args=${r#*|}
  line=$(grep "^$name|" <<< "$PLAN"); IFS='|' read -r _ ours jvm sib <<< "$line"
  port=$((PORT0 + 2 * idx))
  t=$CELLS/$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t" || { echo "cp -al failed $name" >> "$OUT/driver.log"; return; }
  ai=$t/third_party/FightingICE7.1/data
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/eval/reports" "$ai/aiData/ERHEA_PI" \
    "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$ai/ai/BlackMamba.jar" "$ai/ai/BlackMamba" "$ai/aiData/BlackMamba"
  if [[ "$args" == *BlackMamba ]]; then
    cp "$BM_JAR" "$ai/ai/BlackMamba.jar" && cp -r "$BM_DATA" "$ai/aiData/BlackMamba" || { echo "BM staging failed $name" >> "$OUT/driver.log"; return; }
  fi
  echo "== $name start $(date -u +%FT%TZ) ours $ours jvm $jvm load $sib port $port" >> "$OUT/driver.log"
  load_pid=""
  if [ "$loaded" = 1 ]; then
    $PY tools/cpu_load.py --cpus "$sib" --seconds "$LOAD_SECONDS" > "$OUT/ck/$name.load.log" 2>&1 &
    load_pid=$!
  fi
  ( cd "$t" && PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py \
      --port "$port" --checkpoint-dir "$OUT/ck/$name" $args > "$OUT/ck/$name.log" 2>&1 ) &
  bp=$!; pin_java "$bp" "$jvm" & wait "$bp"; rc=$?
  [ -n "$load_pid" ] && kill "$load_pid" 2>/dev/null
  wait
  k=0; for f in "$t"/eval/reports/*.json; do [ -e "$f" ] || continue; cp "$f" "$OUT/reports/$name.json"; k=$((k + 1)); done
  [ "$k" = 1 ] || { echo "report count $k $name" >> "$OUT/driver.log"; rc=99; }
  rm -rf "$t"
  { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
}
i=0
for spec in "${queue[@]}"; do
  run_cell "$spec" $i &
  i=$((i + 1))
done
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
