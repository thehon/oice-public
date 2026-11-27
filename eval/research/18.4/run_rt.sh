#!/usr/bin/env bash
# 18.4b item 3 (reviewer leg): 18.0a 8-bot real-time confirmation of the locked plain finalist, s58g1m-main-s58150@1499873280 (the
# Gen 1 PSRO main; later gens all lose to it head to head). A copy of eval/research/18.0/run_calib.sh with one config (F, plain, no
# search): 100 games a cell, p1, --no-input-sync, seed 18100 + 1000 * bot index (the calibration's seeds, so cells pair with K and S).
# Score with eval/research/18.0/sota_score.py --cand-dir <OUT>/reports/F --base-dir eval/research/18.0/calib/reports/K.
# Run it alone on a quiet whole-machine box. BlackMamba is never played. DRY=1 lists the cells; an output directory with output is refused.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=${CK:-eval/bridge_checkpoints}
PY=.venv/bin/python
DRY=${DRY:-0}
# 18.4e: SEAT=2 plays our agent as p2 (eval_bridge --seat 2); cell names gain -p2 so the seat 1 names stay valid.
SEAT=${SEAT:-1}
case "$SEAT" in 1) SFX="" ;; 2) SFX="-p2" ;; *) echo "SEAT must be 1 or 2"; exit 1 ;; esac
EPISODES=${EPISODES:-}
CELL_CORES=${CELL_CORES:-8}
PORT0=${PORT0:-29400}
CELLS=${CELLS:-/root/cells}
OUT=${EVAL_OUT:-$ROOT/eval/research/18.4/rt}
FIN=$CK/s58g1m-main-s58150/0000001499873280.bin
BOTS="Thunder2021 ERHEA_PI TeraThunder RHEA_PI ReiwaThunder MctsAi23i MctsAiZoning JayBot_GM"
queue=()
bi=0
for bot in $BOTS; do
  seed=$((18100 + 1000 * bi))
  queue+=("F-$bot$SFX|plain|0|--seed $seed --games ${EPISODES:-100} --seat $SEAT --weights $FIN --no-input-sync --opponents $bot")
  bi=$((bi + 1))
done
if [ -n "${ONLY:-}" ]; then  # a smoke test runs a subset: ONLY="name name"
  keep=()
  for spec in "${queue[@]}"; do for n in $ONLY; do [ "${spec%%|*}" = "$n" ] && keep+=("$spec"); done; done
  queue=("${keep[@]}")
fi
if [ "$DRY" = 1 ]; then printf '%s\n' "${queue[@]}" | cut -c1-260; echo "cells ${#queue[@]} out $OUT"; exit 0; fi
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

# rt: bridge cells, in waves that fit the cores, each cell on its own cores with its own tree and port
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
  name=${spec%%|*}; r=${spec#*|}; r=${r#*|}; args=${r#*|}
  half=$((CELL_CORES / 2)); port=$((PORT0 + 2 * idx))
  ours=$(IFS=,; echo "${CORES[*]:$c0:$half}"); jvm=$(IFS=,; echo "${CORES[*]:$((c0 + half)):$half}")
  t=$CELLS/$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t" || { echo "cp -al failed $name" >> "$OUT/driver.log"; return; }
  ai=$t/third_party/FightingICE7.1/data
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/eval/reports" "$ai/aiData/ERHEA_PI" \
    "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$ai/ai/BlackMamba.jar" "$ai/ai/BlackMamba" "$ai/aiData/BlackMamba"
  echo "== $name start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port" >> "$OUT/driver.log"
  ( cd "$t" && PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py \
      --port "$port" --checkpoint-dir "$OUT/ck/$name" $args > "$OUT/ck/$name.log" 2>&1 ) &
  bp=$!; pin_java "$bp" "$jvm" & wait "$bp"; rc=$?; wait
  k=0; for f in "$t"/eval/reports/*.json; do [ -e "$f" ] || continue; mkdir -p "$OUT/reports/${name%%-*}"; cp "$f" "$OUT/reports/${name%%-*}/$name.json"; k=$((k + 1)); done
  [ "$k" = 1 ] || { echo "report count $k $name" >> "$OUT/driver.log"; rc=99; }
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
