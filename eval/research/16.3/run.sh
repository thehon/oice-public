#!/usr/bin/env bash
# 16.3 repeatability cells. Each s47 attacker (final checkpoint 99614720) plays s41c plain in the
# simulator, both seats, N games per seat, seed 16. One worker per two physical cores. DRY=1 lists.
#   bash eval/research/16.3/run.sh            (EVAL_OUT, N, SLOTS override)
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD; CK=eval/bridge_checkpoints; STEP=0000000099614720
OUT=${EVAL_OUT:-$ROOT/eval/research/16.3/cells}; N=${N:-200}; SEED=16
PY=.venv/bin/python; DRY=${DRY:-0}
TARGET=$CK/s41c-ctl-d14-s101/$STEP.bin
ARMS=(s47a-atk-set1-s161 s47b-atk-set1-s162 s47c-atk-set1-s163 s47d-atk-set2-s164 s47e-atk-set2-s165 s47f-atk-set2-s166)
queue=()
for arm in "${ARMS[@]}"; do for seat in 0 1; do
  queue+=("${arm%%-*}-p$((seat + 1))|$CK/$arm/$STEP.bin|$seat")
done; done
if [ "$DRY" = 1 ]; then printf '%s\n' "${queue[@]}"; echo "cells ${#queue[@]} N $N seed $SEED target $TARGET"; exit 0; fi
if [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then echo "refusing: $OUT already has output"; exit 1; fi
for q in "${queue[@]}"; do w=$(echo "$q" | cut -d'|' -f2); [ -s "$w" ] || { echo "missing $w"; exit 1; }; done
[ -s "$TARGET" ] || { echo "missing $TARGET"; exit 1; }
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
SLOTS=${SLOTS:-$(( ${#CORES[@]} / 2 ))}; [ "$SLOTS" -ge 1 ] || SLOTS=1
mkdir -p "$OUT/ck"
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
    IFS='|' read -r name weights seat <<< "${queue[$i]}"
    echo "== $name start $(date -u +%FT%TZ) slot $slot cpus $cpus" >> "$OUT/driver.log"
    taskset -c "$cpus" $PY tools/eval_cell.py --weights "$weights" --opponent-weights "$TARGET" \
      --seat "$seat" --episodes "$N" --seed "$SEED" --out "$OUT/ck/$name" > "$OUT/ck/$name.log" 2>&1
    echo "exit $? $name" >> "$OUT/driver.log"
  done
}
for ((s = 0; s < SLOTS; s++)); do worker "$s" & done
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
