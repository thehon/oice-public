#!/usr/bin/env bash
# 14P.4e Part 3a. The s45 320-cell design in the C simulator.
# Same arms, families, seed 14, 100 games, orders and modes as
# eval/research/14.5b/eval-run.sh. Search stays on the arm: seat 0 in p1,
# seat 1 in p2. One worker per two physical cores, the jar script's pin.
# DRY=1 lists the cells. ONLY=n runs the first n. Does not launch a box.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
OUT=${EVAL_OUT:-$ROOT/eval/research/14P.4e/sim}
PY=.venv/bin/python
DRY=${DRY:-0}
ONLY=${ONLY:-0}

if [ "$DRY" != 1 ] && [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then
  echo "refusing: $OUT already has output"; exit 1
fi

ARMS="s45a-ctl-d14-s131 s45b-ctl-d14-s132 s45c-ctl-d14-s133 s45d-ctl-d14-s134 s45e-ctl-d14-s135
s45f-def-d14-s131 s45g-def-d14-s132 s45h-def-d14-s133 s45i-def-d14-s134 s45j-def-d14-s135"
declare -A W F
for run in $ARMS; do W[${run%%-*}]=$CK/$run/0000000099614720.bin; done
for run in s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 \
           s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 \
           s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 \
           s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118; do
  F[${run%%-*}]=$CK/$run/0000000099614720.bin
done
if [ "$DRY" != 1 ]; then
  for path in "${W[@]}" "${F[@]}"; do [ -s "$path" ] || { echo "missing $path"; exit 1; }; done
fi

SX="--honest 4 --search-threads 2 --search-lead 1"
S="--search 3,4,16 $SX"
queue=()
for mode in s pl; do
  for run in $ARMS; do
    ck=${run%%-*}
    for fam in s43a s43b s43c s43d s43e s43f s43g s43h; do
      if [ $mode = s ]; then
        queue+=("${mode}-${ck}-${fam}-p1|--weights ${W[$ck]} $S --opponent-weights ${F[$fam]} --seat 0")
        queue+=("${mode}-${ck}-${fam}-p2|--weights ${W[$ck]} $S --opponent-weights ${F[$fam]} --seat 1")
      else
        queue+=("${mode}-${ck}-${fam}-p1|--weights ${W[$ck]} --opponent-weights ${F[$fam]} --seat 0")
        queue+=("${mode}-${ck}-${fam}-p2|--weights ${F[$fam]} --opponent-weights ${W[$ck]} --seat 0")
      fi
    done
  done
done
[ "$ONLY" -gt 0 ] && queue=("${queue[@]:0:$ONLY}")

if [ "$DRY" = 1 ]; then
  printf '%s\n' "${queue[@]}"; echo "cells ${#queue[@]}"; echo "not launched"; exit 0
fi

mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
SLOTS=${SLOTS:-$(( ${#CORES[@]} / 2 ))}
echo "physical cores: ${#CORES[@]} slots: $SLOTS cells: ${#queue[@]}"
[ ${#CORES[@]} -ge $((2 * SLOTS)) ] || { echo "need $((2 * SLOTS)) physical cores for SLOTS=$SLOTS"; exit 1; }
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
  slot=$1
  cpus=$(IFS=,; echo "${CORES[*]:$((2 * slot)):2}")
  while i=$(next_cell) && [ -n "$i" ]; do
    spec=${queue[$i]}; name=${spec%%|*}; args=${spec#*|}
    dest=$OUT/ck/$name
    rm -rf "$dest"
    echo "== $name start $(date -u +%FT%TZ) slot $slot cpus $cpus" >> "$OUT/driver.log"
    ( cd "$ROOT" && taskset -c "$cpus" $PY tools/eval_cell.py --episodes 100 --seed 14 \
        --out "$dest" $args > "$OUT/ck/$name.log" 2>&1 )
    rc=$?
    { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
  done
}

for ((s = 0; s < SLOTS; s++)); do worker "$s" & done
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
