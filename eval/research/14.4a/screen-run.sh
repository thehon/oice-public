#!/usr/bin/env bash
# 14.4a screen (reviewer), frozen in the ticket. Simulator, ship s41c@99614720,
# base search 3,4,16 / honest 4 / threads 2 / lead 1, seed 14.
#   PHASE=calib   B, A and C at N=12..20, seat 0, 20 games against s32 (never scored).
#   PHASE=screen  NC=<frozen N>. A, B, C against the 8 s43 finals, both seats,
#                 200 games; bot guards 8 and 9, both seats, 200 games, A and B.
# One worker per two physical cores. DRY=1 lists the cells.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
PHASE=${PHASE:?PHASE=calib or screen}
OUT=${EVAL_OUT:-$ROOT/eval/research/14.4a/$PHASE}
PY=.venv/bin/python
DRY=${DRY:-0}
if [ "$DRY" != 1 ] && [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then
  echo "refusing: $OUT already has output"; exit 1
fi
SHIP=$CK/s41c-ctl-d14-s101/0000000099614720.bin
A="--search 3,4,16"; B="--search 3,4,16 --search-extend 4,64"
queue=()
if [ "$PHASE" = calib ]; then
  S32=$CK/s32-exp-ship-s94/0000000099614720.bin
  queue+=("B|$B --opponent-weights $S32 --seat 0 --episodes 20")
  queue+=("A|$A --opponent-weights $S32 --seat 0 --episodes 20")
  for n in 12 13 14 15 16 17 18 19 20; do
    queue+=("C$n|--search 3,$n,16 --opponent-weights $S32 --seat 0 --episodes 20")
  done
elif [ "$PHASE" = screen ]; then
  NC=${NC:?NC=<the N frozen in the ticket>}
  C="--search 3,$NC,16"
  for arm in B C A; do
    case $arm in A) X=$A;; B) X=$B;; C) X=$C;; esac
    for run in s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 \
               s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 \
               s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 \
               s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118; do
      for seat in 0 1; do
        queue+=("$arm-${run%%-*}-p$((seat + 1))|$X --opponent-weights $CK/$run/0000000099614720.bin --seat $seat --episodes 200")
      done
    done
  done
  for arm in B A; do
    case $arm in A) X=$A;; B) X=$B;; esac
    for bot in 8 9; do for seat in 0 1; do
      queue+=("$arm-bot$bot-p$((seat + 1))|$X --bot $bot --seat $seat --episodes 200")
    done; done
  done
else
  echo "PHASE must be calib or screen"; exit 1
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
SLOTS=${SLOTS:-$(( ${#CORES[@]} / 2 ))}
echo "physical cores: ${#CORES[@]} slots: $SLOTS cells: ${#queue[@]}"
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
    spec=${queue[$i]}; name=${spec%%|*}; args=${spec#*|}
    dest=$OUT/ck/$name; rm -rf "$dest"
    echo "== $name start $(date -u +%FT%TZ) slot $slot cpus $cpus" >> "$OUT/driver.log"
    ( cd "$ROOT" && taskset -c "$cpus" $PY eval/research/14.4a/cell.py --weights $SHIP --seed 14 \
        --out "$dest" $args > "$OUT/ck/$name.log" 2>&1 )
    rc=$?
    { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
  done
}
for ((s = 0; s < SLOTS; s++)); do worker "$s" & done
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
