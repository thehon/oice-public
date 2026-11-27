#!/usr/bin/env bash
# 14.5b defender evaluation (reviewer, 2026-11-11), frozen in the ticket before training.
# Each s45 arm's final 99614720 against each of the 8 s43 attackers' final 99614720,
# both seat orders, 100 games, lockstep seed 14, ordinary starts.
#   searched: the arm plays --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1,
#             the attacker plays plain (the 14.0b phase 2 / 14.3c protocol).
#   plain:    both sides plain.
# 10 arms x 8 families x 2 orders x 2 modes = 320 cells, searched cells first.
# A pool of SLOTS workers (two physical cores and one port each) pulls the next
# cell from a shared counter, so a slot never waits for a wave. DRY=1 lists cells.
# ONLY=n runs the first n cells (the speed check), into $EVAL_OUT.
# Each cell's tree is removed when the cell ends (FightingICE replay logs).
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
OUT=${EVAL_OUT:-$ROOT/eval/research/14.5b/eval}
PY=.venv/bin/python
DRY=${DRY:-0}
ONLY=${ONLY:-0}
# Below the kernel ephemeral range (32768-60999 on the s45 box): at 34000+ a client
# socket took a slot's port first and that slot failed every cell (Address already in use).
PORT0=${PORT0:-20000}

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
S="--search 3,4,16 $SX"; OS="--opponent-search 3,4,16 $SX"
queue=()
for mode in s pl; do
  for run in $ARMS; do
    ck=${run%%-*}
    for fam in s43a s43b s43c s43d s43e s43f s43g s43h; do
      if [ $mode = s ]; then
        queue+=("${mode}-${ck}-${fam}-p1|--weights ${W[$ck]} $S --opponent-weights ${F[$fam]}")
        queue+=("${mode}-${ck}-${fam}-p2|--weights ${F[$fam]} --opponent-weights ${W[$ck]} $OS")
      else
        queue+=("${mode}-${ck}-${fam}-p1|--weights ${W[$ck]} --opponent-weights ${F[$fam]}")
        queue+=("${mode}-${ck}-${fam}-p2|--weights ${F[$fam]} --opponent-weights ${W[$ck]}")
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
echo "physical cores: ${#CORES[@]} slots: $SLOTS cells: ${#queue[@]} ports: $PORT0+"
range=$(cat /proc/sys/net/ipv4/ip_local_port_range 2>/dev/null)
if [ -n "$range" ] && [ $((PORT0 + 2 * SLOTS)) -ge ${range%%[[:space:]]*} ]; then
  echo "refusing: ports $PORT0..$((PORT0 + 2 * SLOTS)) reach the ephemeral range $range"; exit 1
fi
[ ${#CORES[@]} -ge $((2 * SLOTS)) ] || { echo "need $((2 * SLOTS)) physical cores for SLOTS=$SLOTS"; exit 1; }
mkdir -p "$OUT/ck" /root/cells
COUNTER=$OUT/.next; echo 0 > "$COUNTER"

next_cell() {  # prints the next queue index, or nothing when the queue is empty
  exec 9>"$COUNTER.lock"; flock 9
  n=$(cat "$COUNTER"); echo $((n + 1)) > "$COUNTER"
  flock -u 9; exec 9>&-
  [ "$n" -lt ${#queue[@]} ] && echo "$n"
}

worker() {  # worker slot
  slot=$1; port=$((PORT0 + 2 * slot))
  cpus=$(IFS=,; echo "${CORES[*]:$((2 * slot)):2}")
  while i=$(next_cell) && [ -n "$i" ]; do
    spec=${queue[$i]}; name=${spec%%|*}; args=${spec#*|}
    t=/root/cells/$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t"; rm -rf "$t/third_party/FightingICE7.1/log"
    echo "== $name start $(date -u +%FT%TZ) slot $slot cpus $cpus port $port" >> "$OUT/driver.log"
    ( cd "$t" && PYTHONPATH=$PWD taskset -c "$cpus" $PY tools/eval_bridge.py --seed 14 --games 100 \
        --port "$port" --checkpoint-dir "$OUT/ck/$name" $args > "$OUT/ck/$name.log" 2>&1 )
    rc=$?
    rm -rf "${t:?}"
    { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
  done
}

for ((s = 0; s < SLOTS; s++)); do worker "$s" & done
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
