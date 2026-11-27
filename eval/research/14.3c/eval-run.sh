#!/usr/bin/env bash
# 14.3c canary evaluation (reviewer, 2026-11-10), frozen in the ticket before training.
# Each s44 arm's final scheduled checkpoint against each of the 8 s43 attackers'
# final 99614720, both seat orders, 100 games, lockstep seed 14, ordinary starts.
#   searched: the arm plays --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1,
#             the attacker plays plain (the 14.0b phase 2 protocol).
#   plain:    both sides plain.
# 3 arms x 8 families x 2 orders x 2 modes = 96 cells, searched cells first.
# Two physical cores per cell, waves of at most WAVE cells. DRY=1 lists cells.
# Each cell's tree is removed when the cell ends (FightingICE replay logs).
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
OUT=${EVAL_OUT:-$ROOT/eval/research/14.3c/eval}
PY=.venv/bin/python
DRY=${DRY:-0}
WAVE=${WAVE:-48}

if [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then
  echo "refusing: $OUT already has output"; exit 1
fi

declare -A W F
W[s44a]=$CK/s44a-ord-d14-s121/0000000099614720.bin
W[s44b]=$CK/s44b-tgt-d14-s121/0000000103284736.bin
W[s44c]=$CK/s44c-brd-d14-s121/0000000103284736.bin
for arm in s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 \
           s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 \
           s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 \
           s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118; do
  F[${arm%%-*}]=$CK/$arm/0000000099614720.bin
done
for path in "${W[@]}" "${F[@]}"; do [ -s "$path" ] || { echo "missing $path"; exit 1; }; done

SX="--honest 4 --search-threads 2 --search-lead 1"
S="--search 3,4,16 $SX"; OS="--opponent-search 3,4,16 $SX"
queue=()
for mode in s pl; do
  for ck in s44a s44b s44c; do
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
echo "physical cores: ${#CORES[@]}"
[ ${#CORES[@]} -ge $((2 * WAVE)) ] || { echo "need $((2 * WAVE)) physical cores for WAVE=$WAVE"; exit 1; }
mkdir -p "$OUT/ck" /root/cells

tree() {  # fresh hardlinked copy without the shared log dir
  t=/root/cells/$1; rm -rf "${t:?}"; cp -al "$ROOT" "$t"
  rm -rf "$t/third_party/FightingICE7.1/log"
}

launch() {  # launch spec slot
  spec=$1; slot=$2
  name=${spec%%|*}; args=${spec#*|}
  next=$((slot * 2)); port=$((34000 + next))
  tree "$name"
  cpus=$(IFS=,; echo "${CORES[*]:$next:2}")
  ( cd /root/cells/"$name" && echo "== $name start $(date -u +%FT%TZ) cpus $cpus port $port" \
    && PYTHONPATH=$PWD taskset -c "$cpus" $PY tools/eval_bridge.py --seed 14 --games 100 --port "$port" \
         --checkpoint-dir "$OUT/ck/$name" $args \
         > "$OUT/ck/$name.log" 2>&1; echo "exit $? $name"; rm -rf "/root/cells/$name"
         echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
}

i=0
while [ $i -lt ${#queue[@]} ]; do
  slot=0
  echo "== wave from cell $i $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  while [ $slot -lt "$WAVE" ] && [ $i -lt ${#queue[@]} ]; do
    launch "${queue[$i]}" "$slot"; i=$((i + 1)); slot=$((slot + 1))
  done
  wait
done
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
