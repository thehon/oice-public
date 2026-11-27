#!/usr/bin/env bash
# 14.5b attacker qualification (reviewer freeze, 2026-11-05). Each s43 attacker, at
# its final checkpoint 99614720, plays its own training target on the bridge: 100
# games per seat order at seed 145. Mixture targets are played at their family
# weights, which is half each, so 50 + 50 games per order. The search is 3,4,16 /
# honest 4 / lead 1 / T 2, as in 14.0b. Each lockstep cell gets its own hardlinked
# tree and two physical cores. Scored by score.py through cell_from_games.
# Order p1: the attacker is P1. Order p2: the target is P1 and the attacker is P2.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
OUT=${QUAL_OUT:-$ROOT/eval/research/14.5b/qual}
PY=.venv/bin/python
STEP=0000000099614720
DRY=${DRY:-0}
SEED=145

if [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then
  echo "refusing: $OUT already has output"; exit 1
fi

SHIP=$CK/s41c-ctl-d14-s101/$STEP.bin
PICK=$CK/s39d-gen2-d14-s77/0000000299892736.bin
ARMS=(s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112
      s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114
      s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116
      s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118)
for path in "$SHIP" "$PICK"; do [ -s "$path" ] || { echo "missing $path"; exit 1; }; done
for arm in "${ARMS[@]}"; do [ -s "$CK/$arm/$STEP.bin" ] || { echo "missing $CK/$arm/$STEP.bin"; exit 1; }; done

queue=()
pair() {  # pair arm component games target-args (target side; search flags apply to the target)
  arm=$1; comp=$2; games=$3; tw=$4; ts=$5
  a=$CK/$arm/$STEP.bin
  if [ -n "$ts" ]; then p1s="--opponent-search $ts"; p2s="--search $ts"; else p1s=""; p2s=""; fi
  queue+=("${arm%%-*}-${comp}-p1|$games|--weights $a --opponent-weights $tw $p1s")
  queue+=("${arm%%-*}-${comp}-p2|$games|--weights $tw $p2s --opponent-weights $a")
}
for arm in "${ARMS[@]}"; do
  case "$arm" in
    *ship_plain*)            pair "$arm" ship 100 "$SHIP" "" ;;
    *ship_searched*)         pair "$arm" shipS 100 "$SHIP" "3,4,16" ;;
    *checkpoint_mixture*)    pair "$arm" ship 50 "$SHIP" ""; pair "$arm" pick 50 "$PICK" "" ;;
    *configuration_mixture*) pair "$arm" ship 50 "$SHIP" ""; pair "$arm" shipS 50 "$SHIP" "3,4,16" ;;
  esac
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
next=${CORE0:-0}
[ ${#CORES[@]} -ge $((next + 2 * ${#queue[@]})) ] || { echo "need $((2 * ${#queue[@]})) physical cores past CORE0"; exit 1; }
mkdir -p "$OUT/ck" /root/cells

for spec in "${queue[@]}"; do
  name=${spec%%|*}; rest=${spec#*|}; games=${rest%%|*}; args=${rest#*|}
  t=/root/cells/q-$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t"
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$t/third_party/FightingICE7.1/data/ai/BlackMamba.jar" "$t/third_party/FightingICE7.1/data/ai/BlackMamba"
  cpus=$(IFS=,; echo "${CORES[*]:$next:2}"); port=$((33000 + next)); next=$((next + 2))
  ( cd "$t" && echo "== $name start $(date -u +%FT%TZ) cpus $cpus port $port" \
    && PYTHONPATH=$PWD taskset -c "$cpus" $PY tools/eval_bridge.py --seed $SEED --games "$games" --port "$port" \
         --honest 4 --search-threads 2 --search-lead 1 --checkpoint-dir "$OUT/ck/$name" $args \
         > "$OUT/ck/$name.log" 2>&1; echo "exit $? $name"; echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
done
echo "launched ${#queue[@]} cells through physical core $next"
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
