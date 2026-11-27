#!/usr/bin/env bash
# 14.0b phase 2 (reviewer, 2026-11-06): the frozen matched block on the 8 qualified
# s43 attacker families, plus a race-fix spot-check that repeats phase-1 cells.
#   phase 2: s41c old_ship s42a pick s42b s42c (with search 3,4,16 / honest 4 /
#            lead 1 / T 2) vs each s43 attacker (plain, sidecar sampling), both
#            orders, 100 games, lockstep seed 14. 96 cells.
#   recheck: s41c and s42a vs EXP1 EXP2 s40a2 s32, both orders, seed 14, and
#            s41c vs ERHEA_PI and Thunder2021, seed 15. Identical to phase-1
#            cells except the engine (threaded-search race fixed). 18 cells.
# Two physical cores per cell, waves of at most WAVE cells. DRY=1 lists cells.
# ONLY=<file of cell names> runs just those cells into an existing OUT (rerun).
# SLOT0=n starts slots (cores and ports) at n, for a second driver beside one running.
# Each cell's tree is removed when the cell ends: FightingICE writes ~340 MB of
# replay logs per cell, and wave 2 of the first launch filled the 40 GB disk.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
OUT=${PHASE2_OUT:-$ROOT/eval/research/14.0b/phase2}
PY=.venv/bin/python
STEP=0000000099614720
DRY=${DRY:-0}
ONLY=${ONLY:-}
SLOT0=${SLOT0:-0}
WAVE=${WAVE:-60}

if [ -z "$ONLY" ] && [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then
  echo "refusing: $OUT already has output"; exit 1
fi

declare -A W F O
W[s41c]=$CK/s41c-ctl-d14-s101/$STEP.bin
W[old_ship]=$CK/s23-gen2-d8-s77/0000000299892736.bin
W[s42a]=$CK/s42a-cont-d14-s102/$STEP.bin
W[pick]=$CK/s39d-gen2-d14-s77/0000000299892736.bin
W[s42b]=$CK/s42b-cont-d14-s103/$STEP.bin
W[s42c]=$CK/s42c-cont-d14-s104/$STEP.bin
for arm in s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 \
           s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 \
           s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 \
           s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118; do
  F[${arm%%-*}]=$CK/$arm/$STEP.bin
done
O[EXP1]=$CK/s34a2-exp-shipsearch-s95/$STEP.bin
O[EXP2]=$CK/s40b2-exp-picksearch-fromexp1-s99/$STEP.bin
O[s40a2]=$CK/s40a2-exp-picksearch-frompick-s99/$STEP.bin
O[s32]=$CK/s32-exp-ship-s94/$STEP.bin
for path in "${W[@]}" "${F[@]}" "${O[@]}"; do [ -s "$path" ] || { echo "missing $path"; exit 1; }; done

S="--search 3,4,16"; OS="--opponent-search 3,4,16"
queue=()
for ck in s41c old_ship s42a pick s42b s42c; do
  for fam in s43a s43b s43c s43d s43e s43f s43g s43h; do
    queue+=("lock|p2-${ck}-${fam}-p1|14|--weights ${W[$ck]} $S --opponent-weights ${F[$fam]}")
    queue+=("lock|p2-${ck}-${fam}-p2|14|--weights ${F[$fam]} --opponent-weights ${W[$ck]} $OS")
  done
done
for ck in s41c s42a; do
  for fam in EXP1 EXP2 s40a2 s32; do
    queue+=("lock|re-${ck}-${fam}-p1|14|--weights ${W[$ck]} $S --opponent-weights ${O[$fam]}")
    queue+=("lock|re-${ck}-${fam}-p2|14|--weights ${O[$fam]} --opponent-weights ${W[$ck]} $OS")
  done
done
for opp in ERHEA_PI Thunder2021; do queue+=("bot|re-bs41c-${opp}|15|${opp}"); done
if [ -n "$ONLY" ]; then
  keep=()
  for spec in "${queue[@]}"; do
    rest=${spec#*|}; name=${rest%%|*}
    if grep -qx "$name" "$ONLY"; then
      [ ! -e "$OUT/ck/$name" ] || { echo "refusing: $OUT/ck/$name exists"; exit 1; }
      keep+=("$spec")
    fi
  done
  queue=("${keep[@]}")
fi

if [ "$DRY" = 1 ]; then
  printf '%s\n' "${queue[@]}" | cut -d'|' -f1-3; echo "cells ${#queue[@]}"; echo "not launched"; exit 0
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
[ ${#CORES[@]} -ge $((2 * (WAVE + SLOT0))) ] || { echo "need $((2 * (WAVE + SLOT0))) physical cores for WAVE=$WAVE"; exit 1; }
mkdir -p "$OUT/ck" /root/cells

tree() {  # fresh hardlinked copy without BlackMamba or the shared log dir
  t=/root/cells/$1; rm -rf "${t:?}"; cp -al "$ROOT" "$t"
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/third_party/FightingICE7.1/data/aiData/ERHEA_PI" \
    "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$t/third_party/FightingICE7.1/data/ai/BlackMamba.jar" "$t/third_party/FightingICE7.1/data/ai/BlackMamba"
}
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

launch() {  # launch spec slot
  spec=$1; slot=$2
  kind=${spec%%|*}; rest=${spec#*|}; name=${rest%%|*}; rest=${rest#*|}; seed=${rest%%|*}; args=${rest#*|}
  next=$((slot * 2)); port=$((34000 + next))
  tree "$name"
  if [ "$kind" = lock ]; then
    cpus=$(IFS=,; echo "${CORES[*]:$next:2}")
    ( cd /root/cells/"$name" && echo "== $name start $(date -u +%FT%TZ) cpus $cpus port $port" \
      && PYTHONPATH=$PWD taskset -c "$cpus" $PY tools/eval_bridge.py --seed "$seed" --games 100 --port "$port" \
           --honest 4 --search-threads 2 --search-lead 1 --checkpoint-dir "$OUT/ck/$name" $args \
           > "$OUT/ck/$name.log" 2>&1; echo "exit $? $name"; rm -rf "/root/cells/$name"
           echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
  else
    ours=${CORES[$next]}; jvm=${CORES[$((next + 1))]}
    ( cd /root/cells/"$name" || exit 1
      echo "== $name start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port"
      PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py --opponents "$args" --games 100 --seed "$seed" \
        --port "$port" --weights "${W[s41c]}" --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1 \
        --checkpoint-dir "$OUT/ck/$name" > "$OUT/ck/$name.log" 2>&1 &
      bp=$!; pin_java "$bp" "$jvm" & wait "$bp"; echo "exit $? $name"; wait; cd /root; rm -rf "/root/cells/$name"
      echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
  fi
}

i=0
while [ $i -lt ${#queue[@]} ]; do
  slot=0
  echo "== wave from cell $i $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  while [ $slot -lt "$WAVE" ] && [ $i -lt ${#queue[@]} ]; do
    launch "${queue[$i]}" "$((slot + SLOT0))"; i=$((i + 1)); slot=$((slot + 1))
  done
  wait
done
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
