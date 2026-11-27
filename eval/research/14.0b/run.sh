#!/usr/bin/env bash
# 14.0b matched block. Reviewer-frozen before any game. One box, one batch.
# 48 lockstep cells and 12 outside-bot cells, two physical cores each (120),
# on a host with at least 128. Search is 3,4,16 / honest 4 / lead 1 / T 2.
# Learned families are plain and sampled. Lockstep seed 14, bots seed 15.
# Executing this script without DRY=1 launches the games. The runner does not.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
OUT=${MATCHED_OUT:-$ROOT/eval/research/14.0b/matched}
PY=.venv/bin/python
STEP=0000000099614720
DRY=${DRY:-0}

if [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then
  echo "refusing: $OUT already has output"
  exit 1
fi

declare -A W F
W[s41c]=$CK/s41c-ctl-d14-s101/$STEP.bin
W[old_ship]=$CK/s23-gen2-d8-s77/0000000299892736.bin
W[s42a]=$CK/s42a-cont-d14-s102/$STEP.bin
W[pick]=$CK/s39d-gen2-d14-s77/0000000299892736.bin
W[s42b]=$CK/s42b-cont-d14-s103/$STEP.bin
W[s42c]=$CK/s42c-cont-d14-s104/$STEP.bin
F[EXP1]=$CK/s34a2-exp-shipsearch-s95/$STEP.bin
F[EXP2]=$CK/s40b2-exp-picksearch-fromexp1-s99/$STEP.bin
F[s40a2]=$CK/s40a2-exp-picksearch-frompick-s99/$STEP.bin
F[s32]=$CK/s32-exp-ship-s94/$STEP.bin
for path in "${W[@]}" "${F[@]}"; do
  [ -s "$path" ] || { echo "missing $path"; exit 1; }
done

queue=()
for ck in s41c old_ship s42a pick s42b s42c; do
  for fam in EXP1 EXP2 s40a2 s32; do
    queue+=("lock|${ck}-${fam}-p1|--weights ${W[$ck]} --search 3,4,16 --opponent-weights ${F[$fam]}")
    queue+=("lock|${ck}-${fam}-p2|--weights ${F[$fam]} --opponent-weights ${W[$ck]} --opponent-search 3,4,16")
  done
  for opp in ERHEA_PI Thunder2021; do
    queue+=("bot|${ck}|${opp}")
  done
done

if [ "$DRY" = 1 ]; then
  echo "cells ${#queue[@]}"
  echo "cores $((${#queue[@]} * 2))"
  echo "not launched"
  exit 0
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
next=${CORE0:-0}
[ ${#CORES[@]} -ge 128 ] || { echo "need at least 128 physical cores"; exit 1; }
[ ${#CORES[@]} -ge $((next + 120)) ] || { echo "need CORE0 + 120 physical cores"; exit 1; }
mkdir -p "$OUT/ck" /root/cells

tree() {  # fresh hardlinked copy; the audited opponent is not in the cell bundle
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

for spec in "${queue[@]}"; do
  kind=${spec%%|*}; rest=${spec#*|}
  if [ "$kind" = lock ]; then
    name=${rest%%|*}; args=${rest#*|}
    tree "$name"
    cpus=$(IFS=,; echo "${CORES[*]:$next:2}"); port=$((32000 + next)); next=$((next + 2))
    ( cd /root/cells/"$name" && echo "== $name start $(date -u +%FT%TZ) cpus $cpus port $port" \
      && PYTHONPATH=$PWD taskset -c "$cpus" $PY tools/eval_bridge.py --seed 14 --games 100 --port "$port" \
           --honest 4 --search-threads 2 --search-lead 1 --checkpoint-dir "$OUT/ck/$name" $args \
           > "$OUT/ck/$name.log" 2>&1; echo "exit $? $name"; echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
  else
    ck=${rest%%|*}; opp=${rest#*|}
    id=b${ck}-${opp}
    tree "$id"
    ours=${CORES[$next]}; jvm=${CORES[$((next + 1))]}; port=$((32000 + next)); next=$((next + 2))
    ( cd /root/cells/"$id" || exit 1
      echo "== $id start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port"
      PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py --opponents "$opp" --games 100 --seed 15 \
        --port "$port" --weights "${W[$ck]}" --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1 \
        --checkpoint-dir "$OUT/ck/b${ck}" > "$OUT/ck/$id.log" 2>&1 &
      bp=$!; pin_java "$bp" "$jvm" & wait "$bp"; echo "exit $? $id"; wait
      echo "== $id end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
  fi
done
echo "launched through physical core $next"
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
