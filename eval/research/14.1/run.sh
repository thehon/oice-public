#!/usr/bin/env bash
# 14.1a frozen corpus. One box, one batch. Both strata go through eval_bridge
# (plain has no --search). 60 cells, 10 games, seed 141 + game, two physical
# cores per cell (120) on a host with at least 128. Search is 3,4,16 /
# honest 4 / lead 1 / T 2 on the source side only.
# Each game's exit is recorded. DRY=1 prints the batch and creates nothing.
# The runner does not launch it.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
OUT=$ROOT/eval/research/14.1/capture
PY=.venv/bin/python
STEP=0000000099614720
OLD=0000000299892736
DRY=${DRY:-0}
export LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

if [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then
  echo "refusing: $OUT already has output"
  exit 1
fi

declare -A W
W[s41c]=$CK/s41c-ctl-d14-s101/$STEP.bin
W[s42a]=$CK/s42a-cont-d14-s102/$STEP.bin
W[pick]=$CK/s39d-gen2-d14-s77/$OLD.bin
W[s32]=$CK/s32-exp-ship-s94/$STEP.bin
W[s40a2]=$CK/s40a2-exp-picksearch-frompick-s99/$STEP.bin
W[EXP1]=$CK/s34a2-exp-shipsearch-s95/$STEP.bin
W[EXP2]=$CK/s40b2-exp-picksearch-fromexp1-s99/$STEP.bin
W[s39b2]=$CK/s39b2-gen2-d14-s75/$OLD.bin
for path in "${W[@]}"; do
  [ -s "$path" ] || { echo "missing $path"; exit 1; }
done

queue=()
for source in s41c s42a pick; do
  for stratum in plain search; do
    for seat in 0 1; do
      for opp in s32 s40a2 EXP1 EXP2 s39b2; do
        queue+=("${source}-${stratum}-${opp}-s${seat}|${stratum}|${seat}|${source}|${opp}")
      done
    done
  done
done

if [ "$DRY" = 1 ]; then
  echo "cells ${#queue[@]}"
  echo "games $((${#queue[@]} * 10))"
  echo "cores $((${#queue[@]} * 2))"
  echo "seed 141"
  echo "out $OUT"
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
mkdir -p "$OUT" /root/cells

tree() {
  t=/root/cells/$1; rm -rf "${t:?}"; cp -al "$ROOT" "$t"
  rm -rf "$t/third_party/FightingICE7.1/log" \
    "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$t/third_party/FightingICE7.1/data/ai/BlackMamba.jar" "$t/third_party/FightingICE7.1/data/ai/BlackMamba"
}

for spec in "${queue[@]}"; do
  IFS='|' read -r name stratum seat source opp <<<"$spec"
  cpus=$(IFS=,; echo "${CORES[*]:$next:2}"); port=$((32000 + next)); next=$((next + 2))
  tree "$name"
  if [ "$stratum" = search ] && [ "$seat" = 0 ]; then
    extra="--search 3,4,16 --honest 4 --search-threads 2 --search-lead 1"
  elif [ "$stratum" = search ]; then
    extra="--opponent-search 3,4,16 --honest 4 --search-threads 2 --search-lead 1"
  else
    extra=""
  fi
  if [ "$seat" = 0 ]; then
    weights="${W[$source]}"
    opponent="${W[$opp]}"
  else
    weights="${W[$opp]}"
    opponent="${W[$source]}"
  fi
  split=train
  case "$opp" in
    EXP1|EXP2) split=calibration ;;
    s39b2) split=reserved ;;
  esac
  ( cd /root/cells/"$name" || exit 1
    echo "== $name start $(date -u +%FT%TZ) cpus $cpus port $port"
    bad=0
    for g in 0 1 2 3 4 5 6 7 8 9; do
      seed=$((141 + g))
      dir="$OUT/$name/captures/g$g/game"
      mkdir -p "$dir"
      PYTHONPATH=$PWD taskset -c "$cpus" $PY tools/eval_bridge.py --games 1 --seed "$seed" \
        --rounds 3 --round-frames 3600 --port "$port" --c1 ZEN --c2 ZEN \
        --weights "$weights" --opponent-weights "$opponent" --capture-dir "$dir" \
        $extra > "$OUT/$name/g$g.log" 2>&1
      rc=$?
      echo "exit $rc $name game $g"
      if [ "$rc" -ne 0 ]; then bad=1; continue; fi
      PYTHONPATH=$PWD $PY tools/research14_probe.py --seal "$dir" \
        --game-id "$name-g$g" --source "$source" --stratum "$stratum" --seat "$seat" \
        --opponent "$opp" --split "$split" --seed "$seed" --rounds 3 --round-frames 3600 \
        --weights "$weights" --opponent-weights "$opponent" >> "$OUT/$name/g$g.log" 2>&1
      rc=$?
      echo "exit $rc $name game $g seal"
      if [ "$rc" -ne 0 ]; then bad=1; fi
    done
    echo "== $name end $(date -u +%FT%TZ)"
    exit "$bad"
  ) >> "$OUT/driver.log" 2>&1 &
done
echo "launched through physical core $next"
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
echo "score with: PYTHONPATH=. $PY tools/research14_probe.py --score $OUT"
