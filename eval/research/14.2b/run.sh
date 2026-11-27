#!/usr/bin/env bash
# 14.2b override screen (reviewer, 2026-11-07). The frozen plan is in the 14.2b
# ticket. s41c weights in every arm: plain, searched (shipped), robust_equal
# (primary), robust_full (extra-budget diagnostic). 64 cells, two physical cores
# each, one wave. DRY=1 lists cells. ONLY=<file> reruns named cells into an
# existing OUT. SLOT0=n offsets cores and ports. Each cell tree is removed at
# cell end (replay logs filled the disk in 14.0b phase 2).
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
OUT=${OUT14B:-$ROOT/eval/research/14.2b/run}
PY=.venv/bin/python
STEP=0000000099614720
DRY=${DRY:-0}
WAVE=${WAVE:-64}
ONLY=${ONLY:-}
SLOT0=${SLOT0:-0}

if [ -z "$ONLY" ] && [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then
  echo "refusing: $OUT already has output"; exit 1
fi

W=$CK/s41c-ctl-d14-s101/$STEP.bin
MODELS="self:1,$CK/s32-exp-ship-s94/$STEP.bin:1,$CK/s40a2-exp-picksearch-frompick-s99/$STEP.bin:1,$CK/s39d-gen2-d14-s77/0000000299892736.bin:1"
declare -A F
for arm in s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 \
           s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 \
           s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 \
           s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118; do
  F[${arm%%-*}]=$CK/$arm/$STEP.bin
done
for path in "$W" "${F[@]}" $CK/s32-exp-ship-s94/$STEP.bin $CK/s40a2-exp-picksearch-frompick-s99/$STEP.bin \
            $CK/s39d-gen2-d14-s77/0000000299892736.bin; do
  [ -s "$path" ] || { echo "missing $path"; exit 1; }
done

# Our-side flags as P1 (ours) and as P2 (theirs), per arm.
declare -A P1 P2
P1[plain]="--weights $W"
P2[plain]="--opponent-weights $W"
P1[searched]="--weights $W --search 3,4,16"
P2[searched]="--opponent-weights $W --opponent-search 3,4,16"
for b in equal full; do
  P1[robust_$b]="--weights $W --search 3,4,16 --search-opponent-models $MODELS --robust-override --robust-budget $b"
  P2[robust_$b]="--opponent-weights $W --opponent-search 3,4,16 --opponent-search-opponent-models $MODELS --opponent-robust-override --opponent-robust-budget $b"
done

queue=()   # kind|name|seed|games|args
for arm in plain searched robust_equal; do
  for fam in s43a s43b s43c s43d s43e s43f s43g s43h; do
    queue+=("lock|f-$arm-$fam-p1|14|100|${P1[$arm]} --opponent-weights ${F[$fam]}")
    queue+=("lock|f-$arm-$fam-p2|14|100|--weights ${F[$fam]} ${P2[$arm]}")
  done
  for bot in ERHEA_PI Thunder2021; do
    queue+=("bot|b-$arm-$bot|15|100|--opponents $bot ${P1[$arm]}")
  done
done
queue+=("lock|h2h-p1|14|100|${P1[robust_equal]} --opponent-weights $W --opponent-search 3,4,16")
queue+=("lock|h2h-p2|14|100|--weights $W --search 3,4,16 ${P2[robust_equal]}")
for fam in s43a s43c s43e s43g; do
  queue+=("lock|x-full-$fam-p1|14|30|${P1[robust_full]} --opponent-weights ${F[$fam]}")
  queue+=("lock|x-full-$fam-p2|14|30|--weights ${F[$fam]} ${P2[robust_full]}")
done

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
  printf '%s\n' "${queue[@]}" | cut -d'|' -f1-4; echo "cells ${#queue[@]}"; echo "not launched"; exit 0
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
[ ${#CORES[@]} -ge $((2 * (WAVE + SLOT0))) ] || { echo "need $((2 * (WAVE + SLOT0))) physical cores"; exit 1; }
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
  kind=${spec%%|*}; rest=${spec#*|}; name=${rest%%|*}; rest=${rest#*|}
  seed=${rest%%|*}; rest=${rest#*|}; games=${rest%%|*}; args=${rest#*|}
  next=$((slot * 2)); port=$((34000 + next))
  tree "$name"
  common="--seed $seed --games $games --port $port --honest 4 --search-threads 2 --search-lead 1 --checkpoint-dir $OUT/ck/$name"
  if [ "$kind" = lock ]; then
    cpus=$(IFS=,; echo "${CORES[*]:$next:2}")
    ( cd /root/cells/"$name" && echo "== $name start $(date -u +%FT%TZ) cpus $cpus port $port" \
      && PYTHONPATH=$PWD taskset -c "$cpus" $PY tools/eval_bridge.py $common $args \
           > "$OUT/ck/$name.log" 2>&1; echo "exit $? $name"; cd /root; rm -rf "/root/cells/$name"
      echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
  else
    ours=${CORES[$next]}; jvm=${CORES[$((next + 1))]}
    ( cd /root/cells/"$name" || exit 1
      echo "== $name start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port"
      PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py $common $args > "$OUT/ck/$name.log" 2>&1 &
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
