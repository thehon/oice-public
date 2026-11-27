#!/usr/bin/env bash
# 14.4d gate 1 (reviewer), frozen in the ticket. Real time (--no-input-sync),
# p1, ship s41c@99614720 3,4,16 / honest 4 / lead 1 against MctsAi23i,
# 10 games, seed 15. Cells one at a time: our side on 4 physical cores, the
# JVM pinned to 4 others. A at T 2,4; batched B at caps 64,48,32 x T 2,4.
# Each cell runs in a hardlinked tree without BlackMamba; its report JSON is
# copied out before the tree is removed. DRY=1 lists.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
PY=.venv/bin/python
OUT=${EVAL_OUT:-$ROOT/eval/research/14.4d/gate1}
DRY=${DRY:-0}
PORT0=${PORT0:-21000}
if [ "$DRY" != 1 ] && [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then
  echo "refusing: $OUT already has output"; exit 1
fi
SHIP=$CK/s41c-ctl-d14-s101/0000000099614720.bin
queue=()
for T in 2 4; do
  base="--games 10 --weights $SHIP --search 3,4,16 --honest 4 --search-threads $T --search-lead 1 --opponents MctsAi23i --no-input-sync"
  queue+=("A-T$T|$base")
  for cap in 64 48 32; do queue+=("B$cap-T$T|$base --search-extend 4,$cap"); done
done
if [ "$DRY" = 1 ]; then printf '%s\n' "${queue[@]}"; echo "cells ${#queue[@]}"; exit 0; fi
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
echo "physical cores: ${#CORES[@]} cells: ${#queue[@]}"
[ ${#CORES[@]} -ge 8 ] || { echo "need 8 physical cores"; exit 1; }
ours=$(IFS=,; echo "${CORES[*]:0:4}"); jvm=$(IFS=,; echo "${CORES[*]:4:4}")
mkdir -p "$OUT/ck" "$OUT/reports" /root/cells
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
i=0
for spec in "${queue[@]}"; do
  name=${spec%%|*}; args=${spec#*|}; port=$((PORT0 + 2 * i))
  t=/root/cells/$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t"
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/eval/reports" \
    "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$t/third_party/FightingICE7.1/data/ai/BlackMamba.jar" "$t/third_party/FightingICE7.1/data/ai/BlackMamba"
  echo "== $name start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port" >> "$OUT/driver.log"
  ( cd "$t" && PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py --seed 15 \
      --port "$port" --checkpoint-dir "$OUT/ck/$name" $args > "$OUT/ck/$name.log" 2>&1 ) &
  bp=$!; pin_java "$bp" "$jvm" & wait "$bp"; rc=$?; wait
  n=0; for f in "$t"/eval/reports/*.json; do [ -e "$f" ] || continue; cp "$f" "$OUT/reports/$name.json"; n=$((n + 1)); done
  [ "$n" = 1 ] || { echo "report count $n $name" >> "$OUT/driver.log"; rc=99; }
  rm -rf "$t"
  { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
  i=$((i + 1))
done
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
