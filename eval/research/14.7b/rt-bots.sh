#!/usr/bin/env bash
# 14.7b real-time bot check (reviewer), frozen in the ticket before any game. Real time (--no-input-sync), p1,
# 100 games, seed 16, ship s41c@99614720 3,4,16 / honest 4 / lead 1:
#   S = ship as deployed (T 2);  X = S + --search-extend 4,32 at T 4.
# Cells S/X x Thunder2021/ERHEA_PI run at the same time, each on its own 8 physical cores (ours 4, JVM 4),
# each in a hardlinked tree without BlackMamba; the report JSON is copied out before the tree is removed.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
PY=.venv/bin/python
OUT=${EVAL_OUT:-$ROOT/eval/research/14.7b}
PORT0=${PORT0:-22000}
[ -d "$OUT/ck" ] && { echo "refusing: $OUT/ck exists"; exit 1; }
SHIP=eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin
B="--games 100 --weights $SHIP --search 3,4,16 --honest 4 --search-lead 1 --no-input-sync"
queue=("S-Thunder2021|$B --search-threads 2 --opponents Thunder2021"
       "X-Thunder2021|$B --search-threads 4 --search-extend 4,32 --opponents Thunder2021"
       "S-ERHEA_PI|$B --search-threads 2 --opponents ERHEA_PI"
       "X-ERHEA_PI|$B --search-threads 4 --search-extend 4,32 --opponents ERHEA_PI")
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
echo "physical cores: ${#CORES[@]}"
[ ${#CORES[@]} -ge 32 ] || { echo "need 32 physical cores"; exit 1; }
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
run_cell() {  # run_cell spec index
  name=${1%%|*}; args=${1#*|}; i=$2; port=$((PORT0 + 2 * i))
  ours=$(IFS=,; echo "${CORES[*]:$((8 * i)):4}"); jvm=$(IFS=,; echo "${CORES[*]:$((8 * i + 4)):4}")
  t=/root/cells/$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t"
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/eval/reports" "$t/third_party/FightingICE7.1/data/aiData/ERHEA_PI" \
    "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$t/third_party/FightingICE7.1/data/ai/BlackMamba.jar" "$t/third_party/FightingICE7.1/data/ai/BlackMamba"
  echo "== $name start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port" >> "$OUT/driver.log"
  ( cd "$t" && PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py --seed 16 \
      --port "$port" --checkpoint-dir "$OUT/ck/$name" $args > "$OUT/ck/$name.log" 2>&1 ) &
  bp=$!; pin_java "$bp" "$jvm" & wait "$bp"; rc=$?; wait
  n=0; for f in "$t"/eval/reports/*.json; do [ -e "$f" ] || continue; cp "$f" "$OUT/reports/$name.json"; n=$((n + 1)); done
  [ "$n" = 1 ] || { echo "report count $n $name" >> "$OUT/driver.log"; rc=99; }
  rm -rf "$t"
  { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
}
i=0; for spec in "${queue[@]}"; do run_cell "$spec" $i & i=$((i + 1)); done
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
