#!/usr/bin/env bash
# 14.7 BlackMamba audit (reviewer), frozen in the ticket before any game. Two arms, 100 games each, seed 3,
# input-synced as every earlier BlackMamba audit (12.11, 13.2), run at the same time on separate physical cores:
#   S  = the ship as deployed: s41c@99614720, search 3,4,16 / honest 4 / lead 1 / T 2
#   X  = S with --search-extend 4,32 and T 4 (14.4d gate 2 CONFIRMED)
# Each arm: our process on 4 physical cores, its JVM (and so BlackMamba) on 4 more. Same JVM cores per arm.
set -u
cd "$(dirname "$0")/../../.."
OUT=eval/research/14.7
W=eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin
PY=.venv/bin/python
export PYTHONPATH=$PWD
[ -n "$(ls -A $OUT/bm 2>/dev/null)" ] && { echo "refusing: $OUT/bm has output"; exit 1; }
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
[ ${#CORES[@]} -ge 16 ] || { echo "need 16 physical cores, have ${#CORES[@]}"; exit 1; }
cpus() { (IFS=,; echo "${CORES[*]:$1:4}"); }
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
arm() {  # arm name first_core port extra_args
  echo "== $1 start $(date -u +%FT%TZ) ours $(cpus $2) jvm $(cpus $(($2 + 4)))"
  taskset -c "$(cpus $2)" $PY tools/eval_bridge.py --opponents BlackMamba --games 100 --seed 3 --port $3 \
    --weights $W --checkpoint-dir $OUT/bm/$1 --search 3,4,16 --honest 4 --search-lead 1 $4 > $OUT/bm-$1.log 2>&1 &
  local bp=$!; pin_java $bp "$(cpus $(($2 + 4)))" &
  wait $bp; echo "exit $? $1 $(date -u +%FT%TZ)"; wait
}
sha256sum third_party/comp_ais/BlackMamba.jar $W
arm S 0 33700 "--search-threads 2" &
arm X 8 33720 "--search-threads 4 --search-extend 4,32" &
wait
grep "EVAL BRIDGE" $OUT/bm-S.log $OUT/bm-X.log
echo "== done $(date -u +%FT%TZ)"
