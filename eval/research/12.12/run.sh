#!/usr/bin/env bash
# 12.12 development cell (reviewer, pre-registered 2026-11-03 in ARCHITECTURE_IMPLEMENTATION 12.12, before
# any 12.11 screen result): the pick plain against ship + search, lockstep, 200 per order, seed 12.
# The pick is P1 in p1 and P2 in p2. Runs on the 12.11 box's spare physical cores (CORE0, W each).
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
PICK=$CK/s39d-gen2-d14-s77/0000000299892736.bin
SHIP=$CK/s23-gen2-d8-s77/0000000299892736.bin
OUT=$ROOT/eval/research/12.12
PY=.venv/bin/python
for f in "$PICK" "$SHIP"; do [ -s "$f" ] || { echo "missing $f"; exit 1; }; done
mkdir -p "$OUT/ck" /root/cells
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
next=${CORE0:-96}
W=${W:-4}
[ ${#CORES[@]} -ge $((next + 2 * W)) ] || { echo "need CORE0 + $((2 * W)) physical cores"; exit 1; }
h2h() {
  name=$1; shift; t=/root/cells/p12-$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t"
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/third_party/FightingICE7.1/data/aiData/ERHEA_PI"
  cpus=$(IFS=,; echo "${CORES[*]:$next:$W}"); port=$((34000 + next)); next=$((next+W))
  ( cd "$t" && echo "== $name start $(date -u +%FT%TZ) cpus $cpus port $port" \
    && PYTHONPATH=$PWD taskset -c $cpus $PY tools/eval_bridge.py --seed 12 --games 200 --port $port \
         --honest 4 --search-threads 4 --search-lead 1 --checkpoint-dir "$OUT/ck/$name" "$@" \
         > "$OUT/ck/$name.log" 2>&1; echo "exit $? $name"; echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
}
h2h plain-p1 --weights "$PICK" --opponent-weights "$SHIP" --opponent-search 3,4,16
h2h plain-p2 --weights "$SHIP" --search 3,4,16 --opponent-weights "$PICK"
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
