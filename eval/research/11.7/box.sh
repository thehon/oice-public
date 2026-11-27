#!/usr/bin/env bash
# 11.5 step 2-3 and 11.7 step 3 + guard, on one rented box (Henry, 2026-10-29: "go for rental").
# Every job runs at once in its own copy of the tree (eval_bridge holds a per-tree replay lock,
# and ERHEA_PI's learned-state dir is per tree), on its own port and its own physical cores.
# Bot cells keep the 11.4 harness: eval_bridge on one physical core (2 threads), the game JVM
# re-pinned to another. h2h is lockstep and timing-free; it gets two physical cores.
# Every comparison is within this box: the ship's own search cells are rerun here at both seeds.
set -u
MODE=${1:-all}  # all | cells: cells only, on the same cores and ports as in all
SRC=/root/oice; CELLS=/root/cells; OUT=/root/out
S=eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin
SA="--honest 4 --search-threads 2 --search-lead 1"
mkdir -p $CELLS $OUT
# Physical cores, each as "cpuA,cpuB" (its two hardware threads), in core order.
# Only cores whose threads are all in this container's affinity.
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
echo "physical cores: ${#CORES[@]}"
[ ${#CORES[@]} -ge 52 ] || { echo "need 52 physical cores"; exit 1; }
next=0; port=32000
take() { CPU_SET=${CORES[$next]}; next=$((next+1)); }
pin_java() {  # pin_java bridge_pid cpus
  while kill -0 "$1" 2>/dev/null; do
    for pid in $(pgrep -f "FightingICE.jar"); do
      p=$pid; while [ "$p" -gt 1 ]; do
        if [ "$p" = "$1" ]; then taskset -a -p -c "$2" "$pid" >/dev/null 2>&1; break; fi
        p=$(ps -o ppid= -p "$p" | tr -d ' '); [ -n "$p" ] || break
      done
    done
    sleep 2
  done
}
tree() {  # tree name -> fresh hardlinked copy (new files land in the copy only)
  rm -rf "${CELLS:?}/$1"; cp -al $SRC $CELLS/$1
  rm -rf $CELLS/$1/third_party/FightingICE7.1/data/aiData/ERHEA_PI $CELLS/$1/third_party/FightingICE7.1/log
}
cell() {  # cell name opp seed extra...
  name=$1; opp=$2; seed=$3; shift 3; id=$name-$opp; tree $id
  take; ours=$CPU_SET; take; jvm=$CPU_SET; port=$((port+1))
  ( cd $CELLS/$id || exit 1
    echo "== $id start $(date -u +%Y.%m.%d-%H.%M.%S) ours $ours jvm $jvm port $port"
    PYTHONPATH=$PWD taskset -c $ours .venv/bin/python tools/eval_bridge.py --opponents $opp --games 100 \
      --seed $seed --weights $S --checkpoint-dir ck/$name --port $port "$@" > $OUT/$id.log 2>&1 &
    bp=$!; pin_java $bp $jvm & wait $bp; echo "exit $? $id"; wait
    echo "== $id end $(date -u +%Y.%m.%d-%H.%M.%S)" ) >> $OUT/driver.log 2>&1 &
}
h2h() {  # h2h name extra...
  name=$1; shift; tree $name
  take; a=$CPU_SET; take; b=$CPU_SET; port=$((port+1))
  ( cd $CELLS/$name || exit 1
    echo "== $name start $(date -u +%Y.%m.%d-%H.%M.%S) cpus $a,$b port $port"
    PYTHONPATH=$PWD taskset -c $a,$b .venv/bin/python tools/eval_bridge.py --seed 1 --games 100 \
      --weights $S --opponent-weights $S --honest 4 --search-threads 4 --search-lead 1 \
      --checkpoint-dir ck/$name --port $port "$@" > $OUT/$name.log 2>&1
    echo "exit $? $name"; echo "== $name end $(date -u +%Y.%m.%d-%H.%M.%S)" ) >> $OUT/driver.log 2>&1 &
}
for opp in ERHEA_PI Thunder2021; do
  for seed in 1 2; do
    cell base-s$seed $opp $seed --search 3,4,16 $SA
    for c in H24:3,4,24 N6:3,6,16 K4:4,4,16; do
      cell ${c%%:*}-s$seed $opp $seed --search ${c#*:} $SA
    done
  done
  cell Q1-s2 $opp 2 --search 3,4,16 $SA --search-threat 1
done
if [ "$MODE" = all ]; then
h2h Q2-p1 --search 3,4,16 --search-threat 2 --opponent-search 3,4,16
h2h Q2-p2 --search 3,4,16 --opponent-search 3,4,16 --opponent-search-threat 2
for c in H24:3,4,24 N6:3,6,16 K4:4,4,16; do
  h2h ${c%%:*}-p1 --search ${c#*:} --opponent-search 3,4,16
  h2h ${c%%:*}-p2 --search 3,4,16 --opponent-search ${c#*:}
done
fi
echo "launched $next physical cores"
wait
echo "== done $(date -u +%FT%TZ)" >> $OUT/driver.log
