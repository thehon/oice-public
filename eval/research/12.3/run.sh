#!/usr/bin/env bash
# 12.3 (reviewer): is there an exploiter of ship+search? The 11.0 harness: eval_bridge
# lockstep, the ship with the shipped search (3,4,16, honest 4, T4, lead 1) against each
# s34 arm plain (its sidecar's sampling), 200 games per order.
#   ./run.sh screen      seed 1, both arms, both orders (the pre-registered screen)
#   ./run.sh diag        seed 1, each arm against the plain ship and against s32 (diagnostics)
#   ./run.sh confirm ARM seed 2, the one picked arm, both orders (the "found" test)
# PAR=1 runs every cell at once, each in its own hardlinked tree on its own 2 physical
# cores (a rented box, as eval/research/11.7/box.sh); PAR=0 (default) runs them in turn.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
MODE=${1:?screen|diag|confirm ARM}
CK=eval/bridge_checkpoints
STEP=0000000099614720
SHIP=$CK/s23-gen2-d8-s77/0000000299892736.bin
S32=$CK/s32-exp-ship-s94/0000000099614720.bin
ARMS=(${ARMS:-s34a2-exp-shipsearch-s95 s34b2-exp-shipsearch-s32-s95})  # ARMS="id" runs one arm
OUT=$ROOT/eval/research/12.3
PY=.venv/bin/python
SA="--honest 4 --search-threads 4 --search-lead 1"
PAR=${PAR:-0}
mkdir -p "$OUT/ck"
if [ "$PAR" = 1 ]; then
  mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
fi
next=${CORE0:-0}  # first physical-core index, so separate calls on one box do not share cores
cell() {  # cell name seed args...
  name=$1; seed=$2; shift 2
  if [ "$PAR" = 1 ]; then
    a=${CORES[$next]}; b=${CORES[$((next+1))]}; port=$((32000 + next)); next=$((next+2))
    tree=/root/cells/$name; rm -rf "${tree:?}"; cp -al "$ROOT" "$tree"
    # A hardlinked log/ would share eval_bridge's fixture lock (and replays) across cells.
    rm -rf "$tree/third_party/FightingICE7.1/log"
    ( cd "$tree" && echo "== $name start $(date -u +%FT%TZ) cpus $a,$b" \
      && PYTHONPATH=$PWD taskset -c $a,$b $PY tools/eval_bridge.py --seed $seed --games 200 \
           --port $port --checkpoint-dir "$OUT/ck/$name" "$@" > "$OUT/ck/$name.log" 2>&1; \
      echo "exit $? $name"; echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
  else
    echo "== $name start $(date -u +%FT%TZ)" >> "$OUT/driver.log"
    PYTHONPATH=$PWD $PY tools/eval_bridge.py --seed $seed --games 200 \
      --checkpoint-dir "$OUT/ck/$name" "$@" > "$OUT/ck/$name.log" 2>&1
    echo "exit $? $name"; echo "== $name end $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  fi
}
# Order p1: the exploiter is P1. Order p2: the ship+search is P1 and the exploiter is P2.
vs_search() {  # vs_search tag arm seed
  w=$CK/$2/$STEP.bin
  cell "$1-p1" "$3" --weights "$w" --opponent-weights "$SHIP" --opponent-search 3,4,16 $SA
  cell "$1-p2" "$3" --weights "$SHIP" --search 3,4,16 $SA --opponent-weights "$w"
}
case "$MODE" in
  screen)  for arm in "${ARMS[@]}"; do vs_search "screen-${arm%%-*}" "$arm" 1; done ;;
  diag)    for arm in "${ARMS[@]}"; do w=$CK/$arm/$STEP.bin; t=${arm%%-*}
             cell "plain-$t-p1" 1 --weights "$w" --opponent-weights "$SHIP"
             cell "plain-$t-p2" 1 --weights "$SHIP" --opponent-weights "$w"
             cell "s32-$t-p1" 1 --weights "$w" --opponent-weights "$S32"
             cell "s32-$t-p2" 1 --weights "$S32" --opponent-weights "$w"
           done ;;
  confirm) arm=${2:?confirm needs the picked arm id}; vs_search "confirm-${arm%%-*}" "$arm" 2 ;;
  *) echo "mode is screen, diag or confirm ARM"; exit 2 ;;
esac
wait
echo "== $MODE done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
