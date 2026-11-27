#!/usr/bin/env bash
# 12.8 (reviewer, VM): is there a development opponent on which the 12.7 pick + search does worse than
# the ship + search, as against BlackMamba? Opponents: EXP1 (s34a2) and s32, both plain, both throwers
# of BlackMamba's punish pattern (DFB / DB_BB). Ours: the pick (s39d-gen2-d14-s77@299892736) and the
# ship (s23-gen2-d8-s77@299892736), each with the shipped search (3,4,16, honest 4, lead 1, T 2) and
# plain. Lockstep (timing-free), 100 games per order, seed 6 (fresh). Two cells at a time, each in its
# own hardlinked tree (log/ lock), port and 2 cores of the 4-core VM. SLOTS=16 on a rented box: every
# cell at once, each on its own two physical cores (lscpu), as eval/research/12.4b/run.sh.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
PICK=$CK/s39d-gen2-d14-s77/0000000299892736.bin
SHIP=$CK/s23-gen2-d8-s77/0000000299892736.bin
EXP1=$CK/s34a2-exp-shipsearch-s95/0000000099614720.bin
S32=$CK/s32-exp-ship-s94/0000000099614720.bin
OUT=$ROOT/eval/research/12.8
CELLS=${CELLS:?CELLS=<scratch dir for per-cell trees>}
PY=.venv/bin/python
mkdir -p "$OUT/ck" "$CELLS"
SLOTS=${SLOTS:-2}
if [ "$SLOTS" -gt 2 ]; then
  mapfile -t PHYS < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
  [ ${#PHYS[@]} -ge $((SLOTS * 2)) ] || { echo "need $((SLOTS * 2)) physical cores"; exit 1; }
fi
cell() {  # cell slot name args...   (VM: slot 0 cores 0,1, slot 1 cores 2,3; box: two physical cores)
  slot=$1; name=$2; shift 2
  [ -s "$OUT/ck/$name/checkpoint.jsonl" ] && [ "$(wc -l < "$OUT/ck/$name/checkpoint.jsonl")" -ge 100 ] && return 0
  t=$CELLS/$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t"; rm -rf "$t/third_party/FightingICE7.1/log"
  if [ "$SLOTS" -gt 2 ]; then cores=${PHYS[$((slot * 2))]},${PHYS[$((slot * 2 + 1))]}
  else cores=$((slot * 2)),$((slot * 2 + 1)); fi
  port=$((33700 + slot))
  echo "== $name start $(date -u +%FT%TZ) cores $cores port $port" >> "$OUT/driver.log"
  ( cd "$t" && PYTHONPATH=$PWD taskset -c $cores $PY tools/eval_bridge.py --seed 6 --games 100 --port $port \
      --honest 4 --search-threads 2 --search-lead 1 --checkpoint-dir "$OUT/ck/$name" "$@" > "$OUT/ck/$name.log" 2>&1 )
  echo "exit $? $name $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  rm -rf "${t:?}"
}
jobs_for() {  # the cells, in order, as "name|args"
  for opp in exp1 s32; do o=$EXP1; [ $opp = s32 ] && o=$S32
    for who in pick ship; do w=$PICK; [ $who = ship ] && w=$SHIP
      echo "$who-S-$opp-p1|--weights $w --search 3,4,16 --opponent-weights $o"
      echo "$who-S-$opp-p2|--weights $o --opponent-weights $w --opponent-search 3,4,16"
      echo "$who-plain-$opp-p1|--weights $w --opponent-weights $o"
      echo "$who-plain-$opp-p2|--weights $o --opponent-weights $w"
    done
  done
}
mapfile -t JOBS < <(jobs_for)
run_slot() {  # every SLOTS-th job, so the slots share the list
  slot=$1
  for ((i = slot; i < ${#JOBS[@]}; i += SLOTS)); do
    name=${JOBS[$i]%%|*}; args=${JOBS[$i]#*|}
    # shellcheck disable=SC2086
    cell "$slot" "$name" $args
  done
}
for ((k = 0; k < SLOTS; k++)); do run_slot $k & done; wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
