#!/bin/bash
# 17.6a. The qualification games. The runner prepares this; the reviewer runs it (simulator, plain play, no search, no new
# training) on Henry's go, after the style arms in sweeps/s53.json have trained, and on a box if the VM is short of room.
# Each agent (the style arms' final checkpoints, the siblings s42a/b/c, and the ship itself as the reference) plays the PLAIN
# ship, both seats, GAMES games a seat, one 3-round game per seed, seeds 530000 + 1000 g. Every trace is counted by
# count_style.py and deleted. Rows land in $OUT/rows/<agent>/p<seat>-<seed>.json. Resumable: a row that exists is skipped.
#   DRY=1 bash eval/research/17.6/qualify.sh     lists the jobs
#   TMP_TRACE=/path/with/space bash eval/research/17.6/qualify.sh
set -u
cd "$(dirname "$0")/../../.."
OUT=${OUT:-eval/research/17.6/qualify}
CK=${CK:-eval/bridge_checkpoints}
SHIPRUN=s41c-ctl-d14-s101
STYLES=${STYLES:-"s53a-style-d14-s1201 s53b-style-d14-s1202 s53c-style-d14-s1203 s53d-style-d14-s1204"}
SIBLINGS=${SIBLINGS:-"s42a-cont-d14-s102 s42b-cont-d14-s103 s42c-cont-d14-s104"}
AGENTS=${AGENTS:-"$STYLES $SIBLINGS $SHIPRUN"}
GAMES=${GAMES:-50}
FINAL=${FINAL:-0000000099614720}
jobs=()
for agent in $AGENTS; do for seat in 0 1; do for g in $(seq 0 $((GAMES - 1))); do
  jobs+=("$agent $seat $((530000 + 1000 * g))"); done; done; done
if [ "${DRY:-0}" = 1 ]; then
  printf '%s\n' "${jobs[@]}" | head -${DRY_LINES:-6}; echo "jobs ${#jobs[@]} out $OUT"; exit 0
fi
TMP=${TMP_TRACE:?set TMP_TRACE to a directory with room for one trace per worker}
mkdir -p "$OUT/rows" "$TMP"
one() {
  set -- $1; agent=$1 seat=$2 seed=$3
  row=$OUT/rows/$agent/p$((seat + 1))-$seed.json
  [ -s "$row" ] && return 0
  mkdir -p "$OUT/rows/$agent"
  w=$CK/$agent/$FINAL.bin; o=$CK/$SHIPRUN/$FINAL.bin
  [ -s "$w" ] && [ -s "$o" ] || { echo "MISSING $agent"; return 1; }
  t=$TMP/$agent-$seat-$seed; mkdir -p $t
  r=$(engine/build/env_eval --policy checkpoint --weights $w --opponent-weights $o --episodes 1 --seed $seed --seat $seat \
      --c1 ZEN --c2 ZEN --rounds 3 --round-frames 3600 --delay 14 --action-repeat 4 --policy-cadence frame \
      --print-rounds --trace $t/t.json --trace-episodes 1 2>&1 | grep '^ROUNDS')
  if [ -z "$r" ]; then echo "FAIL $agent $seat $seed"; rm -rf $t; return 1; fi
  .venv/bin/python eval/research/17.6/count_style.py $t/t.json $seat $agent $seed "$r" > $row.tmp && mv $row.tmp $row \
    || echo "FAIL count $agent $seat $seed"
  rm -rf $t
}
export -f one; export OUT CK SHIPRUN TMP FINAL
printf '%s\n' "${jobs[@]}" | xargs -P "${PARALLEL:-8}" -I{} bash -c 'one "{}"'
echo "done $(find $OUT/rows -name '*.json' | wc -l) rows"
