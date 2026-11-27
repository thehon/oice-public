#!/bin/bash
# 16.12a. The guard rail: does the arm still throw STAND_D_DB_BB against a Thunder-like opponent it did not train on?
# Each arm (the D arms, the 16.10b C arms and the ship, the ship with its deployed search 3,4,16 honest 4 threads 2 lead 1)
# plays s42b and s42c as plain opponents, both seats, 20 games per seat each, one game per seed, seeds 160000 + 1000 g,
# the setup of 15.3a.1b (eval/research/15.3a/contrast/run.sh). Every trace is counted ship side by that directory's
# count.py and deleted. Rows land in $OUT/rows/<arm>/<opp>-p<seat>-<seed>.json. Resumable: a row that exists is skipped.
#   DRY=1 bash eval/research/16.12/guard.sh     lists the jobs
#   TMP_TRACE=/path/with/space bash eval/research/16.12/guard.sh
set -u
cd "$(dirname "$0")/../../.."
OUT=${OUT:-eval/research/16.12/guard}
CK=${CK:-eval/bridge_checkpoints}
SHIPRUN=s41c-ctl-d14-s101
ARMS=${ARMS:-"s52a-D-d14-s181 s52b-D-d14-s182 s52c-D-d14-s183 s52d-D-d14-s184 s52e-D-d14-s185 s49a-C-d14-s181 s49b-C-d14-s182 s49c-C-d14-s183 s49d-C-d14-s184 s49e-C-d14-s185 $SHIPRUN"}
OPPS=${OPPS:-"s42b s42c"}
GAMES=${GAMES:-20}
SEED_BASE=${SEED_BASE:-160000}   # 17.1b plays the same rail at 171200 + 1000 g
jobs=()
for arm in $ARMS; do for opp in $OPPS; do for seat in 0 1; do for g in $(seq 0 $((GAMES - 1))); do
  jobs+=("$arm $opp $seat $((SEED_BASE + 1000 * g))"); done; done; done; done
if [ "${DRY:-0}" = 1 ]; then
  printf '%s\n' "${jobs[@]}" | head -${DRY_LINES:-6}; echo "jobs ${#jobs[@]} out $OUT"; exit 0
fi
TMP=${TMP_TRACE:?set TMP_TRACE to a directory with room for one trace per worker}
mkdir -p "$OUT/rows" "$TMP"
one() {
  set -- $1; arm=$1 opp=$2 seat=$3 seed=$4
  row=$OUT/rows/$arm/$opp-p$((seat + 1))-$seed.json
  [ -s "$row" ] && return 0
  mkdir -p "$OUT/rows/$arm"
  w=$CK/$arm/0000000099614720.bin
  o=$CK/$(case $opp in s42b) echo s42b-cont-d14-s103;; s42c) echo s42c-cont-d14-s104;; esac)/0000000099614720.bin
  [ -s "$w" ] && [ -s "$o" ] || { echo "MISSING $arm $opp"; return 1; }
  t=$TMP/$arm-$opp-$seat-$seed; mkdir -p $t
  r=$(engine/build/env_eval --policy checkpoint --weights $w --opponent-weights $o --episodes 1 --seed $seed --seat $seat \
      --c1 ZEN --c2 ZEN --rounds 3 --round-frames 3600 --delay 14 --action-repeat 4 --policy-cadence frame \
      --print-rounds --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1 \
      --trace $t/t.json --trace-episodes 1 2>&1 | grep '^ROUNDS')
  if [ -z "$r" ]; then echo "FAIL $arm $opp $seat $seed"; rm -rf $t; return 1; fi
  .venv/bin/python eval/research/15.3a/contrast/count.py $t/t.json $seat $opp $seed "$r" > $row.tmp && mv $row.tmp $row \
    || echo "FAIL count $arm $opp $seat $seed"
  rm -rf $t
}
export -f one; export OUT CK TMP
echo "START $(date -u +%FT%TZ) head $(git rev-parse --short HEAD) jobs ${#jobs[@]}"
printf '%s\n' "${jobs[@]}" | xargs -P ${PARALLEL:-2} -I{} bash -c 'one "{}"'
echo "DONE $(date -u +%FT%TZ) rows $(find $OUT/rows -name '*.json' | wc -l)"
