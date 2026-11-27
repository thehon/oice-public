#!/bin/bash
# 15.3a.1b (reviewer, Henry's go 2026-11-19). Simulator, ship + deployed search vs 4 candidates and EXP1,
# 20 games per seat, one game per seed, seeds 160000 + 1000*g. Traces are counted and deleted per game.
cd "$(dirname "$0")/../../../.."
OUT=eval/research/15.3a/contrast
CK=eval/bridge_checkpoints
SHIP=$CK/s41c-ctl-d14-s101/0000000099614720.bin
TMP=${TMP_TRACE:?}
mkdir -p "$OUT/rows" "$TMP"
jobs=()
for opp in ${OPPS:-bot8 bot9 s42a self exp1}; do for seat in 0 1; do for g in $(seq 0 19); do
  jobs+=("$opp $seat $((160000 + 1000 * g))"); done; done; done
one() {
  set -- $1; opp=$1 seat=$2 seed=$3; row=$OUT/rows/$opp-p$((seat + 1))-$seed.json
  [ -s "$row" ] && return 0
  case $opp in
    bot8) o="--bot 8" ;; bot9) o="--bot 9" ;;
    s42a) o="--opponent-weights $CK/s42a-cont-d14-s102/0000000099614720.bin" ;;
    s42b) o="--opponent-weights $CK/s42b-cont-d14-s103/0000000099614720.bin" ;;
    s42c) o="--opponent-weights $CK/s42c-cont-d14-s104/0000000099614720.bin" ;;
    self) o="--opponent-weights $SHIP" ;;
    exp1) o="--opponent-weights $CK/s34a2-exp-shipsearch-s95/0000000099614720.bin" ;;
  esac
  t=$TMP/$opp-$seat-$seed; mkdir -p $t
  r=$(engine/build/env_eval --policy checkpoint --weights $SHIP $o --episodes 1 --seed $seed --seat $seat \
      --c1 ZEN --c2 ZEN --rounds 3 --round-frames 3600 --delay 14 --action-repeat 4 --policy-cadence frame \
      --print-rounds --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1 \
      --trace $t/t.json --trace-episodes 1 2>&1 | grep '^ROUNDS')
  if [ -z "$r" ]; then echo "FAIL $opp $seat $seed"; rm -rf $t; return 1; fi
  .venv/bin/python $OUT/count.py $t/t.json $seat $opp $seed "$r" > $row.tmp && mv $row.tmp $row || echo "FAIL count $opp $seat $seed"
  rm -rf $t
}
export -f one; export OUT CK SHIP TMP
echo "START $(date -u +%FT%TZ) head $(git rev-parse --short HEAD) jobs ${#jobs[@]}"
printf '%s\n' "${jobs[@]}" | xargs -P 2 -I{} bash -c 'one "{}"'
echo "DONE $(date -u +%FT%TZ) rows $(ls $OUT/rows | wc -l)"
