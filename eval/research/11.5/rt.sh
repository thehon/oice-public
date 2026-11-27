#!/usr/bin/env bash
# 11.5 step 1: real time at T = 4, L = 1 (8.10e method). Ship s23-s77 @299892736 (sampled) vs
# MctsAi23i, 10 games, seed 1, --no-input-sync (the jar does not wait). Bar: frames over 16.67 ms
# <= 1 % (8.10r). The shipped 3,4,16 is re-measured as today's reference.
set -u
cd "$(dirname "$0")/../../.."
S=eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin
OUT=eval/research/11.5/rt
mkdir -p $OUT
export PYTHONPATH=$PWD
for c in ship:3,4,16 H24:3,4,24 N6:3,6,16 K4:4,4,16; do
  name=${c%%:*}; knh=${c#*:}
  echo "== $name $knh start $(date -u +%FT%TZ)"
  .venv/bin/python tools/eval_bridge.py --opponents MctsAi23i --games 10 --seed 1 --weights $S \
    --search $knh --honest 4 --search-threads 4 --search-lead 1 --no-input-sync \
    --checkpoint-dir $OUT/$name > $OUT/$name.log 2>&1
  echo "exit $?"
  grep "EVAL BRIDGE" $OUT/$name.log
done
echo "== done $(date -u +%FT%TZ)"
