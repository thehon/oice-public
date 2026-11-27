#!/usr/bin/env bash
# 9.4d review: s23-s77 @299892736, sampled sidecar, no search, seed 1, 30 games per entry.
# Five shimmed entries now get roundEnd; ERHEA_PI and RHEA_PI fresh (model wiped per game);
# then ERHEA_PI 30 games in one JVM with --keep-opponent-state, from an empty model.
set -u
cd "$(dirname "$0")/../../.."
export PYTHONPATH=$PWD
S=eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin
OUT=eval/research/9.4d
echo "== fresh $(date -u +%FT%TZ)"
.venv/bin/python tools/eval_bridge.py --opponents Thunder2021,TeraThunder,Thunder,KotlinTestAgent,JayBot_GM,ERHEA_PI,RHEA_PI \
  --games 30 --seed 1 --weights $S --checkpoint-dir $OUT/sample > $OUT/sample.log 2>&1; echo "exit $?"
grep "EVAL BRIDGE" $OUT/sample.log
rm -rf third_party/FightingICE7.1/data/aiData/ERHEA_PI
echo "== kept $(date -u +%FT%TZ)"
.venv/bin/python tools/eval_bridge.py --opponents ERHEA_PI --keep-opponent-state \
  --games 30 --seed 1 --weights $S --checkpoint-dir $OUT/kept > $OUT/kept.log 2>&1; echo "exit $?"
grep "EVAL BRIDGE" $OUT/kept.log
echo "== done $(date -u +%FT%TZ)"
