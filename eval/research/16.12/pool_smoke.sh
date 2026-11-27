#!/usr/bin/env bash
# 16.12a pool smoke, the checks. On the reviewer's GPU box, after the 16.10a box order:
#   python3 tools/sweep.py sweeps/s52-smoke.json        (one D arm, 2M steps; launch_allowed is false until the reviewer sets it)
# then   bash eval/research/16.12/pool_smoke.sh D_CONSOLE_LOG D_FINAL.bin
# It checks, from the trainer's own log and the final checkpoint, that
#   1. the two-member population splits uniformly: the log carries "population on 1664 envs members
#      s34a2-exp-shipsearch-s95:832,s42a-cont-d14-s102:832 share 0.406 buffer0 416/1024" (4 buffers, 416 of 1024 hist envs
#      each, 208 per member per buffer);
#   2. the run produced no NaN or crash;
#   3. the D arm's 16 block columns are exactly zero (tools/check_zero_block.py), as the C arm's are.
# The split is also asserted in code by engine/tests/test_population.c (make sweep-self-test): 208 and 208 envs, 104 per
# member and learner seat. The smoke is the same check on the real trainer. If the line is not that one, stop and report;
# do not change the trainer. DRY=1 prints the commands.
set -u
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
LOG=${1:?D console log}; BIN=${2:?D final .bin}
PY=${PY:-$ROOT/.venv/bin/python}; [ -x "$PY" ] || PY=python3
MEMBERS=s34a2-exp-shipsearch-s95:832,s42a-cont-d14-s102:832
if [ "${DRY:-0}" = 1 ]; then
  echo "$PY tools/check_population_log.py $LOG --members $MEMBERS --buffer0 416"
  echo "no NaN / crash in $LOG"
  echo "$PY tools/check_zero_block.py $BIN"
  exit 0
fi
fail=0
bad() { echo "FAIL: $*"; fail=1; }
"$PY" tools/check_population_log.py "$LOG" --members "$MEMBERS" --buffer0 416 || bad "$LOG: the two members are not on 832 envs each (416 of 1024 per buffer)"
grep -qiE "\bnan\b|segfault|assertion|core dumped" "$LOG" && bad "$LOG: nan or crash"
"$PY" tools/check_zero_block.py "$BIN" || bad "D arm: block columns are not zero"
[ $fail = 0 ] && echo "pool smoke checks ok" || echo "pool smoke checks FAILED"; exit $fail
