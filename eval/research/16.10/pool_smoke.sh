#!/usr/bin/env bash
# 16.10b pool smoke, the checks. On the reviewer's box, after the GPU build and the 16.10a box order:
#   python3 tools/sweep.py sweeps/s49-smoke.json        (a B arm and a C arm, 2M steps each; launch_allowed is false)
# then   bash eval/research/16.10/pool_smoke.sh B_CONSOLE_LOG C_CONSOLE_LOG B_FINAL.bin C_FINAL.bin
# It checks, from the trainer's own log and the final checkpoints, that
#   1. EXP1 plays the fixed share: both logs carry "population on 832 envs members s34a2-exp-shipsearch-s95:832 share 0.203 buffer0 208/1024" (4 buffers, 208 of 1024 hist envs each);
#   2. neither run produced a NaN or a crash;
#   3. the C arm's 16 block columns are exactly zero (tools/check_zero_block.py);
#   4. the B arm's block fills: a FICE_AGREE capture of the B checkpoint at obs_spec 8 with the block on passes
#      tools/v8_capture_check.py (a start in flight and a resolved start appear), and the C checkpoint's capture with
#      env.read_block_off=1 passes it with --off.
# DRY=1 prints the commands.
set -u
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
BLOG=${1:?B console log}; CLOG=${2:?C console log}; BBIN=${3:?B final .bin}; CBIN=${4:?C final .bin}
PY=${PY:-$ROOT/.venv/bin/python}; [ -x "$PY" ] || PY=python3
OUT=${OUT:-$(dirname "$ROOT")/out-16.10-smoke}; mkdir -p "$OUT"
fail=0
bad() { echo "FAIL: $*"; fail=1; }
if [ "${DRY:-0}" = 1 ]; then
  echo "$PY tools/check_population_log.py $BLOG $CLOG"
  echo "no NaN / crash in either log"
  echo "$PY tools/check_zero_block.py $CBIN"
  echo "FICE_AGREE capture of $BBIN at --env.obs_spec=8 --env.read_block_off=0, then tools/v8_capture_check.py"
  echo "FICE_AGREE capture of $CBIN at --env.obs_spec=8 --env.read_block_off=1, then tools/v8_capture_check.py --off"
  exit 0
fi
for log in "$BLOG" "$CLOG"; do
  "$PY" tools/check_population_log.py "$log" || bad "$log: EXP1 is not on 208 of 1024 envs per buffer"
  grep -qiE "\bnan\b|segfault|assertion|core dumped" "$log" && bad "$log: nan or crash"
done
"$PY" tools/check_zero_block.py "$CBIN" || bad "C arm: block columns are not zero"
cap() {  # cap NAME BIN OFF
  ( cd third_party/PufferLib && FICE_AGREE="$OUT/$1.agree.jsonl" ./puffer_float eval "$2" --headless --vec.total_agents=2 \
      --vec.num_buffers=1 --vec.num_threads=1 --vec.num_policies=1 --base.eval_episodes=2 --env.seed=1 \
      --env.obs_spec=8 --env.read_block_off="$3" --env.gas_frames=0 ) > "$OUT/$1.capture.log" 2>&1 || bad "$1 capture failed"
}
cap B "$BBIN" 0; cap C "$CBIN" 1
"$PY" tools/v8_capture_check.py "$OUT/B.agree.jsonl" || bad "B capture: the block did not fill"
"$PY" tools/v8_capture_check.py "$OUT/C.agree.jsonl" --off || bad "C capture: the block is not zero"
[ $fail = 0 ] && echo "pool smoke checks ok" || echo "pool smoke checks FAILED"; exit $fail
