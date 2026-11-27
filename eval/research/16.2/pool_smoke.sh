#!/usr/bin/env bash
# 16.2 pool smoke: the first GPU box compiles the 16.1b trainer patch and runs this before any sweep arm.
# Every learner is obs v7 (572), as every 16.2 arm is, warm-started from s41c (v3) through the same
# chain the sweep uses: obs pad v3 -> v7, then the warm action pad. The trainer prints
# "selfplay hold seats: <slot>=<flag> ..." when a slot's seat flag changes, and
# "selfplay slot <n> step <s> <path>" when a slot swaps its member: the log is the evidence.
#   bash eval/research/16.2/pool_smoke.sh        (DRY=1 lists the commands)
set -u
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
OUT=${OUT:-$(dirname "$ROOT")/out-16.2-smoke}; STEPS=${STEPS:-6000000}; V7STEPS=${V7STEPS:-2000000}
SHIP_DIR=eval/bridge_checkpoints/s41c-ctl-d14-s101
SRC=$(ls "$ROOT/$SHIP_DIR"/*.bin | sort | tail -1); SIDE=${SRC%.bin}.json
PY=${PY:-$ROOT/.venv/bin/python}; [ -x "$PY" ] || PY=python3
G=$OUT/members
run() { if [ "${DRY:-0}" = 1 ]; then echo "+ $*"; else "$@"; fi; }
mkdir -p "$G"
# v3 members: masked (a frozen member keeps its own prefix); v7 masked (a grow pool member is padded up).
run "$PY" tools/pad_actions.py pad "$SRC" "$SIDE" "$G/masked3.bin" "$G/masked3.json" --mode masked
run "$PY" tools/pad_obs.py --pad "$SRC" "$G/v7.bin" 7
run "$PY" tools/pad_actions.py pad "$G/v7.bin" "$G/v7.json" "$G/masked7.bin" "$G/masked7.json" --mode masked
run "$PY" tools/pad_actions.py pad "$G/v7.bin" "$G/v7.json" "$G/warm7.bin" "$G/warm7.json" --mode warm
run bash tools/build_env.sh
( cd third_party/PufferLib && run ./build.sh fice )
COMMON="--env.hold_actions=1 --env.obs_spec=7 --env.delay=14 --vec.hist_policy_percent=1.0 --train.ent_coef=0.0003 --train.init_model_path=$G/warm7.bin"
fail=0
has() { grep -qE "$2" "$OUT/$1.log"; }
nonan() { if grep -qiE "\bnan\b|segfault|assertion|core dumped" "$OUT/$1.log"; then echo "FAIL $1: nan or crash"; fail=1; fi; }
need() { if ! has "$1" "$2"; then echo "FAIL $1: $3"; fail=1; fi; }
if [ "${DRY:-0}" = 1 ]; then
  echo "# 1 frozen: v3 masked member, log has 'selfplay hold seats: 0=0'"
  echo "# 2 grow: v7 masked anchor, checkpoint_interval 1, opponent timeout 1: the log must show a swap to a"
  echo "#   run snapshot ('selfplay slot .* 16.2-smoke-grow') AND 'selfplay hold seats: 0=1'; no swap fails, not passes"
  echo "# 3 refuse: the 42-wide original is refused with the pad_actions hint"
  echo "# 4 v7 warm: $V7STEPS steps from the v7 warm pad, no NaN, exits 0"
  exit 0
fi
# 1. frozen: a v3 masked member, the learner's holds on. The member's slot must read 0=0.
( cd third_party/PufferLib && ./puffer train --base.run_id=16.2-smoke-frozen --train.total_timesteps=$STEPS $COMMON \
    --selfplay.enabled=1 --selfplay.frozen_path="$G/masked3.bin" ) > "$OUT/frozen.log" 2>&1
nonan frozen; need frozen "selfplay hold seats: 0=0" "member slot did not read 0=0"
# 2. grow: a snapshot is appended every epoch and a slot resamples every epoch, so a swap to a snapshot
# is near-certain; the check asserts it happened and fails if it did not.
( cd third_party/PufferLib && ./puffer train --base.run_id=16.2-smoke-grow --train.total_timesteps=$STEPS $COMMON \
    --selfplay.enabled=1 --selfplay.pool_mode=grow --selfplay.frozen_path="$G/masked7.bin" \
    --base.checkpoint_interval=1 --selfplay.opp_timeout_steps=1 --selfplay.pool_capacity=8 ) > "$OUT/grow.log" 2>&1
nonan grow
need grow "selfplay slot [0-9]+ step [0-9]+ .*16\.2-smoke-grow" "no swap to a run snapshot happened (the check is vacuous)"
need grow "selfplay hold seats: 0=1" "a swap to a run snapshot did not set the seat's flag to 1"
# 3. a 42-wide member must be refused with the pad hint.
( cd third_party/PufferLib && ./puffer train --base.run_id=16.2-smoke-refuse --train.total_timesteps=$STEPS $COMMON \
    --selfplay.enabled=1 --selfplay.frozen_path="$SRC" ) > "$OUT/refuse.log" 2>&1
need refuse "tools/pad_actions.py" "a 42-wide member was not refused with the pad hint"
# 4. a v7 hold arm warm-started from s41c (v3) trains without NaN.
( cd third_party/PufferLib && ./puffer train --base.run_id=16.2-smoke-v7 --train.total_timesteps=$V7STEPS $COMMON ) \
    > "$OUT/v7.log" 2>&1; rc=$?
[ $rc = 0 ] || { echo "FAIL v7: exit $rc"; fail=1; }
nonan v7
[ $fail = 0 ] && echo "pool smoke ok" || echo "pool smoke FAILED"; exit $fail
