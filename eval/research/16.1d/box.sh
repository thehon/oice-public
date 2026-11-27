#!/usr/bin/env bash
# 16.1d GPU leg: the trainer's own rows against the evaluator's, v3, v4 and v7. One short GPU box, run by the
# reviewer on Henry's go. Two phases:
#   PHASE=capture bash eval/research/16.1d/box.sh     (DRY=1 lists the work)
#   PHASE=rescore bash eval/research/16.1d/box.sh     (only after a fix: the diagnostic attackers again)
# capture. The trainer env writes FICE_ROWS: every frame's row for both seats and both seats' actions at every
#   decision (env/ocean/fice/fice.h, fice_row_dump; off unless FICE_ROWS is set). Three short trainer runs in the
#   s47 attacker's setup: delay 14, the learner warm-started from s41c and padded to its spec (v3 masked 46-wide,
#   v4 masked 46-wide, v7 warm with holds on), against the frozen masked v3 s41c (selfplay.frozen_path). Each capture is
#   replayed by env_eval (`env_eval --replay-rows`: the env built from the capture's header, then the evaluator's
#   defaults) and every row of both seats is compared bit for bit, together with the rows the bridge builds from the
#   wire. The first differing row is printed as frame, seat, column and block, or "identical".
# rescore. After a fix: the three diagnostic attackers (eval/research/16.3/box-v7/diag/ck-*) against s41c plain,
#   both seats, 200 games each, seed 16, in the simulator, as the first diagnostic did.
set -u
PHASE=${PHASE:-}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
OUT=${OUT:-$(dirname "$ROOT")/out-16.1d}
SHIP=${SHIP:-eval/bridge_checkpoints/s41c-ctl-d14-s101}
STEPS=${STEPS:-2000000}; FRAMES=${FRAMES:-8000}
PY=${PY:-$ROOT/.venv/bin/python}; [ -x "$PY" ] || PY=python3
G=$OUT/capture
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$OUT/driver.log"; }
if [ "${DRY:-0}" = 1 ]; then
  cat <<EOD
phase capture: pad: $SHIP -> $G/masked3 (v3, 46 wide, masked), $G/masked4 (pad_obs 4, masked), $G/warm7 (pad_obs 7, warm)
               bash tools/build_env.sh; ./build.sh fice; cc env_eval.c -> engine/build/env_eval_replay
               per spec 3, 4, 7: FICE_ROWS=$G/spec<N>.rows.jsonl FICE_ROWS_MAX=$FRAMES ./puffer train --train.total_timesteps=$STEPS \\
                     --env.delay=14 --env.obs_spec=<N> --env.hold_actions=<0|0|1> --train.init_model_path=<padded> \\
                     --selfplay.enabled=1 --selfplay.frozen_path=$G/masked3.bin ...
               env_eval_replay --replay-rows spec<N>.rows.jsonl [--as-eval --rounds 1 | --as-eval]   -> first differing row or identical
               -> $OUT/rows_summary.json
phase rescore: eval_cell the three diagnostic attackers vs s41c plain, both seats, 200 games, seed 16 -> $OUT/rescore/
EOD
  exit 0
fi
mkdir -p "$G" "$OUT"
src=$(ls "$ROOT/$SHIP"/*.bin | sort | tail -1); side=${src%.bin}.json
if [ "$PHASE" = capture ]; then
  "$PY" tools/pad_actions.py pad "$src" "$side" "$G/masked3.bin" "$G/masked3.json" --mode masked >/dev/null || exit 1
  "$PY" tools/pad_obs.py --pad "$src" "$G/v4.bin" 4 >/dev/null || exit 1
  "$PY" tools/pad_actions.py pad "$G/v4.bin" "$G/v4.json" "$G/masked4.bin" "$G/masked4.json" --mode masked >/dev/null || exit 1
  "$PY" tools/pad_obs.py --pad "$src" "$G/v7.bin" 7 >/dev/null || exit 1
  "$PY" tools/pad_actions.py pad "$G/v7.bin" "$G/v7.json" "$G/warm7.bin" "$G/warm7.json" --mode warm >/dev/null || exit 1
  bash tools/build_env.sh >/dev/null && ( cd third_party/PufferLib && ./build.sh fice ) || { say "trainer build failed"; exit 1; }
  RL=third_party/PufferLib/raylib-5.5_linux_amd64
  cc -std=c11 -O2 -D_POSIX_C_SOURCE=200809L -DFICE_WIRE_SEPARATE -Ithird_party/PufferLib/ocean/fice \
     -Ithird_party/PufferLib/src -I$RL/include -Iengine engine/tests/env_eval.c engine/fice_policy.c engine/fice_wire.c \
     -L$RL/lib -lraylib -lm -ldl -lpthread -o engine/build/env_eval_replay 2>"$G/cc.log" || { say "env_eval build failed"; exit 1; }
  rc=0
  for spec in 3 4 7; do
    case $spec in 3) init=$G/masked3.bin; ho=0;; 4) init=$G/masked4.bin; ho=0;; 7) init=$G/warm7.bin; ho=1;; esac
    ( cd third_party/PufferLib && FICE_ROWS="$G/spec$spec.rows.jsonl" FICE_ROWS_MAX=$FRAMES ./puffer train \
        --base.run_id=16.1d-spec$spec --train.total_timesteps=$STEPS --env.delay=14 --env.obs_spec=$spec \
        --env.hold_actions=$ho --vec.hist_policy_percent=1.0 --train.ent_coef=0.0003 --train.init_model_path="$init" \
        --selfplay.enabled=1 --selfplay.frozen_path="$G/masked3.bin" ) > "$G/spec$spec.train.log" 2>&1 \
      || { say "spec $spec train failed"; rc=1; continue; }
    [ "$(wc -l < "$G/spec$spec.rows.jsonl")" -gt 1000 ] || { say "spec $spec: the capture is short or missing"; rc=1; continue; }
    LD_LIBRARY_PATH=$RL/lib engine/build/env_eval_replay --replay-rows "$G/spec$spec.rows.jsonl" --max-report 5 \
      > "$G/spec$spec.replay-own.txt" 2>&1 || { say "spec $spec: rows DIFFER in the capture's own env"; rc=1; }
    # The evaluator's own row layout (784 wide for v3 and v4) and rounds: three-round matches.
    LD_LIBRARY_PATH=$RL/lib engine/build/env_eval_replay --replay-rows "$G/spec$spec.rows.jsonl" --as-eval --max-report 5 \
      > "$G/spec$spec.replay-eval.txt" 2>&1 || { say "spec $spec: rows DIFFER with the evaluator's defaults"; }
    cat "$G/spec$spec.replay-own.txt" "$G/spec$spec.replay-eval.txt"
  done
  "$PY" - "$G" "$rc" <<'EOP'
import json, pathlib, sys
g = pathlib.Path(sys.argv[1]); out = {"rc": int(sys.argv[2])}
for spec in (3, 4, 7):
    entry = {}
    for name in ("own", "eval"):
        p = g / f"spec{spec}.replay-{name}.txt"
        text = p.read_text() if p.exists() else ""
        last = [l for l in text.splitlines() if l.startswith("replay-rows:")]
        entry[name] = {"verdict": last[-1] if last else None,
                       "differs": [l for l in text.splitlines() if l.startswith(("ROW DIFFERS", "WIRE ROW DIFFERS"))][:5]}
    out[f"spec{spec}"] = entry
(g.parent / "rows_summary.json").write_text(json.dumps(out, indent=2) + "\n"); print(json.dumps(out, indent=2))
EOP
  exit $rc
fi
if [ "$PHASE" = rescore ]; then
  D=eval/research/16.3/box-v7/diag; TARGET=$SHIP/0000000099614720.bin; N=${N:-200}
  mkdir -p "$OUT/rescore"
  for ck in ck-v3 ck-v4off ck-v7off; do for seat in 0 1; do
    w=$(ls "$ROOT/$D/$ck"/*.bin | sort | tail -1)
    "$PY" tools/eval_cell.py --weights "$w" --opponent-weights "$TARGET" --seat $seat --episodes "$N" --seed 16 \
      --out "$OUT/rescore/$ck-p$((seat + 1))" > "$OUT/rescore/$ck-p$((seat + 1)).log" 2>&1 &
  done; done
  wait; say "rescore cells done in $OUT/rescore"; exit 0
fi
echo "PHASE=capture or PHASE=rescore (DRY=1 lists the work)"; exit 2
