#!/usr/bin/env bash
# 16.1c GPU leg: obs v7 in the trainer. One short GPU box, run by the reviewer on Henry's go.
#   PHASE=gpu bash eval/research/16.1c/box.sh        (DRY=1 lists the work)
# The ship is padded v3 -> v7 (zero columns) and then to the 46-wide head, masked and warm. For each:
#   1. a float32 FICE_AGREE capture at env.obs_spec=7 and tools/agree.py (bar 0.99; the GPU forward
#      pass reads v7 rows and agrees with the C policy), then
#   2. tools/v7_capture_check.py on the capture: the trainer env's own rows carry a well-formed hold
#      block (one-hots, ages, legality equal to the mask, no history on a reset row, levers used);
#      the masked net's capture must hold no action in 42..45 and the warm net's may.
# Writes $OUT/v7_summary.json. The trainer's v7 row width itself (obs_width_for_spec(7) = 572) is
# exercised by the capture (a wrong width makes agree.py fail) and by eval/research/16.2/pool_smoke.sh.
set -u
PHASE=${PHASE:-}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
OUT=${OUT:-$(dirname "$ROOT")/out-16.1c}
SHIP=${SHIP:-eval/bridge_checkpoints/s41c-ctl-d14-s101}
PY=${PY:-$ROOT/.venv/bin/python}; [ -x "$PY" ] || PY=python3
G=$OUT/gpu
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$OUT/driver.log"; }
if [ "${DRY:-0}" = 1 ]; then
  cat <<EOD
phase gpu: pad_obs.py --pad $SHIP/*.bin -> $G/v7.bin (spec 7); pad_actions.py pad masked and warm -> $G/{masked,warm}.bin
           bash tools/build_env.sh; ./build.sh fice puffer_float --float
           per mode: FICE_AGREE=$G/<mode>.agree.jsonl ./puffer_float eval <mode>.bin --headless --vec.total_agents=2 \\
                     --vec.num_buffers=1 --vec.num_threads=1 --vec.num_policies=1 --base.eval_episodes=1 --env.seed=1 \\
                     --env.obs_spec=7 --env.hold_actions=<0|1> --env.gas_frames=0
                     tools/agree.py --compare <mode>.agree.jsonl --checkpoint <mode>.bin   (bar 0.99)
                     tools/v7_capture_check.py <mode>.agree.jsonl [--holds]   (masked: no mask bit in 42..45)
           -> $OUT/v7_summary.json
EOD
  exit 0
fi
[ "$PHASE" = gpu ] || { echo "PHASE=gpu (DRY=1 lists the work)"; exit 2; }
mkdir -p "$G"
src=$(ls "$ROOT/$SHIP"/*.bin | sort | tail -1); side=${src%.bin}.json
"$PY" tools/pad_obs.py --pad "$src" "$G/v7.bin" 7 >/dev/null || exit 1
for mode in masked warm; do
  "$PY" tools/pad_actions.py pad "$G/v7.bin" "$G/v7.json" "$G/$mode.bin" "$G/$mode.json" --mode $mode >/dev/null || exit 1
done
bash tools/build_env.sh >/dev/null && ( cd third_party/PufferLib && ./build.sh fice && ./build.sh fice puffer_float --float ) \
  || { say "build failed"; exit 1; }
rc=0
for mode in masked warm; do
  ho=0; [ $mode = warm ] && ho=1
  ( cd third_party/PufferLib && FICE_AGREE="$G/$mode.agree.jsonl" ./puffer_float eval "$G/$mode.bin" --headless \
      --vec.total_agents=2 --vec.num_buffers=1 --vec.num_threads=1 --vec.num_policies=1 \
      --base.eval_episodes=1 --env.seed=1 --env.obs_spec=7 --env.hold_actions=$ho --env.gas_frames=0 ) \
      > "$G/$mode.capture.log" 2>&1 || { say "$mode capture failed"; rc=1; continue; }
  "$PY" tools/agree.py --compare "$G/$mode.agree.jsonl" --checkpoint "$G/$mode.bin" > "$G/$mode.agree.txt" 2>&1 \
    || { say "$mode agreement FAILED"; rc=1; }
  cat "$G/$mode.agree.txt"
  flag=""; [ $mode = warm ] && flag="--holds"
  "$PY" tools/v7_capture_check.py "$G/$mode.agree.jsonl" > "$G/$mode.rows.json" 2>&1 \
    || { say "$mode row check FAILED: $(tail -1 "$G/$mode.rows.json")"; rc=1; }
  if [ $mode = masked ]; then
    "$PY" - "$G/masked.agree.jsonl" > "$G/masked.holds.txt" 2>&1 <<'EOP' || { say "masked net: a hold bit or action in 42..45"; rc=1; }
import json, sys
bad = 0
for line in open(sys.argv[1]):
    if not line.strip():
        continue
    r = json.loads(line)
    if any(int(c) for c in r["mask"][42:46]) or r["action"] >= 42:
        bad += 1
print("rows with a hold bit or action:", bad)
sys.exit(1 if bad else 0)
EOP
  fi
done
"$PY" - "$G" "$rc" <<'EOP'
import json, pathlib, sys
g = pathlib.Path(sys.argv[1]); out = {"rc": int(sys.argv[2])}
for m in ("masked", "warm"):
    out[m] = {"agree": (g / f"{m}.agree.txt").read_text()[-300:] if (g / f"{m}.agree.txt").exists() else None,
              "rows": (g / f"{m}.rows.json").read_text().strip() if (g / f"{m}.rows.json").exists() else None}
(g.parent / "v7_summary.json").write_text(json.dumps(out, indent=2) + "\n"); print(json.dumps(out, indent=2))
EOP
exit $rc
