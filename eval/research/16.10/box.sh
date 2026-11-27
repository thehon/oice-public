#!/usr/bin/env bash
# 16.10a. Observation v8 (opponent-reading block). The VM does acceptance 1-4 and 6; this runs on the reviewer's box
# on Henry's go (GPU: the trainer's v8 row; Java jar: the bridge leg).
#   PHASE=gpu     the trainer's own v8 rows: the ship padded v3 -> v8 (zero block columns), a FICE_AGREE capture at
#                 env.obs_spec=8 with the block on and with env.read_block_off=1, tools/agree.py (bar 0.99) and
#                 tools/v8_capture_check.py on each capture. Writes $OUT/v8_summary.json.
#   PHASE=padded  the bridge leg of acceptance 3: s41c and s41c padded to v8 play the same input-synced Java games
#                 (2 games per mode, plain and searched), result lines compared. Needs the Java stack and Thunder2021.
#   PHASE=leak    prints the leak check's command (acceptance 5): sweeps/s50.json, v3 vs v8 attackers against s41c plain
#                 at 100M (written by eval/research/16.10/make_leak_sweep.py, launch_allowed false).
# DRY=1 lists the work.
set -u
PHASE=${PHASE:-}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
OUT=${OUT:-$(dirname "$ROOT")/out-16.10}
SHIP=${SHIP:-eval/bridge_checkpoints/s41c-ctl-d14-s101}
PY=${PY:-$ROOT/.venv/bin/python}; [ -x "$PY" ] || PY=python3
G=$OUT/gpu
say() { mkdir -p "$OUT"; echo "$(date -u +%H:%M:%S) $*" | tee -a "$OUT/driver.log"; }
case "$PHASE" in gpu | padded | leak) ;; *) echo "PHASE=gpu, padded or leak (DRY=1 lists the work)"; exit 2 ;; esac
if [ "${DRY:-0}" = 1 ]; then
  case "$PHASE" in
    gpu) cat <<EOD
phase gpu: pad_obs.py --pad $SHIP/*.bin -> $G/v8.bin (spec 8)
           bash tools/build_env.sh; ./build.sh fice puffer_float --float
           per mode (on, off): FICE_AGREE=$G/<mode>.agree.jsonl ./puffer_float eval v8.bin --headless --vec.total_agents=2 \\
                     --vec.num_buffers=1 --vec.num_threads=1 --vec.num_policies=1 --base.eval_episodes=1 --env.seed=1 \\
                     --env.obs_spec=8 --env.read_block_off=<0|1> --env.gas_frames=0
                     tools/agree.py --compare <mode>.agree.jsonl --checkpoint v8.bin   (bar 0.99)
                     tools/v8_capture_check.py <mode>.agree.jsonl [--off]
           -> $OUT/v8_summary.json
EOD
    ;;
    padded) echo "phase padded: python3 eval/research/16.10/padded_bridge.py --out $OUT/padded  (the bridge leg; needs the Java stack and Thunder2021)" ;;
    leak) echo "phase leak: python3 tools/sweep.py sweeps/s50.json   (launch_allowed is false; Henry's go, base_commit set to the 16.10a commit)" ;;
  esac
  exit 0
fi
if [ "$PHASE" = leak ]; then
  echo "sweeps/s50.json has launch_allowed false. On Henry's go: set base_commit to the 16.10a commit, set launch_allowed, then"
  echo "  python3 tools/sweep.py sweeps/s50.json      (6 arms, 100M each; score v8 minus v3 on the paired mean, bar +100 HP)"
  exit 0
fi
mkdir -p "$OUT"
src=$(ls "$ROOT/$SHIP"/*.bin | sort | tail -1)
if [ "$PHASE" = gpu ]; then
  mkdir -p "$G"
  "$PY" tools/pad_obs.py --pad "$src" "$G/v8p.bin" 8 >/dev/null || exit 1
  # Reviewer fix 2026-11-18: the trainer's head is 46 wide since 16.1b; pad the 42-wide ship as 16.1c's box did.
  "$PY" tools/pad_actions.py pad "$G/v8p.bin" "$G/v8p.json" "$G/v8.bin" "$G/v8.json" --mode masked >/dev/null || exit 1
  bash tools/build_env.sh >/dev/null && ( cd third_party/PufferLib && ./build.sh fice && ./build.sh fice puffer_float --float ) \
    || { say "build failed"; exit 1; }
  rc=0
  for mode in on off; do
    off=0; [ $mode = off ] && off=1
    ( cd third_party/PufferLib && FICE_AGREE="$G/$mode.agree.jsonl" ./puffer_float eval "$G/v8.bin" --headless \
        --vec.total_agents=2 --vec.num_buffers=1 --vec.num_threads=1 --vec.num_policies=1 \
        --base.eval_episodes=1 --env.seed=1 --env.obs_spec=8 --env.read_block_off=$off --env.gas_frames=0 ) \
        > "$G/$mode.capture.log" 2>&1 || { say "$mode capture failed"; rc=1; continue; }
    "$PY" tools/agree.py --compare "$G/$mode.agree.jsonl" --checkpoint "$G/v8.bin" > "$G/$mode.agree.txt" 2>&1 \
      || { say "$mode agreement FAILED"; rc=1; }
    cat "$G/$mode.agree.txt"
    flag=""; [ $mode = off ] && flag="--off"
    "$PY" tools/v8_capture_check.py "$G/$mode.agree.jsonl" $flag > "$G/$mode.rows.json" 2>&1 \
      || { say "$mode row check FAILED: $(tail -1 "$G/$mode.rows.json")"; rc=1; }
  done
  "$PY" - "$G" "$rc" <<'EOP'
import json, pathlib, sys
g = pathlib.Path(sys.argv[1]); out = {"rc": int(sys.argv[2])}
for m in ("on", "off"):
    out[m] = {"agree": (g / f"{m}.agree.txt").read_text()[-300:] if (g / f"{m}.agree.txt").exists() else None,
              "rows": (g / f"{m}.rows.json").read_text().strip() if (g / f"{m}.rows.json").exists() else None}
(g.parent / "v8_summary.json").write_text(json.dumps(out, indent=2) + "\n"); print(json.dumps(out, indent=2))
EOP
  exit $rc
fi
# PHASE=padded: the bridge leg (needs the Java stack and Thunder2021).
exec "$PY" eval/research/16.10/padded_bridge.py --out "$OUT/padded"
