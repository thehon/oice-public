#!/usr/bin/env bash
# 16.1b legs the VM could not finish. One short GPU box, run by the reviewer on Henry's go.
#   PHASE=java|crossup|gpu|gate bash eval/research/16.1b/box.sh      (DRY=1 lists the work)
# Every phase is resumable and writes its own summary JSON under $OUT.
#   java    all Java parts, one JVM per part, parallel across physical cores, distinct ports, no
#           port reused (the 14.1 rerun lost 234 games to port reuse). Skips parts already scored.
#   crossup the HOLD_BACK / HOLD_FORWARD cross-up, C against Java.
#   gpu     float32 FICE_AGREE capture of a masked-padded and a warm-padded ship at 46 wide,
#           replayed on CPU (tools/agree.py, bar 0.99); then a short smoke train at 46 wide that
#           must log no NaN and show hold probability near 4.9% warm and about 0% masked.
#   gate    make gate, on a quiet machine.
set -u
PHASE=${PHASE:-}
ROOT=$(cd "$(dirname "$0")/../../.." && pwd); cd "$ROOT"
OUT=${OUT:-$(dirname "$ROOT")/out-16.1b}   # outside the tree: per-part trees are cp -al copies of it
SHIP=${SHIP:-eval/bridge_checkpoints/s41c-ctl-d14-s101}   # directory; the newest .bin in it
PARTS=${PARTS:-108}
SMOKE_STEPS=${SMOKE_STEPS:-5000000}
PY=${PY:-$ROOT/.venv/bin/python}; [ -x "$PY" ] || PY=python3
J=eval/research/16.1b
mkdir -p "$OUT"
ship_bin() { ls "$ROOT/$SHIP"/*.bin | sort | tail -1; }
say() { echo "$(date -u +%H:%M:%S) $*" | tee -a "$OUT/driver.log"; }

if [ "${DRY:-0}" = 1 ]; then
  cat <<EOD
phase java    : java_all.py plan $OUT/java $PARTS (once), then one JVM per part on its own physical core,
                ports 33000+2k, each part run once; java_all.py summary -> $OUT/java/java_all_score.json
phase crossup : build engine/build/test_hold_scripted, java_crossup.py run $OUT/crossup 34001 -> java_crossup.json
phase gpu     : pad_actions.py pad masked and warm from $SHIP -> $OUT/gpu/{masked,warm}.bin
                ./build.sh fice puffer_float --float; FICE_AGREE capture each, agree.py --compare (bar 0.99)
                smoke train $SMOKE_STEPS steps at 46 wide from each (train.init_model_path), no NaN,
                hold_probe.py on the capture of each final checkpoint -> $OUT/gpu/gpu_summary.json
phase gate    : make gate > $OUT/gate.log -> $OUT/gate_summary.json
EOD
  exit 0
fi

physical_cores() {
  lscpu -p=CPU,CORE | grep -v '^#' | "$PY" -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))'
}

pin_java() {  # pin_java parent_pid cpus
  while kill -0 "$1" 2>/dev/null; do
    for pid in $(pgrep -f "FightingICE.jar"); do
      p=$pid; while [ "$p" -gt 1 ]; do
        if [ "$p" = "$1" ]; then taskset -a -p -c "$2" "$pid" >/dev/null 2>&1; break; fi
        p=$(ps -o ppid= -p "$p" | tr -d ' '); [ -n "$p" ] || break
      done
    done
    sleep 2
  done
}

phase_java() {
  local d=$OUT/java
  [ -f "$d/part1.json" ] || "$PY" $J/java_all.py plan "$d" "$PARTS" || return 1
  mapfile -t CORES < <(physical_cores)
  local ncore=${#CORES[@]} k=0 running=0
  say "java: ${ncore} physical cores"
  [ "$ncore" -ge 1 ] || return 1
  for f in "$d"/part*.json; do
    part=$(basename "$f" .json); part=${part#part}
    [ -f "$d/scores/part$part.json" ] && continue
    # Every part has its own tree: eval_bridge/fixture_gen write to third_party/FightingICE7.1/log.
    tree=$OUT/trees/p$part; rm -rf "$tree"; mkdir -p "$OUT/trees"; cp -al "$ROOT" "$tree"
    rm -rf "$tree/third_party/FightingICE7.1/log"
    cpus=${CORES[$((k % ncore))]}; port=$((33000 + 2 * k)); k=$((k + 1))
    ( cd "$tree" && PYTHONPATH=$PWD taskset -c "$cpus" "$PY" $J/java_all.py batch "$d" "$port" "$part" \
        >> "$OUT/java_p$part.log" 2>&1 &
      bp=$!; pin_java $bp "$cpus" & wait $bp; echo "exit $? part $part" >> "$OUT/driver.log"; wait
      rm -rf "$tree" ) &
    running=$((running + 1))
    if [ "$running" -ge "$ncore" ]; then wait -n; running=$((running - 1)); fi
  done
  wait
  "$PY" $J/java_all.py summary "$d"
  cp "$d/java_all_score.json" "$OUT/java_summary.json"
}

phase_crossup() {
  make -C engine build/test_hold_scripted build/fice_replay >/dev/null || return 1
  PYTHONPATH=$PWD "$PY" $J/java_crossup.py run "$OUT/crossup" 34001 || return 1
  cp "$OUT/crossup/java_crossup.json" "$OUT/crossup_summary.json"
}

phase_gpu() {
  local g=$OUT/gpu; mkdir -p "$g"; local src; src=$(ship_bin); local side=${src%.bin}.json
  [ -f "$side" ] || side=$(dirname "$src")/$(basename "$src" .bin).json
  local spec width
  spec=$("$PY" -c "import json,sys;print(json.load(open('$side'))['obs_spec'])")
  for mode in masked warm; do
    "$PY" tools/pad_actions.py pad "$src" "$side" "$g/$mode.bin" "$g/$mode.json" --mode $mode >/dev/null || return 1
  done
  bash tools/build_env.sh >/dev/null && ( cd third_party/PufferLib && ./build.sh fice && ./build.sh fice puffer_float --float ) \
    || { say "gpu: build failed"; return 1; }
  local rc=0
  for mode in masked warm; do
    ho=0; [ $mode = warm ] && ho=1
    ( cd third_party/PufferLib && FICE_AGREE="$g/$mode.agree.jsonl" ./puffer_float eval "$g/$mode.bin" --headless \
        --vec.total_agents=2 --vec.num_buffers=1 --vec.num_threads=1 --vec.num_policies=1 \
        --base.eval_episodes=1 --env.seed=1 --env.obs_spec=$spec --env.hold_actions=$ho --env.gas_frames=0 ) \
        > "$g/$mode.capture.log" 2>&1 || { say "gpu: $mode capture failed"; rc=1; continue; }
    "$PY" tools/agree.py --compare "$g/$mode.agree.jsonl" --checkpoint "$g/$mode.bin" \
        > "$g/$mode.agree.txt" 2>&1 || { say "gpu: $mode agreement FAILED"; rc=1; }
    cat "$g/$mode.agree.txt"
    # smoke train from the padded file at 46 wide: no NaN, hold probability stays near the start
    run=$mode-smoke
    ( cd third_party/PufferLib && ./puffer train --base.run_id=16.1b-$run --train.total_timesteps=$SMOKE_STEPS \
        --train.init_model_path="$g/$mode.bin" --env.obs_spec=$spec --env.hold_actions=$ho --env.gas_frames=0 \
        --selfplay.enabled=0 --vec.num_policies=1 --vec.hist_policy_percent=0 ) > "$g/$run.train.log" 2>&1 \
        || { say "gpu: $run train failed"; rc=1; continue; }
    final=$(ls -t "$ROOT"/third_party/PufferLib/checkpoints/fice/16.1b-$run/*.bin 2>/dev/null | head -1)
    [ -n "$final" ] || { say "gpu: $run left no checkpoint"; rc=1; continue; }
    cp "$final" "$g/$run.bin"; cp "${final%.bin}.json" "$g/$run.json" 2>/dev/null
    ( cd third_party/PufferLib && FICE_AGREE="$g/$run.agree.jsonl" ./puffer eval "$g/$run.bin" --headless \
        --vec.total_agents=2 --vec.num_buffers=1 --vec.num_threads=1 --vec.num_policies=1 \
        --base.eval_episodes=1 --env.seed=1 --env.obs_spec=$spec --env.hold_actions=$ho --env.gas_frames=0 ) \
        > "$g/$run.capture.log" 2>&1
    "$PY" $J/hold_probe.py "$g/$run.bin" "$g/$run.agree.jsonl" > "$g/$run.hold.json" 2>&1
    nan=$(grep -ci "nan" "$g/$run.train.log")
    say "gpu: $run nan_lines=$nan hold=$(cat "$g/$run.hold.json")"
  done
  "$PY" - "$g" "$rc" <<'EOP'
import json, sys, pathlib
g = pathlib.Path(sys.argv[1]); out = {"rc": int(sys.argv[2])}
for m in ("masked", "warm"):
    out[m] = {"agree": (g / f"{m}.agree.txt").read_text()[-400:] if (g / f"{m}.agree.txt").exists() else None,
              "nan_lines": sum("nan" in l.lower() for l in (g / f"{m}-smoke.train.log").read_text().splitlines())
              if (g / f"{m}-smoke.train.log").exists() else None}
    h = g / f"{m}-smoke.hold.json"
    out[m]["hold"] = json.loads(h.read_text().splitlines()[-1]) if h.exists() else None
(g / "gpu_summary.json").write_text(json.dumps(out, indent=2) + "\n"); print(json.dumps(out, indent=2))
EOP
  cp "$g/gpu_summary.json" "$OUT/gpu_summary.json"
  return $rc
}

phase_gate() {
  make gate > "$OUT/gate.log" 2>&1; rc=$?
  "$PY" -c "import json;json.dump({'rc':$rc,'tail':open('$OUT/gate.log').read()[-600:]},open('$OUT/gate_summary.json','w'),indent=2)"
  return $rc
}

case "$PHASE" in
  java) phase_java ;; crossup) phase_crossup ;; gpu) phase_gpu ;; gate) phase_gate ;;
  *) echo "PHASE=java|crossup|gpu|gate (DRY=1 lists the work)"; exit 2 ;;
esac
