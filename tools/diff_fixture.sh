#!/usr/bin/env bash
set -euo pipefail

fixture=${1:?fixture directory required}
chars=${2:-third_party/FightingICE7.1/data/characters}
meta="$fixture/meta.json"
read -r p1 p2 frames rounds hp1 hp2 < <(python3 - "$meta" <<'PY'
import json, sys
m=json.load(open(sys.argv[1], encoding='utf-8'))
hp=m.get('max_hp', [400, 400])
print(m['c1'], m['c2'], m['frames'], m['rounds'], hp[0], hp[1])
PY
)
name=$(basename "$fixture")
out_dir="runs/diff/${name}"
mkdir -p "$out_dir"
keys="$out_dir/keys.txt"
out="$out_dir/c_log.json"
replay=${FICE_REPLAY:-engine/build/fice_replay}
java_log="$fixture/java_log.json.gz"
if [[ ! -e "$java_log" ]]; then java_log="$fixture/java_log.json"; fi
python3 tools/extract_keys.py "$java_log" > "$keys"
"$replay" --chars "$chars" --c1 "$p1" --c2 "$p2" --frames "$frames" --rounds "$rounds" --hp1 "$hp1" --hp2 "$hp2" --keys "$keys" --out "$out"
agent=()
if [[ -e "$fixture/agent_P1.jsonl.gz" || -e "$fixture/agent_P1.jsonl" ]]; then
  agent=(--agent-dir "$fixture")
fi
python3 tools/diff_log.py "$java_log" "$out" ${agent[@]+"${agent[@]}"}
python3 - "$meta" "$java_log" <<'PY'
import gzip, json, sys
meta = json.load(open(sys.argv[1], encoding="utf-8"))
expected = meta.get("coverage_actions")
if expected is None:
    raise SystemExit(0)
open_log = gzip.open if sys.argv[2].endswith(".gz") else open
with open_log(sys.argv[2], "rt", encoding="utf-8") as stream:
    log = json.load(stream)
actual = sorted({p["action"] for frames in log["rounds"] for frame in frames for p in (frame["P1"], frame["P2"])})
if actual != expected:
    raise SystemExit(f"coverage mismatch: meta={expected} log={actual}")
print(f"COVERAGE {len(actual)} actions")
PY
