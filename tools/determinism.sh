#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
rounds=1
frames=600
c1=ZEN
c2=ZEN
seed=1
script1=random
script2=random
hp1=400
hp2=400
while (($#)); do
  case "$1" in
    --rounds) rounds="$2"; shift 2 ;;
    --frames) frames="$2"; shift 2 ;;
    --c1) c1="$2"; shift 2 ;;
    --c2) c2="$2"; shift 2 ;;
    --seed) seed="$2"; shift 2 ;;
    --script1) script1="$2"; shift 2 ;;
    --script2) script2="$2"; shift 2 ;;
    --hp1) hp1="$2"; shift 2 ;;
    --hp2) hp2="$2"; shift 2 ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
suffix="${c1}_${c2}_r${rounds}_f${frames}_s${seed}"
out_a="runs/det_${suffix}_a"
out_b="runs/det_${suffix}_b"
rm -rf "$out_a" "$out_b"
.venv/bin/python tools/fixture_gen.py --out "$out_a" --seed "$seed" --rounds "$rounds" --frames "$frames" --c1 "$c1" --c2 "$c2" --script1 "$script1" --script2 "$script2" --hp1 "$hp1" --hp2 "$hp2"
.venv/bin/python tools/fixture_gen.py --out "$out_b" --seed "$seed" --rounds "$rounds" --frames "$frames" --c1 "$c1" --c2 "$c2" --script1 "$script1" --script2 "$script2" --hp1 "$hp1" --hp2 "$hp2"
for f in agent_P1.jsonl agent_P2.jsonl; do
  if ! cmp -s "$out_a/$f" "$out_b/$f"; then
    echo "DIFFERENT: $f" >&2
    cmp -l "$out_a/$f" "$out_b/$f" | head -1 || true
    n=$(diff -U0 "$out_a/$f" "$out_b/$f" | awk '/^@@/{gsub(/[-+,].*/,"",$3); print substr($3,2); exit}')
    if [[ -n "${n:-}" ]]; then
      echo "line $n (A): $(sed -n "${n}p" "$out_a/$f" | cut -c1-300)"
      echo "line $n (B): $(sed -n "${n}p" "$out_b/$f" | cut -c1-300)"
    fi
    exit 1
  fi
done
tools/canon_json.py "$out_a/java_log.json" > "$out_a/java_log.canon"
tools/canon_json.py "$out_b/java_log.json" > "$out_b/java_log.canon"
if ! cmp -s "$out_a/java_log.canon" "$out_b/java_log.canon"; then
  echo "DIFFERENT: canonical java_log.json" >&2
  cmp -l "$out_a/java_log.canon" "$out_b/java_log.canon" | head -1 || true
  echo "canonical logs differ"
  exit 1
fi
echo DETERMINISTIC
