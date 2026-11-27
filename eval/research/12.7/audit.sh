#!/usr/bin/env bash
# 12.7 BlackMamba audit (12.5's audit rule; Henry's go 2026-10-31, given in advance, conditional on
# 12.7 rule 3 passing). One arm only: the passed config, s39d-gen2-d14-s77@299892736 with the shipped
# search (3,4,16, honest 4, lead 1, T 2). 30 games, seed 1, sampled sidecar, pinned exactly as
# 9.4c/search and s30-boss (our process cores 0-1, the game JVM cores 2-3). VM only: BlackMamba is
# never uploaded to a rented box. No plain arm and no ship rerun (BlackMamba stays held out); the
# comparison is the recorded ship+search audit (FINDINGS 9.4c / Stage 10 scoring audit).
set -u
cd "$(dirname "$0")/../../.."
W=eval/bridge_checkpoints/s39d-gen2-d14-s77/0000000299892736.bin
OUT=eval/research/12.7
PY=.venv/bin/python
export PYTHONPATH=$PWD
pin_java() {
  while kill -0 "$1" 2>/dev/null; do
    for pid in $(pgrep -f "[F]ightingICE.jar"); do
      p=$pid; while [ "$p" -gt 1 ]; do
        if [ "$p" = "$1" ]; then taskset -a -p -c 2,3 "$pid" >/dev/null 2>&1; break; fi
        p=$(ps -o ppid= -p "$p" | tr -d ' '); [ -n "$p" ] || break
      done
    done
    sleep 2
  done
}
echo "== bm-search $(date -u +%FT%TZ)"
taskset -c 0,1 $PY tools/eval_bridge.py --opponents BlackMamba --games 30 --seed 1 --port 33600 \
  --weights $W --checkpoint-dir $OUT/bm/search --search 3,4,16 --honest 4 --search-threads 2 \
  --search-lead 1 > $OUT/bm-search.log 2>&1 &
bp=$!; pin_java $bp & wp=$!
wait $bp; echo "exit $?"; wait $wp
grep "EVAL BRIDGE" $OUT/bm-search.log
echo "== done $(date -u +%FT%TZ)"
