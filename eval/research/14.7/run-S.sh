#!/usr/bin/env bash
# 14.7a fix-up (reviewer): arm S relaunched in its own hardlinked tree, because the bridge's per-tree
# lock made S wait behind X. Same args, seed, port, cores and output path as audit.sh.
set -u
R=/root/oice; T=/root/cells/S
rm -rf "$T"; mkdir -p /root/cells; cp -al "$R" "$T"; rm -rf "$T/third_party/FightingICE7.1/log"
cd "$T"; export PYTHONPATH=$PWD
OUT=$R/eval/research/14.7
W=eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin
echo "== S relaunch $(date -u +%FT%TZ) ours 0,64,1,65,2,66,3,67 jvm 4,68,5,69,6,70,7,71 tree $T"
taskset -c 0,64,1,65,2,66,3,67 .venv/bin/python tools/eval_bridge.py --opponents BlackMamba --games 100 --seed 3 --port 33700 \
  --weights $W --checkpoint-dir $OUT/bm/S --search 3,4,16 --honest 4 --search-lead 1 --search-threads 2 > $OUT/bm-S.log 2>&1 &
bp=$!
while kill -0 $bp 2>/dev/null; do
  for pid in $(pgrep -f "[F]ightingICE.jar"); do
    p=$pid; while [ "$p" -gt 1 ]; do
      if [ "$p" = "$bp" ]; then taskset -a -p -c 4,68,5,69,6,70,7,71 "$pid" >/dev/null 2>&1; break; fi
      p=$(ps -o ppid= -p "$p" | tr -d ' '); [ -n "$p" ] || break
    done
  done
  sleep 2
done
wait $bp; echo "exit $? S $(date -u +%FT%TZ)"
