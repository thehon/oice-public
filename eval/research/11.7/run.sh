#!/usr/bin/env bash
# 11.7 and 11.5 step 2, back to back on the VM (Henry, 2026-10-28). Ship s23-s77 @299892736.
#  A. Real time (11.7 step 1 and 11.5's K4 retry): 10 games vs MctsAi23i, --no-input-sync, T4, L1;
#     ship, Q2, K4, ship again, interleaved so the session's load is visible on the reference.
#  B. 11.7 screen: Q1/Q2 (3,4,16 honest 4 L1, --search-threat 1/2) x ERHEA_PI, Thunder2021,
#     100 games, seed 1, the 11.4 harness (we are P1 on cores 0-1 at T2, game JVM on cores 2-3).
#  C. 11.7 guard: ship+threat vs ship+search, lockstep, 100 games in each order, T4.
#  D. 11.5 screen: H24 (3,4,24), N6 (3,6,16), K4 (4,4,16) x the same two opponents, 11.4 harness.
# Cell start/end stamps go to driver.log (11.4/diag.py windows); 11.5 cells also to 11.5/driver.log.
set -u
cd "$(dirname "$0")/../../.."
S=eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin
R7=eval/research/11.7
R5=eval/research/11.5
mkdir -p $R7/ck $R7/rt $R5/ck $R5/rt2
export PYTHONPATH=$PWD
PY=.venv/bin/python
stamp() { date -u +%Y.%m.%d-%H.%M.%S; }
pin_java() {  # re-pin every java descendant of $1 to cores 2-3
  while kill -0 "$1" 2>/dev/null; do
    for pid in $(pgrep -f "FightingICE.jar" ); do
      p=$pid; while [ "$p" -gt 1 ]; do
        if [ "$p" = "$1" ]; then taskset -a -p -c 2,3 "$pid" >/dev/null 2>&1; break; fi
        p=$(ps -o ppid= -p "$p" | tr -d ' '); [ -n "$p" ] || break
      done
    done
    sleep 2
  done
}
rt() {  # rt name dir K,N,H [extra]
  name=$1; dir=$2; knh=$3; shift 3
  echo "== rt-$name MctsAi23i start $(stamp) load $(cut -d' ' -f1-3 /proc/loadavg)"
  $PY tools/eval_bridge.py --opponents MctsAi23i --games 10 --seed 1 --weights $S \
    --search $knh --honest 4 --search-threads 4 --search-lead 1 --no-input-sync \
    --checkpoint-dir $dir/$name "$@" > $dir/$name.log 2>&1
  echo "exit $?"; echo "== rt-$name MctsAi23i end $(stamp)"
  grep "EVAL BRIDGE" $dir/$name.log
}
cell() {  # cell log name opp extra...  (11.4 harness)
  log=$1; name=$2; opp=$3; shift 3
  line="== $name $opp start $(stamp) load $(cut -d' ' -f1-3 /proc/loadavg)"; echo "$line"; echo "$line" >> $log
  taskset -c 0,1 $PY tools/eval_bridge.py --opponents $opp --games 100 --seed 1 \
    --weights $S --checkpoint-dir $(dirname $log)/ck/$name "$@" > $(dirname $log)/ck/$name-$opp.log 2>&1 &
  bp=$!; pin_java $bp & wp=$!
  wait $bp; echo "exit $?"; wait $wp
  line="== $name $opp end $(stamp)"; echo "$line"; echo "$line" >> $log
  grep "EVAL BRIDGE" $(dirname $log)/ck/$name-$opp.log
}
h2h() {  # h2h name extra...  (lockstep, ship vs ship)
  name=$1; shift
  echo "== $name h2h start $(stamp) load $(cut -d' ' -f1-3 /proc/loadavg)"
  $PY tools/eval_bridge.py --seed 1 --games 100 --weights $S --opponent-weights $S \
    --honest 4 --search-threads 4 --search-lead 1 --checkpoint-dir $R7/ck/$name "$@" \
    > $R7/ck/$name.log 2>&1
  echo "exit $?"; echo "== $name h2h end $(stamp)"
  grep "EVAL BRIDGE" $R7/ck/$name.log
}
SA="--honest 4 --search-threads 2 --search-lead 1"
L7=$R7/screen.log; L5=$R5/driver.log
# A
rt ship $R7/rt 3,4,16
rt Q2 $R7/rt 3,4,16 --search-threat 2
rt K4 $R5/rt2 4,4,16
rt ship2 $R7/rt 3,4,16
# B
for q in 1 2; do
  for opp in ERHEA_PI Thunder2021; do
    cell $L7 Q$q $opp --search 3,4,16 $SA --search-threat $q
  done
done
# C
for q in 1 2; do
  h2h Q$q-p1 --search 3,4,16 --search-threat $q --opponent-search 3,4,16
  h2h Q$q-p2 --search 3,4,16 --opponent-search 3,4,16 --opponent-search-threat $q
done
# D
for c in H24:3,4,24 N6:3,6,16 K4:4,4,16; do
  name=${c%%:*}; knh=${c#*:}
  for opp in ERHEA_PI Thunder2021; do
    cell $L5 $name $opp --search $knh $SA
  done
done
echo "== done $(date -u +%FT%TZ)"
