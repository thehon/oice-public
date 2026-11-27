#!/usr/bin/env bash
# 14.4c jar run (reviewer), frozen in the ticket. Ship s41c@99614720, search
# 3,4,16 / honest 4 / lead 1. A = ship search, B = A + --search-extend 4,64.
#   PHASE=latency  A and B at T in {1,2,4}, seat p1, 10 games against s32,
#                  each cell alone on 4 physical cores, one after another.
#   PHASE=confirm  T=<threads>. A and B against the 8 s43 finals, both orders,
#                  100 games; head-to-head B v A both orders; Thunder2021 and
#                  ERHEA_PI (jar AIs play p2 only), 100 games, A and B.
# Seed 14. Each cell runs in a hardlinked tree without BlackMamba. DRY=1 lists.
# 14.4d gate 2: SEED and EXT override the seed and STEP,CAP (defaults are
# 14.4c's). Confirm cells run in waves that fit the physical cores, B cells
# first; input-synced results do not depend on the timing.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
PY=.venv/bin/python
PHASE=${PHASE:?PHASE=latency or confirm}
OUT=${EVAL_OUT:-$ROOT/eval/research/14.4c/$PHASE}
DRY=${DRY:-0}
PORT0=${PORT0:-20000}
if [ "$DRY" != 1 ] && [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then
  echo "refusing: $OUT already has output"; exit 1
fi
SHIP=$CK/s41c-ctl-d14-s101/0000000099614720.bin
EXT=${EXT:-4,64}
SEED=${SEED:-14}
queue=()   # kind|name|cores|args   kind: ck (checkpoint v checkpoint) or bot (jar AI)
if [ "$PHASE" = latency ]; then
  S32=$CK/s32-exp-ship-s94/0000000099614720.bin
  for T in 1 2 4; do
    queue+=("ck|A-T$T|4|--games 10 --weights $SHIP --search 3,4,16 --honest 4 --search-threads $T --search-lead 1 --opponent-weights $S32")
    queue+=("ck|B-T$T|4|--games 10 --weights $SHIP --search 3,4,16 --honest 4 --search-threads $T --search-lead 1 --search-extend $EXT --opponent-weights $S32")
  done
  SEQ=1
elif [ "$PHASE" = confirm ]; then
  T=${T:?T=<search threads, frozen in the ticket>}
  SX="--honest 4 --search-threads $T --search-lead 1"
  C=$(( T > 2 ? T : 2 ))
  for run in s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 \
             s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 \
             s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 \
             s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118; do
    F=$CK/$run/0000000099614720.bin; fam=${run%%-*}
    for arm in B A; do
      e=""; oe=""; [ $arm = B ] && { e="--search-extend $EXT"; oe="--opponent-search-extend $EXT"; }
      queue+=("ck|$arm-$fam-p1|$C|--games 100 --weights $SHIP --search 3,4,16 $SX $e --opponent-weights $F")
      queue+=("ck|$arm-$fam-p2|$C|--games 100 --weights $F --opponent-weights $SHIP --opponent-search 3,4,16 $SX $oe")
    done
  done
  queue+=("ck|H2H-p1|$((2 * C))|--games 100 --weights $SHIP --search 3,4,16 $SX --search-extend $EXT --opponent-weights $SHIP --opponent-search 3,4,16")
  queue+=("ck|H2H-p2|$((2 * C))|--games 100 --weights $SHIP --search 3,4,16 $SX --opponent-weights $SHIP --opponent-search 3,4,16 --opponent-search-extend $EXT")
  for bot in Thunder2021 ERHEA_PI; do
    queue+=("bot|B-$bot-p1|$((2 * C))|--games 100 --weights $SHIP --search 3,4,16 $SX --search-extend $EXT --opponents $bot")
    queue+=("bot|A-$bot-p1|$((2 * C))|--games 100 --weights $SHIP --search 3,4,16 $SX --opponents $bot")
  done
  # B cells, head-to-head and B bot cells first; A cells after (faster).
  mapfile -t queue < <(printf '%s\n' "${queue[@]}" | grep -v '^[a-z]*|A-'; printf '%s\n' "${queue[@]}" | grep '^[a-z]*|A-')
  SEQ=0
else
  echo "PHASE must be latency or confirm"; exit 1
fi
if [ "$DRY" = 1 ]; then printf '%s\n' "${queue[@]}"; echo "cells ${#queue[@]}"; exit 0; fi

mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
need=0; for spec in "${queue[@]}"; do r=${spec#*|}; r=${r#*|}; need=$((need + ${r%%|*})); done
[ "$SEQ" = 1 ] && need=4
echo "physical cores: ${#CORES[@]} cells: ${#queue[@]} cores needed: $need"
[ "$SEQ" = 1 ] && { [ ${#CORES[@]} -ge 4 ] || { echo "not enough physical cores"; exit 1; }; }
mkdir -p "$OUT/ck" /root/cells

tree() {
  t=/root/cells/$1; rm -rf "${t:?}"; cp -al "$ROOT" "$t"
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/third_party/FightingICE7.1/data/aiData/ERHEA_PI" \
    "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$t/third_party/FightingICE7.1/data/ai/BlackMamba.jar" "$t/third_party/FightingICE7.1/data/ai/BlackMamba"
}
pin_java() {  # pin_java bridge_pid cpus
  while kill -0 "$1" 2>/dev/null; do
    for pid in $(pgrep -f "[F]ightingICE.jar"); do
      p=$pid; while [ "$p" -gt 1 ]; do
        if [ "$p" = "$1" ]; then taskset -a -p -c "$2" "$pid" >/dev/null 2>&1; break; fi
        p=$(ps -o ppid= -p "$p" | tr -d ' '); [ -n "$p" ] || break
      done
    done
    sleep 2
  done
}
run_cell() {  # run_cell spec first_core index
  spec=$1; c0=$2; idx=$3
  kind=${spec%%|*}; r=${spec#*|}; name=${r%%|*}; r=${r#*|}; n=${r%%|*}; args=${r#*|}
  port=$((PORT0 + 2 * idx))
  cpus=$(IFS=,; echo "${CORES[*]:$c0:$n}")
  tree "$name"
  echo "== $name start $(date -u +%FT%TZ) cpus $cpus port $port" >> "$OUT/driver.log"
  if [ "$kind" = ck ]; then
    ( cd /root/cells/"$name" && PYTHONPATH=$PWD taskset -c "$cpus" $PY tools/eval_bridge.py --seed "$SEED" \
        --port "$port" --checkpoint-dir "$OUT/ck/$name" $args > "$OUT/ck/$name.log" 2>&1 )
    rc=$?
  else
    half=$((n / 2))
    ours=$(IFS=,; echo "${CORES[*]:$c0:$half}"); jvm=$(IFS=,; echo "${CORES[*]:$((c0 + half)):$half}")
    ( cd /root/cells/"$name" && PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py --seed "$SEED" \
        --port "$port" --checkpoint-dir "$OUT/ck/$name" $args > "$OUT/ck/$name.log" 2>&1 ) &
    bp=$!; pin_java "$bp" "$jvm" & wait "$bp"; rc=$?; wait
  fi
  rm -rf "/root/cells/$name"
  { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
}
if [ "$SEQ" = 1 ]; then
  i=0; for spec in "${queue[@]}"; do run_cell "$spec" 0 $i; i=$((i + 1)); done
else
  c0=0; i=0; wave=1
  for spec in "${queue[@]}"; do
    r=${spec#*|}; r=${r#*|}; n=${r%%|*}
    [ "$n" -le ${#CORES[@]} ] || { echo "cell needs $n cores"; exit 1; }
    if [ $((c0 + n)) -gt ${#CORES[@]} ]; then
      wait; wave=$((wave + 1)); c0=0
      echo "== wave $wave $(date -u +%FT%TZ)" >> "$OUT/driver.log"
    fi
    run_cell "$spec" $c0 $i &
    c0=$((c0 + n)); i=$((i + 1))
  done
  wait
fi
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
