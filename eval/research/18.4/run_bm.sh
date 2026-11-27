#!/usr/bin/env bash
# 18.4b item 4: BlackMamba Audit #1 of the plain v2 finalist s58g1m-main-s58150@1499873280 (reviewer, Henry's go 2026-11-26).
# A copy of eval/research/16.7/box.sh PHASE=bm with the candidate swapped: plain, no search, p1 (jar AIs play p2 only), 100 games
# a cell, input-synced seeds 18400 19400 20400 21400 and real-time (--no-input-sync) seeds 22400 23400 24400 25400 (1000 apart:
# consecutive seeds duplicate input-synced games, 16.7). Pre-registration: eval/research/18.4/bm/prediction.json, committed first.
# Refused unless BM_JAR is set and matches third_party/comp_ais.sha256; BlackMamba is copied into each cell's own tree only.
# Every cell keeps the eval_bridge report, the per-game Java replay logs (gzipped) and the decision log (gzipped). Nothing else may
# run on the box. DRY=1 lists the cells; an output directory with output is refused.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
PY=.venv/bin/python
PHASE=bm
OUT=${EVAL_OUT:-$ROOT/eval/research/18.4/bm/run}
DRY=${DRY:-0}
# 18.4e: SEAT=2 plays our agent as p2 (eval_bridge --seat 2); cell names gain -p2 so Audit #1 (SEAT=1) names stay valid.
SEAT=${SEAT:-1}
case "$SEAT" in 1) SFX="" ;; 2) SFX="-p2" ;; *) echo "SEAT must be 1 or 2"; exit 1 ;; esac
EPISODES=${EPISODES:-100}
CELL_CORES=${CELL_CORES:-16}
BOTS=${BOTS:-"Thunder2021 ERHEA_PI"}
# 18.4e reviewer: the seat-2 audit uses the ticket's fresh seeds, not Audit #1's.
if [ "$SEAT" = 2 ]; then DS="26400 27400 28400 29400"; DR="30400 31400 32400 33400"; else DS="18400 19400 20400 21400"; DR="22400 23400 24400 25400"; fi
SYNC_SEEDS=${SYNC_SEEDS-$DS}
RT_SEEDS=${RT_SEEDS-$DR}
PORT0=${PORT0:-27000}
CELLS=${CELLS:-/root/cells}
FIN=$CK/s58g1m-main-s58150/0000001499873280.bin
queue=()
add() { queue+=("$1$SFX|$CELL_CORES|--seed $2 --games $EPISODES --seat $SEAT --weights $FIN $3 --opponents $4"); }
case "$PHASE" in bots | bm | all) ;; *) echo "PHASE must be bots, bm or all"; exit 1 ;; esac
if [ "$PHASE" = bots ] || [ "$PHASE" = all ]; then
  for bot in $BOTS; do
    add "B-S-$bot" 165 "--no-input-sync" "$bot"
    add "B-G-$bot" 165 "--no-input-sync $G" "$bot"
  done
fi
if [ "$PHASE" = bm ] || [ "$PHASE" = all ]; then
  for seed in $SYNC_SEEDS; do add "A-sync-$seed" "$seed" "" BlackMamba; done
  for seed in $RT_SEEDS; do add "A-rt-$seed" "$seed" "--no-input-sync" BlackMamba; done
fi
if [ "$DRY" = 1 ]; then printf '%s\n' "${queue[@]}"; echo "cells ${#queue[@]} out $OUT"; exit 0; fi
if [ "$PHASE" != bots ]; then
  [ -n "${BM_JAR:-}" ] || { echo "refusing: PHASE=$PHASE needs BM_JAR (BlackMamba is staged only on request)"; exit 1; }
  [ -s "$BM_JAR" ] || { echo "missing BM_JAR $BM_JAR"; exit 1; }
  want=$(grep ' comp_ais/BlackMamba.jar$' third_party/comp_ais.sha256 | awk '{print $1}')
  have=$(sha256sum "$BM_JAR" | awk '{print $1}')
  [ -n "$want" ] && [ "$want" = "$have" ] || { echo "BM_JAR sha256 $have is not the pinned $want"; exit 1; }
  BM_DATA=${BM_DATA:-$(dirname "$BM_JAR")/BlackMamba}
  [ -d "$BM_DATA" ] || { echo "missing BM_DATA $BM_DATA (BlackMamba's aiData directory)"; exit 1; }
fi
if [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then echo "refusing: $OUT already has output"; exit 1; fi
for spec in "${queue[@]}"; do
  for w in $(grep -o -- '--weights [^ ]*' <<< "$spec" | awk '{print $2}'); do
    [ -s "$w" ] || { echo "missing $w"; exit 1; }
  done
done
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
echo "physical cores: ${#CORES[@]} cells: ${#queue[@]}"
mkdir -p "$OUT/ck" "$OUT/reports" "$OUT/logs" "$OUT/dec" "$CELLS" || exit 1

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
  name=${spec%%|*}; r=${spec#*|}; n=${r%%|*}; args=${r#*|}
  port=$((PORT0 + 2 * idx)); half=$((n / 2))
  ours=$(IFS=,; echo "${CORES[*]:$c0:$half}"); jvm=$(IFS=,; echo "${CORES[*]:$((c0 + half)):$half}")
  t=$CELLS/$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t" || { echo "cp -al failed $name" >> "$OUT/driver.log"; return; }
  ai=$t/third_party/FightingICE7.1/data
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/eval/reports" "$ai/aiData/ERHEA_PI" \
    "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$ai/ai/BlackMamba.jar" "$ai/ai/BlackMamba" "$ai/aiData/BlackMamba"
  if [[ "$args" == *BlackMamba ]]; then
    cp "$BM_JAR" "$ai/ai/BlackMamba.jar" && cp -r "$BM_DATA" "$ai/aiData/BlackMamba" || { echo "BM staging failed $name" >> "$OUT/driver.log"; return; }
  fi
  echo "== $name start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port" >> "$OUT/driver.log"
  ( cd "$t" && PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py \
      --port "$port" --checkpoint-dir "$OUT/ck/$name" --decision-log "$OUT/dec/$name.jsonl" $args \
      > "$OUT/ck/$name.log" 2>&1 ) &
  bp=$!; pin_java "$bp" "$jvm" & wait "$bp"; rc=$?; wait
  k=0; for f in "$t"/eval/reports/*.json; do [ -e "$f" ] || continue; cp "$f" "$OUT/reports/$name.json"; k=$((k + 1)); done
  [ "$k" = 1 ] || { echo "report count $k $name" >> "$OUT/driver.log"; rc=99; }
  # The per-frame logs go out of the tree before it is removed (16.5 deleted them).
  mkdir -p "$OUT/logs/$name"; g=0
  for f in $(ls "$t"/third_party/FightingICE7.1/log/replay/*.json 2>/dev/null | sort); do
    g=$((g + 1)); gzip -c "$f" > "$OUT/logs/$name/game-$(printf %03d $g).json.gz"
  done
  [ -f "$OUT/dec/$name.jsonl" ] && gzip -f "$OUT/dec/$name.jsonl"
  echo "replay logs $g $name" >> "$OUT/driver.log"
  rm -rf "$t"
  { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
}
c0=0; i=0; wave=1
for spec in "${queue[@]}"; do
  r=${spec#*|}; n=${r%%|*}
  [ "$n" -le ${#CORES[@]} ] || { echo "cell needs $n cores"; exit 1; }
  if [ $((c0 + n)) -gt ${#CORES[@]} ]; then
    wait; wave=$((wave + 1)); c0=0
    echo "== wave $wave $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  fi
  run_cell "$spec" $c0 $i &
  c0=$((c0 + n)); i=$((i + 1))
done
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
