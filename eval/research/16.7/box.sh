#!/usr/bin/env bash
# 16.7 BlackMamba diagnostic of the ship, and what the guard loses to. Runner prepares, reviewer runs on Henry's go.
# Every arm plays the ship s41c@99614720 with its contract --search 3,4,16 --honest 4 --search-threads 2
# --search-lead 1, as p1 (jar AIs play p2 only). Each cell gets 4 physical cores for our process and 4 for its JVM,
# pinned, in its own hardlinked tree and port, as eval/research/16.5/run.sh does. Nothing else may run on the box:
# a contended real-time cell is invalid, not scored (the ship was 18% late in 16.5's contended run).
#   Part B (PHASE=bots)  real time, --no-input-sync, seed 165 (16.5's), 100 games each:
#                        S (ship) and G (--search-crn 1 --search-guard 1) against Thunder2021 and ERHEA_PI.
#   Part A (PHASE=bm)    S against BlackMamba, 100 games per cell: input-synced seeds 167..170 and real time seeds
#                        171..174. Refused unless BM_JAR is set; BM_DATA (default: a BlackMamba directory next to
#                        the jar) is its aiData. BlackMamba is copied into each cell's own tree only, never into a
#                        committed path, and the jar's sha256 is checked against third_party/comp_ais.sha256.
#   PHASE=all            Part B first, then Part A, in waves that fit the cores (96 cores run all 12 at once).
# Every cell keeps: the eval_bridge report, the per-game Java replay logs (gzipped, the per-frame source of
# tools/guard_metrics.py), and the agent's decision log (--decision-log, gzipped). Output under OUT:
#   ck/<cell>/ (results jsonl), ck/<cell>.log, reports/<cell>.json, logs/<cell>/game-NNN.json.gz, dec/<cell>.jsonl.gz
# DRY=1 lists the cells. EPISODES, CELL_CORES, BOTS, SYNC_SEEDS and RT_SEEDS shrink a run for a smoke test and is never set for the real one (the scorer
# reports a shrunk run as PARTIAL). Refuses an output directory with output.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
PY=.venv/bin/python
PHASE=${PHASE:?PHASE=bots, bm or all}
OUT=${EVAL_OUT:-$ROOT/eval/research/16.7/$PHASE}
DRY=${DRY:-0}
EPISODES=${EPISODES:-100}
CELL_CORES=${CELL_CORES:-8}
BOTS=${BOTS:-"Thunder2021 ERHEA_PI"}
SYNC_SEEDS=${SYNC_SEEDS-"167 168 169 170"}
RT_SEEDS=${RT_SEEDS-"171 172 173 174"}
PORT0=${PORT0:-27000}
CELLS=${CELLS:-/root/cells}
SHIP=$CK/s41c-ctl-d14-s101/0000000099614720.bin
SX="--search 3,4,16 --honest 4 --search-threads 2 --search-lead 1"
G="--search-crn 1 --search-guard 1"
queue=()
add() { queue+=("$1|$CELL_CORES|--seed $2 --games $EPISODES --weights $SHIP $SX $3 --opponents $4"); }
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
