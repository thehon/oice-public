#!/usr/bin/env bash
# 18.2d. Phase 1 stage 1 cells for sweeps/s57.json. The runner prepares this; the reviewer runs it on Henry's go after s57 has trained.
# Every number is an arm's FINAL scheduled checkpoint ($CK/<arm id>/0000000499875840.bin) played PLAIN: no search for any s57 arm, in
# any cell. s41c is the opponent, plain, or (for the searched contrast) the player, with the ship's search contract
# --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1. No BlackMamba. Never rerun a cell for a better number: a failed cell
# is reported, and an output directory that has output is refused.
#
#   PART=sim    eval_cell cells, both seats, 200 games a seat, for the nine arms:
#                 H-<arm>-p<k>   the arm against s41c plain, seed 1801
#                 X-<arm>-p<k>   s41c SEARCHED against the arm (s41c is the player: its margin negated is the arm's), seed 1802
#                 E1-<arm>-p<k>  the arm against EXP1 (s34a2-exp-shipsearch-s95, plain), seed 1803
#   PART=bots   tools/eval.py reports, the arm against the C bots 154..159, 100 games a bot, both seats, seed 1804
#   PART=rt     the Java bridge, quiet box, p1, 100 games each, the best V2Ctrl (CTRL_BEST) and the best V2Blind (BLIND_BEST), read from
#               SCORE_JSON=<score_phase1.py output> or set by hand, against
#               Thunder2021 (seed 13165) and ERHEA_PI (seed 14165), plain, --no-input-sync. Run it alone on a box whose lateness was
#               checked; the scorer gates a late share of 0.5%.
# DRY=1 lists the cells and writes nothing. EPISODES, ARMS, ONLY, CELL_CORES shrink a run for a smoke test and are never set for the
# real one.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=${CK:-eval/bridge_checkpoints}
PY=.venv/bin/python
PART=${PART:-sim}
DRY=${DRY:-0}
EPISODES=${EPISODES:-}
CELL_CORES=${CELL_CORES:-8}
PORT0=${PORT0:-29300}
CELLS=${CELLS:-/root/cells}
FINAL=${FINAL:-0000000499875840}
OUT=${EVAL_OUT:-$ROOT/eval/research/18.2/phase1-$PART}
ARMS=${ARMS:-"s57a-V2Ctrl-s2001 s57b-V2Ctrl-s2002 s57c-V2Ctrl-s2003 s57d-V2Blind-s2001 s57e-V2Blind-s2002 s57f-V2Blind-s2003 s57g-V1Clean-s2001 s57h-V1Clean-s2002 s57i-V1Clean-s2003"}
S41C=$CK/s41c-ctl-d14-s101/0000000099614720.bin
EXP1=$CK/s34a2-exp-shipsearch-s95/0000000099614720.bin
SX="--search 3,4,16 --honest 4 --search-threads 2 --search-lead 1"
ck_of() { echo "$CK/$1/$FINAL.bin"; }
queue=()
case "$PART" in
  sim)
    for arm in $ARMS; do for seat in 0 1; do
      k=$((seat + 1))
      queue+=("H-$arm-p$k|sim|0|--weights $(ck_of "$arm") --opponent-weights $S41C --seat $seat --episodes ${EPISODES:-200} --seed 1801")
      queue+=("X-$arm-p$k|sim|0|--weights $S41C --opponent-weights $(ck_of "$arm") --seat $((1 - seat)) --episodes ${EPISODES:-200} --seed 1802 $SX")
      queue+=("E1-$arm-p$k|sim|0|--weights $(ck_of "$arm") --opponent-weights $EXP1 --seat $seat --episodes ${EPISODES:-200} --seed 1803")
    done; done ;;
  bots)
    for arm in $ARMS; do for seat in 0 1; do
      cad=""; case "$arm" in *V2Ctrl* | *V2Blind*) cad="--cadence-mode cc" ;; esac   # the bots play at the cadence the arm trained at
      queue+=("B-$arm-p$((seat + 1))|bots|0|--bots 154,155,156,157,158,159 --policy checkpoint --weights $(ck_of "$arm") --episodes ${EPISODES:-100} --seeds 1804 --seat $seat --label phase1-$arm-p$((seat + 1)) $cad")
    done; done ;;
  rt)
    # The two arms come from SCORE_JSON=<a score_phase1.py output>, whose best_ctrl and best_blind are the pre-registered picks
    # (the highest plain head-to-head margin in each family, a tie to the lower seed). CTRL_BEST and BLIND_BEST override it.
    source="the environment"
    if [ -n "${SCORE_JSON:-}" ]; then
      [ -s "$SCORE_JSON" ] || { echo "SCORE_JSON $SCORE_JSON is missing"; exit 1; }
      picks=$(python3 -c '
import json, sys
text = open(sys.argv[1]).read()
doc = json.JSONDecoder().raw_decode(text[text.index("{"):])[0]
print(doc.get("best_ctrl") or "", doc.get("best_blind") or "")' "$SCORE_JSON") || exit 1
      set -- $picks
      [ -n "${CTRL_BEST:-}" ] || { CTRL_BEST=${1:-}; source="$SCORE_JSON"; }
      [ -n "${BLIND_BEST:-}" ] || { BLIND_BEST=${2:-}; source="$SCORE_JSON"; }
    fi
    [ -n "${CTRL_BEST:-}" ] && [ -n "${BLIND_BEST:-}" ] || { echo "PART=rt needs SCORE_JSON=<a score_phase1.py output>, or CTRL_BEST=<best V2Ctrl arm> and BLIND_BEST=<best V2Blind arm>"; exit 1; }
    echo "rt arms: CTRL_BEST=$CTRL_BEST BLIND_BEST=$BLIND_BEST (source: $source)" >&2
    case "$CTRL_BEST" in *V2Ctrl*) ;; *) echo "CTRL_BEST $CTRL_BEST is not a V2Ctrl arm"; exit 1 ;; esac
    case "$BLIND_BEST" in *V2Blind*) ;; *) echo "BLIND_BEST $BLIND_BEST is not a V2Blind arm"; exit 1 ;; esac
    for pair in "Thunder2021 13165" "ERHEA_PI 14165"; do set -- $pair
      for arm in $CTRL_BEST $BLIND_BEST; do
        queue+=("R-$arm-$1|plain|0|--seed $2 --games ${EPISODES:-100} --weights $(ck_of "$arm") --no-input-sync --opponents $1")
      done
    done ;;
  *) echo "PART=sim|bots|rt"; exit 1 ;;
esac
if [ -n "${ONLY:-}" ]; then  # a smoke test runs a subset: ONLY="name name"
  keep=()
  for spec in "${queue[@]}"; do for n in $ONLY; do [ "${spec%%|*}" = "$n" ] && keep+=("$spec"); done; done
  queue=("${keep[@]}")
fi
if [ "$DRY" = 1 ]; then printf '%s\n' "${queue[@]}" | cut -c1-260; echo "cells ${#queue[@]} out $OUT"; exit 0; fi
if [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then echo "refusing: $OUT already has output"; exit 1; fi
for spec in "${queue[@]}"; do
  for w in $(grep -o -- '--\(opponent-\)\?weights [^ ]*' <<< "$spec" | awk '{print $2}'); do
    [ -s "$w" ] || { echo "missing $w"; exit 1; }
  done
done
mkdir -p "$OUT/ck" "$OUT/reports" "$OUT/logs" "$CELLS" || exit 1
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
echo "physical cores: ${#CORES[@]} cells: ${#queue[@]}"

if [ "$PART" = sim ] || [ "$PART" = bots ]; then
  SLOTS=${SLOTS:-$(( ${#CORES[@]} / 2 ))}; [ "$SLOTS" -ge 1 ] || SLOTS=1
  if [ "$PART" = sim ]; then
    $PY -c "import sys; sys.path.insert(0,'tools'); import eval_cell; eval_cell.ensure_binary()" || exit 1
  else
    $PY -c "import sys; sys.path.insert(0,'tools'); import eval; eval.build_env_eval()" || exit 1
  fi
  COUNTER=$OUT/.next; echo 0 > "$COUNTER"
  next_cell() {
    exec 9>"$COUNTER.lock"; flock 9
    n=$(cat "$COUNTER"); echo $((n + 1)) > "$COUNTER"
    flock -u 9; exec 9>&-
    [ "$n" -lt ${#queue[@]} ] && echo "$n"
  }
  worker() {
    slot=$1; cpus=$(IFS=,; echo "${CORES[*]:$((2 * slot)):2}")
    while i=$(next_cell) && [ -n "$i" ]; do
      spec=${queue[$i]}; name=${spec%%|*}; args=${spec##*|}
      echo "== $name start $(date -u +%FT%TZ) slot $slot cpus $cpus" >> "$OUT/driver.log"
      if [ "$PART" = sim ]; then
        dest=$OUT/ck/$name; rm -rf "$dest"
        ( cd "$ROOT" && taskset -c "$cpus" $PY tools/eval_cell.py --out "$dest" $args > "$OUT/ck/$name.log" 2>&1 )
      else
        ( cd "$ROOT" && taskset -c "$cpus" $PY tools/eval.py $args > "$OUT/logs/$name.log" 2>&1 )
      fi
      rc=$?
      { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
    done
  }
  for ((s = 0; s < SLOTS; s++)); do worker "$s" & done
  wait
  if [ "$PART" = bots ]; then  # eval.py writes eval/reports/<label>-bot<N>.json; keep them with the cells
    for arm in $ARMS; do for k in 1 2; do
      for f in "$ROOT"/eval/reports/*phase1-$arm-p$k-bot*.json; do [ -e "$f" ] && mv "$f" "$OUT/reports/"; done
    done; done
  fi
  echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  exit 0
fi

# rt: bridge cells, in waves that fit the cores, each cell on its own cores with its own tree and port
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
  name=${spec%%|*}; r=${spec#*|}; r=${r#*|}; args=${r#*|}
  half=$((CELL_CORES / 2)); port=$((PORT0 + 2 * idx))
  ours=$(IFS=,; echo "${CORES[*]:$c0:$half}"); jvm=$(IFS=,; echo "${CORES[*]:$((c0 + half)):$half}")
  t=$CELLS/$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t" || { echo "cp -al failed $name" >> "$OUT/driver.log"; return; }
  ai=$t/third_party/FightingICE7.1/data
  rm -rf "$t/third_party/FightingICE7.1/log" "$t/eval/reports" "$ai/aiData/ERHEA_PI" \
    "$t/third_party/comp_ais/BlackMamba.jar" "$t/third_party/comp_ais/BlackMamba" \
    "$ai/ai/BlackMamba.jar" "$ai/ai/BlackMamba" "$ai/aiData/BlackMamba"
  echo "== $name start $(date -u +%FT%TZ) ours $ours jvm $jvm port $port" >> "$OUT/driver.log"
  ( cd "$t" && PYTHONPATH=$PWD taskset -c "$ours" $PY tools/eval_bridge.py \
      --port "$port" --checkpoint-dir "$OUT/ck/$name" $args > "$OUT/ck/$name.log" 2>&1 ) &
  bp=$!; pin_java "$bp" "$jvm" & wait "$bp"; rc=$?; wait
  k=0; for f in "$t"/eval/reports/*.json; do [ -e "$f" ] || continue; cp "$f" "$OUT/reports/$name.json"; k=$((k + 1)); done
  [ "$k" = 1 ] || { echo "report count $k $name" >> "$OUT/driver.log"; rc=99; }
  rm -rf "$t"
  { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
}
c0=0; i=0; wave=1
for spec in "${queue[@]}"; do
  [ "$CELL_CORES" -le ${#CORES[@]} ] || { echo "cell needs $CELL_CORES cores"; exit 1; }
  if [ $((c0 + CELL_CORES)) -gt ${#CORES[@]} ]; then
    wait; wave=$((wave + 1)); c0=0
    echo "== wave $wave $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  fi
  run_cell "$spec" $c0 $i &
  c0=$((c0 + CELL_CORES)); i=$((i + 1))
done
wait
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
