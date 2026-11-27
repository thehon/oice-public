#!/usr/bin/env bash
# 18.4a. Box cell runner for one PSRO generation: STEP=exp|main GEN=G. The reviewer runs it on Henry's go after the generation's sweeps
# have trained; nothing here launches training. Every cell is sim and PLAIN (env_eval refuses search against a cc seat), both seats.
# The cell list comes from eval/research/18.4/score_gen.py cells (the same module scores the cells), so the names, seeds and games a seat
# are written once:
#   STEP=exp   (MAIN=RUN@STEP optional)   X-<id>-p<k>: the four exploiters (seed 5801) and three probes (seed 5802) against main G-1, 200 games a seat
#   STEP=main                  L-: each main seed vs each policy member of its league (5803, 200 a seat); B-: vs the league's C bots
#                              through tools/eval.py --cadence-mode cc (100 a bot a seat); R-: s41c plain and EXP1 (5804, 200 a seat);
#                              D-: the step-log cells (4 games a seat vs s41c) for the pick's action diversity and guard share
# env_eval is BUILT ONCE here, before any cell, and no cell rebuilds it (tools/eval.py --no-build, eval_cell --binary): 18.2d lost its
# first bots run to 18 parallel eval.py builds racing.
# DRY=1 lists the cells and writes nothing. An output directory that has output is refused. EPISODES, ONLY, SLOTS shrink a smoke test.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
STEP=${STEP:-}
GEN=${GEN:-}
CK=${CK:-eval/bridge_checkpoints}
DRY=${DRY:-0}
PY=${PY:-.venv/bin/python}
# 18.4c. PARALLEL_GAMES=N (default 1) plays each sim cell's games as N lockstep games sharing one batched forward pass per network.
# 1 keeps the sequential path. Above 1, every game has its own RNG streams, so a cell's games are not the sequential cell's games
# (episode 0 is) but are the same for every N > 1; bot and step-log cells never take it.
PARALLEL_GAMES=${PARALLEL_GAMES:-1}
case "$PARALLEL_GAMES" in '' | *[!0-9]* | 0) echo "PARALLEL_GAMES must be a positive integer"; exit 1 ;; esac
PG_ARGS=""; [ "$PARALLEL_GAMES" -gt 1 ] && PG_ARGS="--parallel-games $PARALLEL_GAMES"
SWEEPS=${SWEEPS:-sweeps}
case "$STEP" in exp | main) ;; *) echo "STEP=exp|main GEN=G (MAIN=RUN@STEP for exp)"; exit 1 ;; esac
case "$GEN" in [1-6]) ;; *) echo "GEN must be 1..6"; exit 1 ;; esac
OUT=${EVAL_OUT:-$ROOT/eval/research/18.4/g$GEN-$STEP}
args=(cells --step "$STEP" --gen "$GEN" --sweeps-dir "$SWEEPS" --ck "$CK")
# MAIN is optional: the exp sweeps carry the main in selfplay.frozen_runs. A MAIN that differs from it is refused by score_gen.py.
if [ "$STEP" = exp ] && [ -n "${MAIN:-}" ]; then args+=(--main "$MAIN"); fi
mapfile -t queue < <($PY eval/research/18.4/score_gen.py "${args[@]}") || exit 1
[ "${#queue[@]}" -ge 1 ] || { echo "no cells"; exit 1; }
if [ -n "${ONLY:-}" ]; then
  keep=()
  for spec in "${queue[@]}"; do for n in $ONLY; do [ "${spec%%|*}" = "$n" ] && keep+=("$spec"); done; done
  queue=("${keep[@]}")
fi
if [ -n "${EPISODES:-}" ]; then   # a smoke test only; never set for the real run
  queue=("${queue[@]//--episodes 200/--episodes $EPISODES}")
  queue=("${queue[@]//--episodes 100/--episodes $EPISODES}")
fi
if [ "$DRY" = 1 ]; then printf '%s\n' "${queue[@]}" | cut -c1-260; echo "cells ${#queue[@]} out $OUT parallel_games $PARALLEL_GAMES"; exit 0; fi
if [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then echo "refusing: $OUT already has output"; exit 1; fi
stale=$(ls "$ROOT"/eval/reports/*-psro-s58g"$GEN"* 2>/dev/null | head -1)   # ids are s58g<G>m-..., labels psro-<id>-p<k>
[ -z "$stale" ] || { echo "refusing: stale report $stale (eval/reports/*-psro-s58g$GEN*); move it away, no stale file is adopted"; exit 1; }
for spec in "${queue[@]}"; do
  for w in $(grep -o -- '--\(opponent-\)\?weights [^ ]*' <<< "$spec" | awk '{print $2}'); do
    [ -s "$w" ] || { echo "missing $w"; exit 1; }
  done
done
mkdir -p "$OUT/ck" "$OUT/reports" "$OUT/logs" || exit 1
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
# CELL_CORES physical cores a cell (default 2). A plain cell is one thread: 1 doubles the cells a box runs at once (18.4b reviewer).
CELL_CORES=${CELL_CORES:-2}
SLOTS=${SLOTS:-$(( ${#CORES[@]} / CELL_CORES ))}; [ "$SLOTS" -ge 1 ] || SLOTS=1
[ $(( SLOTS * CELL_CORES )) -le ${#CORES[@]} ] || { echo "SLOTS $SLOTS x CELL_CORES $CELL_CORES is more than ${#CORES[@]} cores"; exit 1; }
echo "physical cores: ${#CORES[@]} slots: $SLOTS cells: ${#queue[@]}"
# make prints to stdout when it rebuilds: keep the build log out of $BIN (18.4b reviewer fix) and check the path.
BIN=$($PY -c "import sys; sys.path.insert(0,'tools'); import eval_cell; print(eval_cell.ensure_binary())" | tail -1) || exit 1   # the one build
[ -x "$BIN" ] || { echo "env_eval build gave no binary: $BIN"; exit 1; }
COUNTER=$OUT/.next; echo 0 > "$COUNTER"
next_cell() {
  exec 9>"$COUNTER.lock"; flock 9
  n=$(cat "$COUNTER"); echo $((n + 1)) > "$COUNTER"
  flock -u 9; exec 9>&-
  [ "$n" -lt ${#queue[@]} ] && echo "$n"
}
worker() {
  slot=$1; cpus=$(IFS=,; echo "${CORES[*]:$((CELL_CORES * slot)):CELL_CORES}")
  while i=$(next_cell) && [ -n "$i" ]; do
    spec=${queue[$i]}; name=${spec%%|*}; r=${spec#*|}; kind=${r%%|*}; cargs=${r##*|}
    echo "== $name start $(date -u +%FT%TZ) slot $slot cpus $cpus" >> "$OUT/driver.log"
    case "$kind" in
      sim) dest=$OUT/ck/$name; rm -rf "$dest"
           ( cd "$ROOT" && taskset -c "$cpus" $PY tools/eval_cell.py --binary "$BIN" --out "$dest" $PG_ARGS $cargs > "$OUT/ck/$name.log" 2>&1 ) ;;
      diversity) dest=$OUT/ck/$name; rm -rf "$dest"
           ( cd "$ROOT" && taskset -c "$cpus" $PY eval/research/18.4/score_gen.py diversity --binary "$BIN" --out "$dest" $cargs \
               > "$OUT/ck/$name.log" 2>&1 ) ;;
      bots) ( cd "$ROOT" && taskset -c "$cpus" $PY tools/eval.py $cargs > "$OUT/logs/$name.log" 2>&1 ) ;;
      *) echo "unknown cell kind $kind" > "$OUT/logs/$name.log"; false ;;
    esac
    rc=$?
    { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
  done
}
for ((s = 0; s < SLOTS; s++)); do worker "$s" & done
wait
for f in "$ROOT"/eval/reports/*-psro-s58g"$GEN"*-bot*.json "$ROOT"/eval/reports/*-psro-s58g"$GEN"*-bot*.md; do
  [ -e "$f" ] && mv "$f" "$OUT/reports/"   # eval.py writes eval/reports/<stamp>-<label>-bot<N>.json and a .md twin
done
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
bad=$(grep -c '^exit [1-9]' "$OUT/driver.log"); true
echo "cells with a nonzero exit: $bad (of ${#queue[@]})"
[ "$bad" -eq 0 ] || exit 1
