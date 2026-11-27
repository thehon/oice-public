#!/usr/bin/env bash
# 16.10b. Train with EXP1 in the mix, with and without the opponent-reading block. The runner prepares this; the
# reviewer runs it on Henry's go, after the 16.10a box order (gpu phase, schedule-pool-test, the s50 leak check) and
# after sweeps/s49.json has trained. Every number is the arm's FINAL scheduled checkpoint
# ($CK/<arm id>/0000000099614720.bin, collected from its run branch) played with the ship's search contract
# --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1. The ship is s41c-ctl-d14-s101@99614720. No BlackMamba
# anywhere. Never rerun a cell for a better number: a failed cell is reported, and the output directory is refused if
# it already has anything in it.
#
#   STAGE=1                     the screen, simulator, searched, every arm and the ship (arms listed in ARMS):
#                                 EXP1 plain, both seats, 200 games per seat, seed 1610;
#                                 the 8 s43 attackers, both seats, 100 games per seat, seed 1611.
#   STAGE=2 PART=sim CAND=<arm>   item 1: EXP1, simulator, candidate and ship, both seats, 200 per seat, seed 1612
#                                 (item 2 uses stage 1's s43 cells, the ship's included).
#   STAGE=2 PART=rt CAND=<arm>    item 3: Java real time, p1, 100 games, Thunder2021 seed 13165 and ERHEA_PI seed 14165,
#                                 candidate and ship. Logs kept for Thunder2021 (the retention mechanism). Run it alone
#                                 on a box whose lateness was checked (the ship <= 0.1% late in a short rt cell).
#   STAGE=2 PART=h2h CAND=<arm>   item 4: candidate against the ship, both searched, input-synced, both orders, 200
#                                 each, seed 1613.
#   STAGE=2 PART=mech CAND=<arm>  reported, not gating: the candidate against EXP1, Java input-synced, 200 games, seed
#                                 1614, logs kept (interrupted STAND_D_DB_BB rate and DFB HP per game).
# Before any C arm is scored, tools/check_zero_block.py must pass on its final checkpoint (a failure voids that C arm:
# it is written to $OUT/c_voided.txt, its cells are not run, and the scorer reports PARTIAL).
# DRY=1 lists the cells. EPISODES, CELL_CORES, ARMS, FAMS shrink a run for a smoke test and are never set for the real
# one. Refuses an output directory with output.
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=${CK:-eval/bridge_checkpoints}
PY=.venv/bin/python
STAGE=${STAGE:?STAGE=1 or 2}
PART=${PART:-}
CAND=${CAND:-}
# 17.4b1. READ_SCOPE=round plays every cell with the v8 block restarted at each round (env.read_scope round); unset is the
# game scope all earlier 16.10 scores were played with. A round run gets its own output directory.
READ_SCOPE=${READ_SCOPE:-}
case "$READ_SCOPE" in '' | round | match) ;; *) echo "READ_SCOPE must be round or match"; exit 1 ;; esac
OUT=${EVAL_OUT:-$ROOT/eval/research/16.10/stage$STAGE${PART:+-$PART}${READ_SCOPE:+-readscope-$READ_SCOPE}}
DRY=${DRY:-0}
EPISODES=${EPISODES:-}
CELL_CORES=${CELL_CORES:-8}
PORT0=${PORT0:-29100}
CELLS=${CELLS:-/root/cells}
SHIPRUN=s41c-ctl-d14-s101
SHIP=$CK/$SHIPRUN/0000000099614720.bin
EXP1=$CK/s34a2-exp-shipsearch-s95/0000000099614720.bin
# 17.1b. The stage 1 seeds are knobs; unset they are 1610 and 1611, the 16.10b and 16.12 cells.
EXP1_SEED=${EXP1_SEED:-1610}
ATK_SEED=${ATK_SEED:-1611}
SX="--search 3,4,16 --honest 4 --search-threads 2 --search-lead 1${READ_SCOPE:+ --read-scope $READ_SCOPE}"
FAMS=${FAMS:-"s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118"}
ARMS=${ARMS:-"s49a-C-d14-s181 s49b-C-d14-s182 s49c-C-d14-s183 s49d-C-d14-s184 s49e-C-d14-s185 s49f-B-d14-s181 s49g-B-d14-s182 s49h-B-d14-s183 s49i-B-d14-s184 s49j-B-d14-s185"}
case "$STAGE" in 1 | 2) ;; *) echo "STAGE must be 1 or 2"; exit 1 ;; esac
if [ "$STAGE" = 2 ]; then
  case "$PART" in sim | rt | h2h | mech) ;; *) echo "STAGE=2 needs PART=sim, rt, h2h or mech"; exit 1 ;; esac
  [ -n "$CAND" ] || { echo "refusing: STAGE=2 needs CAND=<the candidate arm id from the stage 1 verdict>"; exit 1; }
  case " $ARMS " in *" $CAND "*) ;; *) echo "CAND $CAND is not one of ARMS"; exit 1 ;; esac
  # 16.10c (reviewer, Henry's go 2026-11-18): the best C arm also runs stage 2, under the same frozen items.
  case "$CAND" in *-B-* | *-D-* | *-A-* | s49e-C-d14-s185) ;; *) echo "refusing: the candidate is not a B or D arm or the 16.10c C arm"; exit 1 ;; esac
fi
ck_of() { echo "$CK/$1/0000000099614720.bin"; }
# queue entry: name|kind|keep logs|args   (kind: sim, plain)
queue=()
sim_cell() {  # sim_cell NAME ARM_ID OPPONENT_BIN SEAT EPISODES SEED
  queue+=("$1|sim|0|--weights $(ck_of "$2") --opponent-weights $3 --seat $4 --episodes ${EPISODES:-$5} --seed $6 $SX")
}
case "$STAGE" in
  1)
    # EXTRA_ARMS (16.12) replaces the ship: set it empty to play ARMS only, the ship's cells being reused.
    for arm in $ARMS ${EXTRA_ARMS-$SHIPRUN}; do
      for seat in 0 1; do
        sim_cell "E1-$arm-p$((seat + 1))" "$arm" "$EXP1" "$seat" 200 "$EXP1_SEED"
        for run in $FAMS; do
          sim_cell "A-$arm-${run%%-*}-p$((seat + 1))" "$arm" "$CK/$run/0000000099614720.bin" "$seat" 100 "$ATK_SEED"
        done
      done
    done ;;
  2)
    case "$PART" in
      sim)
        for arm in $CAND $SHIPRUN; do for seat in 0 1; do
          sim_cell "E1-$arm-p$((seat + 1))" "$arm" "$EXP1" "$seat" 200 1612
        done; done ;;
      rt)
        for pair in "Thunder2021 13165 1" "ERHEA_PI 14165 0"; do set -- $pair
          for arm in K S; do
            w=$(ck_of $CAND); [ $arm = S ] && w=$SHIP
            queue+=("R-$arm-$1|plain|$3|--seed $2 --games ${EPISODES:-100} --weights $w $SX --no-input-sync --opponents $1")
          done
        done ;;
      h2h)
        queue+=("H-K-p1|plain|0|--seed 1613 --games ${EPISODES:-200} --weights $(ck_of $CAND) $SX --opponent-weights $SHIP --opponent-search 3,4,16")
        queue+=("H-K-p2|plain|0|--seed 1613 --games ${EPISODES:-200} --weights $SHIP $SX --opponent-weights $(ck_of $CAND) --opponent-search 3,4,16") ;;
      mech)
        queue+=("M-K-exp1|plain|1|--seed 1614 --games ${EPISODES:-200} --weights $(ck_of $CAND) $SX --opponent-weights $EXP1") ;;
    esac ;;
esac

# The binding C-arm check: before any C cell runs, its final checkpoint's 16 block columns must be exactly zero.
voided=()
for arm in $ARMS; do
  case "$arm" in *-C-* | *-D-*) ;; *) continue ;; esac  # 16.12's D arms also write the block as zeros
  w=$(ck_of "$arm")
  if [ -s "$w" ] && ! $PY tools/check_zero_block.py "$w" > /dev/null 2>&1; then voided+=("$arm"); fi
done
if [ "${#voided[@]}" -gt 0 ]; then
  keep=()
  for spec in "${queue[@]}"; do
    drop=0; for v in "${voided[@]}"; do case "${spec%%|*}" in *"-$v-"* | *"$v"*) drop=1 ;; esac; done
    [ $drop = 0 ] && keep+=("$spec")
  done
  queue=("${keep[@]}")
fi
if [ -n "${ONLY:-}" ]; then  # a smoke test runs a subset: ONLY="name name"
  keep=()
  for spec in "${queue[@]}"; do for n in $ONLY; do [ "${spec%%|*}" = "$n" ] && keep+=("$spec"); done; done
  queue=("${keep[@]}")
fi
if [ "$DRY" = 1 ]; then [ "${#voided[@]}" -gt 0 ] && echo "voided C arms: ${voided[*]}"; printf '%s\n' "${queue[@]}" | cut -c1-250; echo "cells ${#queue[@]} out $OUT"; exit 0; fi
if [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then echo "refusing: $OUT already has output"; exit 1; fi
for spec in "${queue[@]}"; do
  for w in $(grep -o -- '--\(opponent-\)\?weights [^ ]*' <<< "$spec" | awk '{print $2}'); do
    [ -s "$w" ] || { echo "missing $w"; exit 1; }
  done
done
mkdir -p "$OUT/ck" "$OUT/reports" "$OUT/logs" "$CELLS" || exit 1
printf "%s\n" "${voided[@]:-}" | grep . > "$OUT/c_voided.txt" || : > "$OUT/c_voided.txt"
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
echo "physical cores: ${#CORES[@]} cells: ${#queue[@]}"

if [[ "${queue[0]}" == *"|sim|"* ]]; then
  SLOTS=${SLOTS:-$(( ${#CORES[@]} / 2 ))}; [ "$SLOTS" -ge 1 ] || SLOTS=1
  $PY -c "import sys; sys.path.insert(0,'tools'); import eval_cell; eval_cell.ensure_binary()" || exit 1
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
      dest=$OUT/ck/$name; rm -rf "$dest"
      echo "== $name start $(date -u +%FT%TZ) slot $slot cpus $cpus" >> "$OUT/driver.log"
      ( cd "$ROOT" && taskset -c "$cpus" $PY tools/eval_cell.py --out "$dest" $args > "$OUT/ck/$name.log" 2>&1 )
      rc=$?
      { echo "exit $rc $name"; echo "== $name end $(date -u +%FT%TZ)"; } >> "$OUT/driver.log"
    done
  }
  for ((s = 0; s < SLOTS; s++)); do worker "$s" & done
  wait
  echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
  exit 0
fi

# bridge cells: in waves that fit the cores, each cell on its own cores with its own tree and port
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
  name=${spec%%|*}; r=${spec#*|}; r=${r#*|}; keep=${r%%|*}; args=${r#*|}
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
  if [ "$keep" = 1 ]; then
    mkdir -p "$OUT/logs/$name"; g=0
    for f in $(ls "$t"/third_party/FightingICE7.1/log/replay/*.json 2>/dev/null | sort); do
      g=$((g + 1)); gzip -c "$f" > "$OUT/logs/$name/game-$(printf %03d $g).json.gz"
    done
    echo "replay logs $g $name" >> "$OUT/driver.log"
  fi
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
