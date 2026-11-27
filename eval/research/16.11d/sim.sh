#!/bin/bash
# 16.11d step 2 (reviewer, Henry's go 2026-11-20): simulator screen, soup K vs ship S, both with the deployed search.
# Cells: EXP1 (100 games/seat, seed 1615), the 8 s43 attackers (25/seat each, seed 1616), ship self-play as the
# Thunder-like stand-in (50/seat, seed 1617). Games per cell via tools/eval_cell.py. Resumable.
cd "$(dirname "$0")/../../.."
OUT=${OUT:-eval/research/16.11d/sim}
CK=eval/bridge_checkpoints
K=$CK/soup4-d14-s101-104/0000000099614720.bin
S=$CK/s41c-ctl-d14-s101/0000000099614720.bin
SX="--search 3,4,16 --honest 4 --search-threads 2 --search-lead 1"
mkdir -p "$OUT/ck"
q=()
for arm in K S; do w=$K; [ $arm = S ] && w=$S
  for seat in 0 1; do p=$((seat + 1))
    q+=("E1-$arm-p$p|$w|$CK/s34a2-exp-shipsearch-s95/0000000099614720.bin|$seat|100|1615")
    for f in s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 \
             s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118; do
      q+=("A-$arm-${f%%-*}-p$p|$w|$CK/$f/0000000099614720.bin|$seat|25|1616"); done
    q+=("SP-$arm-p$p|$w|$S|$seat|50|1617")
  done
done
cell() { IFS='|' read -r name w opp seat n seed <<< "$1"
  [ -s "$OUT/ck/$name/checkpoint.jsonl" ] && return 0
  rm -rf "$OUT/ck/$name"
  if .venv/bin/python tools/eval_cell.py --weights "$w" --opponent-weights "$opp" --seat "$seat" --episodes "$n" \
       --seed "$seed" --out "$OUT/ck/$name" $SX > "$OUT/ck/$name.log" 2>&1; then echo "exit 0 $name $(date -u +%FT%TZ)"
  else echo "exit 1 $name $(date -u +%FT%TZ)"; fi >> "$OUT/driver.log"; }
export -f cell; export OUT SX
.venv/bin/python -c "import sys; sys.path.insert(0,'tools'); import eval_cell; eval_cell.ensure_binary()" || { echo STOP build >> "$OUT/driver.log"; exit 1; }
J=$(( $(.venv/bin/python -c "import os; print(len(os.sched_getaffinity(0)))") / 2 ))
echo "START $(date -u +%FT%TZ) head $(git rev-parse --short HEAD) cells ${#q[@]} jobs $J" >> "$OUT/driver.log"
printf '%s\n' "${q[@]}" | xargs -P "$J" -I{} bash -c 'cell "{}"'
echo "SIM_DONE $(date -u +%FT%TZ)" >> "$OUT/driver.log"
