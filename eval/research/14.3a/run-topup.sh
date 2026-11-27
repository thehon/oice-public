#!/usr/bin/env bash
# 14.3a collection 2. Reviewer-frozen top-up for the pre_punish shortfall.
# 3× the first collection: --learned-seeds 72 --bot-seeds 30, about 9,240 games.
# Selection seed 14301. Output is a new directory. The tag is not loosened.
# DRY=1 prints the command and creates nothing. The runner does not launch it.
set -u
cd "$(dirname "$0")/../../.."
OUT=eval/research/14.3a/archive2
DRY=${DRY:-0}

if [ -d "$OUT" ] && [ -n "$(find "$OUT" -mindepth 1 -print -quit)" ]; then
  echo "refusing: $OUT already has output"
  exit 1
fi

cmd=(
  python3 tools/position_archive.py build
  --out "$OUT"
  --roster delay14
  --selection-seed 14301
  --reserved-family s39b2-gen2-d14-s75
  --learned-seeds 72
  --bot-seeds 30
)

if [ "$DRY" = 1 ]; then
  printf '%q ' "${cmd[@]}"
  echo
  echo "not launched"
  exit 0
fi

export LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
"${cmd[@]}"
