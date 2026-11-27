#!/usr/bin/env bash
# 14.3a archive collection. The reviewer runs this. The runner does not.
# TAG_TARGET is 5000 per tag. Selection seed 14301. Output is a new directory.
# build() confirms exact replay on every entry before it writes the manifest.
# DRY=1 prints the command and creates nothing.
set -u
cd "$(dirname "$0")/../../.."
OUT=eval/research/14.3a/archive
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
  --learned-seeds 24
  --bot-seeds 10
)

if [ "$DRY" = 1 ]; then
  printf '%q ' "${cmd[@]}"
  echo
  echo "not launched"
  exit 0
fi

export LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
"${cmd[@]}"
