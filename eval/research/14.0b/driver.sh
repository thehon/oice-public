#!/usr/bin/env bash
# 14.0b scores recorded games. It does not launch a game, a rental, or training.
set -euo pipefail
cd "$(dirname "$0")/../../.."
exec .venv/bin/python tools/research14_transfer.py \
  --phase eval/research/14.0b/phase1.json --score
