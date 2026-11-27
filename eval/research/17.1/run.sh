#!/usr/bin/env bash
# 17.1b. Stage 1 cells for sweeps/s54.json (K = flag off, L = learner_rows_only 1). A thin front for
# eval/research/16.10/run.sh (the simulator cells) and eval/research/16.12/guard.sh (the guard rail), as 16.12/run.sh is. The runner
# prepares this; the reviewer runs it on Henry's go after s54 has trained. Every number is the arm's FINAL scheduled checkpoint
# ($CK/<arm id>/0000000099614720.bin) played with the ship's search contract. No BlackMamba. Never rerun a cell for a better number.
#   PART=sim    EXP1 plain, both seats, 200 per seat, seed 1710; the 8 s43 attackers, 100 per seat per family, seed 1711; the ten
#               arms only (the ship's cells are 16.12's and are not rerun: the rule compares L with K).
#   PART=guard  the ten arms against s42b and s42c as plain opponents, 20 games a seat each, seeds 171200 + 1000 g, counting
#               STAND_D_DB_BB (16.12/guard.sh with SEED_BASE 171200); this is the "seed 1712" rail.
# DRY=1 lists the cells. Refuses an output directory that has output.
set -u
cd "$(dirname "$0")/../../.."
PART=${PART:-sim}
K_ARMS="s54a-K-d14-s1301 s54b-K-d14-s1302 s54c-K-d14-s1303 s54d-K-d14-s1304 s54e-K-d14-s1305"
L_ARMS="s54f-L-d14-s1301 s54g-L-d14-s1302 s54h-L-d14-s1303 s54i-L-d14-s1304 s54j-L-d14-s1305"
ARMS=${ARMS:-"$K_ARMS $L_ARMS"}
case "$PART" in
  sim)
    export ARMS EXTRA_ARMS="" STAGE=1 EXP1_SEED=1710 ATK_SEED=1711
    export EVAL_OUT=${EVAL_OUT:-$PWD/eval/research/17.1/stage1}
    exec bash eval/research/16.10/run.sh ;;
  guard)
    export ARMS SEED_BASE=171200 OUT=${OUT:-eval/research/17.1/guard}
    exec bash eval/research/16.12/guard.sh ;;
  *) echo "PART=sim|guard"; exit 1 ;;
esac
