#!/usr/bin/env bash
# 17.7b. The cells for sweeps/s56.json (the A arms: the 16.12 D recipe with a constant retention anchor). A thin front for
# eval/research/16.10/run.sh (simulator, real-time and head-to-head cells) and eval/research/16.12/guard.sh (the guard rail), as
# 16.12/run.sh is. The runner prepares this; the reviewer runs it on Henry's go after s56 has trained. Every number is the arm's FINAL
# scheduled checkpoint ($CK/<arm id>/0000000099614720.bin) played with the ship's search contract. No BlackMamba. Never rerun a
# cell for a better number. The seeds are 16.12's, so the D arms' and the ship's rows are reused and not rerun.
#   STAGE=1 PART=sim    EXP1 plain, both seats, 200 per seat, seed 1610; the 8 s43 attackers, 100 per seat per family, seed 1611;
#                       the five A arms only.
#   STAGE=1 PART=guard  the five A arms against s42b and s42c as plain opponents, 20 games a seat each, seeds 160000 + 1000 g,
#                       counting STAND_D_DB_BB (16.12/guard.sh).
#   STAGE=2 PART=sim|rt|h2h|mech CAND=<A arm>   the 16.12 stage 2 cells for the candidate (EXP1 simulator seed 1612, Java real time
#                       against Thunder2021 and ERHEA_PI, head to head, the mechanism cell). Item 3, the 16.11 short Thunder2021
#                       screen, runs with eval/research/16.11/run.py under its own freeze. Items 4 run alone on a quiet box.
# DRY=1 lists the cells. A-arm checkpoints whose 16 block columns are not exactly zero are voided (the same check as the D arms).
# Refuses an output directory that has output.
set -u
cd "$(dirname "$0")/../../.."
STAGE=${STAGE:?STAGE=1 or 2}
PART=${PART:-sim}
A_ARMS=${A_ARMS:-"s56a-A-d14-s181 s56b-A-d14-s182 s56c-A-d14-s183 s56d-A-d14-s184 s56e-A-d14-s185"}
case "$STAGE:$PART" in
  1:sim)
    export ARMS="$A_ARMS" EXTRA_ARMS="" STAGE=1 EXP1_SEED=1610 ATK_SEED=1611
    export EVAL_OUT=${EVAL_OUT:-$PWD/eval/research/17.7/stage1}
    exec bash eval/research/16.10/run.sh ;;
  1:guard)
    export ARMS="$A_ARMS" SEED_BASE=160000 OUT=${OUT:-eval/research/17.7/guard}
    exec bash eval/research/16.12/guard.sh ;;
  2:sim | 2:rt | 2:h2h | 2:mech)
    export ARMS="$A_ARMS" STAGE=2 PART
    export EVAL_OUT=${EVAL_OUT:-$PWD/eval/research/17.7/stage2-$PART}
    exec bash eval/research/16.10/run.sh ;;
  *) echo "STAGE=1 PART=sim|guard, or STAGE=2 PART=sim|rt|h2h|mech CAND=<A arm>"; exit 1 ;;
esac
