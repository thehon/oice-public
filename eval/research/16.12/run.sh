#!/usr/bin/env bash
# 16.12a. The D arms' cells. A thin front for eval/research/16.10/run.sh (the simulator, real-time and head-to-head cells
# are the same cells) and eval/research/16.12/guard.sh (the guard rail). The runner prepares this; the reviewer runs it on
# Henry's go after sweeps/s52.json has trained. Every number is the arm's FINAL scheduled checkpoint
# ($CK/<arm id>/0000000099614720.bin) played with the ship's search contract. No BlackMamba anywhere. Never rerun a
# cell for a better number.
#
#   STAGE=1 PART=sim     EXP1 plain, both seats, 200 games per seat, seed 1610, and the 8 s43 attackers, 100 per seat per
#                        family, seed 1611, for the five D arms only. The ship's and the C arms' cells are the 16.10b stage 1
#                        cells and are reused, not rerun.
#   STAGE=1 PART=guard   the guard rail: the five D arms, the five 16.10b C arms and the ship against s42b and s42c as plain
#                        opponents, 20 games a seat each, seeds 160000 + 1000 g, counting STAND_D_DB_BB (guard.sh).
#   STAGE=2 PART=sim|rt|h2h|mech CAND=<D arm>   the 16.10 stage 2 cells for the candidate (EXP1 simulator, Java real time
#                        against Thunder2021 and ERHEA_PI, head to head, the mechanism cell). Item 3, the 16.11 short
#                        Thunder2021 screen, is run with eval/research/16.11/run.py under its own freeze and starts with its
#                        2-game launcher smoke.
# DRY=1 lists the cells. A D arm whose final checkpoint's 16 block columns are not exactly zero is voided and its cells are
# dropped (the same check as the C arms). Refuses an output directory that has output.
set -u
cd "$(dirname "$0")/../../.."
STAGE=${STAGE:?STAGE=1 or 2}
PART=${PART:-sim}
D_ARMS=${D_ARMS:-"s52a-D-d14-s181 s52b-D-d14-s182 s52c-D-d14-s183 s52d-D-d14-s184 s52e-D-d14-s185"}
case "$STAGE:$PART" in
  1:sim)
    export ARMS="$D_ARMS" EXTRA_ARMS="" STAGE=1
    export EVAL_OUT=${EVAL_OUT:-$PWD/eval/research/16.12/stage1}
    exec bash eval/research/16.10/run.sh ;;
  1:guard)
    exec bash eval/research/16.12/guard.sh ;;
  2:sim | 2:rt | 2:h2h | 2:mech)
    export ARMS="$D_ARMS" STAGE=2 PART
    export EVAL_OUT=${EVAL_OUT:-$PWD/eval/research/16.12/stage2-$PART}
    exec bash eval/research/16.10/run.sh ;;
  *) echo "STAGE=1 PART=sim|guard, or STAGE=2 PART=sim|rt|h2h|mech CAND=<D arm>"; exit 1 ;;
esac
