#!/bin/bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
puffer="$root/third_party/PufferLib"

if [ ! -d "$puffer/.git" ]; then
    echo "PufferLib is absent; run make fetch first" >&2
    exit 1
fi
mkdir -p "$puffer/ocean/fice" "$puffer/config"
cp "$root/env/ocean/fice/fice.h" "$puffer/ocean/fice/"
cp "$root/engine/buffer_profile.h" "$puffer/ocean/fice/"
cp "$root/engine/buffer_profile.h" "$puffer/src/"
cp "$root/engine/frame_pool.h" "$puffer/src/"
cp "$root/engine/population.h" "$puffer/src/"
cp "$root/engine/fice_v2_ppo_impl.h" "$puffer/src/"
cp "$root/engine/fice.h" "$puffer/ocean/fice/fice_core.h"
cp "$root"/engine/fice_*.c "$puffer/ocean/fice/"
cp "$root/engine/fice_guard.h" "$puffer/ocean/fice/"
sed -i 's/#include "fice.h"/#include "fice_core.h"/' "$puffer"/ocean/fice/fice_*.c
cp "$root/env/config/fice.ini" "$puffer/config/fice.ini"
# A marker already in the file is not proof the patch finished. patch applies
# the hunks it can, writes a .rej, and exits 1; the next run then sees the
# marker and skips. Dry-run first, and refuse any reject that is already there.
refuse_rejects() {
  local reject
  reject=$(find "$puffer" -name '*.rej' -print -quit)
  if [ -n "$reject" ]; then
    echo "refusing to build: $reject is a partial patch" >&2
    exit 1
  fi
}
apply_cu_patch() {
  local marker="$1"
  local patchfile="$2"
  refuse_rejects
  if grep -q "$marker" "$puffer/src/pufferl.cu"; then
    return 0
  fi
  if ! patch --dry-run -p1 -d "$puffer" < "$patchfile" > /dev/null; then
    echo "refusing to build: $patchfile does not apply cleanly" >&2
    exit 1
  fi
  patch -p1 -d "$puffer" < "$patchfile"
  refuse_rejects
}
# F7 Task 13. The ladder's early-stop lives in upstream pufferl.cu, which is
# not part of this repo; re-apply the patch on top of the pinned commit.
apply_cu_patch "F7 Task 13" "$root/tools/puffer_ladder.patch"
# F7 Task 17a. <run_id>.ini is written at config resolution and again at exit.
apply_cu_patch "F7 Task 17a" "$root/tools/puffer_ini_order.patch"
# F7 Task 30. ./puffer eval writes gpu_actions.jsonl when FICE_AGREE is set.
apply_cu_patch "F7 Task 30" "$root/tools/puffer_agree.patch"
# Task 5.2a. Losses column gains grad_norm, grad_clip, ret_mean, ret_std.
apply_cu_patch "Task 5.2a" "$root/tools/puffer_trainstats.patch"
# Task 6.2a. selfplay.frozen_path holds one opponent for the whole run.
apply_cu_patch "Task 6.2a" "$root/tools/puffer_frozen_opp.patch"
# Task 7.3. Policy and entropy gradients average over decision rows.
apply_cu_patch "Task 7.3" "$root/tools/puffer_decision_loss.patch"
# Task 7.4a. grow appends this run's checkpoints after the frozen anchors.
apply_cu_patch "Task 7.4a" "$root/tools/puffer_pool_grow.patch"
# Task 7.4b. PFSP draws grow-pool entries by the learner's win-rate EMA.
apply_cu_patch "Task 7.4b" "$root/tools/puffer_pfsp.patch"
# Task 8.3. A frozen pool may use a different hidden size than the learner.
apply_cu_patch "Task 8.3" "$root/tools/puffer_arch_split.patch"
# Task 8.4. mlp encoder is per policy. Frozen slots keep their sidecar encoder.
apply_cu_patch "Task 8.4" "$root/tools/puffer_mlp_encoder.patch"
# Task 8.2g. Frozen policy opponents can take the masked argmax.
apply_cu_patch "Task 8.2g" "$root/tools/puffer_frozen_argmax.patch"
# Task 8.6. A frozen v3 member gathers the first 264 observation columns.
apply_cu_patch "Task 8.6" "$root/tools/puffer_obs_prefix.patch"
# Task 8.6b. env.obs_spec selects the row width. 3 is 264, 4 is 516.
apply_cu_patch "Task 8.6b" "$root/tools/puffer_obs_width.patch"
# Task 9.1c. Spec 5 is 728. Spec 4 stays 516. A lower spec may be a prefix.
apply_cu_patch "Task 9.1c" "$root/tools/puffer_obs_v5.patch"
# Task 9.2a. train.ema_decay writes a sibling .ema.bin. 0 leaves the path idle.
apply_cu_patch "Task 9.2a" "$root/tools/puffer_ema.patch"
# Task 9.5a. selfplay.minimax_coef subtracts the frozen seat's next value.
apply_cu_patch "Task 9.5a" "$root/tools/puffer_minimax.patch"
# Task 9.3. train.distil_coef adds KL(target || pi) on flagged rows.
apply_cu_patch "Task 9.3" "$root/tools/puffer_distil.patch"
# Task 12.1. selfplay.frozen_search hands the one frozen seat to FiceSearch.
apply_cu_patch "Task 12.1" "$root/tools/puffer_frozen_search.patch"
# 14P.0b. Optional per-buffer environment sum, mean and maximum.
apply_cu_patch "14P.0b" "$root/tools/puffer_buffer_profile.patch"
# 14.3b. env.reset_share restores archived positions; forced rows leave the loss.
# FICE_NO_RESET_PATCH=1 builds the trainer without it, for the off-is-identical comparison.
if [ -z "${FICE_NO_RESET_PATCH:-}" ]; then
  apply_cu_patch "14.3b" "$root/tools/puffer_reset_forced.patch"
  apply_cu_patch "14.3b rework 1" "$root/tools/puffer_reset_rework.patch"
fi
apply_cu_patch "14P.2b schedule_pool" "$root/tools/puffer_schedule_pool.patch"
# 14.5b-def. A fixed share of hist envs faces population_runs.
# Reviewer: the marker must be text the patch adds ("14.5b-def population" is not,
# so a second build re-applied the patch and refused).
apply_cu_patch "14.5b-def. 0 is off." "$root/tools/puffer_population.patch"
# Task 16.1b. The 46-wide head: distil rows, member width check, per-slot hold mask.
apply_cu_patch "Task 16.1b. The action head" "$root/tools/puffer_hold_actions.patch"
# Its two forced-row self-test hunks sit in code the 14.3b reset patches add, so they ship
# as their own patch and apply only with them (FICE_NO_RESET_PATCH=1 skips both).
if [ -z "${FICE_NO_RESET_PATCH:-}" ]; then
  apply_cu_patch "constexpr int A = FICE_NUM_MACROS" "$root/tools/puffer_hold_actions_fst.patch"
fi
# 17.1a. train.learner_rows_only / learner_rows_value: a seat the learner did not play leaves the PPO loss. It
# reuses the 14.3b forced-row mask, so it ships with the reset patches (FICE_NO_RESET_PATCH=1 skips it too).
# FICE_NO_LEARNER_ROWS_PATCH=1 skips only this one, for the off-is-identical comparison against a build without it.
if [ -z "${FICE_NO_RESET_PATCH:-}" ] && [ -z "${FICE_NO_LEARNER_ROWS_PATCH:-}" ]; then
  apply_cu_patch "17.1a. train.learner_rows_only" "$root/tools/puffer_learner_rows.patch"
fi
# 17.7a. train.anchor_coef / anchor_model_path: a KL term to a frozen anchor policy on the learner's rows. It builds on the
# row-mask hunks, so it ships with them. FICE_NO_ANCHOR_PATCH=1 skips only this one, for the off-is-identical comparison.
if [ -z "${FICE_NO_RESET_PATCH:-}" ] && [ -z "${FICE_NO_LEARNER_ROWS_PATCH:-}" ] && [ -z "${FICE_NO_ANCHOR_PATCH:-}" ]; then
  apply_cu_patch "17.7a. The anchor: policy 0" "$root/tools/puffer_anchor.patch"
fi
# 18.2b. train.norm_adv / train.mask_draining_frames / train.reward_clip, and the epoch-0 learner_steps_per_epoch line. It builds on
# the row-mask and anchor hunks (the loss kernel's drain arguments follow the anchor's), so it ships with them.
# FICE_NO_V2_PPO_PATCH=1 skips only this one, for the off-is-identical comparison against a build without it.
if [ -z "${FICE_NO_RESET_PATCH:-}" ] && [ -z "${FICE_NO_LEARNER_ROWS_PATCH:-}" ] && [ -z "${FICE_NO_ANCHOR_PATCH:-}" ] \
    && [ -z "${FICE_NO_V2_PPO_PATCH:-}" ]; then
  apply_cu_patch "18.2b. train.norm_adv" "$root/tools/puffer_v2_ppo.patch"
fi
# 18.2c3. policy.arch resmlp, train.priv_critic / priv_critic_legal_only / aux_pred_coef, and the *.train.bin file. It builds on
# the 18.2b hunks (the drain arguments, actor_forced), so it ships with them. FICE_NO_RESMLP_PATCH=1 skips only this one, for the
# off-is-identical comparison against a build without it.
if [ -z "${FICE_NO_RESET_PATCH:-}" ] && [ -z "${FICE_NO_LEARNER_ROWS_PATCH:-}" ] && [ -z "${FICE_NO_ANCHOR_PATCH:-}" ] \
    && [ -z "${FICE_NO_V2_PPO_PATCH:-}" ] && [ -z "${FICE_NO_RESMLP_PATCH:-}" ]; then
  apply_cu_patch "18.2c3. The training-only block. Registered" "$root/tools/puffer_resmlp.patch"
fi
# 18.3c. The league mix: up to 16 population members, bot members, selfplay.pool_slots own-snapshot PFSP slots, the epoch-0 layout census.
# It builds on every patch above, so it ships with them. FICE_NO_LEAGUE_V2_PATCH=1 skips only this one, for the off-is-identical comparison.
if [ -z "${FICE_NO_RESET_PATCH:-}" ] && [ -z "${FICE_NO_LEARNER_ROWS_PATCH:-}" ] && [ -z "${FICE_NO_ANCHOR_PATCH:-}" ] \
    && [ -z "${FICE_NO_V2_PPO_PATCH:-}" ] && [ -z "${FICE_NO_RESMLP_PATCH:-}" ] && [ -z "${FICE_NO_LEAGUE_V2_PATCH:-}" ]; then
  apply_cu_patch "18.3c. Own-snapshot PFSP slots" "$root/tools/puffer_league_v2.patch"
fi
cd "$puffer"
exec ./build.sh fice --cpu
