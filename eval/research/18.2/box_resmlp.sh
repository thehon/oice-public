#!/bin/bash
# 18.2c3 box script, for the reviewer's GPU legs (18.2r). `dry` prints the command list and does not build or train. The other
# modes run on a GPU box with nvcc (the runner's host has none: the patch applies, `make patch-check`, and the host math runs, but
# the kernels have never been compiled there). The legs are the table in eval/research/18.2/DESIGN_RESMLP.md section 8.
#   bash eval/research/18.2/box_resmlp.sh dry
#   bash eval/research/18.2/box_resmlp.sh kernels     build (bf16 and float32); the three self tests on both
#   bash eval/research/18.2/box_resmlp.sh identical   legacy mingru with and without puffer_resmlp.patch: plain pass and learner_rows_only pass
#   bash eval/research/18.2/box_resmlp.sh repeat      resmlp with the critic and aux, 2M steps twice: identical checkpoint
#   bash eval/research/18.2/box_resmlp.sh agree       a float32 resmlp checkpoint, FICE_AGREE capture against the CPU FicePolicy
#   bash eval/research/18.2/box_resmlp.sh export      the smoke's final checkpoint is a valid, loadable, actor-only file with a zero value row, plays one cc game under env_eval; a .train.bin exists and is skipped
#   bash eval/research/18.2/box_resmlp.sh smoke       20M steps of sweeps/s18c-smoke.json (arm P, then arm L)
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
puffer="$root/third_party/PufferLib"
py=${PY:-$root/.venv/bin/python}; [ -x "$py" ] || py=python3
# CUDA graphs off wherever two runs are compared: with them on, two runs of one build differed on a box on 2026-11-22.
identical_args="--train.total_timesteps=2000000 --base.seed=1 --vec.total_agents=512 --vec.num_threads=4 --selfplay.enabled=0 --vec.num_policies=1 --vec.hist_policy_percent=0 --base.cudagraphs=-1"
resmlp_args="--base.async=0 --env.cadence_mode=cc --env.use_live_control=1 --env.obs_spec=9 --policy.arch=resmlp --policy.hidden_size=512 --policy.num_layers=4 --train.learner_rows_only=1 --train.norm_adv=1 --train.mask_draining_frames=1 --train.priv_critic=1 --train.aux_pred_coef=0.1 --train.reward_clip=2.0"

build_trainer() {
  git -C "$puffer" checkout -- src/pufferl.cu src/algo.cu build.sh
  if [ "${1:-}" = unpatched ]; then FICE_NO_RESMLP_PATCH=1 bash tools/build_env.sh; else bash tools/build_env.sh; fi
  ( cd "$puffer" && ./build.sh fice )
  if [ "${2:-}" = float ]; then ( cd "$puffer" && ./build.sh fice puffer_float --float ); fi
}

last_checkpoint() { ls -t "$puffer/checkpoints/fice/$1"/*.bin | grep -v '\.train\.bin$' | grep -v '\.ema\.bin$' | head -1; }

case "${1:-}" in
  dry)
    cat <<EOT
kernels: git -C third_party/PufferLib checkout -- src/pufferl.cu src/algo.cu build.sh ; bash tools/build_env.sh ; ./build.sh fice ; ./build.sh fice puffer_float --float
kernels: ./puffer forced-self-test ; ./puffer v2-ppo-self-test ; ./puffer resmlp-self-test
kernels: ./puffer_float resmlp-self-test (the float build runs the finite-difference checks the bf16 build skips)
identical: FICE_NO_RESMLP_PATCH=1 bash tools/build_env.sh ; ./build.sh fice ; bash tools/build_env.sh ; ./build.sh fice
identical: pass plain: train old, old2 (unpatched) and new with --base.cudagraphs=-1, mingru, flags off; sha256 of the checkpoints; fails if old != old2, or new != old
identical: pass rows: the same three runs with --train.learner_rows_only=1; the same two failures
repeat: ./puffer train --base.run_id=resmlp_rep_a --policy.arch=resmlp --train.priv_critic=1 --train.aux_pred_coef=0.1 (2M steps, --base.cudagraphs=-1) ; the same as resmlp_rep_b ; fails unless the checkpoints are identical
agree: ./puffer_float train a short resmlp run ; FICE_AGREE=<out> ./puffer_float eval <checkpoint> --headless (resmlp keys) ; tools/agree.py --compare <out> --checkpoint <checkpoint> ; fails below 0.999
export: the smoke's final .bin has fice_resmlp_weight_count floats and a zero decoder row 46; fice_policy_load accepts it; a .train.bin exists and the latest-checkpoint scan skips it
export: env_eval --bot 8 --episodes 1 --policy checkpoint --weights <ckpt> --rounds 1 --round-frames 600 --cadence-mode cc (one cc game, spec 9 from the sidecar); fails on a non-zero exit or a game with no frames
smoke: python3 tools/sweep.py sweeps/s18c-smoke.json   (arm P: privileged critic; arm L: priv_critic_legal_only 1)
smoke: python3 eval/research/18.2/check_resmlp_smoke.py CONSOLE   (no NaN; finite aux_loss, vf_loss_priv, actor_ent; the last third of the intervals below the first; SPS printed)
EOT
    ;;
  kernels)
    build_trainer patched float
    ( cd "$puffer" && ./puffer forced-self-test && ./puffer v2-ppo-self-test && ./puffer resmlp-self-test && ./puffer_float resmlp-self-test )
    ;;
  identical)
    build_trainer unpatched
    cp "$puffer/puffer" /tmp/puffer_old
    build_trainer
    cp "$puffer/puffer" /tmp/puffer_new
    cd "$puffer"
    for pass in plain rows; do
      extra=""
      [ "$pass" = rows ] && extra="--train.learner_rows_only=1"
      declare -A sha=()
      for tag in old old2 new; do
        bin=/tmp/puffer_${tag%2}
        "$bin" train --base.run_id="ident182c_${pass}_$tag" $identical_args $extra > "/tmp/ident182c_${pass}_$tag.log" 2>&1
        sha[$tag]=$(sha256sum "$(last_checkpoint "ident182c_${pass}_$tag")" | cut -d' ' -f1)
        echo "$pass $tag ${sha[$tag]}"
      done
      if [ "${sha[old]}" != "${sha[old2]}" ]; then
        echo "FAIL ($pass): old and old2 differ: the run is not deterministic on this box, so nothing can be compared"; exit 1
      fi
      if [ "${sha[old]}" != "${sha[new]}" ]; then
        echo "FAIL ($pass): old and new differ: the 18.2c3 patch changes a mingru run"; exit 1
      fi
      echo "identical ($pass): old = old2 = new (${sha[old]})"
    done
    ;;
  repeat)
    build_trainer
    cd "$puffer"
    declare -A sha=()
    for tag in a b; do
      ./puffer train --base.run_id="resmlp_rep_$tag" $identical_args $resmlp_args > "/tmp/resmlp_rep_$tag.log" 2>&1
      sha[$tag]=$(sha256sum "$(last_checkpoint "resmlp_rep_$tag")" | cut -d' ' -f1)
      echo "$tag ${sha[$tag]}"
    done
    if [ "${sha[a]}" != "${sha[b]}" ]; then
      echo "FAIL: two runs of the same resmlp arm differ: a new kernel is not deterministic"; exit 1
    fi
    echo "repeat: a = b (${sha[a]})"
    ;;
  agree)
    build_trainer patched float
    cd "$puffer"
    ./puffer_float train --base.run_id=resmlp_agree $identical_args $resmlp_args > /tmp/resmlp_agree_train.log 2>&1
    ckpt=$(last_checkpoint resmlp_agree)
    # 18.2r (reviewer): the trainer writes no sidecar; write it from the run's resolved ini, as sweep.py does.
    "$py" -c "import sys; sys.path.insert(0, '$root/tools'); from pathlib import Path; import run_manifest as rm; ck = Path('$ckpt'); rm.write_sidecar(ck, rm.resolved_config_from_ini(Path('$puffer/logs/fice/resmlp_agree.ini')), 'resmlp_agree', 'box')"
    out=/tmp/resmlp_gpu_actions.jsonl
    FICE_AGREE=$out ./puffer_float eval "$ckpt" --headless --vec.total_agents=2 --vec.num_buffers=1 --vec.num_threads=1 \
      --vec.num_policies=1 --base.eval_episodes=1 --env.seed=1 $resmlp_args > /tmp/resmlp_agree_eval.log 2>&1
    "$py" "$root/tools/agree.py" --compare "$out" --checkpoint "$ckpt" | tee /tmp/resmlp_agree.txt
    rate=$(sed -n 's/^CPU\/GPU agreement \([0-9.]*\) .*/\1/p' /tmp/resmlp_agree.txt | head -1)
    "$py" -c "import sys; sys.exit(0 if float('$rate') >= 0.999 else 1)" || { echo "FAIL: action agreement $rate is below 0.999"; exit 1; }
    echo "agree: $rate"
    ;;
  export)
    ckpt=${CKPT:-$(last_checkpoint "${RUN_ID:-s18csmoke20-P-d14-s181}")}
    "$py" "$root/eval/research/18.2/check_resmlp_export.py" "$ckpt"
    ;;
  smoke)
    build_trainer
    python3 tools/sweep.py sweeps/s18c-smoke.json
    echo "then: python3 eval/research/18.2/check_resmlp_smoke.py <console of each arm>"
    ;;
  *)
    echo "usage: $0 dry|kernels|identical|repeat|agree|export|smoke" >&2
    exit 2
    ;;
esac
