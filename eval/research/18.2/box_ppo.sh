#!/bin/bash
# 18.2b box script, for the reviewer's GPU legs (18.2r). `dry` prints the command list and does not build or train. The other
# modes run on a GPU box with nvcc (the runner's host has none: the patch applies, `make patch-check`, and its host math runs,
# `make v2-ppo-test`, but the kernels have never been compiled there).
#   bash eval/research/18.2/box_ppo.sh dry
#   bash eval/research/18.2/box_ppo.sh kernels      build, then ./puffer forced-self-test and ./puffer v2-ppo-self-test
#   bash eval/research/18.2/box_ppo.sh identical    flags off, twice (plain, then learner_rows_only 1): old == old2 and new == old, cudagraphs off
#   bash eval/research/18.2/box_ppo.sh smoke        20M steps of two arms (norm_adv + reward_clip; cc + draining mask), then check_smoke.py on each console
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
puffer="$root/third_party/PufferLib"
identical_args="--train.total_timesteps=2000000 --base.seed=1 --vec.total_agents=512 --vec.num_threads=4 --selfplay.enabled=0 --vec.num_policies=1 --vec.hist_policy_percent=0 --base.cudagraphs=-1"

build_trainer() {
  git -C "$puffer" checkout -- src/pufferl.cu src/algo.cu build.sh
  if [ "${1:-}" = unpatched ]; then
    FICE_NO_V2_PPO_PATCH=1 bash tools/build_env.sh
  else
    bash tools/build_env.sh
  fi
  ( cd "$puffer" && ./build.sh fice )
}

case "${1:-}" in
  dry)
    cat <<EOT
kernels: bash tools/build_env.sh
kernels: ./build.sh fice
kernels: ./puffer forced-self-test
kernels: ./puffer v2-ppo-self-test
identical: git -C third_party/PufferLib checkout -- src/pufferl.cu src/algo.cu build.sh
identical: FICE_NO_V2_PPO_PATCH=1 bash tools/build_env.sh
identical: ./build.sh fice
identical: pass plain: train old, old2 (unpatched) and new with --base.cudagraphs=-1, flags off; sha256 of the checkpoints; fails if old != old2, or new != old
identical: pass rows: the same three runs with --train.learner_rows_only=1 (the FORCED loss path); the same two failures
smoke: ./puffer train --base.run_id=v2smoke_adv --train.total_timesteps=20000000 --train.norm_adv=1 --train.reward_clip=2.0
smoke: ./puffer train --base.run_id=v2smoke_cc --train.total_timesteps=20000000 --env.cadence_mode=cc --env.obs_spec=9 --train.learner_rows_only=1 --train.mask_draining_frames=1 --train.norm_adv=1
smoke: python3 eval/research/18.2/check_smoke.py CONSOLE adv|cc
EOT
    ;;
  kernels)
    build_trainer
    ( cd "$puffer" && ./puffer forced-self-test && ./puffer v2-ppo-self-test )
    ;;
  identical)
    build_trainer unpatched
    cp "$puffer/puffer" /tmp/puffer_old
    build_trainer
    cp "$puffer/puffer" /tmp/puffer_new
    cd "$puffer"
    # Two passes, every new flag off. The second turns learner_rows_only on: every line the patch changed in the loss kernel
    # sits under the FORCED path, which the first pass never enters.
    for pass in plain rows; do
      extra=""
      [ "$pass" = rows ] && extra="--train.learner_rows_only=1"
      declare -A sha=()
      for tag in old old2 new; do
        bin=/tmp/puffer_${tag%2}
        "$bin" train --base.run_id="ident182_${pass}_$tag" $identical_args $extra > "/tmp/ident182_${pass}_$tag.log" 2>&1
        ckpt=$(ls -t "checkpoints/fice/ident182_${pass}_$tag"/*.bin | head -1)
        sha[$tag]=$(sha256sum "$ckpt" | cut -d' ' -f1)
        echo "$pass $tag ${sha[$tag]}"
      done
      if [ "${sha[old]}" != "${sha[old2]}" ]; then
        echo "FAIL ($pass): old and old2 differ: the run is not deterministic on this box, so nothing can be compared"; exit 1
      fi
      if [ "${sha[old]}" != "${sha[new]}" ]; then
        echo "FAIL ($pass): old and new differ: the 18.2b patch changes a run with its flags off"; exit 1
      fi
      echo "identical ($pass): old = old2 = new (${sha[old]})"
    done
    ;;
  smoke)
    build_trainer
    cd "$puffer"
    smoke_args="--train.total_timesteps=20000000 --base.seed=1 --vec.total_agents=2048 --vec.num_threads=8 --selfplay.enabled=0 --vec.num_policies=1 --vec.hist_policy_percent=0"
    ./puffer train --base.run_id=v2smoke_adv $smoke_args --train.norm_adv=1 --train.reward_clip=2.0 > /tmp/v2smoke_adv.log 2>&1 || true
    ./puffer train --base.run_id=v2smoke_cc $smoke_args --env.cadence_mode=cc --env.obs_spec=9 --train.learner_rows_only=1 \
      --train.mask_draining_frames=1 --train.norm_adv=1 > /tmp/v2smoke_cc.log 2>&1 || true
    cd "$root"
    python3 eval/research/18.2/check_smoke.py /tmp/v2smoke_adv.log adv
    python3 eval/research/18.2/check_smoke.py /tmp/v2smoke_cc.log cc
    ;;
  *)
    echo "usage: $0 dry|kernels|identical|smoke" >&2
    exit 2
    ;;
esac
