#!/bin/bash
# 14.3b box script. `dry` prints the command list and does not build or train.
# The other modes run on a box with nvcc. From the repo root:
#   bash engine/tests/forced_rows_box.sh dry
#   bash engine/tests/forced_rows_box.sh kernels
#   bash engine/tests/forced_rows_box.sh identical
#   bash engine/tests/forced_rows_box.sh smoke
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
cd "$root"
puffer="$root/third_party/PufferLib"
# 382 updates of 8192 x 64. The 2M-frame smoke ends before any episode, so the
# reset metrics are never written. This is the 200M-frame size that did.
smoke_frames=200278016
identical_args="--train.total_timesteps=2000000 --base.seed=1 --vec.total_agents=512 --vec.num_threads=4 --selfplay.enabled=0 --vec.num_policies=1 --vec.hist_policy_percent=0"

# build_env.sh applies the patches and finishes with the CPU play binary.
# The trainer is a second build: ./build.sh fice, which writes ./puffer.
build_trainer() {
  if [ "${1:-}" = unpatched ]; then
    # Reviewer: build.sh too. puffer_distil.patch (Task 9.3) edits it, and its marker
    # lives in pufferl.cu, so a two-file checkout makes the re-apply refuse.
    git -C "$puffer" checkout -- src/pufferl.cu src/algo.cu build.sh
    FICE_NO_RESET_PATCH=1 bash tools/build_env.sh
  else
    bash tools/build_env.sh
  fi
  ( cd "$puffer" && ./build.sh fice )
}

case "${1:-}" in
  dry)
    cat <<EOF
kernels: bash tools/build_env.sh
kernels: ./build.sh fice
kernels: ./puffer forced-self-test
identical: git -C third_party/PufferLib checkout -- src/pufferl.cu src/algo.cu build.sh
identical: FICE_NO_RESET_PATCH=1 bash tools/build_env.sh
identical: ./build.sh fice
identical: checkpoints/fice/ident_<tag>/*.bin
smoke: --train.total_timesteps=${smoke_frames}
smoke: --env.reset_share=0.3 --env.reset_burnin=32
smoke: --env.reset_archive=eval/research/14.3b/reset_table.txt
EOF
    ;;
  kernels)
    build_trainer
    ( cd "$puffer" && ./puffer forced-self-test )
    ;;
  identical)
    build_trainer unpatched
    cp "$puffer/puffer" /tmp/puffer_old
    build_trainer
    cp "$puffer/puffer" /tmp/puffer_new
    cd "$puffer"
    for tag in old old2 new; do
      bin=/tmp/puffer_${tag%2}
      "$bin" train --base.run_id="ident_$tag" $identical_args > "/tmp/ident_$tag.log" 2>&1
      ckpt=$(ls -t "checkpoints/fice/ident_$tag"/*.bin | head -1)
      sha256sum "$ckpt"
    done
    ;;
  smoke)
    build_trainer
    cd "$puffer"
    ./puffer train --base.run_id=reset_smoke \
      --train.total_timesteps="$smoke_frames" \
      --env.reset_archive="$root/eval/research/14.3b/reset_table.txt" \
      --env.reset_share=0.3 --env.reset_burnin=32
    ;;
  *)
    echo "usage: $0 dry|kernels|identical|smoke" >&2
    exit 2
    ;;
esac
