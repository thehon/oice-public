#!/bin/bash
# 17.1a box script. `dry` prints the command list and does not build or train. The other modes run on a GPU box with nvcc
# (this machine has none: the patch applies, `make patch-check`, but the kernels have never been compiled here).
#   bash eval/research/17.1/box.sh dry
#   bash eval/research/17.1/box.sh kernels      build, then ./puffer forced-self-test (the 14.3b cases plus the 17.1a value cases)
#   bash eval/research/17.1/box.sh identical    flag off: a build without the 17.1a patch and a build with it write the same checkpoint
#   bash eval/research/17.1/box.sh smoke        20M steps of sweeps/s17a-smoke.json's two arms, then check_smoke.py on each
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
puffer="$root/third_party/PufferLib"
identical_args="--train.total_timesteps=2000000 --base.seed=1 --vec.total_agents=512 --vec.num_threads=4 --selfplay.enabled=0 --vec.num_policies=1 --vec.hist_policy_percent=0"

build_trainer() {
  if [ "${1:-}" = unpatched ]; then
    git -C "$puffer" checkout -- src/pufferl.cu src/algo.cu build.sh
    FICE_NO_LEARNER_ROWS_PATCH=1 bash tools/build_env.sh
  else
    git -C "$puffer" checkout -- src/pufferl.cu src/algo.cu build.sh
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
identical: git -C third_party/PufferLib checkout -- src/pufferl.cu src/algo.cu build.sh
identical: FICE_NO_LEARNER_ROWS_PATCH=1 bash tools/build_env.sh
identical: ./build.sh fice
identical: checkpoints/fice/ident_<tag>/*.bin
smoke: python3 tools/sweep.py sweeps/s17a-smoke.json
smoke: --train.learner_rows_only=1
smoke: --train.learner_rows_value=0
smoke: python3 eval/research/17.1/check_smoke.py CONSOLE
EOT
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
    python3 tools/sweep.py sweeps/s17a-smoke.json
    echo "then: python3 eval/research/17.1/check_smoke.py <L console>; and with --arm-v for the V arm (the console is the sweep log; the counters are printed there)"
    ;;
  *)
    echo "usage: $0 dry|kernels|identical|smoke" >&2
    exit 2
    ;;
esac
