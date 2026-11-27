#!/bin/bash
# 17.7a box script. `dry` prints the command list and does not build or train. The other modes run on a GPU box with nvcc (this
# machine has none: the patch applies, `make patch-check`, but the kernels have never been compiled here).
#   bash eval/research/17.7/box.sh dry
#   bash eval/research/17.7/box.sh identical    anchor off: a build without puffer_anchor.patch and a build with it write the same checkpoint
#   bash eval/research/17.7/box.sh identity     the stored anchor probabilities against the CPU forward of the same checkpoint (v3 and v8 learners)
#   bash eval/research/17.7/box.sh smoke        20M steps of sweeps/s55-smoke.json, then check_smoke.py on its console
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
puffer="$root/third_party/PufferLib"
ship=${SHIP:-eval/bridge_checkpoints/s41c-ctl-d14-s101}
out=${OUT:-$(dirname "$root")/out-17.7}
py=${PY:-$root/.venv/bin/python}; [ -x "$py" ] || py=python3
# CUDA graphs off: with them on, two runs of one unpatched build gave two checkpoints on the A2000 box, so the comparison had nothing in it.
identical_args="--train.total_timesteps=2000000 --base.seed=1 --vec.total_agents=512 --vec.num_threads=4 --selfplay.enabled=0 --vec.num_policies=1 --vec.hist_policy_percent=0 --base.cudagraphs=-1"

build_trainer() {
  git -C "$puffer" checkout -- src/pufferl.cu src/algo.cu build.sh
  if [ "${1:-}" = unpatched ]; then FICE_NO_ANCHOR_PATCH=1 bash tools/build_env.sh; else bash tools/build_env.sh; fi
  ( cd "$puffer" && ./build.sh fice )
  # The identity leg compares probabilities at --tol 1e-4, which only a float32 trainer can meet.
  if [ "${2:-}" = float ]; then ( cd "$puffer" && ./build.sh fice puffer_float --float ); fi
}

case "${1:-}" in
  dry)
    cat <<EOT
identical: git -C third_party/PufferLib checkout -- src/pufferl.cu src/algo.cu build.sh
identical: FICE_NO_ANCHOR_PATCH=1 bash tools/build_env.sh ; ./build.sh fice ; train (anchor off, --base.cudagraphs=-1) twice ; sha256 of the checkpoints ; fails if old != old2
identical: bash tools/build_env.sh ; ./build.sh fice ; train (anchor off, --base.cudagraphs=-1) ; fails if the checkpoint differs from the unpatched build's
identity: ./build.sh fice puffer_float --float (the float32 trainer: --tol 1e-4 is meaningful)
identity: tools/pad_actions.py pad $ship -> $out/masked3.bin (v3, 46 wide, masked)
identity: per learner spec 3 and 8: FICE_ANCHOR_DUMP=$out/spec<N>.anchor.jsonl ./puffer_float train --train.anchor_coef=1 --train.anchor_model_path=$out/masked3.bin --base.cudagraphs=-1
identity: python eval/research/17.7/check_identity.py $out/spec<N>.anchor.jsonl $out/masked3.bin
smoke: python3 tools/sweep.py sweeps/s55-smoke.json
smoke: python3 eval/research/17.7/check_smoke.py <console> --coef 1.0 --coef-end 0 --total-epochs <20000000 / (total_agents * horizon)>
EOT
    ;;
  identical)
    build_trainer unpatched
    cp "$puffer/puffer" /tmp/puffer_old
    build_trainer
    cp "$puffer/puffer" /tmp/puffer_new
    cd "$puffer"
    declare -A sha
    for tag in old old2 new; do
      bin=/tmp/puffer_${tag%2}
      "$bin" train --base.run_id="ident17_$tag" $identical_args > "/tmp/ident17_$tag.log" 2>&1
      ckpt=$(ls -t "checkpoints/fice/ident17_$tag"/*.bin | head -1)
      sha[$tag]=$(sha256sum "$ckpt" | cut -d' ' -f1)
      echo "$tag ${sha[$tag]}"
    done
    if [ "${sha[old]}" != "${sha[old2]}" ]; then
      echo "FAIL: old and old2 differ: the run is not deterministic on this box, so nothing can be compared"; exit 1
    fi
    if [ "${sha[old]}" != "${sha[new]}" ]; then
      echo "FAIL: old and new differ: the anchor patch changes a run with the anchor off"; exit 1
    fi
    echo "identical: old = old2 = new (${sha[old]})"
    ;;
  identity)
    build_trainer patched float
    mkdir -p "$out"
    src=$(ls "$root/$ship"/*.bin | sort | tail -1); side=${src%.bin}.json
    "$py" tools/pad_actions.py pad "$src" "$side" "$out/masked3.bin" "$out/masked3.json" --mode masked > /dev/null
    rc=0
    for spec in 3 8; do
      extra=""; [ "$spec" = 8 ] && extra="--env.read_block_off=1"
      ( cd "$puffer" && FICE_ANCHOR_DUMP="$out/spec$spec.anchor.jsonl" FICE_ANCHOR_DUMP_STEPS=192 ./puffer_float train \
          --base.run_id=17.7-identity-spec$spec --train.total_timesteps=2000000 --env.delay=14 --env.obs_spec=$spec $extra \
          --vec.hist_policy_percent=1.0 --train.ent_coef=0.0003 --base.cudagraphs=-1 \
          --train.anchor_coef=1.0 --train.anchor_coef_end=0 --train.anchor_model_path="$out/masked3.bin" \
          --selfplay.enabled=1 --selfplay.frozen_path="$out/masked3.bin" ) > "$out/spec$spec.train.log" 2>&1 \
        || { echo "spec $spec train failed"; rc=1; continue; }
      tol=${TOL:-1e-4}
      "$py" eval/research/17.7/check_identity.py "$out/spec$spec.anchor.jsonl" "$out/masked3.bin" --tol "$tol" \
        | tee "$out/spec$spec.identity.txt" | tail -4 || rc=1
    done
    exit $rc
    ;;
  smoke)
    build_trainer
    python3 tools/sweep.py sweeps/s55-smoke.json
    echo "then: python3 eval/research/17.7/check_smoke.py <console> --coef 1.0 --coef-end 0 --total-epochs N  (the console is the sweep log; N = 20000000 / (total_agents * horizon))"
    ;;
  *)
    echo "usage: $0 dry|identical|identity|smoke" >&2
    exit 2
    ;;
esac
