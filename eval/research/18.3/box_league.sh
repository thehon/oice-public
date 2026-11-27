#!/bin/bash
# 18.3c box script, for the reviewer's GPU legs (18.2r). `dry` prints the command list and does not build or train. The other modes run
# on a GPU box with nvcc (the runner's host has none: the patch applies, `make patch-check`, and the layout arithmetic runs on the host).
#   bash eval/research/18.3/box_league.sh dry
#   bash eval/research/18.3/box_league.sh identical   league keys off: a build without puffer_league_v2.patch and one with it write the same checkpoint
#   bash eval/research/18.3/box_league.sh agree       a float32 league run's checkpoint against the CPU FicePolicy (tools/agree.py)
#   bash eval/research/18.3/box_league.sh smoke       20M steps: 25% live self-play, 50% own-snapshot PFSP (4 slots), 25% the six C bots 154 to 159
set -euo pipefail
root=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$root"
puffer="$root/third_party/PufferLib"
py=${PY:-$root/.venv/bin/python}; [ -x "$py" ] || py=python3
# CUDA graphs off wherever two runs are compared (two runs of one build differed on a box on 2026-11-22). The identical leg runs a
# frozen list of bots (bot slots need no checkpoint) with hist 1.0 and one population member of... none: the pre-18.3c shape.
identical_args="--train.total_timesteps=2000000 --base.seed=1 --vec.total_agents=512 --vec.num_threads=4 --base.cudagraphs=-1 --vec.num_policies=3 --vec.hist_policy_percent=1.0 --selfplay.frozen_path=/tmp/s41c46.bin,bot:8"
# 18.2r (reviewer): the unpatched trainer refuses an all-bot frozen list (18.3c lifts that), so the old build needs a checkpoint
# member: the ship, padded to 46 (stream eval/bridge_checkpoints/s41c-ctl-d14-s101 to the box).
# The starter pool at 480 envs a buffer x 4 buffers (3840 agents): 120 live, 240 over four own-snapshot slots, 120 over six bot members.
members="bot:154,bot:155,bot:156,bot:157,bot:158,bot:159"
league_args="--vec.total_agents=3840 --vec.num_buffers=4 --vec.num_threads=8 --vec.num_policies=11 --vec.hist_policy_percent=0.75 --selfplay.pool_mode=grow --selfplay.pool_slots=4 --selfplay.population_runs=$members --selfplay.population_path=$members --selfplay.population_share=0.3333 --selfplay.pfsp_p=2 --base.seed=1"

build_trainer() {
  git -C "$puffer" checkout -- src/pufferl.cu src/algo.cu build.sh
  if [ "${1:-}" = unpatched ]; then FICE_NO_LEAGUE_V2_PATCH=1 bash tools/build_env.sh; else bash tools/build_env.sh; fi
  ( cd "$puffer" && ./build.sh fice )
  if [ "${2:-}" = float ]; then ( cd "$puffer" && ./build.sh fice puffer_float --float ); fi
}

last_checkpoint() { ls -t "$puffer/checkpoints/fice/$1"/*.bin | grep -v '\.train\.bin$' | grep -v '\.ema\.bin$' | head -1; }

case "${1:-}" in
  dry)
    cat <<EOT
identical: git -C third_party/PufferLib checkout -- src/pufferl.cu src/algo.cu build.sh ; FICE_NO_LEAGUE_V2_PATCH=1 bash tools/build_env.sh ; ./build.sh fice ; bash tools/build_env.sh ; ./build.sh fice
identical: ./puffer train old, old2 (unpatched) and new with --base.cudagraphs=-1, hist 1.0, frozen_path bot:8,bot:9, no population; sha256 of the checkpoints; fails if old != old2, or new != old
agree: ./build.sh fice puffer_float --float ; ./puffer_float train a short league run ; FICE_AGREE=<out> ./puffer_float eval <checkpoint> --headless ; python tools/agree.py --compare <out> --checkpoint <checkpoint> ; fails below 0.999
smoke: ./puffer train --vec.hist_policy_percent=0.75 --selfplay.pool_mode=grow --selfplay.pool_slots=4 --selfplay.population_runs=bot:154,bot:155,bot:156,bot:157,bot:158,bot:159 --selfplay.population_share=0.3333 --vec.num_policies=11 (20M steps)
smoke: the epoch-0 console has "league census:" with live_selfplay=120 pfsp_slots=240 population_slots=120 (480 envs a buffer); python eval/research/18.3/check_league_smoke.py CONSOLE ; the final checkpoint loads (fice_policy_load) and tools/agree.py accepts it
EOT
    ;;
  identical)
    # 18.2r (reviewer): the ship is 42 wide; the trainer's head is 46. Masked padding plays exactly like the original.
    s41c="$root/eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720"
    "$py" "$root/tools/pad_actions.py" pad "$s41c.bin" "$s41c.json" /tmp/s41c46.bin /tmp/s41c46.json --mode masked
    build_trainer unpatched
    cp "$puffer/puffer" /tmp/puffer_old
    build_trainer
    cp "$puffer/puffer" /tmp/puffer_new
    cd "$puffer"
    declare -A sha=()
    for tag in old old2 new; do
      bin=/tmp/puffer_${tag%2}
      "$bin" train --base.run_id="ident183_$tag" $identical_args > "/tmp/ident183_$tag.log" 2>&1
      sha[$tag]=$(sha256sum "$(last_checkpoint "ident183_$tag")" | cut -d' ' -f1)
      echo "$tag ${sha[$tag]}"
    done
    if [ "${sha[old]}" != "${sha[old2]}" ]; then
      echo "FAIL: old and old2 differ: the run is not deterministic on this box, so nothing can be compared"; exit 1
    fi
    if [ "${sha[old]}" != "${sha[new]}" ]; then
      echo "FAIL: old and new differ: the 18.3c patch changes a run with its keys off"; exit 1
    fi
    echo "identical: old = old2 = new (${sha[old]})"
    ;;
  agree)
    build_trainer patched float
    cd "$puffer"
    ./puffer_float train --base.run_id=league_agree --train.total_timesteps=4000000 $league_args > /tmp/league_agree_train.log 2>&1
    ckpt=$(last_checkpoint league_agree)
    "$py" -c "import sys; sys.path.insert(0, '$root/tools'); from pathlib import Path; import run_manifest as rm; ck = Path('$ckpt'); rm.write_sidecar(ck, rm.resolved_config_from_ini(Path('$puffer/logs/fice/league_agree.ini')), 'league_agree', 'box')"
    out=/tmp/league_gpu_actions.jsonl
    FICE_AGREE=$out ./puffer_float eval "$ckpt" --headless --vec.total_agents=2 --vec.num_buffers=1 --vec.num_threads=1 \
      --vec.num_policies=1 --base.eval_episodes=1 --env.seed=1 > /tmp/league_agree_eval.log 2>&1
    "$py" "$root/tools/agree.py" --compare "$out" --checkpoint "$ckpt" | tee /tmp/league_agree.txt
    rate=$(sed -n 's/^CPU\/GPU agreement \([0-9.]*\) .*/\1/p' /tmp/league_agree.txt | head -1)
    "$py" -c "import sys; sys.exit(0 if float('$rate') >= 0.999 else 1)" || { echo "FAIL: action agreement $rate is below 0.999"; exit 1; }
    echo "agree: $rate"
    ;;
  smoke)
    build_trainer
    cd "$puffer"
    ./puffer train --base.run_id=league_smoke --train.total_timesteps=20000000 $league_args > /tmp/league_smoke.log 2>&1 || true
    "$py" "$root/eval/research/18.3/check_league_smoke.py" /tmp/league_smoke.log
    ckpt=$(last_checkpoint league_smoke)
    echo "final checkpoint: $ckpt (the manifest writes its sidecar; load it with fice_policy_load)"
    ;;
  *)
    echo "usage: $0 dry|identical|agree|smoke" >&2
    exit 2
    ;;
esac
