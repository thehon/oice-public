#!/bin/bash
# 18.4b generation driver (reviewer, Henry's go 2026-11-25). One step of one generation, then stop.
#   gen.sh exp  G MAIN_RUN@STEP
#   gen.sh main G PREV_MAINS(newest first, comma)
set -u
export PATH=/usr/local/cuda/bin:$PATH
cd /root/oice
PY=.venv/bin/python
STEP=$1; G=$2; ARG=$3
CM=eval/research/18.3/clones_manifest_phase2.json
log() { echo "$* $(date -u +%FT%TZ)" >> /root/psro.log; }
die() { log "FAIL g$G $STEP: $*"; exit 1; }
launch() {
  f=$1; b=$(basename "$f"); mkdir -p /root/launch
  python3 - "$f" "$(git rev-parse HEAD)" "/root/launch/$b" <<'P' || return 1
import json, sys
s = json.load(open(sys.argv[1])); s["launch_allowed"] = True; s["base_commit"] = sys.argv[2]
json.dump(s, open(sys.argv[3], "w"), indent=2)
P
  ids=$(python3 -c "import json,sys;print(' '.join(a['id'] for a in json.load(open(sys.argv[1]))['arms']))" "$f")
  have=0; n=0
  for id in $ids; do n=$((n+1)); git rev-parse -q --verify "refs/heads/run/$id" > /dev/null && have=$((have+1)); done
  if [ "$have" -eq "$n" ]; then
    log "SWEEP skip $b: all $n runs already collected"
  else
    log "SWEEP start $b"
    python3 tools/sweep.py "/root/launch/$b" > "/root/sweep-$b.log" 2>&1; rc=$?
    log "SWEEP end $b rc=$rc"; [ "$rc" -eq 0 ] || return $rc
  fi
  # sweep.py collects with --no-push: publish each run to the box's origin, where resolve_frozen_run and stage() read it.
  for id in $ids; do
    git rev-parse -q --verify "refs/heads/run/$id" > /dev/null || { log "no run/$id after the sweep"; return 1; }
    git push -q origin "run/$id" || return 1
  done
  git fetch -q origin "+refs/heads/run/*:refs/remotes/origin/run/*"
}
stage() {   # every checkpoint a cell names, from origin/run/<id>, sha-checked against SHA256SUMS
  for w in $($PY eval/research/18.4/score_gen.py cells --step "$STEP" --gen "$G" | grep -o -- '--\(opponent-\)\?weights [^ ]*' | awk '{print $2}' | sort -u); do
    [ -s "$w" ] && continue
    run=$(basename "$(dirname "$w")"); step=$(basename "$w")
    git fetch -q origin "+refs/heads/run/$run:refs/remotes/origin/run/$run" || return 1
    mkdir -p "$(dirname "$w")"
    git show "origin/run/$run:eval/runs/$run/checkpoints/$step" > "$w" || return 1
    git show "origin/run/$run:eval/runs/$run/checkpoints/${step%.bin}.json" > "${w%.bin}.json" || return 1
    want=$(git show "origin/run/$run:eval/runs/$run/SHA256SUMS" | grep "$step" | awk '{print $1}')
    got=$(sha256sum "$w" | awk '{print $1}')
    [ -n "$want" ] && [ "$want" = "$got" ] || { log "sha mismatch $w"; return 1; }
    log "staged $w"
  done
}
case "$STEP" in
  exp)
    log "START g$G exp main=$ARG"
    $PY eval/research/18.4/make_psro_gen.py exp --gen "$G" --live-control 1 --main "$ARG" >> /root/psro.log 2>&1 || die gen
    launch "sweeps/s58-g$G-exp.json" || die "exp sweep"
    launch "sweeps/s58-g$G-probe.json" || die "probe sweep"
    stage || die stage
    CELL_CORES=1 SLOTS=30 STEP=exp GEN=$G PY=$PY bash eval/research/18.4/run_gen.sh > "/root/cells-g$G-exp.log" 2>&1 || die cells
    $PY eval/research/18.4/score_gen.py exp --gen "$G" --sim "eval/research/18.4/g$G-exp" \
      $( [ "$G" -gt 1 ] && echo --prev-score "eval/research/18.4/g$((G-1))-exp-score.json" ) \
      --out "eval/research/18.4/g$G-exp-score.json" >> /root/psro.log 2>&1 || die score
    log "END g$G exp"
    ;;
  main)
    log "START g$G main prev=$ARG"
    scores=$(for g in $(seq 1 "$G"); do echo -n "eval/research/18.4/g$g-exp-score.json "; done)
    $PY eval/research/18.4/make_psro_gen.py main --gen "$G" --live-control 1 --exp-scores $scores --prev-mains "$ARG" \
      --clones-manifest "$CM" >> /root/psro.log 2>&1 || die gen
    launch "sweeps/s58-g$G-main.json" || die "main sweep"
    stage || die stage
    CELL_CORES=1 SLOTS=30 STEP=main GEN=$G PY=$PY bash eval/research/18.4/run_gen.sh > "/root/cells-g$G-main.log" 2>&1 || die cells
    $PY eval/research/18.4/score_gen.py main --gen "$G" --sim "eval/research/18.4/g$G-main" --bots "eval/research/18.4/g$G-main" \
      --out "eval/research/18.4/g$G-main-score.json" >> /root/psro.log 2>&1 || die score
    log "END g$G main"
    ;;
esac
