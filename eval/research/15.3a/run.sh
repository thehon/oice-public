#!/bin/bash
# 15.3a.6a. The measured decision-probe run: record every planned game, build one decision table per capture,
# merge them and score. Resumable (finished captures and tables are skipped). Simulator only, no Java, no real time.
#
#   bash eval/research/15.3a/run.sh                 the full 240-game run into eval/research/15.3a/run
#   SMOKE=1 bash eval/research/15.3a/run.sh         one game per family at quota 1 into eval/research/15.3a/run-smoke
#
# Environment: MANIFEST (default eval/research/15.3a/manifest.json), OUT, GAME_JOBS (default cores/2),
# TABLE_JOBS (default min(cores, 4)). Raw traces stay under $OUT/raw and are deleted per game; pull only
# $OUT/captures (gzipped, under 5 MB each), $OUT/tables, $OUT/score and driver.log.
set -u
cd "$(dirname "$0")/../../.."
MANIFEST=${MANIFEST:-eval/research/15.3a/manifest.json}
SMOKE=${SMOKE:-0}
if [ "$SMOKE" = 1 ]; then OUT=${OUT:-eval/research/15.3a/run-smoke}; else OUT=${OUT:-eval/research/15.3a/run}; fi
PY=.venv/bin/python
TP="$PY tools/threat_probe.py"
export MANIFEST OUT PY TP SMOKE

refuse() { echo "REFUSED: $*" >&2; exit 3; }

# A frozen manifest is the committed file with the recorded hash. Anything else is a dirty manifest.
sumfile="${MANIFEST%.json}.sha256"
[ -s "$sumfile" ] || refuse "no $sumfile"
want=$(cut -d' ' -f1 "$sumfile")
have=$(sha256sum "$MANIFEST" | cut -d' ' -f1)
[ "$want" = "$have" ] || refuse "manifest hash $have is not the frozen $want"
git diff --quiet HEAD -- "$MANIFEST" "$sumfile" 2>/dev/null || refuse "the manifest differs from the committed file"

mkdir -p "$OUT/captures" "$OUT/tables" "$OUT/raw"
LOG="$OUT/driver.log"
export LOG
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

if [ -s "$OUT/score/report.json" ]; then log "score already present"; echo ALL_DONE | tee -a "$LOG"; exit 0; fi
$TP validate "$MANIFEST" --launch || refuse "validate --launch failed"

# Always rebuild: a stale engine/build/env_eval without --trace-search would record nothing to read.
if [ "${SKIP_BUILD:-0}" != 1 ]; then
  PYTHONPATH=. $PY -c "from tools.eval import build_env_eval; build_env_eval()" >> "$OUT/build.log" 2>&1 || refuse "cannot build env_eval (see $OUT/build.log)"
fi
engine/build/env_eval --help 2>&1 | grep -q -- "--trace-search" || refuse "engine/build/env_eval has no --trace-search"

cores=$($PY -c "import os; print(len(os.sched_getaffinity(0)))")
GAME_JOBS=${GAME_JOBS:-$(( cores / 2 > 0 ? cores / 2 : 1 ))}
TABLE_JOBS=${TABLE_JOBS:-$(( cores < 4 ? cores : 4 ))}
SMOKE_ARG=""; QUOTA_ARG=""
[ "$SMOKE" = 1 ] && SMOKE_ARG="--smoke" && QUOTA_ARG="--quota 1"
export QUOTA_ARG
log "START head $(git rev-parse --short HEAD) manifest $have smoke $SMOKE cores $cores game_jobs $GAME_JOBS table_jobs $TABLE_JOBS"

SHIP=$($PY -c "import json,os; print(json.load(open(os.environ['MANIFEST']))['actor']['weights'])")
export SHIP

play() {
  IFS=$'\t' read -r gid fam split seat seed opp <<< "$1"
  cap="$OUT/captures/$gid"
  if [ -s "$cap/sim_trace.json.gz" ] && [ -s "$cap/capture.json" ]; then return 0; fi
  mkdir -p "$cap"
  raw="$OUT/raw/$gid.json"
  t0=$(date +%s)
  r=$(engine/build/env_eval --policy checkpoint --weights "$SHIP" --opponent-weights "$opp" --episodes 1 \
        --seed "$seed" --seat "$seat" --c1 ZEN --c2 ZEN --rounds 1 --round-frames 3600 --delay 14 \
        --action-repeat 4 --policy-cadence frame --print-rounds --search 3,4,16 --honest 4 --search-threads 2 \
        --search-lead 1 --trace-search 1 --trace "$raw" --trace-episodes 1 2>&1 | grep '^ROUNDS')
  if [ -z "$r" ] || [ ! -s "$raw" ]; then echo "$(date -u +%FT%TZ) FAIL game $gid" >> "$LOG"; rm -f "$raw"; return 1; fi
  gzip -9n -c "$raw" > "$cap/sim_trace.json.gz.tmp" && mv "$cap/sim_trace.json.gz.tmp" "$cap/sim_trace.json.gz"
  rm -f "$raw"
  size=$(stat -c %s "$cap/sim_trace.json.gz")
  if [ "$size" -ge 5000000 ]; then echo "$(date -u +%FT%TZ) FAIL game $gid capture $size bytes" >> "$LOG"; rm -f "$cap/sim_trace.json.gz"; return 1; fi
  $TP capture-json "$MANIFEST" "$gid" --out "$cap/capture.json" || { echo "$(date -u +%FT%TZ) FAIL capture-json $gid" >> "$LOG"; return 1; }
  echo "$(date -u +%FT%TZ) GAME $gid seat $seat seed $seed $(( $(date +%s) - t0 ))s $r" >> "$LOG"
}
table() {
  gid=$1
  [ -s "$OUT/tables/$gid.meta.json" ] && return 0
  t0=$(date +%s)
  if s=$($TP tables "$OUT/captures/$gid" --out "$OUT/tables/$gid.jsonl" --manifest "$MANIFEST" $QUOTA_ARG 2>>"$LOG.err"); then
    echo "$(date -u +%FT%TZ) TABLE $gid $(( $(date +%s) - t0 ))s $s" >> "$LOG"
  else
    echo "$(date -u +%FT%TZ) FAIL table $gid" >> "$LOG"; rm -f "$OUT/tables/$gid.jsonl" "$OUT/tables/$gid.meta.json"; return 1
  fi
}
export -f play table

$TP jobs "$MANIFEST" $SMOKE_ARG > "$OUT/jobs.tsv"
njobs=$(wc -l < "$OUT/jobs.tsv")
log "games planned $njobs"
xargs -a "$OUT/jobs.tsv" -d '\n' -P "$GAME_JOBS" -I{} bash -c 'play "$1"' _ {}
cut -f1 "$OUT/jobs.tsv" | xargs -P "$TABLE_JOBS" -I{} bash -c 'table "$1"' _ {}

done_caps=$(ls "$OUT/captures"/*/sim_trace.json.gz 2>/dev/null | wc -l)
done_tabs=$(ls "$OUT/tables"/*.meta.json 2>/dev/null | wc -l)
if [ "$done_caps" -lt "$njobs" ] || [ "$done_tabs" -lt "$njobs" ]; then
  log "INCOMPLETE captures $done_caps tables $done_tabs of $njobs; rerun to resume"; exit 1
fi
rm -f "$OUT/table.jsonl"
summary=$($TP merge-tables "$OUT/tables" --out "$OUT/table.jsonl") || { log "FAIL merge"; exit 1; }
log "MERGED $summary"
frac=$($PY -c "import json,sys; v=json.loads(sys.argv[1])['refused_fraction']; print(1.0 if v is None else v)" "$summary")
$PY tools/threat_score.py score "$MANIFEST" "$OUT/table.jsonl" --out "$OUT/score" --refused-fraction "$frac" 2>&1 | tee -a "$LOG"
[ -s "$OUT/score/report.json" ] || { log "FAIL score"; exit 1; }
log "SCORED $(grep -m1 '^# Threat' "$OUT/score/report.md")"
echo ALL_DONE | tee -a "$LOG"
