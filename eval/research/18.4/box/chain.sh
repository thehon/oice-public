#!/bin/bash
# 18.4b overnight chain (reviewer, Henry 2026-11-25 "keep this going"): after the running gen 1 exp step, run
# main 1, then exp/main for gens 2..6, each against the previous pick. Stops on any failure, a missing pick,
# low disk, or /root/STOP.
cd /root/oice
log() { echo "CHAIN $* $(date -u +%FT%TZ)" >> /root/psro.log; }
while [ "$(ps -eo args | grep -c '^bash /root/gen.sh')" -gt 0 ]; do sleep 60; done
[ -s eval/research/18.4/g1-exp-score.json ] || { log "STOP: no g1 exp score"; exit 1; }
# Resumable (2026-11-26): a step whose score file is complete is skipped.
MAINS="s57c-V2Ctrl-s2003@499875840"
for G in 1 2 3 4 5 6; do
  [ -e /root/STOP ] && { log "STOP file before g$G"; exit 0; }
  free=$(df --output=avail -BG / | tail -1 | tr -dc 0-9); [ "$free" -ge 6 ] || { log "STOP: disk ${free}G"; exit 1; }
  done_exp=$(.venv/bin/python -c "import json,sys;d=json.load(open(sys.argv[1]));print(1 if isinstance(d.get('qualified'),list) and not str(d.get('verdict','')).startswith('PARTIAL') else 0)" "eval/research/18.4/g$G-exp-score.json" 2>/dev/null || echo 0)
  if [ "$G" -gt 1 ] && [ "$done_exp" != 1 ]; then
    bash /root/gen.sh exp "$G" "${MAINS%%,*}" || { log "STOP: g$G exp failed"; exit 1; }
  fi
  [ -e /root/STOP ] && { log "STOP file before g$G main"; exit 0; }
  have=$(.venv/bin/python -c "import json,sys;print(json.load(open(sys.argv[1])).get('pick_final') or '')" "eval/research/18.4/g$G-main-score.json" 2>/dev/null)
  if [ -z "$have" ]; then
    bash /root/gen.sh main "$G" "$MAINS" || { log "STOP: g$G main failed"; exit 1; }
  else
    log "skip g$G main: already picked $have"
  fi
  pick=$(.venv/bin/python -c "import json;print(json.load(open('eval/research/18.4/g$G-main-score.json')).get('pick_final') or '')")
  [ -n "$pick" ] || { log "STOP: g$G no pick"; exit 1; }
  log "g$G pick $pick"
  MAINS="$pick,$MAINS"
done
log "DONE 6 generations"
