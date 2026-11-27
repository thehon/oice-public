#!/usr/bin/env bash
# 14.3c wave 2 (reviewer, 2026-11-10): the 48 plain cells of eval-run.sh, unchanged
# arguments, launched beside the running searched wave on physical cores 96-191
# (slots 48-95, ports 34096+). The original driver loop was stopped by PID before
# it reached these cells. When all 96 cells have ended, run the summary.
set -u
cd /root/oice
ROOT=$PWD
CK=eval/bridge_checkpoints
OUT=$ROOT/eval/research/14.3c/eval
PY=.venv/bin/python
declare -A W F
W[s44a]=$CK/s44a-ord-d14-s121/0000000099614720.bin
W[s44b]=$CK/s44b-tgt-d14-s121/0000000103284736.bin
W[s44c]=$CK/s44c-brd-d14-s121/0000000103284736.bin
for arm in s43a-atk-ship_plain-L1-s111 s43b-atk-ship_plain-L2-s112 \
           s43c-atk-ship_searched-L1-s113 s43d-atk-ship_searched-L2-s114 \
           s43e-atk-checkpoint_mixture-L1-s115 s43f-atk-checkpoint_mixture-L2-s116 \
           s43g-atk-configuration_mixture-L1-s117 s43h-atk-configuration_mixture-L2-s118; do
  F[${arm%%-*}]=$CK/$arm/0000000099614720.bin
done
queue=()
for ck in s44a s44b s44c; do
  for fam in s43a s43b s43c s43d s43e s43f s43g s43h; do
    queue+=("pl-${ck}-${fam}-p1|--weights ${W[$ck]} --opponent-weights ${F[$fam]}")
    queue+=("pl-${ck}-${fam}-p2|--weights ${F[$fam]} --opponent-weights ${W[$ck]}")
  done
done
mapfile -t CORES < <(lscpu -p=CPU,CORE | grep -v '^#' | python3 -c '
import os, sys
ok = os.sched_getaffinity(0); core = {}
for line in sys.stdin:
    cpu, c = map(int, line.split(","))
    core.setdefault(c, []).append(cpu)
for c in sorted(core):
    if all(x in ok for x in core[c]): print(",".join(map(str, sorted(core[c]))))')
[ ${#CORES[@]} -ge 192 ] || { echo "need 192 physical cores, have ${#CORES[@]}"; exit 1; }
for n in "${queue[@]}"; do [ ! -e "$OUT/ck/${n%%|*}" ] || { echo "refusing: ${n%%|*} exists"; exit 1; }; done
echo "== wave2 plain cells beside wave 1 $(date -u +%FT%TZ)" >> "$OUT/driver.log"
slot=48
for spec in "${queue[@]}"; do
  name=${spec%%|*}; args=${spec#*|}
  next=$((slot * 2)); port=$((34000 + next))
  t=/root/cells/$name; rm -rf "${t:?}"; cp -al "$ROOT" "$t"; rm -rf "$t/third_party/FightingICE7.1/log"
  cpus=$(IFS=,; echo "${CORES[*]:$next:2}")
  ( cd "$t" && echo "== $name start $(date -u +%FT%TZ) cpus $cpus port $port" \
    && PYTHONPATH=$PWD taskset -c "$cpus" $PY tools/eval_bridge.py --seed 14 --games 100 --port "$port" \
         --checkpoint-dir "$OUT/ck/$name" $args \
         > "$OUT/ck/$name.log" 2>&1; echo "exit $? $name"; rm -rf "/root/cells/$name"
         echo "== $name end $(date -u +%FT%TZ)" ) >> "$OUT/driver.log" 2>&1 &
  slot=$((slot + 1))
done
wait
until [ "$(grep -c '^== .* end ' "$OUT/driver.log")" -ge 96 ]; do sleep 60; done
echo "== done $(date -u +%FT%TZ)" >> "$OUT/driver.log"
echo "EVAL_RC=0 (both waves ended) $(date -u +%FT%TZ)" >> /root/drive.log
$PY eval/research/14.3c/eval_summary.py > /root/eval_summary.out 2>&1
echo "SUMMARY_RC=$? $(date -u +%FT%TZ)" >> /root/drive.log
