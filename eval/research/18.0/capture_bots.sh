#!/usr/bin/env bash
# 18.0b held-in Java bot replay capture. One game per eval_bridge call (--capture-dir refuses more), a fresh JVM each
# time, so ERHEA_PI and RHEA_PI never carry a saved model between games. Our policy is seat 0 (P1), the Java bot is
# seat 1 (P2): target_seat = 1 in every meta.json. Replays come from eval_bridge's own --capture-dir (it moves Java's
# log/replay file to <dir>/java_log.json); no second recorder.
#
#   BOTS=...   default the seven D5 bots (MctsAi23i is scored but not cloned; name it explicitly to include it)
#   GAMES=500  per bot, at most 1000 (seed = 181000 + 1000*bot_index + game, so seeds never repeat across bots)
#   OUT=...    default eval/research/18.0/capture
#   DRY=1      print the exact commands, run nothing, create nothing
#   JOBS=N     parallel slots. Java's replay log directory is shared per checkout and eval_bridge holds a lock on it for the
#              whole game, so JOBS > 1 needs CELLS=/path with slot0..slot{N-1}, each a full copy of the checkout.
# Real-time cells belong on a quiet CPU box (Henry's go). BlackMamba is refused (exit 2).
set -u
cd "$(dirname "$0")/../../.."
ROOT=$PWD
CK=eval/bridge_checkpoints
PY=${PY:-.venv/bin/python}
OUT=${OUT:-$ROOT/eval/research/18.0/capture}
GAMES=${GAMES:-500}
DRY=${DRY:-0}
JOBS=${JOBS:-1}
SX="--search 3,4,16 --honest 4 --search-threads 2 --search-lead 1"
ROSTER="Thunder2021 ERHEA_PI TeraThunder RHEA_PI ReiwaThunder MctsAi23i MctsAiZoning JayBot_GM"
BOTS=${BOTS:-"Thunder2021 ERHEA_PI TeraThunder RHEA_PI ReiwaThunder MctsAiZoning JayBot_GM"}
BOTS=${BOTS//,/ }
export LD_LIBRARY_PATH=third_party/PufferLib/raylib-5.5_linux_amd64/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}

if [[ "${BOTS,,}$OUT" == *blackmamba* ]]; then
  echo "refusing: BlackMamba is held out and is never captured" >&2; exit 2
fi
for b in $BOTS; do
  case " $ROSTER " in *" $b "*) ;; *) echo "refusing: $b is not a held-in bot ($ROSTER)" >&2; exit 2 ;; esac
done
if ! [[ "$GAMES" =~ ^[0-9]+$ ]] || [ "$GAMES" -lt 1 ] || [ "$GAMES" -gt 1000 ]; then
  echo "GAMES must be 1..1000" >&2; exit 2
fi
if [ "$JOBS" -gt 1 ] && [ -z "${CELLS:-}" ]; then
  echo "JOBS > 1 needs CELLS=<dir holding slot0..slotN-1 checkouts> (the replay lock serialises one checkout)" >&2; exit 2
fi

# Partners: they excite different spacing and reactions. Plain s41c, searched s41c, plain s42a, plain s23.
PART=(s41c-plain s41c-search s42a-plain s23-plain)
declare -A W SEARCH
W[s41c-plain]=$CK/s41c-ctl-d14-s101/0000000099614720.bin;      SEARCH[s41c-plain]=""
W[s41c-search]=$CK/s41c-ctl-d14-s101/0000000099614720.bin;     SEARCH[s41c-search]=$SX
W[s42a-plain]=$CK/s42a-cont-d14-s102/0000000099614720.bin;     SEARCH[s42a-plain]=""
W[s23-plain]=$CK/s23-gen2-d8-s77/0000000299892736.bin;         SEARCH[s23-plain]=""

jobs_file=$(mktemp); trap 'rm -f "$jobs_file"' EXIT
bi=0
for bot in $BOTS; do
  for ((g = 0; g < GAMES; g++)); do
    part=${PART[$((g % 4))]}
    seed=$((181000 + 1000 * bi + g))
    dir=$OUT/$bot/g$(printf %04d "$g")
    cmd="PYTHONPATH=\$PWD $PY tools/eval_bridge.py --games 1 --seed $seed --rounds 3 --round-frames 3600 --c1 ZEN --c2 ZEN --weights ${W[$part]} ${SEARCH[$part]} --no-input-sync --opponents $bot --capture-dir $dir/game"
    printf '%s\t%s\t%s\t%s\t%s\n' "$bot" "$g" "$part" "$seed" "$cmd" >> "$jobs_file"
  done
  bi=$((bi + 1))
done

if [ "$DRY" = 1 ]; then
  echo "# bots: $BOTS | games per bot: $GAMES | jobs: $JOBS | out: $OUT"
  awk -F'\t' '{print $5}' "$jobs_file"
  exit 0
fi

run_one() {  # slot bot g part seed cmd
  local slot=$1 bot=$2 g=$3 part=$4 seed=$5 cmd=$6
  local dir=$OUT/$bot/g$(printf %04d "$g") root=$ROOT
  [ -n "${CELLS:-}" ] && root=$CELLS/slot$slot
  if [ -f "$dir/meta.json" ]; then return 0; fi
  rm -rf "$dir"; mkdir -p "$dir"
  ( cd "$root" && eval "$cmd --port $((31421 + slot))" ) > "$dir/eval.log" 2>&1
  local rc=$?
  echo "exit $rc $bot g$g slot $slot"
  [ "$rc" -eq 0 ] && [ -f "$dir/game/java_log.json" ] || return 1
  printf '{"bot": "%s", "game": %s, "seed": %s, "partner": "%s", "target_seat": 1, "char_p1": "ZEN", "char_p2": "ZEN", "rounds": 3, "round_frames": 3600, "control": "real_time_no_input_sync"}\n' \
    "$bot" "$g" "$seed" "$part" > "$dir/meta.json"
}

mkdir -p "$OUT"
n=0
while IFS=$'\t' read -r bot g part seed cmd; do
  run_one $((n % JOBS)) "$bot" "$g" "$part" "$seed" "$cmd" &
  n=$((n + 1))
  if [ $((n % JOBS)) -eq 0 ]; then wait; fi
done < "$jobs_file"
wait
echo "capture done: $n games requested"
