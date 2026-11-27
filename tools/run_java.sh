#!/usr/bin/env bash
set -euo pipefail
port=31415
rounds=
frames=
window=0
hp1=400
hp2=400
input_sync=1
while (($#)); do
  case "$1" in
    --port) port="$2"; shift 2 ;;
    --rounds) rounds="$2"; shift 2 ;;
    --frames) frames="$2"; shift 2 ;;
    --hp1) hp1="$2"; shift 2 ;;
    --hp2) hp2="$2"; shift 2 ;;
    --window) window=1; shift ;;
    --no-input-sync) input_sync=0; shift ;;
    *) echo "Unknown argument: $1" >&2; exit 2 ;;
  esac
done
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/../third_party/FightingICE7.1"
jvm_args=()
java_bin=(java)
case "$(uname -s)/$(uname -m)" in
  Linux/x86_64) natives=linux/amd64 ;;
  Darwin/arm64)
    natives=macos/arm64
    jvm_args+=(-XstartOnFirstThread)
    # JDK 21: Homebrew's keg-only openjdk@21, else a registered arm64 JDK 21.
    # run_local.sh only forwards; this is the one place the JDK is chosen.
    if [[ -x /opt/homebrew/opt/openjdk@21/bin/java ]]; then
      export JAVA_HOME=/opt/homebrew/opt/openjdk@21
    elif JAVA_HOME="$(/usr/libexec/java_home -v 21 -a arm64 2>/dev/null)"; then
      export JAVA_HOME
    else
      echo "JDK 21 not found: brew install openjdk@21" >&2
      exit 2
    fi
    export PATH="$JAVA_HOME/bin:$PATH"
    java_bin=("$JAVA_HOME/bin/java")
    ;;
  *) echo "Unsupported platform: $(uname -s)/$(uname -m) (need Linux/x86_64 or Darwin/arm64)" >&2; exit 2 ;;
esac
if [[ ! -d "lib/lwjgl/natives/$natives" ]]; then
  echo "LWJGL natives missing: third_party/FightingICE7.1/lib/lwjgl/natives/$natives" >&2; exit 2
fi
cmd=("${java_bin[@]}" ${jvm_args[@]+"${jvm_args[@]}"} -cp "FightingICE.jar:./lib/*:./lib/lwjgl/*:./lib/lwjgl/natives/$natives/*:../parsson-1.1.7.jar" Main)
if ((window == 0)); then cmd+=(--lightweight-mode); fi
if ((input_sync)); then cmd+=(--input-sync); fi
cmd+=(--pyftg-mode --mute --limithp "$hp1" "$hp2" --json --non-delay 2 --port "$port")
[[ -z "$rounds" ]] || cmd+=(-r "$rounds")
[[ -z "$frames" ]] || cmd+=(-f "$frames")
# Task 9.4d. One thread for the native BLAS the PI jars load. A parallel
# eval otherwise lets those libraries take every core, and a time-limited
# bot gets weaker. Harmless for a game that never loads them.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
printf 'Running:' >&2
printf ' %q' "${cmd[@]}" >&2
printf '\n' >&2
exec "${cmd[@]}"
