#!/usr/bin/env bash
# Watch a match on an Apple Silicon Mac. See RUNNING_LOCALLY.md.
#   tools/run_local.sh                 # 3 rounds vs MctsAi23i in a window
#   tools/run_local.sh --check         # first run the Mac-side gate subset (test, diff, obs-golden, bridge-test)
#   tools/run_local.sh --rounds 1 ...  # anything else is passed to bridge.watch
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

check=0
args=()
while (($#)); do
  case "$1" in
    --check) check=1; shift ;;
    *) args+=("$1"); shift ;;
  esac
done

if [[ "$(uname -s)/$(uname -m)" != Darwin/arm64 ]]; then
  echo "This script is for Apple Silicon macOS; got $(uname -s)/$(uname -m)" >&2; exit 2
fi

# The JDK is chosen in tools/run_java.sh. This wrapper only forwards.
[[ -f third_party/FightingICE7.1/FightingICE.jar ]] || make fetch
[[ -x .venv/bin/python ]] || { python3.12 -m venv .venv && make venv; }
make -s -C engine lib

if ((check)); then
  # Xcode 14's ASan runtime cannot install interceptors on current macOS; use Homebrew clang when present.
  test_cc=()
  if [[ -x /opt/homebrew/opt/llvm/bin/clang ]]; then
    test_cc=(CC="/opt/homebrew/opt/llvm/bin/clang -isysroot $(xcrun --show-sdk-path)")
  fi
  make -C engine clean
  make -C engine test ${test_cc[@]+"${test_cc[@]}"}
  make -C engine clean
  make -C engine diff
  make obs-golden
  make bridge-test
fi

exec .venv/bin/python -m bridge.watch --window --opponent MctsAi23i --rounds 3 --round-frames 3600 \
  ${args[@]+"${args[@]}"}
