#!/usr/bin/env bash
# Build the replay driver under supported compiler configurations and replay
# every committed fixture.  The trap leaves the working tree with its default
# optimized engine build even if a portability leg fails.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
base_flags='-std=c11 -Wall -Wextra -Werror -Wshadow -Wconversion'
restored=false

restore_default() {
    if "$restored"; then
        return
    fi
    restored=true
    make -C "$root/engine" clean all >/dev/null
    printf 'PORTABILITY default build restored\n'
}

trap restore_default EXIT

run_leg() {
    local label=$1
    local tag=$2
    local compiler=$3
    local flags=$4
    local goal=${5:-all}
    local build="build-portability-$tag"
    local log

    printf 'PORTABILITY %s: building\n' "$label"
    make -C "$root/engine" BUILD="$build" clean >/dev/null
    make -C "$root/engine" BUILD="$build" "$goal" CC="$compiler" CFLAGS="$flags" >/dev/null

    log=$(mktemp)
    if ASAN_OPTIONS=detect_leaks=0 FICE_REPLAY="$root/engine/$build/fice_replay" \
        "$root/tools/diff_all.sh" >"$log" 2>&1; then
        make -C "$root/engine" BUILD="$build" clean >/dev/null
        rm -f "$log"
        printf 'PORTABILITY %s: PASS\n' "$label"
    else
        cat "$log" >&2
        rm -f "$log"
        printf 'PORTABILITY %s: FAIL\n' "$label" >&2
        return 1
    fi
}

run_leg 'gcc -O0' gcc-o0 gcc "$base_flags -O0"
run_leg 'gcc -O2' gcc-o2 gcc "$base_flags -O2"
run_leg 'gcc -O3 -fno-strict-aliasing' gcc-o3-noalias gcc "$base_flags -O3 -fno-strict-aliasing"
run_leg 'gcc -O2 ASan+UBSan' gcc-sanitize gcc \
    "$base_flags -O2 -fsanitize=address,undefined -fno-sanitize-recover=all"

if command -v clang >/dev/null 2>&1; then
    # tests/*.c, not only the replay driver. GCC legs stay on `all`.
    run_leg 'clang -O2' clang-o2 clang "$base_flags -O2" test
else
    printf 'PORTABILITY clang -O2: SKIPPED (clang unavailable; install after apt-get update)\n'
fi
