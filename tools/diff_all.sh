#!/usr/bin/env bash
# Replay every committed fixture.  Keep the enumeration here so the gate grows
# automatically when a new fixture directory is committed.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
fixtures=()
while IFS= read -r -d '' meta; do
    fixtures+=("$(dirname "$meta")")
done < <(find fixtures -mindepth 2 -maxdepth 2 -name meta.json -print0 | sort -z)

if ((${#fixtures[@]} == 0)); then
    echo "GATE: no fixtures found" >&2
    exit 1
fi

rounds=0
frames=0
for fixture in "${fixtures[@]}"; do
    result=$(tools/diff_fixture.sh "$fixture")
    printf '%s\n' "$result"
    if [[ $result =~ MATCH\ ([0-9]+)\ rounds,\ ([0-9]+)\ frames ]]; then
        rounds=$((rounds + BASH_REMATCH[1]))
        frames=$((frames + BASH_REMATCH[2]))
    else
        echo "GATE: fixture did not report a parseable match: $fixture" >&2
        exit 1
    fi
done

printf 'GATE: %d fixtures, %d rounds, %d frames, 0 divergences\n' "${#fixtures[@]}" "$rounds" "$frames"
