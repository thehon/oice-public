#!/usr/bin/env bash
# Build one shim jar per entry. The game loads data/ai/<Name>.jar. The
# original jar stays in third_party/comp_ais/<Name>.jar.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
src="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ice="$root/third_party/FightingICE7.1"
out="$(mktemp -d)"
trap 'rm -rf "$out"' EXIT
javac --class-path "$ice/FightingICE.jar" -d "$out" "$src"/*.java
mkdir -p "$ice/data/ai"
for name in Thunder TeraThunder Thunder2021 JayBot_GM KotlinTestAgent ERHEA_PI RHEA_PI; do
  jar cfe "$ice/data/ai/$name.jar" "$name" -C "$out" "$name.class" -C "$out" CompShim.class -C "$out" 'CompShim$1.class'
done
echo ok
