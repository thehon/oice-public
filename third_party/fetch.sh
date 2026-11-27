#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if command -v sha256sum >/dev/null; then sha() { sha256sum "$@"; }
else sha() { shasum -a 256 "$@"; }; fi

fetch_one() {
  local file="$1" url="$2"
  if [[ ! -f "$file" ]]; then
    curl -fL --retry 3 -o "$file" "$url"
  fi
}

fetch_one DareFightingICE-7.1.zip https://github.com/TeamFightingICE/FightingICE/releases/download/v7.1/DareFightingICE-7.1.zip
fetch_one resource-7.1.zip https://github.com/TeamFightingICE/FightingICE/releases/download/v7.1/resource-7.1.zip
# The 7.1 log writer needs this JSON-P provider alongside its API jar.
# Maven Central answers some rented boxes' IPs with 429. Google's mirror of
# Central serves the same file, and checksums.sha256 checks it below.
if [[ ! -f parsson-1.1.7.jar ]]; then
  parsson=org/eclipse/parsson/parsson/1.1.7/parsson-1.1.7.jar
  curl -fL --retry 3 -o parsson-1.1.7.jar "https://repo.maven.apache.org/maven2/$parsson" \
    || curl -fL --retry 3 -o parsson-1.1.7.jar "https://maven-central.storage-download.googleapis.com/maven2/$parsson"
fi
if ! sha -c checksums.sha256; then
  while read -r expected file; do
    if [[ -f "$file" ]] && ! echo "$expected  $file" | sha -c --status; then
      rm -f "$file"
      echo "Removed checksum-mismatched $file" >&2
    fi
  done < checksums.sha256
  exit 1
fi
if [[ ! -f FightingICE7.1/FightingICE.jar ]]; then unzip -q DareFightingICE-7.1.zip; fi
if [[ ! -d FightingICE7.1/data/characters ]]; then unzip -q resource-7.1.zip -d FightingICE7.1; fi
if [[ ! -d FightingICE-src/.git ]]; then
  git clone --quiet --depth 1 --branch v7.1 https://github.com/TeamFightingICE/FightingICE.git FightingICE-src
fi
source_commit="$(git -C FightingICE-src rev-parse HEAD 2>/dev/null || true)"
if [[ "$source_commit" != ea3d6f0f955828f418ca2fefa737612b2de842d5 ]]; then
  echo "FightingICE source commit mismatch: expected ea3d6f0f955828f418ca2fefa737612b2de842d5, got ${source_commit:-missing}" >&2
  exit 1
fi
puffer_commit=6ffa5b10dbbbe4d1e8288367c7d9d3acd3bad4a2
if [[ ! -d PufferLib/.git ]]; then
  git clone --quiet https://github.com/PufferAI/PufferLib.git PufferLib
  git -C PufferLib checkout --quiet --detach "$puffer_commit"
fi
puffer_head="$(git -C PufferLib rev-parse HEAD 2>/dev/null || true)"
if [[ "$puffer_head" != "$puffer_commit" ]]; then
  echo "PufferLib source commit mismatch: expected $puffer_commit, got ${puffer_head:-missing}" >&2
  exit 1
fi
required=(FightingICE7.1/FightingICE.jar FightingICE7.1/data/ai/MctsAi23i.jar parsson-1.1.7.jar FightingICE-src/src/fighting/Fighting.java)
for char in ZEN GARNET LUD NEZ; do required+=("FightingICE7.1/data/characters/$char/Motion.csv"); done
for path in "${required[@]}"; do
  if [[ ! -e "$path" ]]; then echo "Required game file missing: $path" >&2; exit 1; fi
done
echo ok
