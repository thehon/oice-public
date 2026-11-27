#!/bin/bash
# Apply the pufferl.cu patches to a pristine checkout of the pinned
# PufferLib. build_env.sh skips a patch whose marker is already in the local
# tree, so make gate on this machine never used to see a broken hunk.
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd)
pin=$(sed -n 's/^puffer_commit=//p' "$root/third_party/fetch.sh")
if [[ ! "$pin" =~ ^[0-9a-f]{40}$ ]]; then
  echo "patch-check: no PufferLib pin in third_party/fetch.sh" >&2
  exit 1
fi
patches=(
  "$root/tools/puffer_ladder.patch"
  "$root/tools/puffer_ini_order.patch"
  "$root/tools/puffer_agree.patch"
  "$root/tools/puffer_trainstats.patch"
  "$root/tools/puffer_frozen_opp.patch"
  "$root/tools/puffer_decision_loss.patch"
  "$root/tools/puffer_pool_grow.patch"
  "$root/tools/puffer_pfsp.patch"
  "$root/tools/puffer_arch_split.patch"
  "$root/tools/puffer_mlp_encoder.patch"
  "$root/tools/puffer_frozen_argmax.patch"
  "$root/tools/puffer_obs_prefix.patch"
  "$root/tools/puffer_obs_width.patch"
  "$root/tools/puffer_obs_v5.patch"
  "$root/tools/puffer_ema.patch"
  "$root/tools/puffer_minimax.patch"
  "$root/tools/puffer_distil.patch"
  "$root/tools/puffer_frozen_search.patch"
  "$root/tools/puffer_buffer_profile.patch"
  "$root/tools/puffer_reset_forced.patch"
  "$root/tools/puffer_reset_rework.patch"
  "$root/tools/puffer_schedule_pool.patch"
  "$root/tools/puffer_population.patch"
  "$root/tools/puffer_hold_actions.patch"
  "$root/tools/puffer_hold_actions_fst.patch"
  "$root/tools/puffer_learner_rows.patch"
  "$root/tools/puffer_anchor.patch"
  "$root/tools/puffer_v2_ppo.patch"
  "$root/tools/puffer_resmlp.patch"
  "$root/tools/puffer_league_v2.patch"
)

# Only the files the patches touch. The whole pinned tree is about 1 GB
# (trailer videos in resources/), staged twice, and filled the VM's disk.
touched=()
while IFS= read -r path; do touched+=("$path"); done < <(
  sed -n 's#^+++ b/\([^[:space:]]*\).*#\1#p' "${patches[@]}" | sort -u)
if (( ${#touched[@]} == 0 )); then
  echo "patch-check: the patches name no files" >&2
  exit 1
fi

stage() {
  local dest=$1
  mkdir -p "$dest"
  git -C "$root/third_party/PufferLib" archive "$pin" -- "${touched[@]}" | tar -C "$dest" -x
}

apply_all() {
  local dest=$1
  shift
  local patch
  for patch in "$@"; do
    if ! patch --dry-run --forward --batch --fuzz=0 -p1 -d "$dest" < "$patch" > /dev/null; then
      echo "patch-check: $(basename "$patch") does not apply" >&2
      return 1
    fi
    patch --forward --batch --fuzz=0 -p1 -d "$dest" < "$patch" > /dev/null
  done
}

# A typed hunk count is how puffer_ladder.patch broke. Refuse one on purpose
# before trusting the real files.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
stage "$tmp/bad-tree"
python3 - "$root/tools/puffer_ladder.patch" "$tmp/bad.patch" << 'PY'
import re, sys
text = open(sys.argv[1], encoding="utf-8").read()
new, n = re.subn(r"^(@@ -\d+,\d+ \+\d+,)\d+", r"\g<1>1", text, count=1, flags=re.M)
if n != 1 or new == text:
    raise SystemExit("patch-check: could not corrupt a hunk header")
open(sys.argv[2], "w", encoding="utf-8").write(new)
PY
if patch --dry-run --forward --batch --fuzz=0 -p1 -d "$tmp/bad-tree" < "$tmp/bad.patch" > /dev/null 2>&1; then
  echo "patch-check: a corrupted hunk header applied" >&2
  exit 1
fi
stage "$tmp/tree"
apply_all "$tmp/tree" "${patches[@]}"
# FICE_NO_RESET_PATCH=1 builds skip the two 14.3b reset patches and the hold and 17.1a hunks that live in their code.
noreset=()
for patch in "${patches[@]}"; do
  case "$patch" in *puffer_reset_*|*puffer_hold_actions_fst.patch|*puffer_learner_rows.patch|*puffer_anchor.patch|*puffer_v2_ppo.patch|*puffer_resmlp.patch|*puffer_league_v2.patch) ;; *) noreset+=("$patch") ;; esac
done
stage "$tmp/tree-noreset"
apply_all "$tmp/tree-noreset" "${noreset[@]}"
# FICE_NO_V2_PPO_PATCH=1 builds skip only the 18.2b patch: every other patch, the reset ones included, still applies.
nov2=()
for patch in "${patches[@]}"; do
  case "$patch" in *puffer_v2_ppo.patch|*puffer_resmlp.patch|*puffer_league_v2.patch) ;; *) nov2+=("$patch") ;; esac
done
stage "$tmp/tree-nov2"
apply_all "$tmp/tree-nov2" "${nov2[@]}"
# FICE_NO_RESMLP_PATCH=1 builds skip only the 18.2c3 patch.
noresmlp=()
for patch in "${patches[@]}"; do
  case "$patch" in *puffer_resmlp.patch|*puffer_league_v2.patch) ;; *) noresmlp+=("$patch") ;; esac
done
stage "$tmp/tree-noresmlp"
apply_all "$tmp/tree-noresmlp" "${noresmlp[@]}"
# FICE_NO_LEAGUE_V2_PATCH=1 builds skip only the 18.3c patch.
noleague=()
for patch in "${patches[@]}"; do
  case "$patch" in *puffer_league_v2.patch) ;; *) noleague+=("$patch") ;; esac
done
stage "$tmp/tree-noleague"
apply_all "$tmp/tree-noleague" "${noleague[@]}"
echo "patch-check: ${#patches[@]} patches apply to ${pin:0:12}, ${#noleague[@]} without the 18.3c patch, ${#noresmlp[@]} without the 18.2c3 patch, ${#nov2[@]} without the 18.2b and 18.2c3 patches, and ${#noreset[@]} without the reset patches; a corrupted hunk header was refused"
