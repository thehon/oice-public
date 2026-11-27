#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."
out_root=runs/cov
mkdir -p "$out_root"
force=false
if [[ ${1:-} == --force ]]; then
    force=true
    shift
fi
if (($#)); then
    echo "usage: $0 [--force]" >&2
    exit 2
fi

generate() {
    local name=$1
    shift
    printf 'GENERATE %s\n' "$name"
    if [[ $force == false && -f "$out_root/$name/meta.json" ]]; then
        .venv/bin/python tools/check_fixture.py "$out_root/$name"
        return
    fi
    rm -rf "$out_root/$name"
    .venv/bin/python tools/fixture_gen.py --out "$out_root/$name" "$@"
    .venv/bin/python tools/check_fixture.py "$out_root/$name"
}

generate cov_guard_zen_zen --c1 ZEN --c2 ZEN --script1 low --script2 crouchguard --rounds 1 --frames 900 --seed 30
generate cov_proj_nez_zen --c1 NEZ --c2 ZEN --script1 projectile --script2 flee --rounds 1 --frames 900 --seed 31
generate cov_rush_garnet_lud --c1 GARNET --c2 LUD --script1 rush --script2 idle --rounds 1 --frames 900 --seed 32
generate cov_air_lud_zen --c1 LUD --c2 ZEN --script1 air --script2 airguard --rounds 1 --frames 900 --seed 33
generate cov_air_623_lud_zen --c1 LUD --c2 ZEN --script1 air --script2 airguard --rounds 1 --frames 900 --seed 37
generate cov_ground_623_lud_zen --c1 LUD --c2 ZEN --script1 ground623 --script2 idle --rounds 1 --frames 900 --seed 38
generate cov_macro_guard_zen_zen --c1 ZEN --c2 ZEN --script1 macro --script2 guard --rounds 1 --frames 900 --seed 39
generate cov_special_nez_zen --c1 NEZ --c2 ZEN --script1 special --script2 special --rounds 1 --frames 900 --seed 40
generate cov_throw_zen_garnet --c1 ZEN --c2 GARNET --script1 rush --script2 jump --rounds 1 --frames 900 --seed 34
generate cov_ko_zen_nez --c1 ZEN --c2 NEZ --script1 rush --script2 macro --rounds 3 --frames 3600 --hp1 120 --hp2 120 --seed 35
generate cov_super_garnet_zen --c1 GARNET --c2 ZEN --script1 macro --script2 macro --rounds 1 --frames 3600 --seed 36

characters=(ZEN NEZ GARNET LUD)
seed=10
for c1 in "${characters[@]}"; do
    for c2 in "${characters[@]}"; do
        generate "cov_pair_${c1}_${c2}" --c1 "$c1" --c2 "$c2" --script1 macro --script2 macro --rounds 1 --frames 900 --seed "$seed"
        seed=$((seed + 1))
    done
done
