# Fixtures

Generate a fixture into `runs/`, validate it, then commit only `meta.json` and
`java_log.json.gz` (`gzip -9n`). For the five delayed-view scenarios, also run
`python3 tools/trim_agent.py IN.jsonl OUT.jsonl` for both players and commit
the resulting `agent_P*.jsonl.gz`; never commit `java.log` or untrimmed agent
records. `tools/gen_coverage.sh` runs every F2 command below in order.

| Fixture | Exact generator arguments (after `tools/fixture_gen.py --out runs/cov/<name>`) | Agents | Size |
| --- | --- | --- | ---: |
| smoke | `--c1 ZEN --c2 ZEN --rounds 1 --frames 600 --seed 1` | full | 236K |
| f1_nez_garnet | `--c1 NEZ --c2 GARNET --rounds 3 --frames 3600 --seed 1` | no | 456K |
| f1_lud_zen | `--c1 LUD --c2 ZEN --rounds 3 --frames 3600 --seed 2` | no | 432K |
| cov_guard_zen_zen | `--c1 ZEN --c2 ZEN --script1 low --script2 crouchguard --rounds 1 --frames 900 --seed 30` | trimmed | 124K |
| cov_proj_nez_zen | `--c1 NEZ --c2 ZEN --script1 projectile --script2 flee --rounds 1 --frames 900 --seed 31` | trimmed | 228K |
| cov_rush_garnet_lud | `--c1 GARNET --c2 LUD --script1 rush --script2 idle --rounds 1 --frames 900 --seed 32` | trimmed | 112K |
| cov_air_lud_zen | `--c1 LUD --c2 ZEN --script1 air --script2 airguard --rounds 1 --frames 900 --seed 33` | trimmed | 168K |
| cov_throw_zen_garnet | `--c1 ZEN --c2 GARNET --script1 rush --script2 jump --rounds 1 --frames 900 --seed 34` | trimmed | 168K |
| cov_ko_zen_nez | `--c1 ZEN --c2 NEZ --script1 rush --script2 macro --rounds 3 --frames 3600 --hp1 120 --hp2 120 --seed 35` | trimmed | 736K |
| cov_super_garnet_zen | `--c1 GARNET --c2 ZEN --script1 macro --script2 macro --rounds 1 --frames 3600 --seed 36` | no | 56K |
| cov_air_623_lud_zen | `--c1 LUD --c2 ZEN --script1 air --script2 airguard --rounds 1 --frames 900 --seed 37` | no | 40K |
| cov_ground_623_lud_zen | `--c1 LUD --c2 ZEN --script1 ground623 --script2 idle --rounds 1 --frames 900 --seed 38` | no | 24K |
| cov_macro_guard_zen_zen | `--c1 ZEN --c2 ZEN --script1 macro --script2 guard --rounds 1 --frames 900 --seed 39` | no | 28K |
| cov_special_nez_zen | `--c1 NEZ --c2 ZEN --script1 special --script2 special --rounds 1 --frames 900 --seed 40` | no | 36K |
| cov_pair_ZEN_ZEN | `--c1 ZEN --c2 ZEN --script1 macro --script2 macro --rounds 1 --frames 900 --seed 10` | no | 40K |
| cov_pair_ZEN_NEZ | `--c1 ZEN --c2 NEZ --script1 macro --script2 macro --rounds 1 --frames 900 --seed 11` | no | 36K |
| cov_pair_ZEN_GARNET | `--c1 ZEN --c2 GARNET --script1 macro --script2 macro --rounds 1 --frames 900 --seed 12` | no | 40K |
| cov_pair_ZEN_LUD | `--c1 ZEN --c2 LUD --script1 macro --script2 macro --rounds 1 --frames 900 --seed 13` | no | 36K |
| cov_pair_NEZ_ZEN | `--c1 NEZ --c2 ZEN --script1 macro --script2 macro --rounds 1 --frames 900 --seed 14` | no | 40K |
| cov_pair_NEZ_NEZ | `--c1 NEZ --c2 NEZ --script1 macro --script2 macro --rounds 1 --frames 900 --seed 15` | no | 36K |
| cov_pair_NEZ_GARNET | `--c1 NEZ --c2 GARNET --script1 macro --script2 macro --rounds 1 --frames 900 --seed 16` | no | 36K |
| cov_pair_NEZ_LUD | `--c1 NEZ --c2 LUD --script1 macro --script2 macro --rounds 1 --frames 900 --seed 17` | no | 36K |
| cov_pair_GARNET_ZEN | `--c1 GARNET --c2 ZEN --script1 macro --script2 macro --rounds 1 --frames 900 --seed 18` | no | 36K |
| cov_pair_GARNET_NEZ | `--c1 GARNET --c2 NEZ --script1 macro --script2 macro --rounds 1 --frames 900 --seed 19` | no | 36K |
| cov_pair_GARNET_GARNET | `--c1 GARNET --c2 GARNET --script1 macro --script2 macro --rounds 1 --frames 900 --seed 20` | no | 40K |
| cov_pair_GARNET_LUD | `--c1 GARNET --c2 LUD --script1 macro --script2 macro --rounds 1 --frames 900 --seed 21` | no | 36K |
| cov_pair_LUD_ZEN | `--c1 LUD --c2 ZEN --script1 macro --script2 macro --rounds 1 --frames 900 --seed 22` | no | 36K |
| cov_pair_LUD_NEZ | `--c1 LUD --c2 NEZ --script1 macro --script2 macro --rounds 1 --frames 900 --seed 23` | no | 36K |
| cov_pair_LUD_GARNET | `--c1 LUD --c2 GARNET --script1 macro --script2 macro --rounds 1 --frames 900 --seed 24` | no | 36K |
| cov_pair_LUD_LUD | `--c1 LUD --c2 LUD --script1 macro --script2 macro --rounds 1 --frames 900 --seed 25` | no | 36K |
