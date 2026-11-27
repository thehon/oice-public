# F0 findings

- Java 21 and pyftg 2.3 run the 7.1 engine headlessly with `--lightweight-mode`. The release omits Jakarta JSON-P's implementation; Parsson 1.1.7 is fetched and checksum-pinned alongside the two game archives.
- Do not probe the game port with a bare TCP connection: EOF kills its accept thread. `fixture_gen.py` waits for `Waiting to launch a game` in `java.log`.
- Smoke run: 600 frames, one round, about 3.3 seconds; P2 HP reaches 380. Java JSON top-level metadata keys dropped during canonical comparison: `max_hp`, `character_names`, `stage_size`; `rounds` contains frame data.
- Delay offset is 14, with 14 empty delayed calls at each round start. Returned keys match Java's applied key at `nd_frame + 1` on 599/600 calls per player; the final call has no next frame in the log.
- State mapping: `hp`, `energy`, `action`→`action_id`, `state`→`state_id`; pyftg `x/y` are hitbox centres, compared to Java `(left+right)//2` and `(top+bottom)//2`. All six fields match on all 600 frames for both players.
- `attack_data.identifier` is a random observer-only UUID (PLAN §0.10); it is recursively removed from agent frame records. The short and full determinism gates both print `DETERMINISTIC`.
- Full gate: two NEZ-vs-GARNET games, 3 rounds × 3600 frames each, completed in 81.73 seconds total (about 41 seconds per game); both recorded `[3600, 3600, 3600]` frames. Canonical Java logs and normalized agent logs match.
- Compressed smoke fixture is 236 KB. The original task omitted Parsson and expected the whole `to_dict()` to compare byte-for-byte despite random UUIDs; both corrections are noted above.
- Review follow-ups: `check_fixture.py` now fails on delay, empty-buffer, key-timing, state, round-count, and truncated-round violations; `fixture_gen.py` records parsed command provenance, Java exit status/version, artifact hashes, git revision, and script version, locks replay harvesting, moves JSON and removes its `.dat`, and times out stalled games. Scratch callers are rerunnable and fixture gzip uses `gzip -9n`.
- F1 Task 1 source pin passed at `ea3d6f0f955828f418ca2fefa737612b2de842d5`.
- F1 Task 2 oracle games passed. `f1_nez_garnet` has 38 distinct actions per player, 151 projectile-bearing frames, 55 DOWN-state frames, and 26 throw attack observations; minimum HP is P1 272/P2 296. `f1_lud_zen` has 40 distinct actions, 273 projectile-bearing frames, 164 DOWN-state frames, and 36 throws; minimum HP is P1 296/P2 295. Both have three 3600-frame rounds and no KO.
- F1 Task 4 loader tests pass for ZEN, GARNET, LUD, and NEZ, including ZEN/GARNET spot values and rejection of a Motion.csv with its first two rows swapped.
- F1 Task 5 command tests pass, including lever mirroring, hand command cases, macro generation, and the 82-row (41 macros × 2 facings) round-trip table. Expected Java macro/table mismatches are `AIR_GUARD back/front -> AIR` and `AIR_FA back/front -> AIR_A`, `AIR_FB back/front -> AIR_B`; these reproduce the documented CommandTable behavior.
- F1 Task 6 now covers Java-ordered command dispatch, attack creation and lifetime, hit resolution, guard/recovery transitions, projectile deque processing, landing, push/fusion/end-stage handling, round initialization, first-frame STAND/type-0 attack state, and the t−14 delay ring. `make test` passes in normal and ASan configurations.
- F1 Task 7 replay tooling reads plain or gzip Java logs, emits round/frame key scripts, replays every configured round, and writes Java-shaped C JSON. The logger closes each nested round explicitly, so a three-round replay is valid JSON.
- The Task 8 comparator checks top-level metadata, round and frame counts, every differing field in the first divergent frame, and the preceding five applied key pairs. With `--agent-dir`, it verifies C-only `_extra` and `_delayed` values against each pyftg call record. Fixture runs report `MATCH 1 rounds, 600 frames` for smoke and `MATCH 3 rounds, 10800 frames` for both full fixtures. The NEZ-vs-GARNET replay ran at 255,512 frames/s on this VM.
- The delayed-view check logs both delayed `CharacterData` objects in the pyftg
  observation shape and compares them field-for-field with agent records once
  the 14-frame warm-up is complete. Empty delayed views intentionally carry no
  fighter data; `fice_delayed_view` documents that clients must test `empty`
  before dereferencing fighter pointers.
- Task 9 passes: `test_match_asan` plays all 16 ordered pairs twice for three default rounds with deterministic xorshift inputs, and the test target verifies no mutable globals and no engine clock/random calls.
- F2 capacity note: `sizeof(FiceGame)` is 76,256 bytes and each delayed-frame write copies 4,480 bytes. `FiceFrame.proj[32]` and the three observer projectile slots per character dominate both. Vectorized environments should size the projectile cap deliberately.
- Review follow-ups: `fice_lever` now directly follows Java's additive `Key.getLever` calculation, including cancellation of opposing direction bits; `test_command` exhaustively checks all 128 key masks for both facings. The air 623A command now requires the Java `3,2,3,6` sequence in its long form. Loader booleans use case-insensitive Java `Boolean.valueOf` semantics, replay number parsing clears `errno`, and the loader test removes its temporary directory.
- Review coverage follow-up: `fixture_gen.py --script macro` emits deterministic CommandCenter-style macro input and writes the exercised action names to `meta.json`; `diff_fixture.sh` checks that recorded coverage baseline after a successful replay. A ZEN-vs-NEZ 600-frame macro smoke run exercised 20 actions, including 236, 623, 214, throws, and recovery states. Committed F1 fixtures remain the original gate; broader macro, air-special, and KO fixtures belong to F2's coverage set.

## F1

- Task 1 source pin and Task 2 oracle fixtures pass. Task 3 builds the initial C API/library skeleton with zero warnings; normal and ASan empty tests pass (ASan leak detection is disabled in the test command because this VM runs tests under ptrace).

## F2

- Task 0: `make lint` rejects `engine/*.c` and `engine/*.h` lines longer than
  120 columns and is a prerequisite of `make test`. The engine sources meet
  that limit after a nonfunctional reformat.
- Tasks 4, 5, and 8 add `coverage.py` baseline floors, trimmed agent records,
  delayed-view content checks, and a fixture-discovering differential gate.
  On the F1 corpus the dynamic gate reports `GATE: 3 fixtures, 7 rounds,
  22200 frames, 0 divergences`; smoke validates 1,172 live delayed views.

## F1 quirks

- A new round starts in `NEUTRAL` with no control. Frame 0 transitions to `STAND` and creates a live type-0 point attack, which Java omits from its JSON log.
- `CommandTable.convertKeyToAction` falls through to `STAND`, including a ground C press without a matching motion command.
- Guard recovery directly assigns an attack's `giveGuardRecov` to `remainingFrame`; this can exceed the six-frame guard-recovery Motion.csv duration (for example, an AIR_D_DB_BB guard grants 30). The randomized invariant excludes those three Java-defined recovery actions.

## F1 blockers

- No blocker observed in the three committed differential fixtures or the robustness checks.
- Full delayed-agent comparison currently represents only live projectiles. Java `CharacterData` retains a frozen source projectile in its per-character slots after the C frame's global deque removes it; preserving that observer-only stale slot requires extending `FiceFrame`. The committed smoke agent trace has no such mismatch and passes field-for-field.

## F2

- The offline gate passes 30 fixtures, 36 rounds, and 50,980 frames with zero
  divergences. Its slack baseline enforces hard action, combo, KO, projectile,
  throw, wall and delayed-view minimums even when `coverage.py --write` runs.
- The committed baseline covers every Java-reachable action: 54 actions have
  positive counts, `NEUTRAL` is the unlogged round-init state, and
  `AIR_GUARD_RECOV` has no producer in pinned Java because
  `Character.isGuard` maps air guard hits to `STAND_GUARD_RECOV`. It records a
  5-hit maximum, 87 frames at four or more hits, four KO rounds, four
  simultaneous projectiles, 175 throw hits, 325 throw suffers, and 90 DOWN
  frames at a wall.
- Macro and scenario input use pyftg's non-delayed `CommandCenter`. HP and
  energy limits flow from fixture metadata through Java and C replay. Trimmed
  delayed agent traces are checked by contents for six scenario fixtures,
  including the KO fixture's 9,554 live delayed views.
- The five-run replay benchmark measured 815,764 median C frames/s
  (1,226 ns/frame; best 849,450) versus 298 Java oracle frames/s. Sizes are
  `FiceGame` 76,256 bytes and `FiceFrame` 4,480 bytes.
- The air 623 regression probe covers both air siblings; `cov_ground_623_lud_zen`
  covers ground A/B while recovery queues its invalid history. The old lever
  ladder is caught by the opposing-direction probe.
- GCC `-O0`, `-O2`, `-O3 -fno-strict-aliasing`, `-O2` with ASan/UBSan, and
  clang `-O2` match the full fixture set on this VM.

## F3

- Observation specification v2 has 210 float32 entries. The widened attack-type
  axis includes throw (type 4). It uses delayed frames
  only; action masks use the current fighter state. `make gate` remains green
  at 30 fixtures, 36 rounds, 50,980 frames, and zero divergences.
- `bash tools/build_env.sh` copies the environment and verified C engine into
  the pinned PufferLib checkout and builds its CPU binary at
  `third_party/PufferLib/fice`.

## F4

- The bridge uses the v1 little-endian wire record and delayed-frame action
  masks. A seeded random policy completed a headless three-round match against
  `MctsAi23i`; 360 calls measured 0.003 ms median and 0.154 ms p99.
- The windowed path completed under Xvfb on this VM (one 120-frame round).
  Actual visual review remains a desktop responsibility because Xvfb has no
  human-visible display.
- `CheckpointPolicy` is deliberately deferred: F4 ships the seeded
  `RandomPolicy` baseline, while F6 is the first checkpoint consumer.
- `tools/delay_sweep.py --matches 200 --seed 1` wrote five deterministic
  random-policy-versus-idle measurements. Each reported 250.665 ± 53.479
  damage dealt, no damage taken, five KOs, and a 3,580.35-frame mean episode.
  That equality is expected: the deliberately random policy samples the
  current legal mask and does not consume observations, so delay cannot alter
  its input distribution. The sweep is a reproducible measurement harness for
  F6 trained policies, not evidence that delay is harmless for a policy.
- `tools/env_bench.py` measured `sizeof(Env)` at 94,920 bytes: 2,048 envs use
  194,396,160 bytes (185.4 MiB), below the 512 MiB threshold. One core runs
  667,376 engine frames/s (166,844 decisions/s at action repeat four); the
  1,000-match ASan run peaked at 13,896 KiB RSS and the 2,048-env allocation
  at 191,884 KiB RSS.
- Desktop watch done on a MacBook Pro (Apple Silicon, macOS 27, Homebrew
  OpenJDK 21) via `tools/run_local.sh`: a real window, three full rounds of
  the seeded random agent (P1, left) against `MctsAi23i`, clean exit. P1 left
  the gate in the correct direction at each round start; the play itself
  flails, as intended for the random baseline.
- The Mac agrees with the VM: `make -C engine test` (ASan/UBSan under
  Homebrew clang 23; Xcode 14's ASan runtime cannot start on macOS 27),
  `make -C engine diff` (30 fixtures, 50,980 frames, 0 divergences),
  `make obs-golden` (10,200 vectors, float-exact on arm64) and
  `make bridge-test` all pass.
- `bridge/watch.py` used a fixed 2 s sleep before `run_game`. Java opens the
  port before the game scene sets `isPyftgReady`, so an early request is
  refused and pyftg waits out its 180 s timeout. The VM's lightweight start
  hid the race; windowed start on macOS exposed it. `watch` now waits for the
  game's "Waiting to launch a game" line.
- Apple clang emits an uninitialised global as a common (`C`) symbol, which
  the engine's mutable-globals check (`[bBdD]`) missed. The check now also
  matches `C`; GCC ≥ 10 never emits it, so Linux is unaffected.

## Trainer spike (rented GPU, 2026-09-23)

First time the environment has been run under PufferLib's own trainer; every
earlier check emulated that loop by hand. Rented RTX 3060 (8 GB usable),
Xeon E5-2697A v4, 16 of 32 vCPU allocated, `nvidia/cuda` devel image on
Ubuntu 24.04, CUDA 13. `make gate` green on the box: 30 fixtures, 36 rounds,
50,980 frames, 0 divergences, `OBS MATCH 10200 vectors`.

- **The environment survives the real loop.** 2M steps, 15 epochs, no asserts.
- **`Params 851.2K` matches the specified architecture exactly**:
  210x256 encoder + 4 x (3x256x256) MinGRU + 43x256 decoder = 851,200. The
  decoder being 43 wide confirms 42 issuable actions plus the fused value
  column, as `PHASE4.md` Appendix D describes.
- **The action mask reaches the policy.** Entropy settled at 3.162 and 3.156
  across two configurations. An unmasked 42-way head sits near ln(42) = 3.738;
  weighting the masked legal counts by the state distribution in
  `coverage_baseline.json` (about 65% ground at 26 legal, 35% air at 16) gives
  ln(22.5) = 3.11. This is the trainer confirming the F4 must-fix
  independently of the hand-written probes.
- **Episode lifecycle is healthy**: mean `episode_length` 9003 and 9011 against
  a 10,800-frame maximum for three rounds, i.e. most matches run to time with
  some early KOs.
- **`perf` near 0.5 is meaningless here and always will be in a mirror.** With
  `num_policies = 1` and ZEN vs ZEN both seats share weights, so
  `policy_0_score` and `policy_1_score` sum to 1 by construction. Learning
  signal in self-play has to come from entropy, value loss, episode length or
  an external opponent - which is what F5's bot ladder is for.

### Throughput, and where the time actually goes

| `total_agents` | SPS | Evaluate | Model | Env | GPU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2048 (`fice.ini`) | 308.6K | 550 ms | 376 ms (61%) | 75 ms (12%) | 6% |
| 8192 | 630.6K | 1330 ms | 360 ms (23%) | 629 ms (40%) | 32% |

- **At 2048 agents the run is GPU-latency-bound, not CPU-bound.** Model time
  is essentially identical (376 ms vs 360 ms) for four times the batch, so
  that phase was waiting on kernel launches, not computing - consistent with
  64 timesteps x 4 MinGRU layers of small sequential kernels. GPU utilisation
  6% -> 32% confirms it.
- **`total_agents = 2048` in `env/config/fice.ini` is therefore too small.**
  It spends 61% of wall-clock in a phase that is idling. Raising it to 8192
  doubles throughput for free.
- **Env time went superlinear**: 8.4x for 4x the agents. At `sizeof(Env)` of
  94,920 bytes that is a 97 MB working set at 1024 envs against 389 MB at
  4096, so a cache effect is the obvious hypothesis - unconfirmed, and worth
  settling before picking a production configuration.
- **Runs are cheap.** 630.6K SPS puts 150M steps at about four minutes. F6's
  cost is the number of sweeps, not the length of a run.
- VRAM 1.3 GB at 2048 agents and 2.0 GB at 8192; host RAM 0.7 GB and 1.1 GB.
  The 4 GB on the desktop's 1050 Ti is comfortable at 2048 and plausible at
  8192, but verify rather than assume.

### Config defects found

- **Superseded (F6 Task 0).** This bullet originally said `env/config/fice.ini`
  "cannot train" because `num_policies = 2` / `hist_policy_percent = 0.2` were
  set without `hist_policy_hidden_size`/`hist_policy_num_layers`, tripping
  `pufferl.cu:1935`. That specific defect no longer exists: F5 Task 0 added
  both keys, so the assert does not fire. The real remaining defect, found
  while implementing F6 Task 0, is different: those two `[vec]` keys were set
  *unconditionally*, regardless of `[selfplay] enabled`. With selfplay off (as
  committed through F5), `./puffer eval` (`EVAL_SCORE` mode) still builds a
  second policy slot from `hist_policy_percent = 0.2` and never loads it
  (`eval_make`'s `if (match)` branch, which is the only branch that loads or
  rewrites `policies[1]`, is skipped for `EVAL_SCORE`) — silently sending 20%
  of eval envs against an all-zero opponent. `PHASE6.md`'s own fix text ("set
  `num_policies = 1`/`hist_policy_percent = 0`, let `[selfplay] enabled = 1`
  raise them") does not match the source either: nothing in `pufferl.cu`
  raises them. `run_train`'s selfplay branch (`:2992-2997`) *asserts*
  `vec.num_policies` is already in `2..SELFPLAY_MAX_HIST+1` and
  `hist_policy_percent > 0` — it is a precondition, not something it sets. The
  fix landed here instead: keep `num_policies = 2` / `hist_policy_percent =
  0.2` committed (F6 D3 trains self-play from the start, so `./puffer train`
  needs no override), drop the two `hist_policy_hidden_size`/
  `hist_policy_num_layers` keys entirely (default.ini already has both at `0`,
  and `run_train` overwrites them from `[policy]` whenever selfplay is
  enabled, `:2998-3005`, so a stale explicit value here could only mask a real
  mismatch), and accept that bare `./puffer eval` still needs
  `--vec.num_policies=1 --vec.hist_policy_percent=0` to score cleanly. That is
  unchanged from before F6 and is not a new gap: per `PLAN.md` F5's status
  note, `./puffer eval` "is not what `make gate` runs or what a report comes
  from" — `tools/eval.py`/`env_eval.c` drive `puf_step` directly and are
  unaffected by this.


## F5

F5's own thesis, restated because it is the point: self-play `perf` near 0.5
proves nothing (D3, confirmed above). Everything below is measured against a
*fixed* opponent instead.

- **Task 0.** `env/config/fice.ini` gained `hist_policy_hidden_size = 256` /
  `hist_policy_num_layers = 4` under `[vec]` (the config-defect fix flagged by
  the trainer spike above, now actually applied rather than only worked
  around on the command line), `total_agents` raised 2048 -> 8192, and a
  `[env] seed` kwarg wired into `env->rng` (previously declared, never
  seeded, never read). `./puffer train` itself needs a GPU box with `nvcc` to
  build at all, so "starts without overrides" could not be checked here.
- **Task 1.** Six bots in `engine/fice_bot.c`, frozen ids in `engine/BOTS.md`.
  `engine/tests/test_bots.c` runs each one 10,000 decisions x 4 characters,
  legal-only and seed-deterministic under ASan-clean `make -C engine test`.
- **The bot ladder's assumed ordering was wrong, and that is the most
  important single result in this phase.** PHASE5.md's Appendix A guessed a
  random policy would lose to rungs 2, 4 and 5, and draw or lose on time
  against 3. Measured (498 episodes/rung, seeds 1/2/3, `ZEN` vs `ZEN`, 95%
  intervals): random beats every fixed-strategy rung -- 0 `IDLE` 1.000
  [0.992, 1.000], 2 `ATTACK` 1.000 [0.992, 1.000], 3 `BLOCK` 1.000
  [0.992, 1.000], 4 `SPACING` 1.000 [0.992, 1.000], 5 `FIREBALL` 0.980
  [0.963, 0.989] (0.973 [0.948, 0.986] vs `NEZ`, n=300) -- except the rung 1
  mirror, 0.506 [0.462, 0.550]. Three distinct, verified-not-a-bug reasons,
  all in `engine/BOTS.md`: guard chip damage means `BLOCK` cannot actually
  win on the clock; `ATTACK`/`SPACING`'s "lowest-index legal attack" is
  always a whiffable `THROW_A`; `FIREBALL` can retreat itself out of its own
  projectile's range against a passive opponent. Also found: rung 4
  (`SPACING`) never backs off when the opponent is *too close*, so it
  measures as a near-duplicate of rung 2 (F5 review S4) -- the
  specifications are otherwise unchanged (frozen, D5); only the expectation
  and this one documentation gap were corrected. A ladder whose assumed
  difficulty ordering goes unmeasured is exactly the kind of number this
  phase exists to distrust.
- **F5 review round 1 found the harness itself was lying about the mirror
  rung, and the fix changed every number above.** The first pass measured
  rung 1 at 0.428 (95% interval [0.385, 0.472], excluding its true value of
  0.500) and rung 5 at 0.671/0.640. Cause (F5 review M1): `env_eval.c`
  resampled the evaluated policy's action every frame instead of once per
  `action_repeat` decision -- `puf_step` only reads it on a decision tick, so
  the policy drew four `advance_rng` values per decision and used every
  fourth, decimating the LCG's low bits (measured: a legal count of 16
  produced only 4/16 distinct values). The opponent bot, inside `puf_step`,
  drew exactly one value per decision and was unaffected: two differently
  distributed seats in what should have been a mirror. Fixed by gating
  `policy_action` on `env.tick % env.action_repeat == 0`. Rung 1 in a
  mirror matchup is now a standing regression test (`check_mirror` in
  `tools/eval.py`, run by `make eval-smoke`/`make gate` every time): its
  true value is known a priori by seat-symmetry, so any future harness bug
  that biases a seat announces itself the same way, instead of being written
  into a report as a result.
- **`env->rng` was also clobbering PufferLib's own per-vectorized-env
  seeding (F5 review M6).** `pufferl.cu` sets `envs[num_envs].rng = num_envs`
  immediately before calling `puf_init`, to give every vectorized env a
  distinct bot RNG stream; `puf_init` overwrote that with just the seed
  kwarg, so with `bot_policy` set and `total_agents = 8192`, every
  environment would have run an identical bot RNG stream. My fault in
  PHASE5.md Task 0, not the implementer's: it said "nothing seeds
  `env->rng`" without checking `pufferl.cu`'s env-construction loop first.
  Fixed to mix (`seed * 2654435761 + env->rng`) rather than replace.
- **The bot RNG itself was a bare LCG whose low bits are exactly periodic
  for a power-of-two modulus (F5 review S10).** 16,000 draws mod 16
  (`advance_rng`, the airborne legal-action count) produced exactly 1000 of
  each value -- a 16-cycle, not noise. Not the cause of M1 (the legal count
  varies frame to frame, which hides it in an aggregate match), but rung 1
  is the repo's shared reference distribution and shouldn't rest on it.
  Added a Murmur3 `fmix32`-style output mix before any modulus; the same
  16,000-draw check now reports 16/16 distinct values.
- **Task 2.** `engine/tests/env_eval.c` + `tools/eval.py`: `make eval` plays
  the full six-rung ladder for `RandomPolicy` in about 45 seconds and writes
  a traceable Appendix-B report per rung. `make eval-smoke` (20 episodes,
  rung 0, asserts the schema) is now a `make gate` dependency.
  `win_rate`/`loss_rate`/`draw_rate` -- not a single `win_rate` averaged from
  a three-valued score, which cannot even be handed a valid Wilson interval
  and cannot distinguish "every episode drew" from "half won, half lost"
  (F5 review M2) -- are three actual Bernoulli proportions summing to 1,
  each with a Wilson interval; `mean_score` and the other metrics get a
  normal-approximation mean interval instead, since Wilson is specifically
  for a bounded proportion (`eval/README.md` explains the split). `setup`'s
  rounds/round_frames/delay/action_repeat/characters now come from a
  `HEADER` line `env_eval.c` prints from its own actual values, not a second
  independent copy of the same literals that had already drifted apart from
  a CLI override (F5 review M3). The `<200`-episode warning
  `eval/README.md` documented but `eval.py` never implemented now exists,
  keyed on episodes actually collected per rung (F5 review M4). Two runs
  with the same seed still produce byte-identical reports.
- **Task 3.** Six behavioural metrics added to `struct Log`/`puf_log`:
  `entropy_in_range`, `attacks_into_block`, `mean_distance`,
  `fireballs_per_round`, `time_cornered`, and (added in review, F5 review S2)
  `attacks_landed_per_round` -- `attacks_into_block` alone is `0/0 -> 0.0`
  both when nothing connected and when nothing was blocked (e.g. `BOT_ATTACK`
  vs `BOT_BLOCK`: `THROW_A` is unguardable, so it reports 0.0 despite landing
  constantly), and the new field is the denominator that tells the two cases
  apart. `attacks_into_block` needed a rising-edge check on `hit_confirm`
  rather than its steady-state value -- `fice_engine.c`'s `run_action` only
  clears it when the attacker's action next changes, so it stays true for
  several frames after one hit. `fireballs_per_round` and
  `attacks_landed_per_round` divide by `env->rounds`, the configured
  constant, not `env->game.s.round` (live state that happens to equal it
  only because `FICE_GAME_END` fires at `round >= rounds` today -- F5 review
  S8). Degenerate cases tested in `env_smoke.c`: always-`NEUTRAL` reports
  `entropy_in_range` exactly 0; sampling uniformly over the legal mask
  reported 3.585 in one measured run. The assertion bound was tightened from
  `> 1.0f` to `> 3.0f` (F5 review S3): `ln(27) = 3.30` for the grounded legal
  count, so a regression collapsing the policy to a handful of actions would
  have passed the original bound.
- **Task 4.** `eval/exploit.sh` exists, documented as GPU-only (needs `nvcc`
  and a CUDA device to build or run `./puffer` at all) and not runnable on
  this VM. Its argument validation and checkpoint-not-found paths are
  verified; the actual `./puffer train` invocation is not, for the same
  reason `./puffer eval` itself is not (D1).
- **Task 5.** `tools/eval_bridge.py` (`make eval-bridge`) plays the bridge's
  `RandomPolicy` -- the same distribution as `FICE_BOT_RANDOM`, deliberately
  -- against both bundled Java MCTS agents. Per Appendix C this is a
  **consistency check, not a difficulty ranking**: RandomPolicy is the only
  thing that plays both the C bot ladder and the real jar, so the point is
  whether HP differentials, episode lengths, distances and cornering rates
  look like the same game, not which side wins.
- **First pass compared incomparable runs, and `FINDINGS.md` drew a
  conclusion from it anyway (F5 review M5).** The original measurement used
  `--round-frames 300`/`900` while the ladder uses 3600; a fighter simply
  has 12x less time to lose HP in a 300-frame round, so the "HP
  differentials are in the same ballpark" sentence compared two different
  games and happened to sound fine. Also quoted both win rates bare: at
  n=12, `MctsAi23i` 0.833 [0.552, 0.953] and `MctsAiZoning` 0.250
  [0.089, 0.532] overlap, so the "gap" between them wasn't resolvable at
  that sample size either. Re-measured at `--round-frames 3600` (matching
  the ladder) and `--games 10` (limited by wall-clock: a real MCTS
  opponent, unlike a near-free C bot, made even 10 games take about
  8-20 minutes per opponent -- `asyncio.wait_for`'s timeout, sized for the
  old 900-frame default, needed raising too, or the whole batch's results
  were lost with nothing recovered):

  | opponent | win_rate | hp_differential | episode_length | mean_distance | time_cornered |
  | --- | --- | --- | --- | --- | --- |
  | `MctsAi23i` | 1.000 [0.722, 1.000] | +116.5 [67.4, 165.6] | 10079 | 128.2 [117.4, 139.1] | 0.400 [0.367, 0.433] |
  | `MctsAiZoning` | 0.400 [0.168, 0.687] | -61.6 [-147.3, 24.1] | 9135 | 273.4 [257.6, 289.2] | 0.234 [0.201, 0.267] |

  Episode length is now directly comparable to the ladder's own 8667-10797
  (out of a 10800-frame maximum) and lands in the same range; HP
  differential, distance and cornering rate are all within the ladder's own
  observed spread, none wildly different -- the consistency check Appendix
  C actually licenses passes. The `mean_distance` and `time_cornered` figures
  in that table predate Task 21. `MctsAiZoning` beating `RandomPolicy` more
  often than not (the first time anything has) is itself informative: it is
  visibly a stronger opponent than any fixed-strategy C bot, which is
  exactly the shape of thing this check exists to surface. n=10 per
  opponent is still below the 200 D4 asks for and `eval_bridge.py` warns
  accordingly; `MctsAiZoning`'s win_rate interval in particular
  ([0.168, 0.687]) is too wide to support any claim more precise than "not
  obviously one-sided". `entropy_in_range`, `attacks_into_block`,
  `fireballs_per_round` and `attacks_landed_per_round` are not computed for
  this check (reported `null`, not a fabricated `0.0`) -- see
  `eval/README.md` for why they are not needed for what Appendix C actually
  asks.
- **Three review-found harness limitations, not fixed.** The policy under
  test is structurally seat 0 -- no `--seat` flag, and the Task 3 metrics
  are all player-0-only in `env/ocean/fice/fice.h` -- so a checkpoint would
  only ever be measured from the left side; worth doing before F6 starts
  producing checkpoints (F5 review S5). `tools/eval_bridge.py` hardcoded
  `get_character(True)` and `remaining_hps[0]` instead of
  `self._player`, correct only because `PufferAgent` is always registered
  first; now uses `self._player` explicitly (F5 review S6, fixed). The
  report schema's `"schema": 1` covers two different shapes -- the ladder's
  `opponent.bot` as an int vs. the bridge's as `null` plus a `jar_ai` key
  and three `null` results -- now disambiguated with a `"source":
  "ladder"|"bridge"` field (F5 review S7, fixed).
- **Task 6, `CheckpointPolicy`, deferred.** No GPU in this environment means
  no trained checkpoint to load and no way to run `./puffer eval` for the
  CPU/GPU action-agreement check Task 6 requires. `env_eval.c` recognises
  `--policy checkpoint` and refuses with a clear message rather than a
  silent no-op. Per the same escape hatch F4 used for this exact feature:
  shipped the ladder without it, said so here. The next checkpoint consumer
  is F6.
- **Task 7, CPU half.** Extended `tools/env_bench.py` with a `--sweep`
  driver: 256-8,192 concurrent `Env`s, single core, single thread,
  round-robin `puf_step`, fixed total-step budget per point. Per-env
  throughput fell off *immediately*, not at a specific cliff -- this
  machine's cache is already exceeded at 256 envs (23.5 MiB) -- which
  supports the memory-bandwidth hypothesis but does not identify a single
  working-set threshold. This single-threaded curve deliberately does not
  set `total_agents` itself (it does not model the real trainer's
  env/model-compute overlap across `num_threads`); Task 0's 8192, from the
  GPU spike's own throughput measurement, stands until the GPU half of this
  sweep is run on a rented box. Full curve in `fixtures/BENCH.md` ## F5
  environment scaling.
- **`sizeof(Env)` grew from 94,920 to 95,296+ bytes** across Tasks 1 and 3
  (bot RNG plumbing needed none; the five behavioural-metric accumulators
  and `last_hp` did). Still two orders of magnitude below the 512 MiB
  review threshold at 2,048 envs.

## F6

- **Task 0.** `env/config/fice.ini` now trains self-play with no command-line
  overrides: `[vec] num_policies = 2` / `hist_policy_percent = 0.2` (kept,
  not zeroed -- see the corrected "Config defects found" bullet above),
  `num_threads` 2 -> 8 (was under-threaded to 1 worker; `pufferl.cu:989`
  divides by `num_buffers`), `[selfplay] enabled = 1` with `max_size = 16`,
  `opp_timeout_steps = 200_000_000`, `eval_bots = 0,1,5,6,7`,
  `eval_bot_games = 500`, and `[train] total_timesteps = 1_000_000_000`
  (default.ini's 10M is smoke-test sized). **The slot-assignment question
  (Appendix E.2) is answered by reading the source, not by guessing**:
  `hist_policy_percent` splits *envs*, not agent slots
  (`pufferl.cu:1035-1049`) -- below `frozen_start` every agent in that env is
  forced onto `policies[0]` (pure mirror self-play), at/above it each env
  uses its own per-seat tag, and `env/ocean/fice/fice.h:137` sets
  `agents[player].policy = player`. So `hist_policy_percent = 0.2` does put
  a frozen historical policy on one seat of 20% of envs while the current
  net plays both seats of the other 80%, which is what self-play against a
  pool needs. `[bot_eval]` stays empty: its
  `env.*` overrides apply once, before the ladder's shared `PuffeRL` is
  built (`pufferl.cu:3291-3330`), so a per-rung `char_p2 = NEZ` for rung 5 is
  not expressible there -- unchanged from F5, that measurement stays on
  `tools/eval.py`. `make gate` is unaffected by any of this: the CPU harness
  has its own hardcoded env parameters, not this ini.
- **Task 1: `CheckpointPolicy` exists.** `engine/fice_policy.c` wraps
  `third_party/PufferLib/src/puffercpu.c`'s CPU forward pass (D2 -- one
  inference implementation, never reimplemented). Two things worth recording
  because they cost real debugging time:
  - `forward_puffernet` itself hard-codes a **stochastic** `multidiscrete`
    sample (`hard=0`, from an unseeded libc PRNG) -- calling it, as `PHASE4.md`'s
    prose reads on a first pass, silently breaks determinism. `fice_policy_act`
    does not call it; it inlines the same encoder -> mingru -> decoder pass
    and calls `multidiscrete(..., hard=1, ...)` (masked argmax) directly.
    Caught by `engine/tests/test_policy.c`'s two-runs-separated-by-reset
    check, which failed load-bearingly before this fix.
  - `puffercpu.c`'s unused continuous-action helpers (`_randn` et al.) carry
    function-local `static` state, which would trip `engine/Makefile`'s "no
    mutable globals in `libfice.a`" invariant. `fice_policy.c` is therefore
    excluded from `libfice.a`'s `SRC` and linked only into `libfice.so` and
    standalone driver binaries (`env_eval`, `test_policy`), each compiled
    with a relaxed flag set (`-Wall -Wextra`, no `-Werror`/`-Wshadow`/
    `-Wconversion`) since the warnings live in vendored code.
  - The mandatory sidecar (D7) is a small hand-rolled key-lookup parser, not
    a JSON library -- engine/ has none and the schema is fixed and
    self-written. `FICE_OBS_SPEC_VERSION`/`fice_obs_spec_version()` is new
    (`engine/fice.h`, `engine/fice_obs.c`): OBS_SPEC.md's version line had no
    code-side counterpart to check a sidecar against before this.
  - Fixed a real train/serve mismatch found while implementing this:
    `bridge/agent.py`'s `PufferAgent.processing()` reset the policy on every
    empty-to-non-empty transition, which fires every *round* (the delay
    ring's warm-up frames make each round start "empty"), not every match.
    `fice_env_end_episode` only sets `terminals[0]` on `FICE_GAME_END`, so
    training only ever resets recurrent state once per 3-round match.
    Removed; `initialize()` (called once per match by pyftg) is now the only
    reset call.
  - Wired into `engine/tests/env_eval.c` (`--policy checkpoint --weights
    PATH`, real now, not a placeholder refusal), `bridge/watch.py`
    (`--policy checkpoint --weights PATH|latest`), and `tools/eval_bridge.py`
    (`--weights PATH|latest`, report filenames say `bridge-checkpoint-vs-*`
    vs `bridge-random-vs-*`). `bridge/policy.py`'s `resolve_checkpoint`
    handles `"latest"` for all three (`checkpoints/fice/<run_id>/`'s most
    recently modified run, highest-numbered `.bin`, per `PHASE4.md`
    Appendix D's zero-padded global-step naming).
- **Task 2.** `FICE_BOT_PUNISH = 6` (counter-attacker: guards, strikes only
  in the opponent's no-`control` recovery window) and `FICE_BOT_ZONE = 7`
  (holds `[FICE_RANGE_CLOSE, FICE_RANGE_FAR]`, `FICE_RANGE_FAR = 350` from
  ZEN's `STAND_FB` reach) in `engine/fice_bot.c`, frozen at `engine/BOTS.md`
  v2 with a new `lowest_legal_strike` helper (like rungs 2/4's
  `lowest_legal_attack` but starting at `STAND_A`, never a throw). **No
  ordering was predicted before measuring (D5's lesson), and random beats
  both anyway**: 0.994 [0.982, 0.998] vs rung 6, 1.000 [0.992, 1.000] vs
  rung 7 (498 episodes/rung, seeds 1/2/3). Same mechanism as rungs 2-4's
  existing diagnosis: both new bots deliberately never throw, but random's
  uniform draw does, and `THROW_A` is unguardable -- so a bot that spends
  much of its time guarding or backing off eats free throw damage it has no
  way to answer. Not a bug in the punish/zone logic; `engine/BOTS.md` ##
  "Measured ordering, rungs 6-7" has the full account.
- **Task 3.** `tools/eval_match.py` drives `engine/tests/env_eval.c` with a
  checkpoint on both seats (new `--opponent-weights` flag; `--bot` and it
  are mutually exclusive). Found a real bug while testing this with a
  fabricated checkpoint (`tools/fabricate_checkpoint.py`, mirroring
  `engine/tests/test_policy.c`'s F6 Task 1 fixture): `engine/fice_policy.c`'s
  sidecar parser only skipped spaces, not newlines, after `act_sizes`'s
  value -- harmless for a hand-written single-line sidecar (Task 1's own
  test), but every Python writer here uses `json.dumps(..., indent=2)`,
  which puts a single-element array's value on its own line. Fixed (a
  shared `skip_ws_colon` helper) and locked into `test_policy.c` by
  reformatting its own sidecar the same multi-line way, which failed
  load-bearingly before the fix. `make eval-match-smoke` (two fabricated
  checkpoints, wired into `make gate`) proves the self-check, both seat
  orders and the agreement calculation all work with no GPU and no trained
  checkpoint.
- **Task 4.** `tools/run_manifest.py` builds/validates `eval/runs/<run_id>.json`
  against Appendix B's schema; `config` is parsed from `<log_dir>/<run_id>.ini`,
  the trainer's own resolved dump (`pufferl.cu:3273-3280`), not a diff
  against `config/default.ini`. `eval/runs/` is committed (D6) -- fixed a
  real gap found while wiring this up: `.gitignore`'s bare `runs/` pattern
  also matched `eval/runs/` (unanchored, matches at any depth), which would
  have silently discarded every manifest; anchored to the two actual
  scratch directories (`/runs/`, `engine/runs/`) instead. Reconstructed the
  F5 trainer spike's three runs (`PHASE5.md` D3's perf 0.494/0.503/0.499
  table) from `FINDINGS.md`'s numbers into
  `eval/runs/fice-20260923-spike-0[123].json`
  (`tools/reconstruct_spike_manifests.py`, a one-time script): `commit` is
  the actual historical revision (`91f031e`, checked out `git show`, not
  current `HEAD`), and `abi`/`bots_md` are that revision's real values
  (ABI 1, no `BOTS.md` yet -- both bumped/created later in F5), not today's.
  Which of the three perf values maps to which throughput configuration
  isn't preserved in `FINDINGS.md`'s prose; the reconstruction's own choice
  is flagged in each manifest's `notes`, not presented as fact.
  `make run-manifest-check` (validates every committed manifest) is in
  `make gate`.
- **Task 5.** `RUNNING_ON_GPU.md` gained `## F6 training runs`. Corrected
  Step 4 in the process: it still described the pre-Task-0 config
  (`--vec.num_policies=1 --vec.hist_policy_percent=0` on the command line)
  as the way to avoid the `pufferl.cu:1935` assert -- that override would
  now actively conflict with the committed `[selfplay] enabled = 1` (a
  *different* assert, `pufferl.cu:2992-2997`, fires instead). `./puffer
  train` needs no overrides now; if it does, that is a Task 0 regression.
- **F6 external review (`prfeedback.md`) found six must-fixes; all six are
  landed.** In order:
  - **M2.** `score0` was the last round's HP only -- `fice_start_round`
    resets both fighters to full HP every round, so rounds 1-2 of a
    `rounds=3` episode had no effect on reward, tripling `episode_length`
    for the same signal (measured: mean 2,893 -> 8,629 ticks between
    `rounds=1` and `rounds=3` at bot 0). Training now runs `[env] rounds =
    1` (rounds are independent, so this is the same distribution at 3x the
    reward density, not an approximation); evaluation stays at `rounds=3`
    but `score0` is now round wins with a cumulative-HP tie-break,
    accumulated at every `ROUND_END`/`GAME_END` before HP resets.
  - **M1.** Every checkpoint measurement had `n=1` reported as `n=500`:
    masked argmax against a deterministic engine and (7 of 8 rungs) a
    deterministic bot replays one match forever, so every interval was a
    zero-width point and `eval_match.py`'s `check_self` would have hard-
    failed on the first real milestone pair. `fice_policy_act` now takes a
    caller-seeded `unsigned int *rng` and samples from the masked softmax
    when the sidecar says `"sampling": "sample"` (matching what training
    itself does, `pufferl.cu`'s `sample_logits` -- resolves S2 for free);
    `"argmax"` stays deterministic for `bridge/watch.py`. Confirmed:
    `make eval-match-smoke`'s self-check went from `{low: 0.5, high: 0.5,
    n: 20}` (one match, reported 20 times) to a real interval with width.
  - **M3.** Nothing anywhere writes a checkpoint sidecar -- `pufferl.cu`
    emits `%016ld.bin` and nothing else -- so no real checkpoint could ever
    have loaded. `tools/run_manifest.py`'s `checkpoints_from_dir` now
    fabricates the sidecar itself from the same resolved config the
    manifest already records, and refuses (nonzero exit) rather than
    recording a path to a checkpoint that still can't load (S5).
  - **M4.** The gate this phase set for itself (Appendix A clause 2:
    non-overlapping, above rungs 5/6/7) is unsatisfiable once those rungs
    measure above 0.98 -- a score cannot clear 0.998 non-overlapping in
    [0,1]. Mine to respec, not implemented here; do not start Task 6
    against the current Appendix A.
  - **M5.** `engine/BOTS.md` v2's rungs-0-5 table was measured *before*
    `advance_rng`'s `mix32` finalizer (F5 review S10) landed and committed
    in the same commit as it, so it never reflected the RNG the fix
    actually shipped -- rung 1's mirror HP lead even flipped sign (+0.8 ->
    -6.7 at HEAD). Re-measured (`make eval`, same 498-500 episodes/rung,
    seeds 1/2/3, `ZEN` vs `ZEN` as before) and replaced; rungs 6-7 (already
    post-`mix32`) reproduced bit-for-bit and needed no change.
  - **M6.** `tools/eval.py`/`tools/eval_bridge.py` hardcoded `bots_md: 1`
    into every report, including for rungs 6/7 which don't exist in v1.
    `tools/run_manifest.py` already had the right function
    (`bots_md_version()`, parsing `BOTS.md`'s own `version:` line); the
    other two writers now use it too.
  A reference table whose provenance is one commit away from the code it
  describes is exactly what D6 exists to prevent -- the lesson from M5 is
  to re-measure after *every* change that touches the bot RNG or the
  ladder's scoring, not just once at introduction.

## F7

Part A (no GPU needed) of "the first real run," under a new number because
`PHASE6.md` Appendix A turned out to be unsatisfiable (`prfeedback.md` M4) --
`PHASE7.md` replaces it with Appendix A'. The headline finding, at the top of
`PHASE7.md` itself: every fixed-strategy rung on the whole ladder throws its
*cheapest* legal move (`STAND_A`, 5 damage on ZEN, `fice_issuable`'s
weakest-first order), so uniform random out-damages the entire ladder on
fewer, bigger hits -- the actual explanation for "random beats everything,"
confirmed rather than assumed since F5.

**Headline.** Three runs spanning 40× in budget produced no learning, and the
reason was visible in the config the whole time. `hp_shaping = 0` makes the
only reward terminal, and `gae_lambda = 0.90` gives a credit window of about
10 decisions against an episode of about 764. The five manifests, each on
`origin/run/<id>` as `eval/runs/<id>.json`, are `f7-smoke2`, `f7-shakedown`,
`f7-run`, `f7-abl-hp1` and `f7-abl-hp1-lam99`.

Box day, RTX 3060 Laptop / Xeon E5-2697A v4 / 32 vCPU. The last column is
`bot_eval_mean_perf` from the manifest, not the self-play dashboard `perf`
(that number sits at 0.5 by arithmetic and is not a result).

CPU/GPU action agreement is 0.9964, n=832 (3 of 832 decisions differ), one
seeded episode. The checkpoint is `run/f7-17b-hist0`
`0000000099614720.bin`. GPU actions were captured on an RTX 3060 and
replayed here through `CheckpointPolicy` forced to argmax
(`tools/agree.py check`). One episode clears the 99% bar. It is not a
distribution. The comparison is argmax against argmax: `FICE_AGREE` dumps
the argmax of the legal logits, and `CheckpointPolicy.force_argmax` ignores
a sidecar that says `"sampling": "sample"`. A figure at or above 99% is the
forward pass. It does not show that sampled rollouts agree, and it cannot.
Below 99%, `tools/agree.py` prints `stop the phase`.

| run | steps | wall | SPS | `entropy_in_range` | `episode_length` | `bot_eval_mean_perf` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `f7-smoke2` | 24.6M | 20.5s | 1.5M | 3.589 | 2976 | 0.7846 |
| `f7-shakedown` | 99.6M | 86s | 1.9M | 3.581 | 3051 | 0.7852 |
| `f7-run` | 999.8M | 858s | 1.5M | 3.573 | 3054 | 0.7808 |
| `f7-abl-hp1` | 99.6M | ~90s | 2.1M | 3.527 | 2469 | 0.8310 |
| `f7-abl-hp1-lam99` | 99.6M | ~90s | 2.1M | 3.410 | 1827 | 0.8917 |

**Box two (2026-09-27, `sweeps/f7-box2.json`)** trained seven arms on one
RTX 3060 instance, at one pin and on one budget. Each prediction was frozen
before its arm ran:
- `f7-17b-ctrl`;
- `f7-11-d14`, `d0`, `d8` and `d20`;
- `f7-17b-hist0` (`selfplay.enabled 0`);
- `f7-17b-run` (1B).

All seven are on `origin/run/<id>` and passed `sha256sum -c` here. The
100M arms trained in 1m 05s–1m 30s, and the 1B arm in 11m 36s (console
`Uptime`; see `PHASE7.md` Task 42). The box-two agreement figure above is
from `f7-17b-hist0`. Their ladder results, verdicts and gate transcripts
belong to `PHASE7.md` Task 43, which is in progress. Nothing here claims
a result for them yet.

### F7-001 · The committed config does not learn

`f7-smoke2`, `f7-shakedown` and `f7-run` are statistically indistinguishable
from uniform random on the CPU ladder (`rounds=1`, seat 0, n=200). The
intervals in the table are the raw ones printed with the reports. The
Holm-adjusted figure is the win-rate difference (checkpoint − random) at
the Holm step's alpha, family of 8 (these four rungs, both checkpoints).
The most significant raw p is 0.19, so the first step fails and every
test uses α = 0.05/8. All eight adjusted intervals cover 0.

| rung | uniform random | 24.6M | 99.6M |
| ---: | --- | --- | --- |
| 1 | 0.495 [0.426, 0.564] | 0.465 [0.397, 0.534] | 0.500 [0.431, 0.569] |
| 5 | 0.995 [0.972, 0.999] | 0.990 [0.964, 0.997] | 0.985 [0.957, 0.995] |
| 8 | 0.195 [0.146, 0.255] | 0.190 [0.142, 0.250] | 0.230 [0.177, 0.293] |
| 9 | 0.960 [0.923, 0.980] | 0.955 [0.917, 0.976] | 0.930 [0.886, 0.958] |

| rung | 24.6M − random, Holm | 99.6M − random, Holm |
| ---: | --- | --- |
| 1 | −0.030 [−0.163, +0.105] | +0.005 [−0.129, +0.139] |
| 5 | −0.005 [−0.049, +0.036] | −0.010 [−0.057, +0.032] |
| 8 | −0.005 [−0.113, +0.103] | +0.035 [−0.077, +0.146] |
| 9 | −0.005 [−0.069, +0.058] | −0.030 [−0.101, +0.037] |

Against rung 8 the margins are random −145.8 [−168.3, −123.4], 24.6M −140.5,
99.6M −137.9, half-widths about 22. Those two checkpoint margins are point
estimates, so they are not in the family of 8. At the Appendix A′ protocol the 1B
checkpoint passes clause 1 and fails clause 2 on all five qualifying rungs,
both seats. `entropy_in_range` moved 3.589 → 3.573 from 24.6M to 1B.
`attacks_into_block` sat at 0.003. A withdrawn claim (pooled rung 9, seat 0)
is in `PHASE7.md` Finding 1 and is not repeated here.

### F7-002 · Dense reward and a longer credit horizon fix it

Ablation A is `--env.hp_shaping=1.0`. Ablation B adds `--train.gae_lambda=0.99`.
Both 100M, about ninety seconds. B on the same CPU ladder as Finding 1:

| rung | uniform random | ablation B (100M) |
| ---: | --- | --- |
| 1 | 0.495 [0.426, 0.564] | 0.970 [0.936, 0.986] |
| 5 | 0.995 [0.972, 0.999] | 1.000 [0.981, 1.000] |
| 8 | 0.195 [0.146, 0.255] | 0.520 [0.451, 0.588] |
| 9 | 0.960 [0.923, 0.980] | 0.995 [0.972, 0.999] |

| rung | random `M(n)` | ablation B |
| ---: | --- | --- |
| 1 | −9.1 [−30.8, +12.5] | +246.1 [+231.6, +260.6] |
| 5 | +181.6 [+167.5, +195.6] | +367.8 [+359.4, +376.2] |
| 6 | +227.6 [+215.1, +240.2] | +334.5 [+329.1, +339.9] |
| 8 | −145.8 [−168.3, −123.4] | −0.3 [−24.6, +24.1] |
| 9 | +174.8 [+159.8, +189.8] | +313.8 [+300.0, +327.5] |

Holm-adjusted difference (ablation B − random), family of 9: the four
win-rate rows above and these five margins. W rung 9's raw difference
excludes 0 (+0.035 [+0.005, +0.072], p = 0.027) and the adjusted interval
does not (p_adj = 0.054).

| | Holm |
| --- | --- |
| W 1 | +0.475 [+0.373, +0.566] |
| W 5 | +0.005 [−0.020, +0.034] |
| W 8 | +0.325 [+0.212, +0.426] |
| W 9 | +0.035 [−0.001, +0.079] |
| M 1 | +255.2 [+218.6, +291.8] |
| M 5 | +186.2 [+162.9, +209.6] |
| M 6 | +106.9 [+88.0, +120.6] |
| M 8 | +145.6 [+103.2, +188.0] |
| M 9 | +138.9 [+111.4, +166.5] |

`fireballs_per_round` 9.8 → 4.6 and `episode_length` 3028 → 1864.
`attacks_into_block` stayed at 0.002. The `mean_distance` pair 185 → 147
predates Task 21 and is not a distance claim. This comparison is `rounds=1`,
seat 0, n=200, and `tools/gate.py` refuses it against the `rounds=3` baseline.
Task 14 is the verdict.

### F7-003 · The two env wrappers disagree about rung 8

| policy | `env_eval.c` | PufferLib wrapper (box ladder) |
| --- | --- | --- |
| uniform-random-equivalent (×4) | 0.195 [0.146, 0.255] | 0.0000 (n = 527–563) |
| ablation B | 0.520 [0.451, 0.588] | 0.2433 (n = 500+) |

They agree on rungs 0, 1, 5, 6, 7 and 9. The box column is a point estimate
from `puffer_ladder`. `compare.py` refuses that harness against a Wilson
interval, so this table is not a Holm family. Task 13: the drivers agree when both
finish the episode. The box column is the ladder stopping at the first 500
games. Against rung 8 those short games are the losses. No arm was run; the
number was read off the box ladder.

### F7-004 · Arm B loses 411 HP when you swap its seat

| rung / seat | arm B margin | random `M` | arm B win |
| --- | ---: | ---: | ---: |
| 3 seat 0 | 1061.7 | 794.3 | 1.000 |
| 3 seat 1 | 651.1 | 788.2 | 1.000 |
| 7 seat 0 | 1145.5 | 1001.4 | 1.000 |
| 7 seat 1 | 867.8 | 968.0 | 0.998 |

The swap costs arm B 411 HP at rung 3 and uniform random 6 HP. Seat 0 minus
seat 1, from the reports behind the point estimates, family of 2: rung 3
+410.6 [+386.9, +434.4], Holm [+383.5, +437.8]; rung 7 +277.6 [+255.8, +299.5],
and that second step uses α = 0.05 so the Holm interval is the raw one.
Random's 6 HP is a point estimate in this table and is not a second family.
At seat 1 it
lands 39% fewer attacks per frame over episodes 15% longer, and wins anyway.
The cause is not known. Finding 6 says the 122px follows the player index, so
a mirror of observation and action does not remove it. Spawn geometry is
falsified. The magnitude is the open question, and it is Task 17b's experiment.

**Task 43.** `f7-17b-hist0` against `f7-17b-ctrl`, M(3), both seats, one Holm
family of 180 (every allowed metric, rungs 0–9, both seats). Seat 0 rose
+124.8 [+103.5, +146.1], Holm [+86.9, +162.7], better. Seat 1 moved −17.6
[−43.9, +8.8], Holm [−62.0, +26.8], indistinguishable. The prediction holds
only if both seats increase. It failed. Removing the frozen historical
opponent raised the seat that was already ahead and left the seat that was
behind where it was, so this ablation did not measure a cause of the 411 HP
gap. `hist0` trained with `selfplay.enabled=0` (Task 41): the on-box ladder
and the pool eval were off. They do not touch the gradient. Verdict:
`eval/research/f7-17b-hist0/verdict.json`.

### F7-005 · Three counters measured the sprite origin

`time_cornered`, `mean_distance` and `entropy_in_range` read `f[i].x`, the
left edge of the 400px graphic, not the hit box. For ZEN the right-wall test
`x > 860` is unreachable: `x` tops out at 800 facing front and 680 facing
back. Seat 0's old `time_cornered` matched the left-band occupancy fraction
(0.239 calculated, 0.236 / 0.242 measured). Task 21 moved those three counters
to the hit-box centre. What survives of the seat gap is 0.23 on rung 3 and
0.16 on rung 7. Those two figures are point estimates, with no interval in
this claim, so they are not a Holm family. `W` and `M` do not use the counter, so no gate verdict moves.
Any number from before that fix is not a distance or a cornering claim.

### F7-006 · The game is not left-right symmetric

`mean_distance` for uniform random, hit-box centre, `engine/BOTS.md` version 4.
Rung 1 is its own mirror. Rungs 5, 7 and 9 are not independent witnesses: those
bots test sprite-origin `|dx|` against hit-box reach.

| rung | seat 0 | seat 1 |
| --- | ---: | ---: |
| 1 `RANDOM` | 256.3 [253.3, 259.2] | 255.9 [252.8, 259.0] |
| 3 `BLOCK` | 319.3 [314.8, 323.9] | 197.7 [193.5, 201.9] |
| 5 `FIREBALL` | 388.7 [384.6, 392.8] | 349.4 [344.2, 354.5] |
| 7 `ZONE` | 232.1 [229.7, 234.5] | 177.3 [174.6, 179.9] |
| 9 `ZONE_HARD` | 256.0 [253.3, 258.6] | 206.3 [203.1, 209.6] |

Seat 0 minus seat 1, Welch on the Task 21 reports, family of 5. Rung 1's
Holm step is α = 0.05, so its adjusted interval is the raw one.

| rung | raw | Holm |
| --- | --- | --- |
| 1 | +0.4 [−3.9, +4.6] | +0.4 [−3.9, +4.6] |
| 3 | +121.6 [+115.4, +127.8] | +121.6 [+113.5, +129.7] |
| 5 | +39.3 [+32.8, +45.9] | +39.3 [+31.8, +46.9] |
| 7 | +54.8 [+51.2, +58.4] | +54.8 [+50.3, +59.4] |
| 9 | +49.6 [+45.4, +53.9] | +49.6 [+44.5, +54.8] |

Rung 3 differs by 122px. Neither agent there can observe position. Task 23
mirrored the spawn and the gap stayed with the player index: of the 122px, the
side component is −0.0 [−4.3, 4.3] and the index component is 121.6 [117.4, 125.9].
Rung 7's components are side 0.7 [−1.9, 3.3] and index 54.1 [51.5, 56.7].
Those four published intervals, widened at the Holm alpha with
`compare.py`'s normal quantile (family of 4; the half-width divided by
1.96 is the SE), are side −0.0 [−4.9, +4.9] and index +121.6 [+116.2, +127.0]
at rung 3, side +0.7 [−2.3, +3.7] and index +54.1 [+50.9, +57.3] at rung 7.
Both index intervals still exclude 0. Both side intervals cover 0. This is
not the Welch row above: that row is the two committed-spawn seats alone,
and its rung-3 interval is wider. The prediction stamp is later than those
reports (Task 24); the measurement stands, the claim that it was written
first does not.

- **Task 18.** `tools/compare.py` reads reports and does not run the environment. An arm with a manifest and no `eval/research/<id>/verdict.json` is unfinished: `python3 tools/compare.py --unfinished`.

- **Task 19.** Before proposing an arm, read `eval/research/` and this file. The `rationale` says which prior arms the new one builds on and which it rules out. A proposal is `hypothesis`, `predicts` (`{metric, rung, direction, vs}`), and `parent` (a `F7-NNN` or a run id), frozen in its own file before the arm runs. The prediction holds when every measured seat at that rung agrees; `vs` has to be the comparison that was run (`baseline` for `--vs-baseline`). `proposer` names who wrote it. The five box-day runs were not pre-registered: their records are `retroactive: true`, parents `F7-001` (smoke, shakedown, the 1B run) and `F7-002` (both ablations). `F7-003` has no arm. An arm is its override set plus the committed `fice.ini`: the driver copies the arm's overrides into the proposal and refuses a different copy, the same flags on a different ini are not a duplicate, and an unreadable ini is treated as the same so the duplicate is refused. The check does not catch a repeated idea. The sweep-file template is `sweeps/TEMPLATE.json`.

- **Task 0.** `tools/eval.py`/`engine/tests/env_eval.c` gain `--seat {0,1}`:
  the policy under test can now play either physical game index, with the
  fixed bot always on the other one. Restructured `env_eval.c`'s ladder mode
  to always wire both agent slots (`num_agents` is always 2 internally now,
  unified with milestone-vs-milestone mode) and dispatch the ladder's fixed
  bot directly via `fice_bot_act`, rather than through `env/ocean/fice/
  fice.h`'s own internal bot branch -- unreachable once every player index
  counts as an agent, so no change to the frozen env header was needed at
  all. `win_rate`/`hp_differential`/`perf` are corrected for seat (verified:
  `--seat 0` reproduces every committed number bit-for-bit); the five other
  Task 3 behavioural metrics stayed hardcoded to game index 0 and were *not*
  corrected -- documented, not fixed, per the task's own permitted fallback.
  Task 20, below, is that fix; the seat-1 cells already printed in
  `engine/BOTS.md` are the pre-fix ones and were not rewritten. **Found and corrected a real error in my own phase-doc
  text while implementing this**: `PHASE7.md`'s worked example predicted the
  two seats' win rates would sum to 1.0, reasoning from *uncorrected* raw
  score0 -- directly contradicting the same task's first sentence ("the
  reported metrics are the policy's, whichever seat it is in"). Once actually
  corrected for seat, the two seats measure the same quantity twice, not
  complements (measured: 0.994 vs 0.992 against rung 6) -- confirming no
  seat-bias bug exists, which is the more valuable result. `check_seat_symmetry`
  asserts overlap, not sum-to-1; `PHASE7.md` corrected in place with the
  reasoning, same culture as `PHASE6.md` Task 0's correction.
- **Task 1.** `FICE_BOT_STRIKE` (8) and `FICE_BOT_ZONE_HARD` (9):
  rungs 6/7's exact logic with `best_legal_strike` (highest
  `attack_hit_damage`, throws included) in place of `lowest_legal_strike`.
  Rungs 2/4/6/7 untouched (D2 -- three committed run manifests are stated
  against them). No ordering predicted before measuring (`BOTS.md`'s own D5
  lesson). **Rung 8 is the first rung on this entire ladder that beats
  uniform random** -- 78-82% of the time, both seats, from rung 6's identical
  punish-window logic with only the move-selection changed. Rung 9 does not
  (93-97% random win rate) despite the identical substitution: ZEN's own
  `Motion.csv` shows the two highest-damage moves have 2.5x-4x `STAND_A`'s
  startup and (for the 120-damage super) a fifth of its reach -- too slow and
  short to convert rung 9's narrow punish window reliably (measured: 0.6
  landed attacks/round). "Highest damage" and "usable" are different
  questions; not patched with a startup heuristic, per the phase doc's
  explicit instruction not to. `engine/BOTS.md` at version 3.
- **Task 2.** `hp_differential` is now the whole episode's margin (every
  round summed, `env->hp_diff_sum`/`last_hp_diff_sum`), not the final round's
  alone -- `hp_differential_final` keeps the old number. `PHASE6.md` M2
  already fixed which one decides `score0`; this was the same fix for the
  *reported* margin, which had kept quoting only the last round's HP as if it
  summarised the match. Same fix ported to `tools/eval_bridge.py` (round-by-
  round accumulation in `round_end`, not just the last round read in
  `game_end`). Re-measured `BOTS.md`'s whole table -- all ten rungs, both
  seats, the third re-measurement of this table in two phases, for the third
  reason (re-measure after every change that touches the bot RNG or the
  ladder's scoring).
- **Task 3.** `tools/gate.py`: Appendix A' as a program, not prose. Reads
  `eval/baseline.json` (`W(n)`/`M(n)`/`R_zoning`, frozen) and a candidate's
  own reports; prints each clause as pass/fail/**refuse** -- a missing rung,
  a mismatched `bots_md`, a report at different `rounds`/`round_frames`/
  `delay`, or an episode count below the baseline's is a refusal, never
  silently scored as a failure (D1's rule, restated: collapsing "cannot
  answer" into "failed" would make a missing report look like evidence of a
  bad policy). Clause 2's qualifying-rung set is computed from
  `eval/baseline.json`, not hardcoded -- Task 2's `hp_diff` -> `hp_diff_sum`
  rename moved the ladder's own margin ceiling enough that the qualifying set
  is now rungs 1, 5, 6, 8 and 9 (five, not the two `PHASE7.md`'s own
  Appendix A' text estimated before Task 2 landed -- Appendix A' explicitly
  anticipated this: "computed by `tools/gate.py` ..., not written here,
  because Tasks 1 and 2 will move every number it depends on"). Self-test
  (`make gate`): `eval/baseline.json` scored against itself passes clause 1
  (noise is not worse than itself) and fails clause 2 (noise is not better
  than itself) -- both asserted. Verified the full CLI path too, against a
  fixed bot (`--policy bot:9`) standing in for a real checkpoint: correctly
  refuses with a partial report set, and correctly fails both clauses with a
  complete one, since a single fixed strategy is not "better than noise" in
  the way Appendix A' asks for.
- **Task 4.** `tools/eval_bridge.py`'s `TrackingAgent` now checkpoints every
  completed game to a JSONL file, flushed immediately, and `run_baseline`
  merges whatever's on disk with whatever `agent.results` collected before an
  exception instead of propagating and losing the whole batch -- a 200-game,
  multi-hour run against a real Java MCTS agent is one process, and a hang or
  a kill used to lose everything `asyncio.run(play(...))` hadn't returned
  yet. Also resumable across invocations: a rerun against the same
  `--checkpoint-dir` only asks for `games - already_recorded` more. Verified
  both directions with a 3-game run followed by a `--games 5` rerun; also
  used for real when the VM needed `make gate` run mid-batch -- killed the
  in-flight run, ran the gate, relaunched against the same checkpoint
  directory, and it correctly resumed from game 10 rather than restarting.
  **`R_zoning` measured at n = 200** (seed 1, `ZEN` vs `ZEN`,
  `round_frames = 3600`): uniform random scores **0.455 [0.387, 0.524]**
  against `MctsAiZoning`, HP margin -111.3 [-140.1, -82.5] (per-episode sum)
  / -17.5 [-36.0, 1.0] (final round only). The old F5 number, `FINDINGS.md`
  §F5 Task 5's 0.400 [0.168, 0.687] at n = 10, was not wrong, just too wide
  to gate on -- D4's whole point, demonstrated: the interval width alone
  dropped by more than half, and the point estimate moved from "loses" to
  "statistically indistinguishable from an even match," which n = 10 could
  never have told apart from noise. `eval/baseline.json` now carries
  `R_zoning`; `tools/gate.py`'s clause 4 goes from refuse to recorded.
  `MctsAi23i` at n = 200 (the "if wall-clock allows" secondary check) ran
  alongside it and landed the same lesson a second time: win rate **0.775
  [0.712, 0.827]**, HP margin +244.1 [219.1, 269.2] (per-episode sum) /
  +87.5 [72.7, 102.4] (final round only) -- not the `1.000 [0.722, 1.000]`
  `FINDINGS.md` §F5 Task 5 recorded at n = 10 (`PHASE7.md` D4's "random
  beats it 1.000" repeats that small-n number). `MctsAi23i` is still not an
  external anchor (D4) -- it stays the consistency check -- but "beats it
  1.000" was never a real property of the matchup, only of measuring it ten
  times.
- **Task 5.** `FICE_DELAY` was doing double duty: the engine-faithful
  default/lookback (`fice_delayed_view`, 14, AIController's real delay) and
  the delay-ring's capacity. A configured delay above 14 silently wrapped
  into ring slots the ring had never retained; `env_measure.c` clamped it
  back down to 14 without saying so, which is how this stayed invisible.
  `FICE_DELAY_MAX = 20` is now the ring's own capacity
  (`delay_ring[FICE_DELAY_MAX + 1]`, written every tick via
  `% (FICE_DELAY_MAX + 1)`); `fice_delayed_view` keeps its fixed 14-frame
  lookback, only its ring-read modulus grew to match. Found a real
  consequence while verifying: `env_smoke.c`'s determinism check zeroed only
  the first `FICE_DELAY + 1` ring slots' `data` pointers before a byte-exact
  memcmp, but the ring's *entire* capacity is written every tick regardless
  of the configured delay -- extended to `FICE_DELAY_MAX` or ASan would have
  started failing the first time anyone used a delay above 14.
  `engine/OBS_SPEC.md` documents both constants and that the observation
  layout itself is unaffected.
- **Task 20.** The five behavioural counters (`entropy_in_range`,
  `attacks_into_block`, `fireballs_per_round`, `time_cornered`,
  `attacks_landed_per_round`) follow `policy_seat`, the same field Task 13
  added for the wrapper differential. `env_eval.c` sets it from `--seat`.
  At `--seat 1` against rung 3 (`BLOCK`, which never attacks) a random
  policy now reads `attacks_landed_per_round = 10.57` while winning 20/20;
  before the fix that cell read `0.00` -- the opponent's count, on a policy
  that was winning every episode. `mean_distance` and `episode_length` were
  already symmetric and were not touched. **W and M are unchanged to the
  last digit:** the same 20 episodes × rungs 0–9 × both seats, seed 1,
  hash the same `outcome`/`perf`/`hp_diff`/`hp_diff_sum` lines as the
  pre-change binary (`check_seat_telemetry` in `make eval-smoke`).
  Re-running the frozen baseline's own seeds (1/2/3, 166 episodes, both
  seats) reproduces every pooled `W`/`M` block in `eval/baseline.json`,
  including the interval endpoints. Schema 2 adds `W_by_seat` and
  `M_by_seat` (n = 498) beside those pooled blocks, which were not edited.
  `tools/gate.py` compares each seat to its own block. The qualifying set
  stays rungs 1, 5, 6, 8, 9; both seats fall on the same side of the 60%
  ceiling. **Biased, and left in place:** `engine/BOTS.md`'s seat-1
  `attacks_landed_per_round` column (both the ten-rung table and the rungs
  8–9 table) is the opponent's count, which the annotations already said.
  The other four counters were omitted from those tables for the same
  bias; they are not in any committed report. Finding 2's signature
  (`mean_distance` 185 → 147, `fireballs_per_round` 9.8 → 4.6) was measured
  at seat 0. That `mean_distance` pair predates Task 21 (sprite origin, not
  the hit-box centre) and is not a distance claim. Task 14's quoted ladder is W and M only, which
  were already the policy's.
- **Task 14.** Appendix A' against both finals. Budgets, so they are not one experiment: `f7-abl-hp1-lam99` is `total_timesteps = 100_000_000`, `hp_shaping = 1.0`, `gae_lambda = 0.99`, checkpoint `0000000099614720.bin`. `f7-run` is `total_timesteps = 1_000_000_000`, `hp_shaping = 0`, `gae_lambda = 0.90`, checkpoint `0000000999817216.bin`. Ladder is rungs 0–9, both seats, 498 episodes, `rounds = 3`, compared per seat to schema 2's `W_by_seat`/`M_by_seat`. Match is 500 episodes each seat order against `f7-abl-hp1`'s final. The jar holds one match at a time, about a minute a game, so `MctsAiZoning` and `MctsAi23i` are n = 40 rather than the baseline's 200; the intervals say so. `tools/gate.py` stdout, refusals included:

`f7-abl-hp1-lam99` (100M):

```
clause 1 (tripwire): FAIL
  {'bot': 3, 'seat': 1, 'candidate_win': {'high': 0.9999999999999998, 'low': 0.9923449949147299, 'n': 498, 'value': 1.0}, 'baseline_win': {'high': 0.9999999999999998, 'low': 0.9923449949147299, 'n': 498, 'value': 1.0}, 'candidate_margin': {'high': 669.9300539121102, 'low': 632.234604722428, 'mean': 651.0823293172691, 'n': 498}, 'baseline_margin': {'high': 804.2343558917864, 'low': 772.1873308552015, 'mean': 788.210843373494, 'n': 498}}
  {'bot': 7, 'seat': 1, 'candidate_win': {'high': 0.9996454541563378, 'low': 0.9887142194936743, 'n': 498, 'value': 0.9979919678714859}, 'baseline_win': {'high': 0.9999999999999998, 'low': 0.9923449949147299, 'n': 498, 'value': 1.0}, 'candidate_margin': {'high': 886.2348223156318, 'low': 849.4238122225208, 'mean': 867.8293172690763, 'n': 498}, 'baseline_margin': {'high': 981.7946807014955, 'low': 954.2896566479021, 'mean': 968.0421686746988, 'n': 498}}
clause 2 (discrimination): PASS
  {'bot': 1, 'seat': 0, 'candidate_margin': {'high': 784.2023735079671, 'low': 754.2032489819927, 'mean': 769.2028112449799, 'n': 498}, 'baseline_margin': {'high': 20.05721586694164, 'low': -28.812235947262927, 'mean': -4.377510040160643, 'n': 498}}
  {'bot': 1, 'seat': 1, 'candidate_margin': {'high': 773.4225830899239, 'low': 742.432838596823, 'mean': 757.9277108433735, 'n': 498}, 'baseline_margin': {'high': -7.046647702998435, 'low': -55.88106314037506, 'mean': -31.46385542168675, 'n': 498}}
  {'bot': 5, 'seat': 0, 'candidate_margin': {'high': 1117.2855041355288, 'low': 1099.5940139367603, 'mean': 1108.4397590361446, 'n': 498}, 'baseline_margin': {'high': 568.7505637248753, 'low': 538.6269463152853, 'mean': 553.6887550200803, 'n': 498}}
  {'bot': 5, 'seat': 1, 'candidate_margin': {'high': 983.0737738344924, 'low': 949.8338566875959, 'mean': 966.4538152610442, 'n': 498}, 'baseline_margin': {'high': 547.735619735958, 'low': 515.6700027540018, 'mean': 531.7028112449799, 'n': 498}}
  {'bot': 6, 'seat': 0, 'candidate_margin': {'high': 999.8518211965986, 'low': 986.9393434620358, 'mean': 993.3955823293172, 'n': 498}, 'baseline_margin': {'high': 694.5251570897226, 'low': 664.4065698179079, 'mean': 679.4658634538152, 'n': 498}}
  {'bot': 6, 'seat': 1, 'candidate_margin': {'high': 973.9780167896733, 'low': 952.6966820055075, 'mean': 963.3373493975904, 'n': 498}, 'baseline_margin': {'high': 687.9933637692699, 'low': 658.7937848251075, 'mean': 673.3935742971887, 'n': 498}}
  {'bot': 8, 'seat': 0, 'candidate_margin': {'high': -4.788285275721602, 'low': -58.44464645118603, 'mean': -31.616465863453815, 'n': 498}, 'baseline_margin': {'high': -424.8891051700366, 'low': -473.34784262112805, 'mean': -449.1184738955823, 'n': 498}}
  {'bot': 8, 'seat': 1, 'candidate_margin': {'high': 43.60212264868918, 'low': -11.365174857524522, 'mean': 16.11847389558233, 'n': 498}, 'baseline_margin': {'high': -409.0987368760914, 'low': -456.02576111587655, 'mean': -432.56224899598396, 'n': 498}}
  {'bot': 9, 'seat': 0, 'candidate_margin': {'high': 947.6454475730761, 'low': 916.0533476076469, 'mean': 931.8493975903615, 'n': 498}, 'baseline_margin': {'high': 563.6889926062443, 'low': 526.6925334981734, 'mean': 545.1907630522088, 'n': 498}}
  {'bot': 9, 'seat': 1, 'candidate_margin': {'high': 854.4630667538411, 'low': 818.3682585473637, 'mean': 836.4156626506024, 'n': 498}, 'baseline_margin': {'high': 656.8206983226527, 'low': 620.6652454524477, 'mean': 638.7429718875502, 'n': 498}}
  qualifying rungs: [1, 5, 6, 8, 9]
clause 3 (progression): PASS
  {'high': 0.9987301839742613, 'low': 0.9812698160257387, 'mean': 0.99, 'n': 500}
  {'high': 0.9864749791448031, 'low': 0.9575250208551969, 'mean': 0.972, 'n': 500}
clause 4 (external anchor): RECORDED
  candidate: {'high': 0.9741644432281419, 'low': 0.8013546984090248, 'n': 40, 'value': 0.925}  baseline: {'high': 0.5242151496303886, 'low': 0.38748099090226035, 'n': 200, 'value': 0.455}  cleared: True
clause 5 (exploitability): REFUSE
  recorded by hand in FINDINGS.md per D6's qualifier, not computed here
clause 6 (five watched matches): REFUSE
  recorded by hand in FINDINGS.md (five paragraphs), not computed here

F7 passes when clauses 1-3 hold: NOT YET
```

`f7-run` (1B):

```
clause 1 (tripwire): PASS
clause 2 (discrimination): FAIL
  {'bot': 1, 'seat': 0, 'candidate_margin': {'high': 10.103507414447842, 'low': -40.03523432207837, 'mean': -14.965863453815262, 'n': 498}, 'baseline_margin': {'high': 20.05721586694164, 'low': -28.812235947262927, 'mean': -4.377510040160643, 'n': 498}}
  {'bot': 1, 'seat': 1, 'candidate_margin': {'high': 30.514497355185323, 'low': -18.715300568036728, 'mean': 5.899598393574297, 'n': 498}, 'baseline_margin': {'high': -7.046647702998435, 'low': -55.88106314037506, 'mean': -31.46385542168675, 'n': 498}}
  {'bot': 5, 'seat': 0, 'candidate_margin': {'high': 551.3280093726107, 'low': 519.6117496635338, 'mean': 535.4698795180723, 'n': 498}, 'baseline_margin': {'high': 568.7505637248753, 'low': 538.6269463152853, 'mean': 553.6887550200803, 'n': 498}}
  {'bot': 5, 'seat': 1, 'candidate_margin': {'high': 562.2892407374527, 'low': 529.9195946039129, 'mean': 546.1044176706828, 'n': 498}, 'baseline_margin': {'high': 547.735619735958, 'low': 515.6700027540018, 'mean': 531.7028112449799, 'n': 498}}
  {'bot': 6, 'seat': 0, 'candidate_margin': {'high': 699.6438446293354, 'low': 672.6131834831143, 'mean': 686.1285140562248, 'n': 498}, 'baseline_margin': {'high': 694.5251570897226, 'low': 664.4065698179079, 'mean': 679.4658634538152, 'n': 498}}
  {'bot': 6, 'seat': 1, 'candidate_margin': {'high': 697.2392758911205, 'low': 668.7406437875943, 'mean': 682.9899598393574, 'n': 498}, 'baseline_margin': {'high': 687.9933637692699, 'low': 658.7937848251075, 'mean': 673.3935742971887, 'n': 498}}
  {'bot': 8, 'seat': 0, 'candidate_margin': {'high': -400.82468668225465, 'low': -450.58093580770515, 'mean': -425.7028112449799, 'n': 498}, 'baseline_margin': {'high': -424.8891051700366, 'low': -473.34784262112805, 'mean': -449.1184738955823, 'n': 498}}
  {'bot': 8, 'seat': 1, 'candidate_margin': {'high': -413.56890308182335, 'low': -462.3306953117509, 'mean': -437.9497991967871, 'n': 498}, 'baseline_margin': {'high': -409.0987368760914, 'low': -456.02576111587655, 'mean': -432.56224899598396, 'n': 498}}
  {'bot': 9, 'seat': 0, 'candidate_margin': {'high': 552.1080532723015, 'low': 516.6991756433611, 'mean': 534.4036144578313, 'n': 498}, 'baseline_margin': {'high': 563.6889926062443, 'low': 526.6925334981734, 'mean': 545.1907630522088, 'n': 498}}
  {'bot': 9, 'seat': 1, 'candidate_margin': {'high': 656.1024126573108, 'low': 618.1907600334522, 'mean': 637.1465863453815, 'n': 498}, 'baseline_margin': {'high': 656.8206983226527, 'low': 620.6652454524477, 'mean': 638.7429718875502, 'n': 498}}
  qualifying rungs: [1, 5, 6, 8, 9]
clause 3 (progression): FAIL
  {'high': 0.21585463566355165, 'low': 0.14814536433644834, 'mean': 0.182, 'n': 500}
  {'high': 0.2051119829976411, 'low': 0.13888801700235898, 'mean': 0.17200000000000004, 'n': 500}
clause 4 (external anchor): RECORDED
  candidate: {'high': 0.454303106543204, 'low': 0.18074670915695296, 'n': 40, 'value': 0.3}  baseline: {'high': 0.5242151496303886, 'low': 0.38748099090226035, 'n': 200, 'value': 0.455}  cleared: False
clause 5 (exploitability): REFUSE
  recorded by hand in FINDINGS.md per D6's qualifier, not computed here
clause 6 (five watched matches): REFUSE
  recorded by hand in FINDINGS.md (five paragraphs), not computed here

F7 passes when clauses 1-3 hold: NOT YET
```

Neither passes clauses 1–3. Arm B fails only the tripwire, on rung 3 seat 1 and rung 7 seat 1, while winning those cells; clause 2 and clause 3 pass, and clause 4 is recorded cleared (0.925 [0.801, 0.974] against `R_zoning` 0.455 [0.387, 0.524]). `f7-run` passes the tripwire and fails discrimination and progression (0.182 / 0.172 against ablation A). Its clause 4 is recorded and not cleared (0.300 [0.181, 0.454]). `MctsAi23i`, the consistency check, not the anchor: arm B 0.975 [0.871, 0.996], HP +568 [518, 618]; `f7-run` 0.675 [0.520, 0.799], HP +252 [185, 319]; both n = 40. Re-running arm B's two failing cells after Task 20 leaves W and M identical. **Withdrawn (Task 14b):** the clause that followed — the policy, in seat 1, cornered ~0.70–0.80 of frames (seat 0 is 0.24) while still landing hits and almost never blocking — is not a behavioural fact. Finding 5 shows `time_cornered` was measuring sprite origin, so those numbers are not evidence. What the re-run actually measured, and what stands: at seat 1 arm B lands **39% fewer attacks per frame** over episodes **15% longer**, wins anyway, and **the cause is not yet known** (`F7-004`). Reports: `eval/reports/20260925T045643Z-bridge-checkpoint-vs-MctsAiZoning.json`, `20260925T061532Z-bridge-checkpoint-vs-MctsAiZoning.json`, `20260925T063627Z-bridge-checkpoint-vs-MctsAi23i.json`, `20260925T052023Z-bridge-checkpoint-vs-MctsAi23i.json`, plus the ladder and match files named in `PHASE7.md`.
- **Task 14b.** The cornering sentence at the end of Task 14 is withdrawn in place. `time_cornered` there was sprite origin (Finding 5). What stands is `F7-004`: at seat 1 arm B lands 39% fewer attacks per frame over episodes 15% longer, wins anyway, and the cause is not yet known. The `mean_distance` pair in Task 20 (185 → 147) and the Task 5 bridge table's `mean_distance` / `time_cornered` figures predate Task 21.
- **Task 21.** `time_cornered`, `mean_distance` and `entropy_in_range` use the hit-box centre. `centre_x()` in `fice_obs.c` stays where it is; the counters use `fice_body_centre_x` because `centre_x()` is static and takes a `FiceProtoFighter`. `corner_both_walls` drives ZEN into each wall, both seats, and requires `cornered_frames` to increment at both; the right-wall sprite origin still fails the old predicate. `check_seat_telemetry` still hashes `acc1a32d66c4b42985dc6eae9bdd736458a152a95bfa2e6bc3675e4d89639ac3`. `engine/BOTS.md` is version 4 for those three columns only (498 episodes, seeds 1/2/3, both seats, random). `eval/baseline.json` was not edited. Arm B at rungs 3 and 7, both seats, same n: W and M match Task 14, including 651.082329. Hit-box `time_cornered` is 0.553 / 0.778 on rung 3 and 0.607 / 0.763 on rung 7 (seat 0 / seat 1). Finding 5's residual was 0.37 → 0.80. The seat gap that survives is **0.23** on rung 3 and **0.16** on rung 7. `F7-004` inherits 0.23. Reports: `eval/reports/20260925T073425Z-task21-armb-s0-bot3.json`, `20260925T074508Z-task21-armb-s0-bot7.json`, `20260925T075957Z-task21-armb-s1-bot3.json`, `20260925T081343Z-task21-armb-s1-bot7.json`.
- **Task 22.** `eval/baseline.json` `bots_md` is 4, matching `engine/BOTS.md`. The `notes` line says version 4 re-measured only `entropy_in_range`, `mean_distance` and `time_cornered`; `W`, `M`, `W_by_seat` and `M_by_seat` were not touched. `run_self_test` compares `bots_md_version()` with `baseline["bots_md"]` and names both. Hand-editing `version:` to 5 made `make gate-self-test` exit 1 with `BOTS.md version 5 != eval/baseline.json bots_md 4`. Reverted to 4. `make gate` is green.
- **Task 23, prediction, 2026-09-25T09:05Z, ~~written before the measurement~~.** The reports are stamped 2026-09-25T09:02:09Z (`20260925T090209Z-task23-mirror-s0-bot3.json`) through 2026-09-25T09:02:35Z (`20260925T090235Z-task23-mirror-s1-bot7.json`); this entry is stamped 2026-09-25T09:05Z. The ordering could not be established. Not repaired (Task 24). Finding 6's asymmetric sites are all ordered by player index (P1 acts before P2, P1 decides facing from a stale P2, overlap and knockback tie-breaks read index 0). Spawn centres are already mirrors, and that candidate is falsified. **Predicted outcome: index.** Mirroring the spawn (index 0 on the right, index 1 on the left) leaves rung 3's `mean_distance` gap with the index: seat 0 stays the long distance and seat 1 the short one. The gap does not swap seats.
  - **Index** (predicted): no reflection removes it. Self-play seat bias stays the leading explanation for arm B's magnitude. Task 17b's arms (`hist_policy_percent = 0` against unchanged) are the experiment to run.
  - **Side:** the gap swaps with the spawn. A mirror augmentation of observation and action could remove it, and is worth trying before a box day. 17b is not the first move.
  - **Both:** the gap moves and does not fully swap. The two interact. Neither remedy alone is enough, and 17b still runs because the index order remains.
- **Task 23, result.** ~~Measured after the prediction above.~~ Mirrored spawn, uniform random, rungs 3 and 7, both seats, 498 episodes, seeds 1/2/3. `mean_distance` with the spawn mirrored: rung 3 seat 0 **320.5 [316.3, 324.7]**, seat 1 **198.8 [194.6, 203.1]**; rung 7 seat 0 **231.4 [228.9, 233.9]**, seat 1 **178.0 [175.2, 180.8]**. The committed-spawn column is `engine/BOTS.md` version 4 (319.3 / 197.7 and 232.1 / 177.3). **Index.** Of rung 3's 122px, the side component is −0.0 [−4.3, 4.3] and the index component is 121.6 [117.4, 125.9]. Rung 7: side 0.7 [−1.9, 3.3], index 54.1 [51.5, 56.7]. The prediction holds. A reflection does not remove the asymmetry, so Task 17b's `hist_policy_percent = 0` arm is the experiment. `fice_start_round` is unchanged. `make diff` is 30 fixtures, 0 divergences. Reports: `eval/reports/20260925T090209Z-task23-mirror-s0-bot3.json`, `20260925T090217Z-task23-mirror-s0-bot7.json`, `20260925T090227Z-task23-mirror-s1-bot3.json`, `20260925T090235Z-task23-mirror-s1-bot7.json`.

- **Task 43.** Nine ladders, each at the baseline's own settings: delay 14, rounds 3, round_frames 3600, action_repeat 4, 500 episodes, seeds 1, 2, 3, rungs 0–9, both seats. That is the delay the real game runs at. The ablation asks which training delay is best at that delay. Reports are `eval/reports/f7/<id>/`, 20 cells each, n = 498. `f7-17b-ctrl` and `f7-run` are re-measured here; the Task 14 transcripts stay the record of those older reports.

  **F7-004.** See the finding. `f7-17b-hist0` vs `f7-17b-ctrl`, M(3): seat 0 +124.8, Holm [+86.9, +162.7], better; seat 1 −17.6, Holm [−62.0, +26.8], indistinguishable. The prediction failed. `hist0` also trained with the on-box ladder and the pool eval off (Task 41). They do not touch the gradient.

  **Task 11, the delay ablation.** Every ladder was run at delay 14, the delay the real game runs at. The question is which training delay is best at that delay. Rows are the training delay. Columns are M on the qualifying rungs (1, 5, 6, 8, 9) for each seat, and `attacks_into_block` on rung 8. The level is the report's own interval. The difference is that arm minus `f7-11-d14`, and the Holm interval is the same comparison inside a family of 180 (9 metrics × 10 rungs × 2 seats). The two delay-14 rows are each minus the other. Every one of these five arms trained 100_000_000 steps on one instance (Xeon E5-2696 v3, RTX 3060), pin `7ed49587`, the same budget, `[base] seed = 73`. `f7-11-d14` and `f7-17b-ctrl` wrote the same checkpoint, `0c56a7dc6adf939b8ec163fe277a024cb22a7f9a32b0e9fd2eead93b7c200ab8`, because both ran that seed on that pin with the same config and training is deterministic. That is a determinism check. The seed-to-seed spread of one config is unmeasured, and every row is one seed. The Holm calls are real. They do not say whether seed 74 would agree.

  Train at delay 8, one seed. It is ahead of delay 14 on every qualifying rung, both seats, after Holm. Delay 0 is behind on every one of those cells and fails the tripwire (rung 0 falls from about 1290 to about 280: a delay-0 policy deployed at delay 14 is a different problem). Delay 20 separates from 14 on rung 1 seat 0 and nowhere else in this table once the family is corrected. `attacks_into_block` on rung 8 does not move at any delay. Every difference is indistinguishable, and the three predictions that named it failed. It is about 0.003 everywhere: the policy almost never swings into a block, at any delay. That metric is not where the delay effect lives.

| train delay | arm | rung | seat | metric | level [low, high] | difference [low, high] | Holm [low, high] | call |
| ---: | --- | ---: | ---: | --- | ---: | ---: | ---: | --- |
| 0 | `f7-11-d0` | 1 | 0 | M | 166.6 [139.6, 193.5] | -331.7 [-365.3, -298.1] | [-393.1, -270.3] | worse |
| 0 | `f7-11-d0` | 1 | 1 | M | 183.7 [157.5, 209.9] | -321.6 [-355.0, -288.2] | [-382.5, -260.6] | worse |
| 0 | `f7-11-d0` | 5 | 0 | M | 680.8 [661.2, 700.3] | -233.8 [-258.2, -209.4] | [-278.2, -189.4] | worse |
| 0 | `f7-11-d0` | 5 | 1 | M | 648.5 [628.7, 668.3] | -209.0 [-234.8, -183.3] | [-255.7, -162.4] | worse |
| 0 | `f7-11-d0` | 6 | 0 | M | 762.1 [747.5, 776.6] | -143.7 [-161.5, -125.9] | [-176.0, -111.4] | worse |
| 0 | `f7-11-d0` | 6 | 1 | M | 735.2 [719.8, 750.5] | -155.6 [-174.9, -136.2] | [-190.6, -120.5] | worse |
| 0 | `f7-11-d0` | 8 | 0 | M | -375.8 [-401.1, -350.5] | -167.0 [-204.8, -129.1] | [-233.3, -100.6] | worse |
| 0 | `f7-11-d0` | 8 | 1 | M | -343.8 [-369.9, -317.8] | -170.9 [-208.5, -133.2] | [-237.1, -104.6] | worse |
| 0 | `f7-11-d0` | 9 | 0 | M | 676.3 [658.4, 694.2] | -123.7 [-148.1, -99.2] | [-167.0, -80.3] | worse |
| 0 | `f7-11-d0` | 9 | 1 | M | 742.4 [722.2, 762.6] | -134.1 [-160.6, -107.6] | [-181.0, -87.2] | worse |
| 0 | `f7-11-d0` | 8 | 0 | attacks_into_block | 0.0021 [0.0011, 0.0030] | -0.0012 [-0.0028, +0.0003] | [-0.0039, +0.0014] | indistinguishable |
| 0 | `f7-11-d0` | 8 | 1 | attacks_into_block | 0.0020 [0.0010, 0.0030] | -0.0010 [-0.0025, +0.0005] | [-0.0035, +0.0015] | indistinguishable |
| 8 | `f7-11-d8` | 1 | 0 | M | 659.9 [643.7, 676.2] | +161.7 [+135.8, +187.6] | [+113.8, +209.6] | better |
| 8 | `f7-11-d8` | 1 | 1 | M | 656.2 [638.8, 673.5] | +150.9 [+123.9, +177.9] | [+101.1, +200.7] | better |
| 8 | `f7-11-d8` | 5 | 0 | M | 1053.9 [1042.5, 1065.4] | +139.4 [+120.8, +157.9] | [+104.9, +173.8] | better |
| 8 | `f7-11-d8` | 5 | 1 | M | 990.2 [975.8, 1004.6] | +132.7 [+110.8, +154.5] | [+92.2, +173.1] | better |
| 8 | `f7-11-d8` | 6 | 0 | M | 970.8 [962.8, 978.7] | +65.0 [+52.0, +78.0] | [+41.0, +89.0] | better |
| 8 | `f7-11-d8` | 6 | 1 | M | 945.7 [935.5, 955.8] | +55.0 [+39.4, +70.5] | [+26.8, +83.2] | better |
| 8 | `f7-11-d8` | 8 | 0 | M | 28.0 [-0.8, 56.8] | +236.8 [+196.5, +277.1] | [+162.4, +311.2] | better |
| 8 | `f7-11-d8` | 8 | 1 | M | 81.3 [52.1, 110.4] | +254.2 [+214.4, +294.1] | [+180.4, +328.1] | better |
| 8 | `f7-11-d8` | 9 | 0 | M | 905.4 [890.2, 920.6] | +105.4 [+82.8, +128.0] | [+63.9, +146.9] | better |
| 8 | `f7-11-d8` | 9 | 1 | M | 973.3 [957.5, 989.1] | +96.8 [+73.5, +120.2] | [+54.2, +139.5] | better |
| 8 | `f7-11-d8` | 8 | 0 | attacks_into_block | 0.0033 [0.0021, 0.0044] | -0.0001 [-0.0018, +0.0016] | [-0.0030, +0.0029] | indistinguishable |
| 8 | `f7-11-d8` | 8 | 1 | attacks_into_block | 0.0026 [0.0016, 0.0036] | -0.0004 [-0.0019, +0.0011] | [-0.0031, +0.0022] | indistinguishable |
| 14 | `f7-11-d14` | 1 | 0 | M | 498.2 [478.2, 518.3] | +0.0 [-28.4, +28.4] | [-52.9, +52.9] | indistinguishable |
| 14 | `f7-11-d14` | 1 | 1 | M | 505.3 [484.6, 525.9] | +0.0 [-29.2, +29.2] | [-54.3, +54.3] | indistinguishable |
| 14 | `f7-11-d14` | 5 | 0 | M | 914.6 [900.0, 929.1] | +0.0 [-20.6, +20.6] | [-38.3, +38.3] | indistinguishable |
| 14 | `f7-11-d14` | 5 | 1 | M | 857.5 [841.1, 873.9] | +0.0 [-23.2, +23.2] | [-43.2, +43.2] | indistinguishable |
| 14 | `f7-11-d14` | 6 | 0 | M | 905.7 [895.5, 916.0] | +0.0 [-14.5, +14.5] | [-27.0, +27.0] | indistinguishable |
| 14 | `f7-11-d14` | 6 | 1 | M | 890.7 [879.0, 902.5] | +0.0 [-16.6, +16.6] | [-30.9, +30.9] | indistinguishable |
| 14 | `f7-11-d14` | 8 | 0 | M | -208.8 [-236.9, -180.7] | +0.0 [-39.8, +39.8] | [-73.9, +73.9] | indistinguishable |
| 14 | `f7-11-d14` | 8 | 1 | M | -173.0 [-200.1, -145.8] | +0.0 [-38.5, +38.5] | [-71.5, +71.5] | indistinguishable |
| 14 | `f7-11-d14` | 9 | 0 | M | 800.0 [783.4, 816.6] | +0.0 [-23.6, +23.6] | [-43.8, +43.8] | indistinguishable |
| 14 | `f7-11-d14` | 9 | 1 | M | 876.5 [859.3, 893.6] | +0.0 [-24.2, +24.2] | [-45.1, +45.1] | indistinguishable |
| 14 | `f7-11-d14` | 8 | 0 | attacks_into_block | 0.0033 [0.0021, 0.0046] | +0.0000 [-0.0018, +0.0018] | [-0.0033, +0.0033] | indistinguishable |
| 14 | `f7-11-d14` | 8 | 1 | attacks_into_block | 0.0030 [0.0018, 0.0041] | +0.0000 [-0.0016, +0.0016] | [-0.0030, +0.0030] | indistinguishable |
| 14 | `f7-17b-ctrl` | 1 | 0 | M | 498.2 [478.2, 518.3] | +0.0 [-28.4, +28.4] | [-52.9, +52.9] | indistinguishable |
| 14 | `f7-17b-ctrl` | 1 | 1 | M | 505.3 [484.6, 525.9] | +0.0 [-29.2, +29.2] | [-54.3, +54.3] | indistinguishable |
| 14 | `f7-17b-ctrl` | 5 | 0 | M | 914.6 [900.0, 929.1] | +0.0 [-20.6, +20.6] | [-38.3, +38.3] | indistinguishable |
| 14 | `f7-17b-ctrl` | 5 | 1 | M | 857.5 [841.1, 873.9] | +0.0 [-23.2, +23.2] | [-43.2, +43.2] | indistinguishable |
| 14 | `f7-17b-ctrl` | 6 | 0 | M | 905.7 [895.5, 916.0] | +0.0 [-14.5, +14.5] | [-27.0, +27.0] | indistinguishable |
| 14 | `f7-17b-ctrl` | 6 | 1 | M | 890.7 [879.0, 902.5] | +0.0 [-16.6, +16.6] | [-30.9, +30.9] | indistinguishable |
| 14 | `f7-17b-ctrl` | 8 | 0 | M | -208.8 [-236.9, -180.7] | +0.0 [-39.8, +39.8] | [-73.9, +73.9] | indistinguishable |
| 14 | `f7-17b-ctrl` | 8 | 1 | M | -173.0 [-200.1, -145.8] | +0.0 [-38.5, +38.5] | [-71.5, +71.5] | indistinguishable |
| 14 | `f7-17b-ctrl` | 9 | 0 | M | 800.0 [783.4, 816.6] | +0.0 [-23.6, +23.6] | [-43.8, +43.8] | indistinguishable |
| 14 | `f7-17b-ctrl` | 9 | 1 | M | 876.5 [859.3, 893.6] | +0.0 [-24.2, +24.2] | [-45.1, +45.1] | indistinguishable |
| 14 | `f7-17b-ctrl` | 8 | 0 | attacks_into_block | 0.0033 [0.0021, 0.0046] | +0.0000 [-0.0018, +0.0018] | [-0.0033, +0.0033] | indistinguishable |
| 14 | `f7-17b-ctrl` | 8 | 1 | attacks_into_block | 0.0030 [0.0018, 0.0041] | +0.0000 [-0.0016, +0.0016] | [-0.0030, +0.0030] | indistinguishable |
| 20 | `f7-11-d20` | 1 | 0 | M | 595.1 [577.0, 613.1] | +96.8 [+69.8, +123.8] | [+47.0, +146.7] | better |
| 20 | `f7-11-d20` | 1 | 1 | M | 550.9 [532.2, 569.6] | +45.6 [+17.8, +73.5] | [-4.5, +95.8] | indistinguishable |
| 20 | `f7-11-d20` | 5 | 0 | M | 944.5 [930.0, 958.9] | +29.9 [+9.3, +50.5] | [-7.1, +66.9] | indistinguishable |
| 20 | `f7-11-d20` | 5 | 1 | M | 896.4 [879.4, 913.3] | +38.9 [+15.3, +62.4] | [-3.6, +81.3] | indistinguishable |
| 20 | `f7-11-d20` | 6 | 0 | M | 909.2 [898.9, 919.4] | +3.4 [-11.1, +17.9] | [-22.7, +29.6] | indistinguishable |
| 20 | `f7-11-d20` | 6 | 1 | M | 899.9 [889.5, 910.4] | +9.2 [-6.5, +25.0] | [-19.1, +37.6] | indistinguishable |
| 20 | `f7-11-d20` | 8 | 0 | M | -169.4 [-196.6, -142.3] | +39.4 [+0.3, +78.5] | [-31.1, +109.8] | indistinguishable |
| 20 | `f7-11-d20` | 8 | 1 | M | -139.6 [-168.4, -110.8] | +33.4 [-6.3, +73.0] | [-38.0, +104.7] | indistinguishable |
| 20 | `f7-11-d20` | 9 | 0 | M | 813.7 [797.3, 830.1] | +13.7 [-9.7, +37.1] | [-28.4, +55.8] | indistinguishable |
| 20 | `f7-11-d20` | 9 | 1 | M | 899.1 [882.6, 915.7] | +22.7 [-1.2, +46.5] | [-20.3, +65.6] | indistinguishable |
| 20 | `f7-11-d20` | 8 | 0 | attacks_into_block | 0.0026 [0.0016, 0.0037] | -0.0007 [-0.0023, +0.0009] | [-0.0036, +0.0022] | indistinguishable |
| 20 | `f7-11-d20` | 8 | 1 | attacks_into_block | 0.0041 [0.0028, 0.0055] | +0.0011 [-0.0006, +0.0029] | [-0.0020, +0.0043] | indistinguishable |

  The one same-config pair across boxes is box day's `f7-abl-hp1-lam99` (100M, `hp_shaping 1.0`, `gae_lambda 0.99`, delay 14, seed 73, pin `09e2522`) against `f7-17b-ctrl` (the same four values, pin `7ed49587`). Task 14's ladder of arm B uses the same `bots_md 4` baseline, and `f7-run`'s Task 14 rung 1 seat 0 margin reproduces to the decimal in today's re-ladder (`-14.965863453815262`), so the ladder itself did not move.

| rung | arm B, Task 14 (seat 0 / seat 1) | `f7-17b-ctrl`, Task 43 |
| ---: | ---: | ---: |
| 1 | 769 / 758 | 498 / 505 |
| 5 | 1108 / 966 | 915 / 858 |
| 8 | −32 / +16 | −209 / −173 |
| 9 | 932 / 836 | 800 / 876 |

  Not a clean replication. `6ca9ca1` seat-corrected the reward between the two pins, and `eval_bot_envs` went from default.ini's 8192 to 500. It is the only evidence of how far one nominal config can land from itself. The means differ by 271 / 253 HP on rung 1 and 177 / 189 on rung 8, the same order as delay 8's +237 / +254 on that rung.

  **Not a verdict.** Removing the pool is the largest effect in the sweep, and the cell was not pre-registered. `hist0` vs `ctrl` on rung 8, the same Holm family of 180, is +300.6 [+260.7, +340.5] seat 0 and +349.8 [+310.9, +388.6] seat 1, both better, adjusted p under 1e-40 (`eval/research/f7-17b-hist0/verdict.json`). That pair is the decision-cadence directories, which is what the verdict was judged on. At frame cadence, `eval/reports/f7-cadence/f7-17b-hist0` against `eval/reports/f7-cadence/f7-17b-ctrl`, the same rung is +270.0, Holm [+197.0, +343.1] seat 0 and +280.3, Holm [+208.4, +352.2] seat 1. The frame directories are the sweep's reference from here. `hist0` is the best 100M arm on rung 8 (92 / 177) and level with or above delay 8 on most rungs. PHASE8 D3: a 100M run saves one checkpoint, so the pool a delay arm fights for `hist_policy_percent` of its games is random-init weights. Each of these delay arms has one checkpoint. Every delay arm trained with that handicap. The rung-3 prediction still failed: seat 1 did not move. This is a hypothesis for the next sweep.

  **1B against 100M.** `f7-17b-run` minus `f7-17b-ctrl`, the same config, raw intervals (the Welch combination before Holm):

| rung | seat 0 | seat 1 |
| ---: | ---: | ---: |
| 0 | −58 [−70, −46] | −81 [−96, −65] |
| 1 | +8 [−20, +36] | −8 [−37, +21] |
| 5 | +1 [−21, +22] | −42 [−66, −17] |
| 8 | +45 [+6, +84] | +46 [+8, +84] |
| 9 | −13 [−35, +10] | −4 [−28, +19] |

  Ten times the steps at delay 14, pool on, is flat on the ladder. Rung 0 is why the 1B arm fails the tripwire. After Holm, in the family of 180, rung 0 is the cell that stays worse; the raw rung 8 gain of about +45 HP does not. The verdict on `f7-17b-run` held only because its `vs` is `f7-run`, the box-day run at `hp_shaping 0` that F7-001 showed does not learn, and that today's re-ladder leaves at the uniform baseline.

  **`tools/gate.py --reports eval/reports/f7/<id>/`.** Refusals included. Clauses 3–6 refuse because this run did not pass `--match` or `--zoning`.

`f7-17b-hist0`. `train.total_timesteps` 100_000_000 (`eval/runs/f7-17b-hist0.json` on `origin/run/f7-17b-hist0`). Checkpoint `0000000099614720.bin`, `global_step` 99614720. The manifest's `wall_clock_s` is 38470.6, the stale timestamp Task 42 recorded; the console Uptime is 1m 30s.

```
clause 1 (tripwire): PASS
clause 2 (discrimination): PASS
  {'bot': 1, 'seat': 0, 'candidate_margin': {'high': 765.6643457311231, 'low': 733.1187867989972, 'mean': 749.3915662650602, 'n': 498}, 'baseline_margin': {'high': 20.05721586694164, 'low': -28.812235947262927, 'mean': -4.377510040160643, 'n': 498}}
  {'bot': 1, 'seat': 1, 'candidate_margin': {'high': 755.7520520915865, 'low': 723.4688314425501, 'mean': 739.6104417670683, 'n': 498}, 'baseline_margin': {'high': -7.046647702998435, 'low': -55.88106314037506, 'mean': -31.46385542168675, 'n': 498}}
  {'bot': 5, 'seat': 0, 'candidate_margin': {'high': 1061.8075284158315, 'low': 1036.405322989791, 'mean': 1049.1064257028113, 'n': 498}, 'baseline_margin': {'high': 568.7505637248753, 'low': 538.6269463152853, 'mean': 553.6887550200803, 'n': 498}}
  {'bot': 5, 'seat': 1, 'candidate_margin': {'high': 996.733036340772, 'low': 963.3633492013968, 'mean': 980.0481927710844, 'n': 498}, 'baseline_margin': {'high': 547.735619735958, 'low': 515.6700027540018, 'mean': 531.7028112449799, 'n': 498}}
  {'bot': 6, 'seat': 0, 'candidate_margin': {'high': 1017.034559386705, 'low': 1002.4513843883954, 'mean': 1009.7429718875502, 'n': 498}, 'baseline_margin': {'high': 694.5251570897226, 'low': 664.4065698179079, 'mean': 679.4658634538152, 'n': 498}}
  {'bot': 6, 'seat': 1, 'candidate_margin': {'high': 1001.6506633948322, 'low': 982.1364851995452, 'mean': 991.8935742971887, 'n': 498}, 'baseline_margin': {'high': 687.9933637692699, 'low': 658.7937848251075, 'mean': 673.3935742971887, 'n': 498}}
  {'bot': 8, 'seat': 0, 'candidate_margin': {'high': 120.07862243990517, 'low': 63.53181932716309, 'mean': 91.80522088353413, 'n': 498}, 'baseline_margin': {'high': -424.8891051700366, 'low': -473.34784262112805, 'mean': -449.1184738955823, 'n': 498}}
  {'bot': 8, 'seat': 1, 'candidate_margin': {'high': 204.5678607400433, 'low': 149.046597091282, 'mean': 176.80722891566265, 'n': 498}, 'baseline_margin': {'high': -409.0987368760914, 'low': -456.02576111587655, 'mean': -432.56224899598396, 'n': 498}}
  {'bot': 9, 'seat': 0, 'candidate_margin': {'high': 944.6735393765599, 'low': 911.1296734748456, 'mean': 927.9016064257028, 'n': 498}, 'baseline_margin': {'high': 563.6889926062443, 'low': 526.6925334981734, 'mean': 545.1907630522088, 'n': 498}}
  {'bot': 9, 'seat': 1, 'candidate_margin': {'high': 1011.5225915856761, 'low': 978.9593361251673, 'mean': 995.2409638554217, 'n': 498}, 'baseline_margin': {'high': 656.8206983226527, 'low': 620.6652454524477, 'mean': 638.7429718875502, 'n': 498}}
  qualifying rungs: [1, 5, 6, 8, 9]
clause 3 (progression): REFUSE
  no --match report given
clause 4 (external anchor): REFUSE
  no --zoning report given
clause 5 (exploitability): REFUSE
  recorded by hand in FINDINGS.md per D6's qualifier, not computed here
clause 6 (five watched matches): REFUSE
  recorded by hand in FINDINGS.md (five paragraphs), not computed here

F7 passes when clauses 1-3 hold: NOT YET
```

`f7-17b-ctrl`. `train.total_timesteps` 100_000_000. Checkpoint `0000000099614720.bin`, `global_step` 99614720. `wall_clock_s` 47942.4 is the same stale timestamp; the console Uptime is 1m 06s.

```
clause 1 (tripwire): PASS
clause 2 (discrimination): PASS
  {'bot': 1, 'seat': 0, 'candidate_margin': {'high': 518.3400543978049, 'low': 478.15793757006657, 'mean': 498.24899598393574, 'n': 498}, 'baseline_margin': {'high': 20.05721586694164, 'low': -28.812235947262927, 'mean': -4.377510040160643, 'n': 498}}
  {'bot': 1, 'seat': 1, 'candidate_margin': {'high': 525.8769297272513, 'low': 484.6491746904194, 'mean': 505.26305220883535, 'n': 498}, 'baseline_margin': {'high': -7.046647702998435, 'low': -55.88106314037506, 'mean': -31.46385542168675, 'n': 498}}
  {'bot': 5, 'seat': 0, 'candidate_margin': {'high': 929.138896144301, 'low': 900.001666104695, 'mean': 914.570281124498, 'n': 498}, 'baseline_margin': {'high': 568.7505637248753, 'low': 538.6269463152853, 'mean': 553.6887550200803, 'n': 498}}
  {'bot': 5, 'seat': 1, 'candidate_margin': {'high': 873.9180761382477, 'low': 841.1140523758086, 'mean': 857.5160642570281, 'n': 498}, 'baseline_margin': {'high': 547.735619735958, 'low': 515.6700027540018, 'mean': 531.7028112449799, 'n': 498}}
  {'bot': 6, 'seat': 0, 'candidate_margin': {'high': 916.007467314272, 'low': 895.4865085893424, 'mean': 905.7469879518072, 'n': 498}, 'baseline_margin': {'high': 694.5251570897226, 'low': 664.4065698179079, 'mean': 679.4658634538152, 'n': 498}}
  {'bot': 6, 'seat': 1, 'candidate_margin': {'high': 902.4637251354177, 'low': 878.9619776758273, 'mean': 890.7128514056225, 'n': 498}, 'baseline_margin': {'high': 687.9933637692699, 'low': 658.7937848251075, 'mean': 673.3935742971887, 'n': 498}}
  {'bot': 8, 'seat': 0, 'candidate_margin': {'high': -180.72560250626526, 'low': -236.89287138931707, 'mean': -208.80923694779116, 'n': 498}, 'baseline_margin': {'high': -424.8891051700366, 'low': -473.34784262112805, 'mean': -449.1184738955823, 'n': 498}}
  {'bot': 8, 'seat': 1, 'candidate_margin': {'high': -145.800619413516, 'low': -200.11504323708644, 'mean': -172.9578313253012, 'n': 498}, 'baseline_margin': {'high': -409.0987368760914, 'low': -456.02576111587655, 'mean': -432.56224899598396, 'n': 498}}
  {'bot': 9, 'seat': 0, 'candidate_margin': {'high': 816.6423424026244, 'low': 783.3737218544037, 'mean': 800.0080321285141, 'n': 498}, 'baseline_margin': {'high': 563.6889926062443, 'low': 526.6925334981734, 'mean': 545.1907630522088, 'n': 498}}
  {'bot': 9, 'seat': 1, 'candidate_margin': {'high': 893.5833558910805, 'low': 859.340338888036, 'mean': 876.4618473895582, 'n': 498}, 'baseline_margin': {'high': 656.8206983226527, 'low': 620.6652454524477, 'mean': 638.7429718875502, 'n': 498}}
  qualifying rungs: [1, 5, 6, 8, 9]
clause 3 (progression): REFUSE
  no --match report given
clause 4 (external anchor): REFUSE
  no --zoning report given
clause 5 (exploitability): REFUSE
  recorded by hand in FINDINGS.md per D6's qualifier, not computed here
clause 6 (five watched matches): REFUSE
  recorded by hand in FINDINGS.md (five paragraphs), not computed here

F7 passes when clauses 1-3 hold: NOT YET
```

`f7-11-d14`. `train.total_timesteps` 100_000_000. Checkpoint `0000000099614720.bin`, `global_step` 99614720.

```
clause 1 (tripwire): PASS
clause 2 (discrimination): PASS
  {'bot': 1, 'seat': 0, 'candidate_margin': {'high': 518.3400543978049, 'low': 478.15793757006657, 'mean': 498.24899598393574, 'n': 498}, 'baseline_margin': {'high': 20.05721586694164, 'low': -28.812235947262927, 'mean': -4.377510040160643, 'n': 498}}
  {'bot': 1, 'seat': 1, 'candidate_margin': {'high': 525.8769297272513, 'low': 484.6491746904194, 'mean': 505.26305220883535, 'n': 498}, 'baseline_margin': {'high': -7.046647702998435, 'low': -55.88106314037506, 'mean': -31.46385542168675, 'n': 498}}
  {'bot': 5, 'seat': 0, 'candidate_margin': {'high': 929.138896144301, 'low': 900.001666104695, 'mean': 914.570281124498, 'n': 498}, 'baseline_margin': {'high': 568.7505637248753, 'low': 538.6269463152853, 'mean': 553.6887550200803, 'n': 498}}
  {'bot': 5, 'seat': 1, 'candidate_margin': {'high': 873.9180761382477, 'low': 841.1140523758086, 'mean': 857.5160642570281, 'n': 498}, 'baseline_margin': {'high': 547.735619735958, 'low': 515.6700027540018, 'mean': 531.7028112449799, 'n': 498}}
  {'bot': 6, 'seat': 0, 'candidate_margin': {'high': 916.007467314272, 'low': 895.4865085893424, 'mean': 905.7469879518072, 'n': 498}, 'baseline_margin': {'high': 694.5251570897226, 'low': 664.4065698179079, 'mean': 679.4658634538152, 'n': 498}}
  {'bot': 6, 'seat': 1, 'candidate_margin': {'high': 902.4637251354177, 'low': 878.9619776758273, 'mean': 890.7128514056225, 'n': 498}, 'baseline_margin': {'high': 687.9933637692699, 'low': 658.7937848251075, 'mean': 673.3935742971887, 'n': 498}}
  {'bot': 8, 'seat': 0, 'candidate_margin': {'high': -180.72560250626526, 'low': -236.89287138931707, 'mean': -208.80923694779116, 'n': 498}, 'baseline_margin': {'high': -424.8891051700366, 'low': -473.34784262112805, 'mean': -449.1184738955823, 'n': 498}}
  {'bot': 8, 'seat': 1, 'candidate_margin': {'high': -145.800619413516, 'low': -200.11504323708644, 'mean': -172.9578313253012, 'n': 498}, 'baseline_margin': {'high': -409.0987368760914, 'low': -456.02576111587655, 'mean': -432.56224899598396, 'n': 498}}
  {'bot': 9, 'seat': 0, 'candidate_margin': {'high': 816.6423424026244, 'low': 783.3737218544037, 'mean': 800.0080321285141, 'n': 498}, 'baseline_margin': {'high': 563.6889926062443, 'low': 526.6925334981734, 'mean': 545.1907630522088, 'n': 498}}
  {'bot': 9, 'seat': 1, 'candidate_margin': {'high': 893.5833558910805, 'low': 859.340338888036, 'mean': 876.4618473895582, 'n': 498}, 'baseline_margin': {'high': 656.8206983226527, 'low': 620.6652454524477, 'mean': 638.7429718875502, 'n': 498}}
  qualifying rungs: [1, 5, 6, 8, 9]
clause 3 (progression): REFUSE
  no --match report given
clause 4 (external anchor): REFUSE
  no --zoning report given
clause 5 (exploitability): REFUSE
  recorded by hand in FINDINGS.md per D6's qualifier, not computed here
clause 6 (five watched matches): REFUSE
  recorded by hand in FINDINGS.md (five paragraphs), not computed here

F7 passes when clauses 1-3 hold: NOT YET
```

`f7-11-d0`. `train.total_timesteps` 100_000_000. Checkpoint `0000000099614720.bin`, `global_step` 99614720.

```
clause 1 (tripwire): FAIL
  {'bot': 0, 'seat': 0, 'candidate_win': {'high': 0.6737095139498148, 'low': 0.5893216895215594, 'n': 498, 'value': 0.6325301204819277}, 'baseline_win': {'high': 0.9999999999999998, 'low': 0.9923449949147299, 'n': 498, 'value': 1.0}, 'candidate_margin': {'high': 300.47602618507256, 'low': 259.7890340558913, 'mean': 280.13253012048193, 'n': 498}, 'baseline_margin': {'high': 1258.483122155935, 'low': 1242.3160746312135, 'mean': 1250.3995983935743, 'n': 498}}
  {'bot': 0, 'seat': 1, 'candidate_win': {'high': 0.6366211900431356, 'low': 0.5506889093986005, 'n': 498, 'value': 0.5943775100401606}, 'baseline_win': {'high': 0.9999999999999998, 'low': 0.9923449949147299, 'n': 498, 'value': 1.0}, 'candidate_margin': {'high': 297.86841080098236, 'low': 255.3524727331542, 'mean': 276.61044176706827, 'n': 498}, 'baseline_margin': {'high': 1259.04575079016, 'low': 1242.9221206957839, 'mean': 1250.9839357429719, 'n': 498}}
clause 2 (discrimination): PASS
  {'bot': 1, 'seat': 0, 'candidate_margin': {'high': 193.48024381407913, 'low': 139.6241738566036, 'mean': 166.55220883534136, 'n': 498}, 'baseline_margin': {'high': 20.05721586694164, 'low': -28.812235947262927, 'mean': -4.377510040160643, 'n': 498}}
  {'bot': 1, 'seat': 1, 'candidate_margin': {'high': 209.937745021024, 'low': 157.46386140467882, 'mean': 183.7008032128514, 'n': 498}, 'baseline_margin': {'high': -7.046647702998435, 'low': -55.88106314037506, 'mean': -31.46385542168675, 'n': 498}}
  {'bot': 5, 'seat': 0, 'candidate_margin': {'high': 700.2571344855256, 'low': 661.2488896108599, 'mean': 680.7530120481928, 'n': 498}, 'baseline_margin': {'high': 568.7505637248753, 'low': 538.6269463152853, 'mean': 553.6887550200803, 'n': 498}}
  {'bot': 5, 'seat': 1, 'candidate_margin': {'high': 668.286692862366, 'low': 628.6691304308067, 'mean': 648.4779116465863, 'n': 498}, 'baseline_margin': {'high': 547.735619735958, 'low': 515.6700027540018, 'mean': 531.7028112449799, 'n': 498}}
  {'bot': 6, 'seat': 0, 'candidate_margin': {'high': 776.6198901225437, 'low': 747.5046078694243, 'mean': 762.062248995984, 'n': 498}, 'baseline_margin': {'high': 694.5251570897226, 'low': 664.4065698179079, 'mean': 679.4658634538152, 'n': 498}}
  {'bot': 6, 'seat': 1, 'candidate_margin': {'high': 750.5083732749647, 'low': 719.8129118655975, 'mean': 735.1606425702811, 'n': 498}, 'baseline_margin': {'high': 687.9933637692699, 'low': 658.7937848251075, 'mean': 673.3935742971887, 'n': 498}}
  {'bot': 8, 'seat': 0, 'candidate_margin': {'high': -350.49545602554247, 'low': -401.0507287134134, 'mean': -375.7730923694779, 'n': 498}, 'baseline_margin': {'high': -424.8891051700366, 'low': -473.34784262112805, 'mean': -449.1184738955823, 'n': 498}}
  {'bot': 8, 'seat': 1, 'candidate_margin': {'high': -317.75809268739, 'low': -369.88046152947743, 'mean': -343.8192771084337, 'n': 498}, 'baseline_margin': {'high': -409.0987368760914, 'low': -456.02576111587655, 'mean': -432.56224899598396, 'n': 498}}
  {'bot': 9, 'seat': 0, 'candidate_margin': {'high': 694.2391585244227, 'low': 658.4475884635292, 'mean': 676.343373493976, 'n': 498}, 'baseline_margin': {'high': 563.6889926062443, 'low': 526.6925334981734, 'mean': 545.1907630522088, 'n': 498}}
  {'bot': 9, 'seat': 1, 'candidate_margin': {'high': 762.5951578353331, 'low': 722.2120710803295, 'mean': 742.4036144578313, 'n': 498}, 'baseline_margin': {'high': 656.8206983226527, 'low': 620.6652454524477, 'mean': 638.7429718875502, 'n': 498}}
  qualifying rungs: [1, 5, 6, 8, 9]
clause 3 (progression): REFUSE
  no --match report given
clause 4 (external anchor): REFUSE
  no --zoning report given
clause 5 (exploitability): REFUSE
  recorded by hand in FINDINGS.md per D6's qualifier, not computed here
clause 6 (five watched matches): REFUSE
  recorded by hand in FINDINGS.md (five paragraphs), not computed here

F7 passes when clauses 1-3 hold: NOT YET
```

`f7-11-d8`. `train.total_timesteps` 100_000_000. Checkpoint `0000000099614720.bin`, `global_step` 99614720.

```
clause 1 (tripwire): PASS
clause 2 (discrimination): PASS
  {'bot': 1, 'seat': 0, 'candidate_margin': {'high': 676.2004374909313, 'low': 643.6790805813578, 'mean': 659.9397590361446, 'n': 498}, 'baseline_margin': {'high': 20.05721586694164, 'low': -28.812235947262927, 'mean': -4.377510040160643, 'n': 498}}
  {'bot': 1, 'seat': 1, 'candidate_margin': {'high': 673.5025786324815, 'low': 638.8307547008518, 'mean': 656.1666666666666, 'n': 498}, 'baseline_margin': {'high': -7.046647702998435, 'low': -55.88106314037506, 'mean': -31.46385542168675, 'n': 498}}
  {'bot': 5, 'seat': 0, 'candidate_margin': {'high': 1065.3527627821395, 'low': 1042.5106910331215, 'mean': 1053.9317269076305, 'n': 498}, 'baseline_margin': {'high': 568.7505637248753, 'low': 538.6269463152853, 'mean': 553.6887550200803, 'n': 498}}
  {'bot': 5, 'seat': 1, 'candidate_margin': {'high': 1004.5979073629683, 'low': 975.7555062916501, 'mean': 990.1767068273092, 'n': 498}, 'baseline_margin': {'high': 547.735619735958, 'low': 515.6700027540018, 'mean': 531.7028112449799, 'n': 498}}
  {'bot': 6, 'seat': 0, 'candidate_margin': {'high': 978.7407308073625, 'low': 962.7813575460511, 'mean': 970.7610441767068, 'n': 498}, 'baseline_margin': {'high': 694.5251570897226, 'low': 664.4065698179079, 'mean': 679.4658634538152, 'n': 498}}
  {'bot': 6, 'seat': 1, 'candidate_margin': {'high': 955.7837060225805, 'low': 935.5496273107527, 'mean': 945.6666666666666, 'n': 498}, 'baseline_margin': {'high': 687.9933637692699, 'low': 658.7937848251075, 'mean': 673.3935742971887, 'n': 498}}
  {'bot': 8, 'seat': 0, 'candidate_margin': {'high': 56.79170754035782, 'low': -0.7876914761007896, 'mean': 28.002008032128515, 'n': 498}, 'baseline_margin': {'high': -424.8891051700366, 'low': -473.34784262112805, 'mean': -449.1184738955823, 'n': 498}}
  {'bot': 8, 'seat': 1, 'candidate_margin': {'high': 110.37452125307513, 'low': 52.14756710033854, 'mean': 81.26104417670683, 'n': 498}, 'baseline_margin': {'high': -409.0987368760914, 'low': -456.02576111587655, 'mean': -432.56224899598396, 'n': 498}}
  {'bot': 9, 'seat': 0, 'candidate_margin': {'high': 920.6339067026976, 'low': 890.1532418916798, 'mean': 905.3935742971887, 'n': 498}, 'baseline_margin': {'high': 563.6889926062443, 'low': 526.6925334981734, 'mean': 545.1907630522088, 'n': 498}}
  {'bot': 9, 'seat': 1, 'candidate_margin': {'high': 989.1211790501958, 'low': 957.4731984598444, 'mean': 973.2971887550201, 'n': 498}, 'baseline_margin': {'high': 656.8206983226527, 'low': 620.6652454524477, 'mean': 638.7429718875502, 'n': 498}}
  qualifying rungs: [1, 5, 6, 8, 9]
clause 3 (progression): REFUSE
  no --match report given
clause 4 (external anchor): REFUSE
  no --zoning report given
clause 5 (exploitability): REFUSE
  recorded by hand in FINDINGS.md per D6's qualifier, not computed here
clause 6 (five watched matches): REFUSE
  recorded by hand in FINDINGS.md (five paragraphs), not computed here

F7 passes when clauses 1-3 hold: NOT YET
```

`f7-11-d20`. `train.total_timesteps` 100_000_000. Checkpoint `0000000099614720.bin`, `global_step` 99614720.

```
clause 1 (tripwire): PASS
clause 2 (discrimination): PASS
  {'bot': 1, 'seat': 0, 'candidate_margin': {'high': 613.092625684953, 'low': 577.0198241142439, 'mean': 595.0562248995984, 'n': 498}, 'baseline_margin': {'high': 20.05721586694164, 'low': -28.812235947262927, 'mean': -4.377510040160643, 'n': 498}}
  {'bot': 1, 'seat': 1, 'candidate_margin': {'high': 569.5952066990527, 'low': 532.2200543451239, 'mean': 550.9076305220883, 'n': 498}, 'baseline_margin': {'high': -7.046647702998435, 'low': -55.88106314037506, 'mean': -31.46385542168675, 'n': 498}}
  {'bot': 5, 'seat': 0, 'candidate_margin': {'high': 958.932737553705, 'low': 929.9989893539255, 'mean': 944.4658634538152, 'n': 498}, 'baseline_margin': {'high': 568.7505637248753, 'low': 538.6269463152853, 'mean': 553.6887550200803, 'n': 498}}
  {'bot': 5, 'seat': 1, 'candidate_margin': {'high': 913.2894700722227, 'low': 879.4494857510706, 'mean': 896.3694779116466, 'n': 498}, 'baseline_margin': {'high': 547.735619735958, 'low': 515.6700027540018, 'mean': 531.7028112449799, 'n': 498}}
  {'bot': 6, 'seat': 0, 'candidate_margin': {'high': 919.3994919678707, 'low': 898.9258092369485, 'mean': 909.1626506024096, 'n': 498}, 'baseline_margin': {'high': 694.5251570897226, 'low': 664.4065698179079, 'mean': 679.4658634538152, 'n': 498}}
  {'bot': 6, 'seat': 1, 'candidate_margin': {'high': 910.3850152151663, 'low': 889.510567114151, 'mean': 899.9477911646586, 'n': 498}, 'baseline_margin': {'high': 687.9933637692699, 'low': 658.7937848251075, 'mean': 673.3935742971887, 'n': 498}}
  {'bot': 8, 'seat': 0, 'candidate_margin': {'high': -142.27588261171056, 'low': -196.59560333206454, 'mean': -169.43574297188755, 'n': 498}, 'baseline_margin': {'high': -424.8891051700366, 'low': -473.34784262112805, 'mean': -449.1184738955823, 'n': 498}}
  {'bot': 8, 'seat': 1, 'candidate_margin': {'high': -110.80453161194764, 'low': -168.38422340813267, 'mean': -139.59437751004015, 'n': 498}, 'baseline_margin': {'high': -409.0987368760914, 'low': -456.02576111587655, 'mean': -432.56224899598396, 'n': 498}}
  {'bot': 9, 'seat': 0, 'candidate_margin': {'high': 830.1153379460887, 'low': 797.3023327366421, 'mean': 813.7088353413654, 'n': 498}, 'baseline_margin': {'high': 563.6889926062443, 'low': 526.6925334981734, 'mean': 545.1907630522088, 'n': 498}}
  {'bot': 9, 'seat': 1, 'candidate_margin': {'high': 915.6647154031845, 'low': 882.5963287735223, 'mean': 899.1305220883534, 'n': 498}, 'baseline_margin': {'high': 656.8206983226527, 'low': 620.6652454524477, 'mean': 638.7429718875502, 'n': 498}}
  qualifying rungs: [1, 5, 6, 8, 9]
clause 3 (progression): REFUSE
  no --match report given
clause 4 (external anchor): REFUSE
  no --zoning report given
clause 5 (exploitability): REFUSE
  recorded by hand in FINDINGS.md per D6's qualifier, not computed here
clause 6 (five watched matches): REFUSE
  recorded by hand in FINDINGS.md (five paragraphs), not computed here

F7 passes when clauses 1-3 hold: NOT YET
```

`f7-shakedown`. `train.total_timesteps` 100_000_000. Checkpoint `0000000099614720.bin`, `global_step` 99614720.

```
clause 1 (tripwire): PASS
clause 2 (discrimination): FAIL
  {'bot': 1, 'seat': 0, 'candidate_margin': {'high': 57.33073035601559, 'low': 7.60501261587196, 'mean': 32.467871485943775, 'n': 498}, 'baseline_margin': {'high': 20.05721586694164, 'low': -28.812235947262927, 'mean': -4.377510040160643, 'n': 498}}
  {'bot': 5, 'seat': 0, 'candidate_margin': {'high': 574.3233170629599, 'low': 540.7088114510964, 'mean': 557.5160642570281, 'n': 498}, 'baseline_margin': {'high': 568.7505637248753, 'low': 538.6269463152853, 'mean': 553.6887550200803, 'n': 498}}
  {'bot': 5, 'seat': 1, 'candidate_margin': {'high': 553.3094259954422, 'low': 518.9556342455215, 'mean': 536.1325301204819, 'n': 498}, 'baseline_margin': {'high': 547.735619735958, 'low': 515.6700027540018, 'mean': 531.7028112449799, 'n': 498}}
  {'bot': 6, 'seat': 1, 'candidate_margin': {'high': 706.7905000071247, 'low': 678.4263674627549, 'mean': 692.6084337349398, 'n': 498}, 'baseline_margin': {'high': 687.9933637692699, 'low': 658.7937848251075, 'mean': 673.3935742971887, 'n': 498}}
  {'bot': 8, 'seat': 0, 'candidate_margin': {'high': -427.8115919571812, 'low': -474.65427149663407, 'mean': -451.2329317269076, 'n': 498}, 'baseline_margin': {'high': -424.8891051700366, 'low': -473.34784262112805, 'mean': -449.1184738955823, 'n': 498}}
  {'bot': 8, 'seat': 1, 'candidate_margin': {'high': -371.46928284190113, 'low': -419.4945725797856, 'mean': -395.48192771084337, 'n': 498}, 'baseline_margin': {'high': -409.0987368760914, 'low': -456.02576111587655, 'mean': -432.56224899598396, 'n': 498}}
  {'bot': 9, 'seat': 0, 'candidate_margin': {'high': 561.8438156470253, 'low': 526.3810839513684, 'mean': 544.1124497991968, 'n': 498}, 'baseline_margin': {'high': 563.6889926062443, 'low': 526.6925334981734, 'mean': 545.1907630522088, 'n': 498}}
  {'bot': 9, 'seat': 1, 'candidate_margin': {'high': 629.8187107784108, 'low': 593.2535783782157, 'mean': 611.5361445783133, 'n': 498}, 'baseline_margin': {'high': 656.8206983226527, 'low': 620.6652454524477, 'mean': 638.7429718875502, 'n': 498}}
  qualifying rungs: [1, 5, 6, 8, 9]
clause 3 (progression): REFUSE
  no --match report given
clause 4 (external anchor): REFUSE
  no --zoning report given
clause 5 (exploitability): REFUSE
  recorded by hand in FINDINGS.md per D6's qualifier, not computed here
clause 6 (five watched matches): REFUSE
  recorded by hand in FINDINGS.md (five paragraphs), not computed here

F7 passes when clauses 1-3 hold: NOT YET
```

`f7-run`. `train.total_timesteps` 1_000_000_000, and `budget.total_timesteps` is 1000000000. Checkpoint `0000000999817216.bin`. This is a re-ladder of the Task 14 checkpoint at the current `bots_md`. The Task 14 transcript stays where it is.

```
clause 1 (tripwire): PASS
clause 2 (discrimination): FAIL
  {'bot': 1, 'seat': 0, 'candidate_margin': {'high': 10.103507414447842, 'low': -40.03523432207837, 'mean': -14.965863453815262, 'n': 498}, 'baseline_margin': {'high': 20.05721586694164, 'low': -28.812235947262927, 'mean': -4.377510040160643, 'n': 498}}
  {'bot': 1, 'seat': 1, 'candidate_margin': {'high': 30.514497355185323, 'low': -18.715300568036728, 'mean': 5.899598393574297, 'n': 498}, 'baseline_margin': {'high': -7.046647702998435, 'low': -55.88106314037506, 'mean': -31.46385542168675, 'n': 498}}
  {'bot': 5, 'seat': 0, 'candidate_margin': {'high': 551.3280093726107, 'low': 519.6117496635338, 'mean': 535.4698795180723, 'n': 498}, 'baseline_margin': {'high': 568.7505637248753, 'low': 538.6269463152853, 'mean': 553.6887550200803, 'n': 498}}
  {'bot': 5, 'seat': 1, 'candidate_margin': {'high': 562.2892407374527, 'low': 529.9195946039129, 'mean': 546.1044176706828, 'n': 498}, 'baseline_margin': {'high': 547.735619735958, 'low': 515.6700027540018, 'mean': 531.7028112449799, 'n': 498}}
  {'bot': 6, 'seat': 0, 'candidate_margin': {'high': 699.6438446293354, 'low': 672.6131834831143, 'mean': 686.1285140562248, 'n': 498}, 'baseline_margin': {'high': 694.5251570897226, 'low': 664.4065698179079, 'mean': 679.4658634538152, 'n': 498}}
  {'bot': 6, 'seat': 1, 'candidate_margin': {'high': 697.2392758911205, 'low': 668.7406437875943, 'mean': 682.9899598393574, 'n': 498}, 'baseline_margin': {'high': 687.9933637692699, 'low': 658.7937848251075, 'mean': 673.3935742971887, 'n': 498}}
  {'bot': 8, 'seat': 0, 'candidate_margin': {'high': -400.82468668225465, 'low': -450.58093580770515, 'mean': -425.7028112449799, 'n': 498}, 'baseline_margin': {'high': -424.8891051700366, 'low': -473.34784262112805, 'mean': -449.1184738955823, 'n': 498}}
  {'bot': 8, 'seat': 1, 'candidate_margin': {'high': -413.56890308182335, 'low': -462.3306953117509, 'mean': -437.9497991967871, 'n': 498}, 'baseline_margin': {'high': -409.0987368760914, 'low': -456.02576111587655, 'mean': -432.56224899598396, 'n': 498}}
  {'bot': 9, 'seat': 0, 'candidate_margin': {'high': 552.1080532723015, 'low': 516.6991756433611, 'mean': 534.4036144578313, 'n': 498}, 'baseline_margin': {'high': 563.6889926062443, 'low': 526.6925334981734, 'mean': 545.1907630522088, 'n': 498}}
  {'bot': 9, 'seat': 1, 'candidate_margin': {'high': 656.1024126573108, 'low': 618.1907600334522, 'mean': 637.1465863453815, 'n': 498}, 'baseline_margin': {'high': 656.8206983226527, 'low': 620.6652454524477, 'mean': 638.7429718875502, 'n': 498}}
  qualifying rungs: [1, 5, 6, 8, 9]
clause 3 (progression): REFUSE
  no --match report given
clause 4 (external anchor): REFUSE
  no --zoning report given
clause 5 (exploitability): REFUSE
  recorded by hand in FINDINGS.md per D6's qualifier, not computed here
clause 6 (five watched matches): REFUSE
  recorded by hand in FINDINGS.md (five paragraphs), not computed here

F7 passes when clauses 1-3 hold: NOT YET
```

`f7-17b-run`. `config.train.total_timesteps` 1_000_000_000. `budget.total_timesteps` in `eval/runs/f7-17b-run.json` is 0. Checkpoint `0000000999817216.bin`, `global_step` 999817216.

```
clause 1 (tripwire): FAIL
  {'bot': 0, 'seat': 1, 'candidate_win': {'high': 0.9979492293498753, 'low': 0.9824398017707013, 'n': 498, 'value': 0.9939759036144579}, 'baseline_win': {'high': 0.9999999999999998, 'low': 0.9923449949147299, 'n': 498, 'value': 1.0}, 'candidate_margin': {'high': 1226.418161417031, 'low': 1196.5497100689129, 'mean': 1211.4839357429719, 'n': 498}, 'baseline_margin': {'high': 1259.04575079016, 'low': 1242.9221206957839, 'mean': 1250.9839357429719, 'n': 498}}
clause 2 (discrimination): PASS
  {'bot': 1, 'seat': 0, 'candidate_margin': {'high': 525.7767063136616, 'low': 487.15502059396886, 'mean': 506.46586345381525, 'n': 498}, 'baseline_margin': {'high': 20.05721586694164, 'low': -28.812235947262927, 'mean': -4.377510040160643, 'n': 498}}
  {'bot': 1, 'seat': 1, 'candidate_margin': {'high': 516.8935513009231, 'low': 477.64460130951863, 'mean': 497.2690763052209, 'n': 498}, 'baseline_margin': {'high': -7.046647702998435, 'low': -55.88106314037506, 'mean': -31.46385542168675, 'n': 498}}
  {'bot': 5, 'seat': 0, 'candidate_margin': {'high': 931.1698871999774, 'low': 899.3963778602636, 'mean': 915.2831325301205, 'n': 498}, 'baseline_margin': {'high': 568.7505637248753, 'low': 538.6269463152853, 'mean': 553.6887550200803, 'n': 498}}
  {'bot': 5, 'seat': 1, 'candidate_margin': {'high': 833.8785566145765, 'low': 797.751965473777, 'mean': 815.8152610441767, 'n': 498}, 'baseline_margin': {'high': 547.735619735958, 'low': 515.6700027540018, 'mean': 531.7028112449799, 'n': 498}}
  {'bot': 6, 'seat': 0, 'candidate_margin': {'high': 903.0345247831356, 'low': 879.6642703975874, 'mean': 891.3493975903615, 'n': 498}, 'baseline_margin': {'high': 694.5251570897226, 'low': 664.4065698179079, 'mean': 679.4658634538152, 'n': 498}}
  {'bot': 6, 'seat': 1, 'candidate_margin': {'high': 896.5259419759903, 'low': 874.0684355340499, 'mean': 885.2971887550201, 'n': 498}, 'baseline_margin': {'high': 687.9933637692699, 'low': 658.7937848251075, 'mean': 673.3935742971887, 'n': 498}}
  {'bot': 8, 'seat': 0, 'candidate_margin': {'high': -137.08488874897373, 'low': -190.6741473956046, 'mean': -163.87951807228916, 'n': 498}, 'baseline_margin': {'high': -424.8891051700366, 'low': -473.34784262112805, 'mean': -449.1184738955823, 'n': 498}}
  {'bot': 8, 'seat': 1, 'candidate_margin': {'high': -100.52710267810005, 'low': -153.80221459097626, 'mean': -127.16465863453816, 'n': 498}, 'baseline_margin': {'high': -409.0987368760914, 'low': -456.02576111587655, 'mean': -432.56224899598396, 'n': 498}}
  {'bot': 9, 'seat': 0, 'candidate_margin': {'high': 802.3452491115862, 'low': 772.112582213715, 'mean': 787.2289156626506, 'n': 498}, 'baseline_margin': {'high': 563.6889926062443, 'low': 526.6925334981734, 'mean': 545.1907630522088, 'n': 498}}
  {'bot': 9, 'seat': 1, 'candidate_margin': {'high': 887.9217781058284, 'low': 856.4717961913603, 'mean': 872.1967871485944, 'n': 498}, 'baseline_margin': {'high': 656.8206983226527, 'low': 620.6652454524477, 'mean': 638.7429718875502, 'n': 498}}
  qualifying rungs: [1, 5, 6, 8, 9]
clause 3 (progression): REFUSE
  no --match report given
clause 4 (external anchor): REFUSE
  no --zoning report given
clause 5 (exploitability): REFUSE
  recorded by hand in FINDINGS.md per D6's qualifier, not computed here
clause 6 (five watched matches): REFUSE
  recorded by hand in FINDINGS.md (five paragraphs), not computed here

F7 passes when clauses 1-3 hold: NOT YET
```

- **Task 44.** `f7-11-d8` again, same checkpoint (`1993268a1fdb…`, `0000000099614720.bin`), both seats, the baseline's settings, with the MinGRU advanced every frame and one draw per decision. Reports: `eval/reports/f7-cadence/f7-11-d8/`, `policy_cadence: frame`, n = 498. The decision ladder is `eval/reports/f7/f7-11-d8/` and was not rewritten. Difference is frame minus decision, Holm family of 180.

  It did not move. Every qualifying `M` cell, both seats, is indistinguishable after Holm. Clauses 1 and 2 both PASS, the same verdicts as Task 43's transcript for this arm. The widest Holm interval on rung 8 is seat 0 [−36.9, +113.3]. That is the bound on how far the cadence could have moved the margin and still not have been called. The nine Task 43 ladders are not re-run. Task 45 changed the bridge to that same cadence: it observes on the three non-decision frames and acts on the fourth, because a watched match should be the policy that was trained. The default is `frame`, so later reports name the cadence training uses. A missing `policy_cadence` is still `decision`. This comparison is frame against decision, and it is the one `--allow-cadence-mismatch` exists for.

  **Observation, not a pre-registered verdict.** The same family of 180 also calls these, all `worse` in the sign of frame minus decision, all after Holm. `entropy_in_range` on 20 of 20 cells, lower by 0.011–0.027 nats. `episode_length` on 7 of 20, shorter by 148–285 frames. `fireballs_per_round` on 6 of 20, fewer by 0.30–0.56. `mean_distance` on 2 of 20, closer by 5.7 and 9.3. The ten qualifying `M` differences are all positive, +1.7 to +38.2 HP, and none of them survives Holm. "Did not move" is that margin verdict. It is not a statement that the cadence is inert. On the state it was trained on, the policy is sharper, the rounds are shorter, and it throws fewer fireballs. That is why Task 45 changed the bridge.

| rung | seat | difference [low, high] | Holm [low, high] | call |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0 | +35.7 [+12.4, +59.0] | [−6.9, +78.3] | indistinguishable |
| 1 | 1 | +35.0 [+11.6, +58.4] | [−7.8, +77.8] | indistinguishable |
| 5 | 0 | +16.7 [+1.3, +32.1] | [−11.4, +44.9] | indistinguishable |
| 5 | 1 | +12.8 [−8.1, +33.7] | [−25.4, +51.0] | indistinguishable |
| 6 | 0 | +2.5 [−8.9, +13.9] | [−18.4, +23.3] | indistinguishable |
| 6 | 1 | +1.7 [−13.3, +16.6] | [−25.6, +28.9] | indistinguishable |
| 8 | 0 | +38.2 [−2.9, +79.3] | [−36.9, +113.3] | indistinguishable |
| 8 | 1 | +12.2 [−28.0, +52.3] | [−61.2, +85.5] | indistinguishable |
| 9 | 0 | +34.5 [+11.8, +57.1] | [−6.9, +75.9] | indistinguishable |
| 9 | 1 | +11.7 [−11.0, +34.4] | [−29.7, +53.2] | indistinguishable |

  `tools/gate.py --reports eval/reports/f7-cadence/f7-11-d8/`. Same step budget as Task 43's `f7-11-d8`: `train.total_timesteps` 100_000_000. Beside that transcript.

```
clause 1 (tripwire): PASS
clause 2 (discrimination): PASS
  {'bot': 1, 'seat': 0, 'candidate_margin': {'high': 712.3265429535445, 'low': 678.9987582512747, 'mean': 695.6626506024096, 'n': 498}, 'baseline_margin': {'high': 20.05721586694164, 'low': -28.812235947262927, 'mean': -4.377510040160643, 'n': 498}}
  {'bot': 1, 'seat': 1, 'candidate_margin': {'high': 706.8467118775872, 'low': 675.474573262975, 'mean': 691.1606425702811, 'n': 498}, 'baseline_margin': {'high': -7.046647702998435, 'low': -55.88106314037506, 'mean': -31.46385542168675, 'n': 498}}
  {'bot': 5, 'seat': 0, 'candidate_margin': {'high': 1080.9474587172272, 'low': 1060.3617782305641, 'mean': 1070.6546184738957, 'n': 498}, 'baseline_margin': {'high': 568.7505637248753, 'low': 538.6269463152853, 'mean': 553.6887550200803, 'n': 498}}
  {'bot': 5, 'seat': 1, 'candidate_margin': {'high': 1018.1043439399411, 'low': 987.8635275460026, 'mean': 1002.9839357429719, 'n': 498}, 'baseline_margin': {'high': 547.735619735958, 'low': 515.6700027540018, 'mean': 531.7028112449799, 'n': 498}}
  {'bot': 6, 'seat': 0, 'candidate_margin': {'high': 981.3732703853937, 'low': 965.0845609399075, 'mean': 973.2289156626506, 'n': 498}, 'baseline_margin': {'high': 694.5251570897226, 'low': 664.4065698179079, 'mean': 679.4658634538152, 'n': 498}}
  {'bot': 6, 'seat': 1, 'candidate_margin': {'high': 958.2506168728563, 'low': 936.3959694725253, 'mean': 947.3232931726908, 'n': 498}, 'baseline_margin': {'high': 687.9933637692699, 'low': 658.7937848251075, 'mean': 673.3935742971887, 'n': 498}}
  {'bot': 8, 'seat': 0, 'candidate_margin': {'high': 95.43520295657851, 'low': 36.96640346912432, 'mean': 66.20080321285141, 'n': 498}, 'baseline_margin': {'high': -424.8891051700366, 'low': -473.34784262112805, 'mean': -449.1184738955823, 'n': 498}}
  {'bot': 8, 'seat': 1, 'candidate_margin': {'high': 121.01214079296136, 'low': 65.81918450824347, 'mean': 93.41566265060241, 'n': 498}, 'baseline_margin': {'high': -409.0987368760914, 'low': -456.02576111587655, 'mean': -432.56224899598396, 'n': 498}}
  {'bot': 9, 'seat': 0, 'candidate_margin': {'high': 956.5771597374196, 'low': 923.1296675718174, 'mean': 939.8534136546185, 'n': 498}, 'baseline_margin': {'high': 563.6889926062443, 'low': 526.6925334981734, 'mean': 545.1907630522088, 'n': 498}}
  {'bot': 9, 'seat': 1, 'candidate_margin': {'high': 1001.2181563307681, 'low': 968.8099561190311, 'mean': 985.0140562248996, 'n': 498}, 'baseline_margin': {'high': 656.8206983226527, 'low': 620.6652454524477, 'mean': 638.7429718875502, 'n': 498}}
  qualifying rungs: [1, 5, 6, 8, 9]
clause 3 (progression): REFUSE
  no --match report given
clause 4 (external anchor): REFUSE
  no --zoning report given
clause 5 (exploitability): REFUSE
  recorded by hand in FINDINGS.md per D6's qualifier, not computed here
clause 6 (five watched matches): REFUSE
  recorded by hand in FINDINGS.md (five paragraphs), not computed here

F7 passes when clauses 1-3 hold: NOT YET
```

  The two controls, same comparison, frame minus decision, each a family of 180. Reports: `eval/reports/f7-cadence/f7-17b-hist0/` (`328b66a`) and `eval/reports/f7-cadence/f7-17b-ctrl/` (`684371c`). Each names the same checkpoint as its decision directory. "Did not move" is `f7-11-d8`'s verdict and `f7-17b-hist0`'s. It is not a property of the cadence. On `f7-17b-ctrl` seven `M` cells moved up after Holm, +30 to +78 HP, no `W` cell, the same direction as d8's uncalled diffs. `ctrl` and d8 get sharper at frame cadence (entropy lower on 20 of 20). `hist0` gets duller (entropy higher on 20 of 20).

| arm | `M` cells called after Holm | sign of the diffs | widest Holm interval |
| --- | ---: | --- | --- |
| `f7-11-d8` | 0 of 20 | qualifying diffs +1.7 to +38.2 | rung 8 seat 0 [−36.9, +113.3] |
| `f7-17b-hist0` | 0 of 20 | −30.7 to +27.1, both signs | rung 8 seat 1 [−102.4, +41.0] |
| `f7-17b-ctrl` | 7 of 20, all better | −10.1 to +78.2 | rung 8 seat 0 [−14.2, +129.7] |

  `f7-17b-ctrl`, the seven called cells. Rung 8 stays indistinguishable, Holm [−14.2, +129.7] seat 0 and [−30.7, +108.2] seat 1. Win rate on that rung at frame is 0.40 / 0.45.

| rung | seat | difference [low, high] | Holm [low, high] | call |
| ---: | ---: | ---: | ---: | --- |
| 1 | 0 | +78.2 [+51.1, +105.3] | [+28.8, +127.5] | better |
| 1 | 1 | +55.5 [+27.0, +84.0] | [+4.7, +106.3] | better |
| 3 | 0 | +60.0 [+38.1, +81.8] | [+20.2, +99.7] | better |
| 5 | 0 | +68.1 [+48.5, +87.7] | [+32.1, +104.2] | better |
| 5 | 1 | +60.0 [+37.6, +82.4] | [+19.3, +100.7] | better |
| 6 | 1 | +30.0 [+14.6, +45.4] | [+2.5, +57.5] | better |
| 9 | 1 | +44.0 [+20.4, +67.6] | [+2.1, +86.0] | better |

  `hist0` against `ctrl`, both at frame, family of 180. `M`: 17 of 20 better. The three indistinguishable cells are rung 3 seat 1 −34.7, Holm [−80.6, +11.2]; rung 7 seat 0 +17.0, Holm [−3.7, +37.7]; rung 7 seat 1 −10.9, Holm [−43.4, +21.5]. Rung 8 is +270.0, Holm [+197.0, +343.1] seat 0 and +280.3, Holm [+208.4, +352.2] seat 1. `W`: 4 of 20 better, rungs 1 and 8, both seats (rung 8: 0.576 vs 0.404 and 0.620 vs 0.446). Those two frame directories are the sweep's reference from here.

- **Task 46, the reproduction check (2026-09-30).** One rented box, no training: `tools/vast.py --ladder f7-11-d8`, instance 53442167, pin `a5d4df8`. The box cloned at the pin, ran `make gate`, fetched `origin/run/f7-11-d8`, staged its checkpoint directory, built its own `env_eval`, and laddered the same checkpoint (`1993268a1fdb…`, `0000000099614720.bin`) at the baseline's settings and frame cadence into `eval/runs/f7-11-d8/ladder/`, pushed that as `473294c` on the run branch, and was destroyed after the sums checked here. The ladder took 9,014 s, two and a half hours, on 12 vCPU; the whole job about 2 h 40 min at about $0.075 an hour. The VM adopted the twenty cells into `eval/reports/f7-box/f7-11-d8/` (`adopted 20 cells from run/f7-11-d8`, nothing spawned).

  **Box and VM ladders are interchangeable.** `compare.py --a eval/reports/f7-box/f7-11-d8 --vs eval/reports/f7-cadence/f7-11-d8`, frame against frame, family of 180: every `M` and `W` difference is exactly +0.0, all 180 tests indistinguishable, and a direct read of the cells finds every result's mean and n identical on all twenty. The two machines share nothing but the source: the box is an Intel i5-10400F, 12 vCPU, `cc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0`, ladder binary sha256 `14e6d861a49f…`; this VM is an AMD EPYC 9354P, 4 vCPU, `cc (Ubuntu 13.3.0-6ubuntu2~24.04.1) 13.3.0` (its cells predate `setup.host` and `setup.binary_sha256`). Step 4 compares box and VM ladders freely, and each arm's ladder comes home on its run branch.

  Three rentals failed first, about ten cents in all, each a tooling fault now fixed and self-tested (PHASE7 Task 46, follow-up): one machine that never accepted the SSH key; the ladder-only job copying the `.bin` without its `.json` sidecar, with the loader's refusal swallowed; and a synchronous SSH session for a two-hour command, which the port mapping dropped after fifty minutes so that nineteen finished cells were never written. The ladder now runs detached on the box and is polled, like the trainer.

- **Step 4, the sweep (2026-09-30).** `sweeps/f7-step4.json`, pin `28b3b12`, six arms on one box (Xeon Gold 6430, A16, 128 vCPU): trained, collected and captured in 4.5 to 26 minutes each; every on-box ladder failed on two tooling faults, so the six ladders ran afterwards as one `vast.py --ladder` job on a second box (EPYC 7C13 slice, 37 effective threads, $0.117/h), about 30 minutes per arm, and were adopted into `eval/reports/f7/<id>/` at frame cadence. Every comparison below is frame against frame, family of 180, Holm-adjusted. Verdicts are in `eval/research/<id>/verdict.json`.

  **The seed floor is a fork, not a spread.** Delay 8 at 100M on seeds 74 and 75 against seed 73 (`eval/reports/f7-cadence/f7-11-d8/`):

  | comparison | `M` called | rung 8, seat 0 / seat 1 | range on qualifying rungs |
  | --- | ---: | ---: | ---: |
  | seed 75 minus seed 73 | 1 better, 2 worse, 17 indistinguishable | −10.3 [−84.2, +63.6] / +9.8 [−58.2, +77.8] | −14 to +31 |
  | seed 74 minus seed 73 | 18 worse, 2 indistinguishable | −392.4 [−464.3, −320.5] / −407.6 [−475.5, −339.7] | −145 to −431 |
  | seed 74 minus seed 75 | 18 worse, 2 indistinguishable | −382.1 [−454.0, −310.1] / −417.4 [−483.7, −351.1] | −144 to −462 |

  Seeds 73 and 75 agree to within about 30 HP; seed 74 sits 150 to 460 HP below both on every qualifying rung and loses four `W` cells. Its training record said so before any ladder ran: `entropy_in_range` 3.552 at 100M against 3.423 and 3.414, `episode_length` 2523 against 1984 and 1798, on-box `bot_eval_mean_perf` 0.868 against 0.958 and 0.954. So a run lands in one of two basins, and one of three did. Every Task 43 call was one seed: delay 8 over delay 14 (+237 / +254 on rung 8) and pool-off over the control (+300 / +350) are smaller than the basin gap and larger than the within-basin spread. They stand as what seed 73 did. A config comparison from here is several seeds per config, read against the training record first, because ninety seconds of training already says which basin a run is in. The two seed arms' frozen predictions (learn at all, against `f7-shakedown`) both held.

  **Pool off at delay 8 is a wash.** `f7-s4-d8-nopool` (delay 8, `selfplay.enabled 0`, 100M; a good-basin run: entropy 3.375, episode length 1787) against seed 73: 2 `M` better (rung 1 seat 0 +40.8, rung 9 seat 0 +62.0), 4 worse (rung 7 seat 1 −100.2, rung 3 seat 1 −72.9, rung 7 seat 0 −24.3, rung 4 seat 0 −12.5), 14 indistinguishable, every `W` indistinguishable. Rung 8 is −47.7 [−119.0, +23.7] and −23.0 [−94.2, +48.2]. The prediction (rung 8 up) failed. The +300 HP that removing the pool bought at delay 14 (`f7-17b-hist0` against `f7-17b-ctrl`) does not add on top of delay 8. Against seed 75 the picture is the same (rung 8 −37.4 / −32.8, rung 7 seat 1 −103.0).

  **The mask curriculum did not help at 100M.** `f7-gas` (the control plus `env.gas_frames 8000`) against `f7-s4-d8-nopool`: 7 `M` worse (rung 9 seat 0 −74.2, rung 6 −30.2 / −37.7, rung 2 −19.1 / −19.0, rung 4 −11.7 / −14.3), 13 indistinguishable, none better; every `W` indistinguishable; rung 8 +2.8 [−73.8, +79.4] and −32.2 [−110.4, +46.0]. The prediction failed. Behaviour: `fireballs_per_round` lower on 14 cells and `entropy_in_range` lower on 9. The transitions, from the console (PHASE8 Task B3): level 2 (8 actions) to epoch 56 at 29.4M steps, `entropy_in_range` 1.949 against ln 8 = 2.079, every round timing out at 3600 frames; level 1 (25 actions) from epoch 71 at 37.2M, entropy 3.012 against ln 25 = 3.219, rounds finishing in 963 frames; native from epoch 125 at 65.5M, entropy 3.068 rising to 3.438 by epoch 150 and settling at 3.352 at epoch 189, episode length 1678. Each unlock landed near-uniform over the new actions and the policy then sharpened; by the end it looked like its control (3.375, 1787) and laddered a little below it. The run manifest's `final` block for this arm (entropy 2.555, `gas_level` 1.402) is not the end of training: the trainer's end-of-run evaluation makes fresh envs, whose clocks start at level 2, so it evaluated under the curriculum. The capture passes `--env.gas_frames=0`; that evaluation should too.

  **1B with the pool off is worse than 100M with the pool off.** `f7-s4-nopool-1b` (`selfplay.enabled 0`, the ini's delay 14 and 1B, seed 73; training end entropy 3.473, episode length 2089) against `f7-17b-hist0` at frame (`eval/reports/f7-cadence/f7-17b-hist0/`): 18 `M` worse, 2 indistinguishable, none better; 3 `W` worse. Rung 8 is −247.6 [−316.9, −178.2] seat 0 and −292.8 [−362.6, −223.0] seat 1, with win rate 0.416 against 0.576 and 0.378 against 0.620; rung 1 −226.8 / −223.2, rung 5 −166.5 / −150.6, rung 6 −115.9 / −99.3, and even rung 0 −57.4 / −47.5. The prediction (rung 8 up) failed. With the pool on, 100M to 1B was flat and lost rung 0 (`f7-17b-run` against `f7-17b-ctrl`); with the pool off, ten times the steps is a loss on every rung but one. One seed, so a basin draw cannot be excluded, but its training record (3.473, 2089) sits between the good basin and seed 74's rather than in seed 74's, and the loss is on every rung rather than the fork's pattern of a few hundred HP on the qualifying rungs only. The simplest reading is that self-play against nothing but the current policy drifts once it has beaten the bots: more steps past 100M make it worse against them.

  **The curriculum at 1B is the worst policy in the sweep.** `f7-gas-1b` (delay 8, pool off, `gas_frames 80000`, 1B) against `f7-s4-nopool-1b`: 18 `M` worse, 2 indistinguishable, 5 `W` worse; rung 8 −297.1 [−363.2, −230.9] / −291.3 [−356.1, −226.4], rung 1 −531.5 / −535.3, rung 5 −360.4 / −293.5, rung 9 −340.1 / −286.2. Against the 100M control `f7-s4-d8-nopool` it is −444.2 / −508.4 on rung 8 and −751.5 / −719.5 on rung 1. The prediction failed. The transitions: level 2 to epoch 56 (29.4M), entropy 1.971, rounds timing out; level 1 from epoch 642 (336.6M), entropy 3.012, rounds 1520 frames; native from epoch 1250 (655.4M), entropy 3.110; and then, over the last 345M steps at the native level, entropy rose to 3.574 and rounds lengthened to 2983 frames by epoch 1907. It ended nearer uniform than seed 74 did. Sixty episodes per env in the coarse levels did not make a curriculum; they made a policy that, once everything was unlocked, drifted the way the 1B pool-off arm did, further.

  **What step 4 settled.** Six frozen predictions: the two seed arms held (they learned), the other four failed. (1) The seed floor is a fork of about 400 HP on the qualifying rungs, one seed in three; within a basin two seeds agree to about 30 HP; the training record at 100M says which basin a run is in. (2) Pool-off does not add to delay 8. (3) With the pool off, 1B is worse than 100M on every rung but one. (4) The mask curriculum does not help at 100M and hurts at 1B. Delay 8, pool on or off, seed 73 or 75, 100M, remains the best-known configuration, and its rung-8 margin is about +65 to +120 HP at frame cadence with the win rate near 0.58. The next lever is not steps and not the action space; it is whatever keeps self-play from drifting past 100M, and any test of it is several seeds per config.

  **Tooling that broke on the way, all fixed and self-tested in the commits between `1735f2c` and `581a1bb`:** the sweep's ladder step pointed at the trainer's checkpoint directory (no sidecar); the ladder's dirty check counted the frozen proposal, then the adopted cells; `tail -c` on the box-drawing console tore a UTF-8 character and the strict decode ended the first launch; the dry-run re-checked box day's stale sweep file; 36 threads of an E5-2686 v4 laddered slower than 12 threads of an i5 (the chooser now skips those Xeon generations and ranks by thread-GHz per dollar); a background job ignores SIGINT (SIGTERM now runs the same cleanup); a bare `--vs` id now follows the arm's cadence. Cost of the night: about $1.50 across seven rentals.

- **The seed fork, nine seeds (2026-10-01).** `sweeps/f7-seeds.json`, pin `21ad5b3`: seeds 76 to 81 of delay 8 at 100M, each trained, collected and laddered on one box (i9-14900HX, 32 threads, about 50 minutes per arm all in) and adopted into `eval/reports/f7/<id>/` at frame cadence; with seeds 73, 74 and 75 from before, nine. All six frozen predictions (learn at all, against `f7-shakedown`) held. Each seed against seed 73 (`eval/reports/f7-cadence/f7-11-d8/`), frame against frame, family of 180:

  | seed | `entropy_in_range` at 100M | `episode_length` | on-box `bot_eval_mean_perf` | rung 8 seat 0 | rung 8 seat 1 | `M` better / worse / indist. |
  | ---: | ---: | ---: | ---: | ---: | ---: | --- |
  | 73 | 3.423 | 1984 | 0.958 | reference | reference | |
  | 76 | 3.335 | 1581 | 0.963 | +63.4 [−9.4, +136.3] | +38.4 [−30.1, +106.8] | 5 / 3 / 12 |
  | 79 | 3.389 | 1800 | 0.963 | +44.8 [−28.0, +117.7] | +41.8 [−29.9, +113.5] | 4 / 0 / 16 |
  | 81 | 3.386 | 1737 | 0.958 | +24.8 [−49.1, +98.7] | +37.9 [−30.3, +106.1] | 3 / 2 / 15 |
  | 75 | 3.414 | 1798 | 0.954 | −10.3 [−84.2, +63.6] | +9.8 [−58.2, +77.8] | 1 / 2 / 17 |
  | 77 | 3.372 | 1824 | 0.948 | −58.7 [−130.0, +12.6] | −23.2 [−91.4, +45.1] | 0 / 13 / 7 |
  | 80 | 3.363 | 1633 | 0.945 | −50.7 [−121.9, +20.5] | −74.1 [−142.7, −5.5] worse | 3 / 8 / 9 |
  | 78 | 3.363 | 1856 | 0.943 | −57.1 [−130.7, +16.4] | −88.7 [−160.8, −16.7] worse | 0 / 12 / 8 |
  | 74 | 3.552 | 2523 | 0.868 | −392.4 [−464.3, −320.5] worse | −407.6 [−475.5, −339.7] worse | 0 / 18 / 2 |

  Intervals are Holm. Three things the table says. First, the fork is one seed in nine: seed 74 alone sits about 400 HP down on rung 8 and loses `W` cells; the other eight span about −90 to +63 on rung 8, a floor of roughly ±75 HP for a one-seed comparison on that rung, and up to about 110 HP on the easier rungs (seed 77 on rung 3, seeds 77 and 81 on rung 0). Second, the sorter is the on-box bot evaluation at the end of training, not the entropy: `bot_eval_mean_perf` at or above 0.953 is the top five, 0.943 to 0.948 is the three that ladder 50 to 90 HP lower on rung 8, and 0.868 is the fork; `entropy_in_range` orders them differently (seeds 77, 78 and 80 are sharper than seed 73). That evaluation is seven rungs of 500 games, free with every run on the box, so a run's standing is known within minutes of training. Third, by that same sorter the earlier phase's controls were fork runs: `f7-17b-ctrl` scored 0.900 and `f7-17b-run` 0.916, beside seed 74's 0.868 and below every one of the eight. Delay 8 over delay 14 (`f7-11-d14` is the ctrl checkpoint) and pool-off over the control were good-basin runs measured against a fork run. What those knobs do inside the basin is unmeasured.   The rung-8 reference for delay 8 at 100M is now eight seeds: margin about +65 to +120 HP on seat 0 and the win rate near 0.58, with seed 74 outside it.

  The same eight, read as groups (2026-10-01). `compare.py --a eval/reports/f7-cadence/f7-11-d8,f7-s4-d8-s75,f7-seeds-s76,f7-seeds-s79,f7-seeds-s81 --vs f7-seeds-s77,f7-seeds-s78,f7-seeds-s80`, frame against frame, Welch on the seed means, family of 180. `f7-11-d8` is seed 73's frame ladder. The sorter, which the test prints and does not apply:

  ```
  seed f7-11-d8  bot_eval_mean_perf 0.958  rung-8 M seat 0 +66.2
  seed f7-s4-d8-s75  bot_eval_mean_perf 0.954  rung-8 M seat 0 +55.9
  seed f7-seeds-s76  bot_eval_mean_perf 0.963  rung-8 M seat 0 +129.6
  seed f7-seeds-s79  bot_eval_mean_perf 0.963  rung-8 M seat 0 +111.0
  seed f7-seeds-s81  bot_eval_mean_perf 0.958  rung-8 M seat 0 +91.0
  seed f7-seeds-s77  bot_eval_mean_perf 0.948  rung-8 M seat 0 +7.5
  seed f7-seeds-s78  bot_eval_mean_perf 0.943  rung-8 M seat 0 +9.1
  seed f7-seeds-s80  bot_eval_mean_perf 0.945  rung-8 M seat 0 +15.5
  ```

  All 180 cells are indistinguishable. Rung 8 `M` is +80.1 [+42.4, +117.8] on seat 0 and +87.6 [+15.4, +159.8] on seat 1 before Holm, and [−72.8, +233.0] / [−425.0, +600.2] after (`p` 0.00372 and 0.0315, `p_adj` 0.659 and 1). The raw seed-mean interval excludes zero on 12 cells; the smallest adjusted p in the family is that 0.659. The top group itself runs from +55.9 to +129.6 on rung 8 seat 0, and that spread is the variance the test uses. The within-basin gap is about 80 HP on rung 8, and the adjusted test leaves it indistinguishable.

- **The pool as a pool (2026-10-01).** `sweeps/f7-pool.json`, pin `525e1e8`: delay 8 at 100M with `selfplay.opp_timeout_steps 20000000` (five opponent rotations in the run) and `base.checkpoint_interval 19` (a checkpoint about every 10M steps, about ten for the pool against `max_size 16`), on seeds 73, 75 and 76, each against the same seed with the committed pool (one opponent for the whole run, the random initial weights). Trained, collected and laddered on one box (i9-14900HX, about 50 minutes per arm), adopted at frame cadence. Frame against frame, family of 180, Holm intervals:

  | seed | rotating pool: `bot_eval_mean_perf` | committed pool: same | rung 8 seat 0 | rung 8 seat 1 | `M` better / worse / indist. | `W` |
  | ---: | ---: | ---: | ---: | ---: | --- | --- |
  | 73 | 0.943 | 0.958 | −141.7 [−216.5, −67.0] worse | −181.8 [−255.5, −108.0] worse | 0 / 10 / 10 | 1 worse |
  | 75 | 0.957 | 0.954 | −16.9 [−92.7, +58.9] | −50.3 [−122.4, +21.8] | 0 / 2 / 18 | none |
  | 76 | 0.952 | 0.963 | −70.6 [−144.7, +3.6] | −39.6 [−109.8, +30.6] | 3 / 4 / 13 | none |

  All three predictions (rung 8 up) failed. On seed 73 the rotating pool is a clear loss, past the ±75 one-seed floor on rung 8 and called on both seats, with rungs 1, 3, 5 and 9 down 50 to 100 as well. On seed 75 it moves nothing. On seed 76 it is down 40 to 70 on rung 8, inside the floor, and net slightly worse. No seed gained. So a pool that rotates through the run's own recent checkpoints is at best neutral against the bots at 100M, and the committed pool's single random opponent was not what held the control back: by the nine-seed sorter, `f7-17b-ctrl` was a fork run. The pool is not the lever. What remains open is the drift past 100M with the pool off (`f7-s4-nopool-1b`), which this did not test; a rotating pool at 1B with three seeds is the natural next arm if the pool is pursued at all.

- **Drift at delay 8, and the pool at 1B (2026-10-01).** `sweeps/f7-drift.json`, pin `b3b22a1`: six arms of 1B steps at delay 8 on seeds 73, 75 and 76, trained, collected and laddered on one box between 05:59 and 12:51 UTC (14 to 26 minutes of training and 38 to 67 minutes of ladder per arm), adopted into `eval/reports/f7/<id>/` at frame cadence. `f7-drift-nopool-s<seed>` is `selfplay.enabled 0` at 1B, the step-4 arm `f7-s4-nopool-1b` moved from delay 14 to delay 8 and run on three seeds; its frozen prediction was a *decrease* on rung 8 against the same seed at 100M (`f7-11-d8`, `f7-s4-d8-s75`, `f7-seeds-s76`), which is the drift hypothesis stated as a test. `f7-drift-pool-s<seed>` is the rotating pool of "The pool as a pool" (`opp_timeout_steps 20000000`, `checkpoint_interval 19`) at 1B; its prediction was an increase on rung 8 against the same seed's pool-off 1B arm. All six held. Frame against frame, family of 180, Holm intervals; `M` is the HP margin, `W` the win rate.

  | seed | arm | vs same seed at 100M: rung 8, seat 0 / seat 1 | `M` better / worse / indist. | `W` called | vs pool-off 1B twin: rung 8 | `M` b / w / i | `bot_eval` |
  | ---: | --- | --- | --- | --- | --- | --- | ---: |
  | 73 | pool off, 1B | −122.7 / −106.8 (rung 0 −235.8 / −244.2) | 0 / 12 / 8 | 2 worse | | | none |
  | 75 | pool off, 1B | −396.1 / −422.3 (rung 1 −415.3 / −435.4) | 0 / 20 / 0 | 4 worse | | | none |
  | 76 | pool off, 1B | −498.1 / −448.5 (rung 1 −456.5 / −425.9) | 0 / 20 / 0 | 4 worse | | | none |
  | 73 | rotating pool, 1B | **+247.7 / +208.1** (rung 1 +127.5 / +127.0, rung 0 −68.3 / −64.3) | 12 / 2 / 6 | rung 8 better both seats, 0.763 / 0.743 against 0.574 / 0.586 | +370.4 / +315.0 | 19 / 0 / 1 | 0.991 |
  | 75 | rotating pool, 1B | −234.5 / −237.8 (rung 1 −204.9 / −234.1) | 2 / 15 / 3 | 4 worse | +161.6 / +184.6 | 19 / 0 / 1 | 0.914 |
  | 76 | rotating pool, 1B | −129.3 / −104.3 (rung 0 −23.8 / −22.1) | 0 / 9 / 11 | none | +368.7 / +344.2 | 18 / 0 / 2 | 0.953 |

  **Self-play against nothing but the current policy gets worse past 100M on every seed.** The step-4 arm had shown it once, at delay 14, on one seed. At delay 8 it holds on three: 110 to 500 HP on the hardest bot, and on seeds 75 and 76 every one of the twenty `M` cells and four `W` cells is worse, including the idle bot on rung 0. Seed 73 drifted least and most oddly, losing 240 HP against the idle bot and nothing against the random one.

  **A pool that rotates stops most of it, on every seed.** Against its pool-off twin, which shares the seed, the budget and the learning-rate schedule, each rotating-pool arm is better on 18 or 19 of 20 `M` cells and by 160 to 370 HP on rung 8. That is the clean comparison in this sweep and it is the first configuration change in the record that moved three seeds the same way. Against the 100M reference the three land at +248, −129 and −235 on rung 8: one seed above anything in the record (`f7-drift-pool-s73` wins 76% against the strongest bot where the reference wins 58%), two below it. The on-box `bot_eval_mean_perf` at the end of training ordered them before any ladder ran (0.991, 0.953, 0.914 against +314, 0, −179 on rung 8 seat 0); the pool-off arms do not produce that number, since the trainer's bot evaluation is part of self-play. Seed groups (`compare.py` with three ids a side, Welch on seed means): rung 8 seat 0 means are +84 for the 100M reference, −255 for pool-off 1B and +45 for the rotating pool at 1B, and every cell of every pairing is indistinguishable, because three seeds a side at this spread gives intervals of ±500 HP. Three against three cannot call a 300 HP difference; the per-seed pairs above can and did.

  **Two caveats, both from `ARCHITECTURE_REVIEW.md`.** The trainer cosine-anneals the learning rate over each run's own budget, so a 1B run spends its first 100M steps at nearly full learning rate while a 100M run has finished annealing: every "1B against 100M" row above compares two schedules, not a continuation. The pool-against-no-pool rows share a schedule and do not have this caveat. And every arm here, like every arm before it, trained and laddered with the neutral action that replays the previous macro's last two keys (review finding 1); the Java bridge does not, so none of these numbers is yet a real-game number.

  **What this settles.** Six frozen predictions, six held. The pool is a lever after all, at 1B, where the step-4 and nine-seed arms could not have seen it because the committed pool never rotated inside 100M. The reference configuration does not change: delay 8 at 100M with the committed settings, read across the eight good seeds. The rotating pool at 1B is the one configuration that has produced a policy above that reference, on one seed of three, and it is the first candidate for the review's within-run milestone ladders (Stage 5) once the control contract is fixed (Stage 1) and the reference re-baselined.

- **Task 10, five matches watched (2026-09-29).** MacBook Pro (Apple Silicon), `tools/run_local.sh`, `f7-11-d8` (`1993268a1fdb…`) at frame cadence (Task 45), seeds 1 to 5, one match of three rounds each against `MctsAi23i`, the policy in seat 0. One combined impression, written and committed before the bridge report was read; the five matches were not distinguished from each other, so this is one paragraph where clause 6 asks for five. It fought well and won, with a lot of visible randomness in its movement, consistent with the checkpoint's `sample` mode: every decision is a draw from the policy, and the ladder measures it the same way. It handled a jumping opponent well, countering the jump-ins rather than trading with them. It blocked, and blocked competently. No throw was seen in fifteen rounds, and no super; the super costs 150 energy and is rare by design, but throws are cheap and legal on most frames, so their absence says the policy has not learned to use them. The watcher did not have a clear expectation that went unmet. The metric, read after the above was committed (`766ec49`): `tools/eval_bridge.py --games 30` on the same Mac, the same checkpoint, thirty three-round matches against `MctsAi23i`, seed 1. Win rate 0.967 [0.833, 0.994] and summed HP margin +561 [+499, +623], n = 30, confirm "fought well and won"; the real-game margin is the same as arm B's Task 14 figure (+568 [518, 618], n = 40) to within the intervals. One number the watcher did not remark on: `time_cornered` 0.373 [0.353, 0.393] against `MctsAi23i`, against 0.233 [0.206, 0.260] in the same run against `MctsAiZoning`, so it fights `MctsAi23i` from the corner more than a third of the time and wins anyway. Throws and the super have no bridge metric, so the "none seen" claim is unconfirmed. Reports: `eval/reports/20260929T*-bridge-checkpoint-vs-MctsAi23i.json` and `…-vs-MctsAiZoning.json`, on the Mac; `eval/reports/` is not tracked.

- **Clause 4 for `f7-11-d8`, recorded.** From the same run: win rate against `MctsAiZoning` 0.867 [0.703, 0.947], n = 30, against `R_zoning` 0.455 [0.387, 0.524]. Intervals do not overlap: **cleared**. n is 30, below the 200 D4 asks for; a 200-game run with `--checkpoint-dir` is the number to quote if this checkpoint is ever the one that ships. Every `gate.py` transcript above says `clause 4: REFUSE` because no `--zoning` report was given; this bullet is that record, by hand.

## F3 quirks

- The verified engine retains frame t−14 and no older frame. The requested
  sweep's 20-frame row therefore records `effective_delay=14` in
  `env/DELAY_SWEEP.csv` rather than inventing a second environment delay
  buffer; the requested and effective values remain separate in the artifact.

## F2 quirks

- The extra `cov_air_623_lud_zen` scenario uses raw controller input for the
  malformed long-623 and opposing-direction probes, because `CommandCenter`
  intentionally cannot emit those invalid histories.

## Stage 1 control contract

- Task 1.1 (2026-10-01): `fice_action_keys` now clears all three macro slots for every valid index, including neutral. Training and the CPU ladder reused `latched_keys`, so neutral could replay the last two keys of the preceding three-frame special; the bridge allocates a fresh array and did not. That is a train/CPU-ladder versus bridge mismatch. Its performance impact has not been measured. The eval smoke pin `check_seat_telemetry` was re-measured because this changes random-versus-bot W and M (`c7d96ac76673…`). Historical reports and `eval/baseline.json` were not rewritten.
- Task 1.2 (2026-10-01): a round is the recurrent and controller boundary in the environment, the CPU ladder, and the bridge. `decision_tick` restarts at each round; `tick` still counts the whole match, so episode length still spans every round. A nonterminal round restart clears both latched actions and all six key bytes, and the ladder resets each loaded checkpoint there without touching its sampling RNG. The bridge `round_end` resets recurrent state, keys, the emitted key, decision phase, and the delayed frame, and keeps call records, latency samples, and the checkpoint sampling RNG. A one-round run keeps the previous cadence because `decision_tick` stays equal to `tick`. The effect on ladder margins has not been measured. `check_seat_telemetry` was re-measured again because a three-round random ladder changes (`ac051d9d3f7f…`). Historical reports and `eval/baseline.json` were not rewritten.

## Stage 2 · what the corrected learner can solve (2026-10-02)

`sweeps/s2.json`, pin `febba3d` (after Stage 1). Six 100M arms at delay 8
on seeds 73, 75 and 76, trained, collected and laddered on one box between
22:44 and 07:03 UTC. Each arm took about 90 s to train and 51 to 58 min to
ladder. All six were adopted into `eval/reports/f7/<id>/` at frame
cadence, and the comparisons are frame against frame. The Task 47 match
ran after `s2-ctrlfix-d8-s73`'s ladder (the clause-3 configuration). It was
stopped on the other five arms by hand, on Henry's go: the checkpoints it
would have compared are on each run branch and can be replayed on the VM.

- **Task 2.1, the corrected reference.** `s2-ctrlfix-d8-s<seed>` uses the
  reference configuration (delay 8, 100M, dense HP reward, gae_lambda 0.99,
  native actions, the committed pool) under the Stage 1 contract. Each
  arm's frozen prediction was an increase on rung 8 over the same seed
  trained and laddered before Stage 1. That is a whole-contract
  comparison, not a paired one, because the fixes change the whole
  training path.

  | seed | old contract, rung-8 M seat 0 | corrected | per-seed call (seat 0 / 1) | verdict | bot_eval |
  | ---: | ---: | ---: | --- | --- | ---: |
  | 73 (`f7-11-d8`) | +66.2 | −26.6 | −92.8 / −93.2, 12 of 20 M worse, none better | failed | 0.954 |
  | 75 (`f7-s4-d8-s75`) | +55.9 | +200.7 | +144.8 / +104.5, 17 of 20 M better, 1 worse | held | 0.977 |
  | 76 (`f7-seeds-s76`) | +129.6 | −56.2 | −185.8 / −199.0, 14 of 20 M worse, none better | failed | 0.929 |

  As groups (Welch on seed means, family of 180), corrected minus old on
  rung 8 is −44.6 [−363.5, +274.3] at seat 0 and −62.6 [−409.5, +284.4] at
  seat 1. W on rung 8 is 0.558 / 0.572 against 0.578 / 0.594. All 20 `M`
  cells are **indistinguishable**. The Stage 1 fixes did not measurably
  change ladder strength at three seeds a side. The interval excludes only
  effects of several hundred HP. The corrected seeds spread wider (−56 to
  +201 on rung 8) than the old three (+56 to +130), and the on-box sorter
  ordered them correctly before the ladder ran. These three arms are the
  control from here, whatever their score, because they play the neutral
  the game plays and reset their memory each round. No old checkpoint is
  used as a control again.

- **Task 2.2, the stationary STRIKE diagnostic.** `s2-strike-d8-s<seed>`
  is one agent trained only against bot 8 (`num_agents 1`, `num_bots 1`,
  `bot_policy 8`, `selfplay.enabled 0`), matched to Task 2.1 in reward,
  model, optimizer, seed, action repeat and budget. It trains in seat 0 and
  is laddered in both seats. Pre-registered rule on rung-8 W: SOLVED if the
  lower 95% bound is above 0.80 in both seats, FAILED if the upper bound is
  below 0.60 in either.

  | seed | rung-8 W seat 0 | rung-8 W seat 1 | rung-8 M | vs corrected self-play twin |
  | ---: | --- | --- | --- | --- |
  | 73 | 0.992 [0.980, 0.997] | 0.992 [0.980, 0.997] | +886 / +899 | 12 M better, 7 worse; held |
  | 75 | 0.990 [0.977, 0.996] | 0.988 [0.974, 0.994] | +816 / +828 | 12 better, 8 worse; held |
  | 76 | 0.982 [0.966, 0.990] | 0.982 [0.966, 0.990] | +863 / +862 | 13 better, 5 worse; held |

  **SOLVED on all three seeds, in both seats.** As groups, STRIKE minus
  corrected self-play on rung 8 is +815.9 [+492.4, +1139.5] raw at both
  seats (p ≈ 0.007). Holm across 180 cells with two degrees of freedom a
  side calls it indistinguishable, which is the tool being honest about
  three seeds, not a doubt about a 0.99-versus-0.56 win rate. A seat-0-only
  trainee wins seat 1 just as often. It also generalises upward: every
  STRIKE seed wins every game on rungs 6, 7 and 9. Where it gives ground is
  the bottom of the ladder. Rung 1 (random) W is 0.90 to 0.92 against
  0.95 to 0.96 for self-play, and rung 0 M is about 215 HP lower, because
  it has never met an opponent that does nothing sensible.

  **Reading, per the plan's interpretation rule.** It is solved, while
  corrected self-play stays at 0.56 on the same rung. So this PPO, MinGRU,
  observation and action contract can learn a near-perfect policy against
  a fixed opponent in 100M steps. Self-play's weakness on rung 8 is not a
  capacity, observation or credit-horizon limit at this opponent's level.
  **Opponent distribution and nonstationarity are the leading problem.**
  Stage 6's panel and exploiter work moves up in priority. Leagues and
  populations are not ruled out. Observation v3 (Stage 3) is still the
  next build per the plan's gate, and it should be judged against this
  result: it is not what stands between self-play and rung 8.

- **Clause 3, and the phase verdict.** `s2-ctrlfix-d8-s73`'s final
  checkpoint (99,614,720 steps) against its previous one (49,807,360),
  `tools/eval_match.py`, 500 episodes per seat order at delay 8 and frame
  cadence. The self-check (final against itself, 600 episodes) scored
  0.518 [0.478, 0.558] and passed. The final scores 0.988 [0.978, 0.998]
  as seat 0 and 0.976 [0.963, 0.989] as seat 1 (implied), with a final-round
  HP lead of +214. `tools/gate.py --reports
  eval/reports/f7/s2-ctrlfix-d8-s73 --match <run/s2-ctrlfix-d8-s73:eval/runs/s2-ctrlfix-d8-s73/match.json>`:

  ```
  clause 1 (tripwire): PASS
  clause 2 (discrimination): PASS      qualifying rungs: [1, 5, 6, 8, 9]
  clause 3 (progression): PASS
  clause 4 (external anchor): REFUSE   no --zoning report given
  clause 5 (exploitability): REFUSE    recorded by hand
  clause 6 (five watched matches): REFUSE   recorded by hand
  F7 passes when clauses 1-3 hold: PASS
  ```

  **F7 passes, on `s2-ctrlfix-d8-s73`.** It is one policy that clears
  clauses 1 to 3 together, under the corrected control contract. Rung 8,
  where random loses by about 440 HP, is drawn: M −26.6 [−54.0, +0.9] /
  +0.2 [−28.5, +28.9]. Clauses 4 and 6 were recorded for `f7-11-d8`, a
  different checkpoint on the old contract. They are not gating. For the
  record to describe this policy, they are owed again on this checkpoint:
  the `MctsAiZoning` bridge run and five watched matches, both on the Mac.

- **Clause 6 for `s2-ctrlfix-d8-s73`, five matches watched
  (2026-10-05/06).** MacBook Pro (Apple Silicon), `tools/run_local.sh` at
  `7546d71`, the last observation-v2 commit. Checkpoint `0000000099614720.bin`
  (`cb05e096…`), extracted from `run/s2-ctrlfix-d8-s73`, at frame cadence.
  Seeds 1 to 5, one three-round match each against `MctsAi23i`, the policy
  in seat 0. The impression was written before the bridge report was read.
  As for `f7-11-d8`, it is one combined paragraph, not five.
  Rounds 2 and 3 looked better than round 1. That fits the Stage 1 round
  reset, under which every round starts from a fresh memory, but it is an
  impression, not a measurement. It fidgets in neutral rather than
  standing. No throw was seen, as before, and there is still no throw
  metric. It uses the fireball (`STAND_D_DF_FA/FB`) and the rising
  uppercut (`STAND_F_D_DFA/DFB`), both free specials. A super
  (`STAND_D_DF_FC`, 150 energy) was not confirmed. It is cornered, and
  fights out. It still counters jump-ins.
- **Clause 4 for `s2-ctrlfix-d8-s73`, recorded: cleared.** Run after the
  notes. `tools/eval_bridge.py --games 30 --seed 1` on the same Mac,
  commit and checkpoint as above, 30 three-round matches per opponent.

  | Opponent | W | HP margin (sum) | `time_cornered` | n |
  | --- | --- | --- | --- | ---: |
  | `MctsAiZoning` | 0.833 [0.664, 0.927] | +387 [+309, +465] | 0.271 [0.248, 0.294] | 30 |
  | `MctsAi23i` | 0.900 [0.744, 0.965] | +586 [+524, +647] | 0.385 [0.365, 0.406] | 30 |

  Against `R_zoning` 0.455 [0.387, 0.524], the `MctsAiZoning` interval
  does not overlap: **cleared**. Against `f7-11-d8`'s figures (0.867
  [0.703, 0.947] vs Zoning; 0.967 [0.833, 0.994], +561 [+499, +623] vs
  23i; cornered 0.233 / 0.373), every number is indistinguishable at n =
  30. The corrected-contract checkpoint transfers to the real game as
  well as the old one did. n is below D4's 200. A 200-game run is the
  number to quote if this checkpoint ships. Reports, on the Mac
  (`eval/reports/` is not tracked):
  `20261006T001155Z-bridge-checkpoint-vs-MctsAi23i.json` and
  `20261006T004422Z-bridge-checkpoint-vs-MctsAiZoning.json`.

## Stage 3 · Observation specification v3

Observation spec is version 3, 264 floats. Entries 0–209 are the v2 vector, including the empty flag at 209. Entries 210–212 are the facing wall distances and the floor distance. Entries 213–263 are the controller context: valid, phase, the one-hot of the last issued macro, and the seven bits of the last emitted key. An empty delayed frame still zeros 0–212 except entry 209, and still writes 213–263, because those describe the agent's own outputs.

The context is the most recently emitted key, not the macro being chosen. A decision frame's observation still holds the preceding emission; the new macro appears in the observation built after that key is sent. A round reset clears the context before the boundary observation, so that vector is invalid. `FICE_ABI_VERSION` stays 2. Controller state is a separate `FiceCtrl` argument, not a field of `FiceProtoView` or the version-1 wire record. A v2 sidecar is refused: width 210 names `obs_size`, and spec 2 at the current width names `obs_spec`.

`sweeps/s3.json` is the Task 3.4 comparison: seeds 73, 75, and 76, the Stage 2 reference settings, against `s2-ctrlfix-d8-s<seed>`. Trained 2026-10-06, results below. `base_commit` is `0c61cb3`, which contains this spec. The duplicate guard treats two commits with different `FICE_OBS_SPEC_VERSION` values as different arms, so these three are not the v2 controls.

### Task 3.4 · v3 against the corrected v2 reference (2026-10-06)

One rental: instance 54410499, RTX 4060 Laptop, 32 vCPU, $0.106/h, pin
`0c61cb3`. A first attempt died at `./build.sh fice` because
`_Static_assert` is not C++ (fixed in `0c61cb3`; `make cxx-check` is now
in the gate). All three arms trained to 100M, laddered on the box (20
cells each), and were adopted here. All three predictions held.

| Seed | Rung 8 M, seat 0 / 1: v2 `s2-ctrlfix` | v3 `s3-obsv3` | Rung 8 W, v2 → v3 | Other M cells |
| ---: | --- | --- | --- | --- |
| 73 | −26.6 / +0.2 | +350.5 [+323.7, +377.4] / +391.4 [+363.6, +419.1] | 0.50/0.52 → 0.78/0.77 | rungs 1, 5, 7, 9 better; rung 0 −11 to −14 (both win every game) |
| 75 | +200.7 / +207.8 | +802.9 [+783.2, +822.5] / +820.1 [+802.3, +837.8] | 0.69/0.69 → 0.97/0.97 | better on rungs 1–9 both seats; rung 0 indistinguishable |
| 76 | −56.2 / −67.3 | +819.7 [+797.5, +842.0] / +787.1 [+762.6, +811.5] | 0.49/0.51 → 0.96/0.95 | better on all 20 cells |

**As 3v3 groups** (Welch on seed means, 2 df), rung 8 M is +618.4 raw
[+69.0, +1167.8] (p 0.037) in seat 0 and +619.3 [+131.6, +1107.0] (p
0.026) in seat 1. The raw interval excludes zero in both seats. After
Holm over the 20-cell table, every cell is indistinguishable. Over the
plan's primary family alone (rung 8, both seats), Holm gives p_adj 0.053
in both. That is just above 0.05, so by the pre-registered statistics
the group result is **not significant**, by a hair. What the test cannot
use is that the groups separate completely. Every v3 seed beats every v2
seed on rung 8 in both seats: the lowest v3 seed, +351, is above the
highest v2 seed, +208. Each seed's own interval is hundreds of HP clear
of its twin's. With three seeds and one v2 seed at +201, Welch at 2 df
has almost no power. That is a property of the design, not of the
effect. The honest wording is: **every seed improved by 377 to 876 HP
on rung 8, and the three-seed test is underpowered and does not reach
0.05 after correction.**

Two of three v3 self-play seeds (75, 76) reach rung-8 W 0.95–0.97 and
M ≈ +800. That is close to the stationary STRIKE diagnostic, 0.98–0.99
and +816 to +899, which trained only against that bot. Stage 2 read the
STRIKE result as "the opponent mix is the limit". With the agent able
to see its own last action and the walls, most of that gap closes
without changing the opponent mix. Seed 73 is the exception at +351 /
+391. Ladder mean perf: v3 0.983 / 0.999 / 0.999, against v2 0.954 /
0.977 / 0.929.

**CPU/GPU agreement fell below the bar, and the cause is the trainer's
bfloat16.** `verify_here` scored the bf16 capture on `s3-obsv3-d8-s73`
at 0.9748 on n = 1152, below 99%. The launcher therefore left the box
up. (Its message says "sha256 mismatch" for every verify failure; the
checksums themselves all pass.) The diagnosis, on the same box and
checkpoint (`a285288f…`):

- **All 29 misses are top-2 swaps.** In every one, the GPU's action is
  the CPU's runner-up. They are isolated single frames, spread evenly
  over phases 0–3, so the recurrent state is not drifting.
- **The CPU is not sensitive at the precision of the file.** Moving every
  input 1–2 ulp changes 0 of 1152 CPU decisions.
- **The trainer is bf16.** `./build.sh fice` builds without `--float`,
  so `precision_t` is `__nv_bfloat16`.
- **A float32 capture agrees perfectly.** `./build.sh fice --float` and
  the identical capture command give **1.0000 on n = 1152**. That file is
  `eval/agree/s3-obsv3-d8-s73-float32.jsonl` (`99a6cb19611a…`).

So the v3 observation contract, the reset handling and the forward pass
agree exactly between GPU and CPU. The bf16 forward pass flips near-ties
more often on this policy than on the v2 one (Task 30: 0.9964, n = 832).
Every ladder and bridge number is measured by the float32 CPU policy,
which is what plays the real game, so the results above stand. The
agreement rule as written ("below 99%, stop the phase") was meant to
catch contract bugs. It now also fires on training precision. Changing
the protocol is queued in `prfeedback.md`: capture with `--float` and
gate on that, and record bf16 agreement as a number with no bar. Until
then, by the letter of the rule, this phase is stopped. Henry decides.

**Real game, `s3-obsv3-d8-s75` (2026-10-06, Mac).** Checkpoint
`0000000099614720.bin` (`4573762b…`), from `run/s3-obsv3-d8-s75`, run on
`main` at `6fbc8b2` with obs spec 3, at frame cadence.

- **Watched first, impression written before the numbers:** "a real
  marked improvement on before". It combos, no longer fidgets in
  neutral, presses the attack, and used the super. This is one combined
  impression of five matches against `MctsAi23i`. It is the first record
  of a super being seen.
- **Then `tools/eval_bridge.py --games 30 --seed 1`:**

| Opponent | W | HP margin (sum) | `time_cornered` | Episode length | n |
| --- | --- | --- | --- | --- | ---: |
| `MctsAi23i` | 1.000 [0.886, 1.000] | +972 [+928, +1016] | 0.303 [0.282, 0.325] | 5761 | 30 |
| `MctsAiZoning` | 1.000 [0.886, 1.000] | +926 [+886, +966] | 0.223 [0.199, 0.246] | 4262 | 30 |

Against the v2 checkpoint recorded above (`s2-ctrlfix-d8-s73`, 0.900 /
+586 vs 23i and 0.833 / +387 vs Zoning):

- **HP margins:** the intervals do not overlap against either opponent.
  It wins by about +390 HP more against `MctsAi23i` and +540 more
  against `MctsAiZoning`.
- **Matches are shorter:** 5761 vs 8312 frames, and 4262 vs 7481.
- **`time_cornered` is lower against `MctsAi23i`**, 0.30 vs 0.39, with
  disjoint intervals.
- **Win rate:** 30 of 30 against each opponent, but at n = 30 the win
  rate cannot separate it from 0.900 / 0.833.
- **Clause 4** is cleared easily: 0.886 lower bound, against `R_zoning`'s
  0.524 upper.

Caveat: this compares v3 seed 75 with v2 seed 73. Those are different
seeds, and the v2 twin `s2-ctrlfix-d8-s75` was not run in the real game.
It is evidence that the ladder gain transfers, not a matched estimate.
Reports, on the Mac: `20261006T040744Z-bridge-checkpoint-vs-MctsAi23i.json`
and `20261006T041151Z-bridge-checkpoint-vs-MctsAiZoning.json`.

The box was destroyed by hand after the float32 capture, at
03:13Z on 2026-10-06. No instance and no token file are left.

**Task 3.5 (2026-10-06).** Henry approved the protocol change. The gate
is now the float32 capture; the bf16 rate is recorded and not gated.
`still_up` names the failure, so an agreement miss no longer says
"sha256". A smoke on `s3-obsv3-d8-s73` (instance 54425072, destroyed
after) printed:

```
CPU/GPU agreement 1.0000 n=1152
CPU/GPU agreement (bf16, not gated) 0.9748 n=1152
```

Singleton masks are excluded from the rate and still stepped. No capture
so far has one, so n stays 1152.

## Stage 4 · decision-frame action mask (Task 4.2, 2026-10-06)

**Result: worse, on five of five seeds. The mask stays switchable with
`decision_mask = 0` as the default, as the plan's rule says.**

One rental: instance 54430529, RTX 4060 Ti with a Ryzen 9 3950X, 32
vCPU, $0.147/h, pin `cb9eb5b`, 04:25–16:16Z, about $1.75. The CPU-bound
ladder ran at about 100 min per arm, three times the s3 box. All seven
arms trained to 100M and laddered on the box (20 cells each), and were
adopted here.

| Seed | Rung 8 M, mask off (seat 0 / 1) | Mask on (`s4-dmask`) | Rung 8 W, off → on | Other M cells (mask on vs off) |
| ---: | --- | --- | --- | --- |
| 73 | +350.5 / +391.4 (`s3-obsv3`) | +260.1 [+236.3, +283.9] / +301.6 [+278.5, +324.8] | 0.78/0.77 → 0.72/0.74 | mixed: better on rung 6 and seat 1 of rungs 2, 4 |
| 75 | +802.9 / +820.1 (`s3-obsv3`) | +134.8 [+108.0, +161.6] / +153.2 [+127.4, +179.0] | 0.97/0.97 → 0.60/0.67 | worse on all 20 |
| 76 | +819.7 / +787.1 (`s3-obsv3`) | +106.0 [+77.5, +134.6] / +125.4 [+98.9, +151.9] | 0.96/0.95 → 0.58/0.63 | worse on all 20 |
| 77 | +734.5 / +756.6 (`s4-v3ref`) | −363.8 [−389.7, −338.0] / −356.7 [−382.7, −330.8] | 0.96/0.96 → 0.28/0.31 | worse on 18, rung 0 better |
| 78 | +496.3 / +501.4 (`s4-v3ref`) | +46.1 [+19.5, +72.7] / +63.3 [+35.4, +91.3] | 0.84/0.85 → 0.57/0.53 | worse on all 20 |

Every per-seed verdict failed after Holm, in both seats.

**As 5v5 groups** (Welch on seed means, 4 df), rung 8 M is −604.1
[−930.1, −278.2] (p 0.0028) in seat 0 and −593.9 [−920.7, −267.2]
(p 0.0033) in seat 1. Holm over the plan's primary family, rung 8
in both seats, gives p_adj 0.0055 in both: **significantly worse**.
Over `compare.py`'s 20-cell table every cell is indistinguishable after
Holm. The pre-registered primary family is the two rung-8 cells, and
that is the reading here. The same rule read Task 3.4 as just short of
significance.

**The mask-off group.** It has five seeds now: rung 8 M +640.8 [+458.9,
+822.7] / +651.3 [+482.7, +819.9], W 0.90 / 0.90. Three of the five
(75, 76, 77) are near the STRIKE diagnostic. This group is the
reference for Stage 5.

**Secondary results (recorded, not gating).**

- **Decision-frame policy entropy** at rung 8, seat 0. The masked
  policies are flatter in four of five seeds: 2.84, 2.91, 2.81, 3.18 and
  2.92 nats, against 2.61 (s75 mask-off, 60 episodes on the VM), 2.71
  (s77) and 2.90 (s78). Top-action probability is mostly lower; s77
  masked has 0.054, almost uniform over legal actions. So the mask-on
  policies are less decided, not collapsed.
- **Episode length** at rung 8 is longer when masked, for example s77
  7700 vs 4655 frames.
- **Training throughput** is higher with the mask on. On the same box,
  s77 ran at 2.6M SPS against 1.9M for its control.

**Reading.** On three frames in four the mask leaves exactly one legal
action, so those samples carry no policy gradient and no entropy bonus.
They still count in the minibatch the PPO loss averages over. The
policy therefore learns from about a quarter of the signal per 100M
frames and ends less trained. That fits the flatter policies and the
seed-to-seed spread (seed 77 barely learned). It is a hypothesis, not a
measurement. The plan's instruction for a worse result is "keep the
implementation switchable and default it off; do not patch PPO yet".
That is what stands. Renormalising the loss over unforced samples
would be the PPO patch the plan defers.

**Agreement under the Task 3.5 protocol** (`s4-dmask-d8-s73`):
float32 1.0000 on n = 1024, gated. bf16 0.9941 on n = 1024, recorded.

**The control arms' sanity predictions** (`s4-v3ref-d8-s{77,78}`, W at
rung 8 vs random) name `"uniform-random"`, which `compare.py` cannot
resolve. No verdict file was written. Checked by hand against
`eval/baseline.json`, rung 8 W 0.960 / 0.964 and 0.837 / 0.849 against
random's 0.18 / 0.22: both held. The validation fix is queued in
`prfeedback.md`.

## Stage 5 · gamma 0.999 (Task 5.2, 2026-10-07)

**Result: indistinguishable as a five-seed group. `gamma = 0.995` stays,
as the pre-registered rule says, and 0.9995 is not tested.**

One rental: instance 54550548, RTX 3060 with a 104-thread Xeon Platinum
8272CL, $0.674/h, pin `bb20611`, 22:29–00:36Z, about $1.45. It was the
first box chosen by the new fastest-under-$0.75 rule: each ladder ran in
15–29 min where s4's 32-thread box took about 100. All five arms trained
to 100M and laddered on the box (20 cells each) and were adopted here.
Agreement on the box: float32 1.0000 (n=1408), bf16 0.9702 (not gated).

| Seed | Rung 8 M, gamma 0.995 (seat 0 / 1) | gamma 0.999 (`s5-g999`) | Rung 8 W, 0.995 → 0.999 | Verdict |
| ---: | --- | --- | --- | --- |
| 73 | +350.5 / +391.4 (`s3-obsv3`) | +471.4 [+447.5, +495.2] / +507.6 [+485.4, +529.9] | 0.78/0.77 → 0.86/0.86 | held |
| 75 | +802.9 / +820.1 (`s3-obsv3`) | +655.8 [+628.6, +683.0] / +674.9 [+649.1, +700.8] | 0.97/0.97 → 0.87/0.90 | failed (worse) |
| 76 | +819.7 / +787.1 (`s3-obsv3`) | +904.1 [+884.1, +924.1] / +900.3 [+881.1, +919.4] | 0.96/0.95 → 0.97/0.98 | held |
| 77 | +734.5 / +756.6 (`s4-v3ref`) | +447.0 [+420.3, +473.8] / +512.8 [+486.2, +539.3] | 0.96/0.96 → 0.82/0.85 | failed (worse) |
| 78 | +496.3 / +501.4 (`s4-v3ref`) | +800.6 [+779.3, +821.8] / +793.6 [+771.1, +816.1] | 0.84/0.85 → 0.95/0.94 | held |

Each per-seed difference is significant after Holm in its own
comparison, in both directions: three seeds better by 84–304 HP, two
worse by 145–288 HP.

**The primary family (5v5, Welch on seed means, rung 8 M):** +15.0
[−282.4, +312.3] p 0.91 seat 0, +26.5 [−240.5, +293.6] p 0.82 seat 1;
Holm p_adj 1. Indistinguishable. Group means +656 / +678 against +641 /
+651. W is indistinguishable too (−0.010 / +0.004).

**Diagnostics (Task 5.2a, first runs to carry them).** No value
instability on any arm. Value loss falls from about 1 in the first
quarter to 0.003–0.005 and stays there. `grad_norm` is about 0.01 for the
whole run against `max_grad_norm` 1.5, so `grad_clip` is 0 on every
epoch: gradient clipping never acts in this setup. Returns settle at
`ret_mean` 0.24–0.30, `ret_std` 0.23–0.31. The trainer's PPO entropy
falls from about 3.16 to about 3.04, as in the controls (3.03 at the end
of s4-v3ref-d8-s77, from its console). Episode length 1351–1657 against
the controls' 1413–1566; throughput 2.0M SPS.

**What this says.** The same seed under the two gammas does not stay on
one trajectory: seed 75 fell from the top of the control group and seed
78 rose to it. The seed-to-seed spread of rung-8 M at 100M is about 205
HP (standard deviation of seed means, both groups). At that spread a
two-group test with Holm over two cells needs about 20 seeds a group
for a 200 HP effect and about 80 for 100 HP. Five seeds can only see
effects the size of Stage 3 (+600) or Stage 4 (−600). Gamma 0.999 is not
one, if it is an effect at all.

## Stage 6 · frozen panel v1 and the exploiter diagnostic (Tasks 6.1, 6.2, 2026-10-07)

**Panel v1 baseline** (`eval/panel-reports/v1/`, delay 14, frame
cadence, 498 episodes per member and seat). panel M is the equal-weight
mean of the seven members' M, seat 0 / seat 1:

| run | panel M | vs v3-g999-s76 |
| --- | --- | --- |
| s3-obsv3-d8-s73 | 506 / 509 | −572 / −574 |
| s3-obsv3-d8-s75 | 778 / 781 | −86 / −72 |
| s3-obsv3-d8-s76 | 812 / 783 | −43 / −71 |
| s4-v3ref-d8-s77 | 704 / 694 | −252 / −215 |
| s4-v3ref-d8-s78 | 605 / 606 | −344 / −310 |
| s6-exp-s75-s91 | 773 / 762 | +70 / +61 |
| s6-exp-s75-s92 | 756 / 752 | +117 / +99 |
| s6-exp-s75-s93 | 799 / 797 | +187 / +213 |

Every v3 run beats both bots and all four v2 policies by +550 to
+1260 HP; only `v3-g999-s76` separates them. Panel v1 is too easy to
rank strong v3 policies. A v2 panel needs harder members.

**Exploiters** (`sweeps/s6.json`): fresh init, 100M, every env plays
frozen `s3-obsv3-d8-s75` @ 99614720 with seats alternating. Head to head
against s75 (`eval_match.py`, 500 episodes per order, delay 14;
reports in `eval/h2h/`), exploiter's W [95%] and M:

| exploiter | as seat 0 | as seat 1 |
| --- | --- | --- |
| s91 | 0.672 [0.630, 0.712], +280 | 0.700 [0.658, 0.739], +272 |
| s92 | 0.666 [0.624, 0.706], +217 | 0.618 [0.575, 0.660], +171 |
| s93 | 0.740 [0.700, 0.777], +318 | 0.738 [0.698, 0.775], +303 |

**Verdict by the pre-registered rule: inconclusive.** Five of six lower
bounds exceed 0.60; s92 as seat 1 is 0.575. Every exploiter beats s75 in
both seat orders (all lower bounds above 0.5, M +171 to +318), so
"not exploitable" is ruled out. Rung 8 M is lower than s75's on all
three (−47 to −160; the arms' predictions held), but still +650 to
+775. s93's panel M is the group's highest, and it is the only run that
beats `v3-g999-s76`. Training against one strong frozen policy produced
general strength, not a narrow counter. The panel self-match put seat 0
at 0.456 (s91) and 0.424 (s92); `eval_match`'s 600-episode seed-1
self-checks were 0.487 and 0.490. The self-match is now recorded, not a
gate.

**Follow-up (same day).** s78, s91 and s92 panelled on a second box.
All three exploiters beat `v3-g999-s76`; all five reference runs lose to
it. As groups, exploiters (3) vs references (5): panel M +95 / +96,
p_adj 0.29, indistinguishable; the exploiters' spread is 756–799, the
references' 506–812. **Control matches** against s75 (same harness):
`s3-obsv3-d8-s76` W 0.570 [0.526, 0.613] / 0.534 [0.490, 0.577], M +56 /
−3; `s4-v3ref-d8-s77` W 0.356 / 0.370, M −169 / −154. The reference runs
are level with or below s75 head to head; the exploiters' 0.62–0.74 is
above both controls. So the exploiters did learn something from s75 that
ordinary self-play does not, and it carried over to the strongest panel
member. Seat-0 self-match at seeds 1–3: s78 0.482, s91 0.456, s92 0.424
(reproducible; the episodes are deterministic per seed).

## Stage 6 · experiment 3, frozen league vs self-play (Task 6.3, 2026-10-08)

**Setup** (`sweeps/s7.json`): `s7-league-d8-s{73,75,76,77,78}`, the
reference group's seeds and settings with every env playing one of four
frozen opponents (`s3-obsv3-d8-s75`, `s3-obsv3-d8-s76`,
`s6-exp-s75-s91`, `s6-exp-s75-s92`, each @ 99614720; pool_size 4, 512
envs per seat per opponent). Control: the five reference runs on panel
v2 (`eval/panel-reports/v2/`, six members, `exp-s93` and `v3-g999-s76`
held out of all training).

**Primary (pre-registered): indistinguishable.** panel v2 M, league vs
reference, Welch on seed means, Holm over two seats:

| seat | league | reference | diff [Holm 95%] | p_adj |
| --- | --- | --- | --- | --- |
| 0 | +597 [+581, +613] | +470 [+360, +581] | +127 [−68, +322] | 0.139 |
| 1 | +596 [+586, +606] | +464 [+359, +569] | +132 [−55, +319] | 0.139 |

By the rule the league does not become the default. As stated in
advance, this is "not shown", not "no effect": the difference is half
the ~250 HP this design resolves.

**Secondary, recorded.** Per-seed M, league | reference:

| member, seat | league | reference | diff | p (Holm over 4) |
| --- | --- | --- | --- | --- |
| exp-s93, 0 | 156 135 78 98 133 | −540 −305 −326 −384 −442 | +519 | 0.0003 |
| exp-s93, 1 | 137 145 74 96 162 | −559 −339 −344 −384 −478 | +543 | 0.0002 |
| v3-g999-s76, 0 | 127 133 56 97 137 | −572 −86 −43 −252 −344 | +369 | 0.033 |
| v3-g999-s76, 1 | 165 127 73 89 122 | −574 −72 −71 −215 −310 | +363 | 0.033 |

- Every league seed beats both held-out policies; no reference seed
  beats either. The `exp-s93` gain is the weaker evidence (its siblings
  s91/s92 were training opponents); `v3-g999-s76` shares no training
  lineage with the league's opponents beyond being a v3 policy.
- Against the bots the league is worse: bot9 M −147 / −152 (p_adj 0.067
  / 0.11 on the ladder), bot8 (rung 8) M −48 / −44, indistinguishable.
  The league lands more attacks per round (+1.7 to +2.6) and fights
  closer (rung 8 mean distance −81, p_adj 0.03).
- **Spread:** panel M seed SD 18 / 11 HP for the league against 126 /
  120 for the references. The worst league seed (571) is above three of
  the five reference seeds; reference s73's fork (289) has no league
  counterpart.

**Reading.** The equal-weight panel mixes two things that moved in
opposite directions: the league trades ~50–150 HP against scripted bots
for ~370–540 HP against strong held-out policies, and it removes the
seed fork. The primary metric was not built to see a trade. A next test
should keep self-play in the mix (for example `hist_policy_percent`
below 1.0) to recover the bot margin, and should pre-register the
held-out policy cells as the primary.

## Stage 6 · experiment 4, league mixed with self-play (2026-10-08)

**Setup** (`sweeps/s8.json`): `s8-mix50-d8-s{73,75,76,77,78}`, the s7
league with `vec.hist_policy_percent` 0.5. Each frozen opponent had 512
envs (256 per seat), against 1024 in s7; the other half of the envs were
plain self-play. Compared with the reference group and the s7 league
group. Task 6.4a (`compare.py --members`) had not landed, so held-out M
was computed by the pre-registered recipe in a script: the mean of the
`exp-s93` and `v3-g999-s76` cells per seat, Welch on seed means, Holm.
The guard cells match `compare.py`'s raw rows to the HP.

**Verdict by the pre-registered rule: both primaries hold.**

| test | seat 0 | seat 1 | p_holm |
| --- | --- | --- | --- |
| held-out M, mix − reference | +517 | +522 | 0.001 / 0.001 |
| guard bot9 M, mix − reference | −48 | −85 | 0.12 / 0.12 |
| guard rung 8 M, mix − reference | −281 | −271 | 0.12 / 0.12 |

The guard passes because no cell is significant after Holm over four.
The pre-registration said a guard pass means "no large loss shown", and
this is the case it warned about: rung 8 is ~275 HP lower on both seats
(raw p 0.036 / 0.033; W 0.760 / 0.778 against 0.902 / 0.901).

**Secondary.**
- Against the s7 league: bot9 M +98 / +68 (p_holm 0.002 / 0.43), so
  mixing recovered part of the bot9 margin. But rung 8 M −233 / −228
  (raw p 0.006 / 0.010; W 0.760 vs 0.884), and held-out M +73 / +69
  (indistinguishable). The per-arm predictions (rung 9 M up vs the same
  seed's league run) held on 9 of 10 seat cells; s78 seat 1 is −68.
- Held-out members alone: `exp-s93` +318 / +323 (league +120, reference
  −399); `v3-g999-s76` +58 / +53 (league +110, reference −259). The gain
  over the league is all on `exp-s93`, the member that shares a recipe
  with two training opponents.
- Spread returns: held-out M seed SD 136 / 141 (league 32 / 34); seed
  76 is −30 / −40, the only arm in either league group below zero on
  held-out M. panel v2 M +582 / +575, sd 48 (league +597 / +596, sd 18).

**Reading.** Halving the frozen share bought back part of the bot9
margin, cost rung 8 heavily, and gave up the pure league's seed
stability. The cleaner held-out member (`v3-g999-s76`) moved toward the
reference, not away from it. On the evidence, the pure league dominates
the mix on stability and rung 8, and the mix's primary pass rests on
the guard's lack of power. Whether the mix becomes the default is
Henry's call (see the plan).

**Decision (Henry, 2026-10-08).** Not adopted. Self-play stays the
default by the rules; the pure s7 league is the best-known variant on
held-out strength and stability, and the base for experiment 5 (a
second-generation league on panel v3, pre-registered in the plan). The
objective is now stated: the strongest possible policy, which must beat
the scripted bots, beat our own policies, and later beat people. The
real-game MCTS agents are the external yardstick when those disagree.

## Stage 6 · real-game yardstick (2026-10-08)

`tools/eval_bridge.py --games 30 --seed 1` on the VM (headless jar, ZEN
mirror, delay 14, 3 rounds of 3600 frames), one seed per arm @ 99614720.
M is the per-game `hp_diff_sum` (summed over rounds, the reports'
`hp_differential`); ± is 1.96 standard errors over games.

| policy | opponent | W | M (HP) | SD | episode frames | time cornered |
|---|---|---|---|---|---|---|
| `s7-league-d8-s75` | MctsAi23i | 30/30 | +958 ± 42 | 117 | 5561 | 0.289 |
| `s3-obsv3-d8-s75` (reference) | MctsAi23i | 30/30 | +940 ± 47 | 131 | 5802 | 0.287 |
| `s7-league-d8-s75` | MctsAiZoning | 30/30 | +874 ± 40 | 111 | 4624 | 0.238 |
| `s3-obsv3-d8-s75` (reference) | MctsAiZoning | 30/30 | +939 ± 42 | 118 | 4100 | 0.220 |

League minus reference: MctsAi23i +19 HP (Welch t 0.58), MctsAiZoning
−66 HP (t −2.23). One seed per arm, so this is a check, not a test. The
reference matches its Mac figures (+972 / +926).

**Reading.** The league's ~150 HP ladder loss at bot9 is not a real-game
loss: both policies win every game against both MCTS agents, by
similar margins. The Zoning deficit is small (~7%) and the same sign as
the ladder's bot cells, so the league's bot-margin cost is real but
modest. The yardstick is saturated on W and only weakly separates on M.
It confirms that neither policy has a hole against an independent
search agent. It cannot rank strong policies. Beating people will need
a stronger external opponent than the jar's MCTS agents.

## Stage 6 · experiment 5, second-generation league (2026-10-09)

`s9-gen2-d8-s{73,75,76,77,78}`: pure frozen league (hist 1.0), eight
opponents (the four s7 opponents plus `s7-league-d8-s{73,75,76,77}`),
64 envs per seat per opponent, 100M, panel v3. Float32 agreement 1.0000.
Seed means, Welch; held-out = mean of `exp-s93`, `v3-g999-s76`,
`league-s78` (computed directly; Task 6.4a has not landed).

| cell (seat 0 / seat 1) | gen 2 (5) | s7 league (4) | reference (5) |
|---|---|---|---|
| held-out v3 M | +301 / +307 | +73 / +73 | −319 / −328 |
| `league-s78` | +436 / +445 | 0 / −7 | −300 / −314 |
| `exp-s93` | +407 / +397 | +117 / +113 | −399 / −421 |
| `v3-g999-s76` | +60 / +79 | +103 / +114 | −259 / −248 |
| bot8 (rung 8) | +349 / +381 | +608 / +621 | +641 / +651 |
| bot9 | +1159 / +1102 | +1063 / +1032 | +1211 / +1191 |
| panel v3 M | +576 / +574 | +513 / +509 | +360 / +353 |
| held-out seed SD | 29 / 35 | 35 / 31 | 120 / 116 |

**Primary 1 (held-out v3 M, gen 2 vs s7 league): passes.** +228 / +234
HP, t 10.4 / 10.5, p ≤ 0.0001 per seat, Holm ≤ 0.0002.

**Primary 2 (rung 8 point bound, no seat below −100 HP vs reference):
fails.** −292 / −270 HP (Welch t −3.05 / −3.00, p 0.032 / 0.032). Gen 2
is also −260 / −240 below the s7 league at rung 8 (p ≤ 0.001). Every
gen-2 seed is below +470 at bot8; every league seed is above +580.

Secondary. Against `league-s78` and `exp-s93`, whose siblings are in the
pool, gen 2 gains +290 to +450 over the s7 league. Against
`v3-g999-s76`, the held-out member with no sibling in the pool, gen 2
is −43 / −34 (n.s.), so the held-out gain is carried by sibling-recipe
members. bot9 is up on the league (+96 / +70) and still below the
reference (−52 / −90). ctrlfix-s76 is −57 / −59 below the league. Each
arm's per-run prediction (panel v3 M above its control) holds on all
five. Seed spread stays at the league's ~30 HP.

**Reading.** A second league generation buys a large margin over
policies of its own lineage and spends rung 8 to do it, more than
experiment 4's mix did. The gain does not reach the one held-out
policy outside that lineage. By the pre-registration, gen 2 does not
replace the s7 league as the best-known variant; self-play stays the
default. The bot8 loss is the recurring cost of every frozen-only
pool, so experiment 6 (scripted bots in the frozen share) is the next
design.

## Stage 6 · experiment 6, league with scripted bots (2026-10-09)

`s10-botleague-d8-s{73,75,76,77,78}`: pure frozen league, N = 8: the
four s7 opponents, `s7-league-d8-s73`, `s7-league-d8-s75`, `bot:8`,
`bot:9` (Task 6.6a), 64 envs per seat per opponent, 100M, panel v3.
Manifests record `trained_on_panel_bots: [bot8, bot9]`. Float32
agreement 1.0000. Judged with `compare.py --members` (Task 6.4a).

| cell (seat 0 / seat 1) | exp 6 (5) | s7 league (4) | gen 2 (5) | reference (5) |
|---|---|---|---|---|
| held-out v3 M | +213 / +204 | +73 / +73 | +301 / +307 | −319 / −328 |
| `league-s78` | +235 / +224 | 0 / −7 | +436 / +445 | −300 / −314 |
| `exp-s93` | +238 / +230 | +117 / +113 | +407 / +397 | −399 / −421 |
| `v3-g999-s76` | +167 / +157 | +103 / +114 | +60 / +79 | −259 / −248 |
| bot8 (trained on) | +589 / +619 | +608 / +621 | +349 / +381 | +641 / +651 |
| bot9 (trained on) | +1052 / +1078 | +1063 / +1032 | +1159 / +1102 | +1211 / +1191 |
| panel v3 M | +564 / +568 | +513 / +509 | +576 / +574 | +360 / +353 |
| held-out seed SD | 20 / 22 | 35 / 31 | 29 / 35 | 120 / 116 |

**Primary 1 (rung 8 bound vs reference, no seat below −100): passes.**
−52 / −33 HP (Welch p 0.62 / 0.74).

**Primary 2 (held-out v3 M vs the s7 league): passes.** +140 / +131 HP,
p_holm 0.0015 on both seats.

By the pre-registration, the bot league replaces the s7 league as the
best-known variant.

Secondary. `v3-g999-s76`, the held-out member with no sibling in the
pool, is +63 / +43 over the s7 league (raw p 0.033 / 0.151, Holm n.s.);
gen 2 was −43 / −34 there. Held-out M is −88 / −103 below gen 2 (p_holm
0.0016), all of it on the two sibling-recipe members. Ladder rungs 0–7,
never trained on, are indistinguishable from the reference on every
cell (largest gap +56, rung 7 seat 1). bot9 is still −159 / −113 below
the reference (p_holm 0.037 seat 0) despite being in the pool, at the
s7 league's level. Panel v3 M is +51 / +59 over the s7 league and
+204 / +215 over the reference. Seed spread is the tightest yet.

**Reading.** A quarter of hist envs on bots buys back the rung 8 loss
that every frozen-only pool paid, at no cost on the untouched rungs
and without giving up the held-out lead over the s7 league. Gen 2's
larger held-out number came from beating its own lineage; against the
one policy outside that lineage, the bot league is the best variant
measured. bot9 remains the one bot cell below self-play, and it does
not move by training on it at this share. Caveat: bot8 and bot9 are
fit, not generalisation; rungs 0–7 and the MCTS agents are the
untouched bot checks.

MCTS yardstick, one seed (`s10-botleague-d8-s75`, same harness as
"Stage 6 · real-game yardstick"): 30/30 against both. M +831 ± 51 vs
MctsAi23i (s7 league s75 +958, reference s75 +940) and +865 ± 47 vs
MctsAiZoning (+874, +939). The Ai23i margin is ~110–125 HP lower than
either twin (about 3.5 SE); one seed, saturated W, so a flag rather
than a finding, and the first thing to recheck on experiment 7.

MCTS yardstick, the other four seeds (VM, same harness, 2026-10-09):
every s10 seed wins 30/30 against both agents. M vs MctsAi23i / MctsAiZoning
(± is 1.96 SE, as above):

| seed | Ai23i | Zoning |
|---|---|---|
| 73 | +914 ± 51 | +849 ± 43 |
| 75 | +831 ± 51 | +865 ± 47 |
| 76 | +872 ± 51 | +873 ± 41 |
| 77 | +898 ± 47 | +863 ± 53 |
| 78 | +906 ± 59 | +870 ± 51 |
| mean | +884 | +864 |

Seed 75 is the low seed against Ai23i; the other four sit at +872 to +914.
The seed-75 flag is mostly seed noise. The five-seed mean is still ~55 HP
below the single reference seed (+940), with only one reference seed to
compare, so it is not a finding. The jar's agents stay saturated.

## Stage 6 · experiment 7, second-generation bot league (2026-10-09)

`s11-botgen2-d8-s{73,75,76,77,78}`: pure frozen league, N = 8:
`s10-botleague-d8-s{73,75,76,77}`, `s9-gen2-d8-s{73,75}`, `bot:8`,
`bot:9`, 100M, panel v3. Same bot share as experiment 6.

| cell (seat 0 / seat 1) | exp 7 (5) | exp 6 (5) | gen 2 (5) | reference (5) |
|---|---|---|---|---|
| held-out v3 M | +206 / +198 | +213 / +204 | +301 / +307 | −319 / −328 |
| `league-s78` | +399 / +394 | +235 / +224 | +436 / +445 | −300 / −314 |
| `exp-s93` | +257 / +248 | +238 / +230 | +407 / +397 | −399 / −421 |
| `v3-g999-s76` | −37 / −49 | +167 / +157 | +60 / +79 | −259 / −248 |
| bot8 (trained on) | +552 / +588 | +589 / +619 | +349 / +381 | +641 / +651 |
| bot9 (trained on) | +1229 / +1243 | +1052 / +1078 | +1159 / +1102 | +1211 / +1191 |
| panel v3 M | +575 / +575 | +564 / +568 | +576 / +574 | +360 / +353 |
| held-out seed SD | 49 / 54 | 20 / 22 | 29 / 35 | 120 / 116 |

**Primary 1 (rung 8 bound vs reference, no seat below −100): passes,
narrowly.** −88 / −63 HP (Welch p 0.41 / 0.51).

**Primary 2 (held-out v3 M vs the s10 bot league): fails.** −7 / −6 HP
(p 0.78 / 0.83). Experiment 7 does not replace the bot league.

Secondary. `v3-g999-s76`, the one held-out member outside the league
lineage, falls by ~205 HP on both seats, and on every seed (s10 +116 to
+210; s11 −102 to +19). `league-s78`, whose siblings fill the pool, gains
~165 HP. Held-out M is −95 / −109 below gen 2 (p_holm 0.014). bot9 rises
+177 / +165 over experiment 6 and now sits above the reference (+18 /
+52, n.s.): the bot9 gap closes with stronger policy opponents, not with
a larger bot share. Rungs 0–7 indistinguishable from the reference (rung 0 seed 75 is
the low cell at ~+925). Panel v3 M is flat vs experiment 6.

**Reading.** A pool drawn only from one lineage trains against that
lineage: it beats the lineage's held-out sibling by more and the outside
policy by much less, as gen 2 did. The four non-league opponents in
experiment 6's pool were doing real work. The next design keeps them and
refreshes only the league slots.

## Stage 6 · experiment 8, bot league with league slots refreshed (2026-10-09)

`s12-botfresh-d8-s{73,75,76,77,78}`: experiment 6's pool with
`s7-league-d8-s{73,75}` replaced by `s10-botleague-d8-s{76,78}`; the four
non-league opponents and `bot:8`, `bot:9` kept. 100M, panel v3.

| cell (seat 0 / seat 1) | exp 8 (5) | exp 6 (5) | exp 7 (5) | reference (5) |
|---|---|---|---|---|
| held-out v3 M | +242 / +243 | +213 / +204 | +206 / +198 | −319 / −328 |
| `league-s78` | +311 / +313 | +235 / +224 | +399 / +394 | −300 / −314 |
| `exp-s93` | +268 / +267 | +238 / +230 | +257 / +248 | −399 / −421 |
| `v3-g999-s76` | +147 / +148 | +167 / +157 | −37 / −49 | −259 / −248 |
| bot8 (trained on) | +555 / +577 | +589 / +619 | +552 / +588 | +641 / +651 |
| bot9 (trained on) | +1082 / +1109 | +1052 / +1078 | +1229 / +1243 | +1211 / +1191 |
| panel v3 M | +569 / +575 | +564 / +568 | +575 / +575 | +360 / +353 |
| held-out seed SD | 48 / 42 | 20 / 22 | 49 / 54 | 120 / 116 |

**Primary 1 (rung 8 bound): passes.** −86 / −74 HP vs the reference.

**Primary 2 (held-out v3 M vs the s10 bot league): fails.** +29 / +39 HP,
p 0.27 / 0.12 (Holm 0.27 / 0.23). Experiment 8 does not replace the bot
league.

Secondary. `v3-g999-s76` holds (−20 / −9 vs experiment 6), so keeping the
non-league opponents does prevent experiment 7's collapse; the held-out
gain sits on the sibling-recipe members. bot9 falls back to experiment 6's
level, so experiment 7's bot9 gain came from its all-strong policy pool.
Rungs 0–7 indistinguishable from the reference.

**Reading.** At 100M, three pool variants (experiments 6, 7, 8) land
within ~40 HP of each other on held-out M and identical on panel v3 M
(+564 to +575). Pool composition at this budget has plateaued. The next
lever is budget: experiment 9 trains the experiment 6 recipe to 1B.

## Stage 6 · experiment 9, bot league at 1B (2026-10-10)

`s13-bot1b-d8-s{73,75,76,77,78}`: experiment 6's overrides exactly
(same frozen pool, hist 1.0, delay 8) at 1B instead of 100M, panel v3.

| cell (seat 0 / seat 1) | exp 9, 1B (5) | exp 6, 100M (5) | reference (5) |
|---|---|---|---|
| held-out v3 M | +151 / +149 | +213 / +204 | −319 / −328 |
| `league-s78` | +220 / +221 | +235 / +224 | −300 / −314 |
| `exp-s93` | +168 / +172 | +238 / +230 | −399 / −421 |
| `v3-g999-s76` | +65 / +53 | +167 / +157 | −259 / −248 |
| bot8 (trained on) | +398 / +423 | +589 / +619 | +641 / +651 |
| bot9 (trained on) | +1082 / +1095 | +1052 / +1078 | +1211 / +1191 |
| `ctrlfix-s76` | +789 / +783 | +835 / +842 | |
| `strike-s73` | +778 / +779 | +832 / +827 | |
| panel v3 M | +500 / +504 | +564 / +568 | +360 / +353 |
| held-out seed SD | 44 / 33 | 20 / 22 | 120 / 116 |

**Primary 1 (rung 8 bound): fails.** −243 / −228 HP vs the reference
(p 0.057 / 0.057), and −191 / −196 vs s10 (p 0.005 / 0.009).

**Primary 2 (held-out v3 M vs the s10 bot league): fails, in the wrong
direction.** −62 / −55 HP, Welch on seed means p 0.030 / 0.019 (Holm
0.037 / 0.037), a significant *decrease*.

Secondary. Every held-out member falls, `v3-g999-s76` most (−102 / −104),
the caveat the spec named. bot8 falls on all five seeds although bot8 is
in the pool; bot9 holds. Rungs 0–7 indistinguishable from the reference.
Seed 78 is the outlier (bot9 +1228, `v3-g999-s76` −25). Training return
keeps rising slowly (0.09 at 100M, 0.12 at 1B) at flat entropy.

**Reading.** Ten times the budget against a fixed eight-slot pool makes
the policy worse everywhere except the one opponent it beats most easily:
it specialises against the pool, the same failure step 4 found for 1B
self-play without a rotating pool. Budget is not the lever while the pool
is frozen. The s10 bot league at 100M stays best-known. Experiment 10
locates the peak: the same recipe at 300M.

## Stage 6 · experiment 10, bot league at 300M (2026-10-10)

`s14-bot300m-d8-s{73,75,76,77,78}`: experiment 6's overrides exactly at
300M, panel v3. With experiments 6 and 9 this gives three points on the
budget curve for the same frozen pool.

| cell (seat 0 / seat 1) | 100M (exp 6) | 300M (exp 10) | 1B (exp 9) | reference |
|---|---|---|---|---|
| held-out v3 M | +213 / +204 | +231 / +231 | +151 / +149 | −319 / −328 |
| `league-s78` | +235 / +224 | +296 / +294 | +220 / +221 | −300 / −314 |
| `exp-s93` | +238 / +230 | +275 / +267 | +168 / +172 | −399 / −421 |
| `v3-g999-s76` | +167 / +157 | +123 / +131 | +65 / +53 | −259 / −248 |
| bot8 (trained on) | +589 / +619 | +479 / +494 | +398 / +423 | +641 / +651 |
| bot9 (trained on) | +1052 / +1078 | +1085 / +1092 | +1082 / +1095 | +1211 / +1191 |
| panel v3 M | +564 / +568 | +558 / +560 | +500 / +504 | +360 / +353 |
| held-out seed SD | 20 / 22 | 54 / 46 | 44 / 33 | 120 / 116 |

**Primary 1 (rung 8 bound): fails.** −162 / −158 HP vs the reference
(p 0.18 / 0.17); seeds 76 and 78 carry it (bot8 +319 / +375).

**Primary 2 (held-out vs s10): fails.** +18 / +27 HP, p 0.51 / 0.28.

Secondary. The held-out gain sits on the sibling-recipe members
(`league-s78` +61 / +70, `exp-s93` +37 / +37); `v3-g999-s76`, the
cleanest member, falls −44 / −26, with seed 75 at −47. Seed spread more
than doubles. Rungs 0–7 indistinguishable from the reference.

**Reading.** On the frozen bot-league pool, held-out M is flat from 100M
to 300M and falls by 1B. bot8 and `v3-g999-s76` fall at every step past
100M, and seed spread grows. More budget specialises the policy to its
pool. The s10 bot league at 100M stays best-known, and budget is closed
as a lever while the pool is frozen. Experiment 4 already showed that
mixing in self-play (a moving opponent) costs rung 8 and seed stability.
The remaining levers need a design decision: see the spec.

## Stage 7 · smoke: patched trainer and vectorised eval validated (sweeps/s7t.json, 2026-10-10)

One rental, pin `d711ecc`, four arms on seed 73.

- **Off path is bit-identical.** `s7t-off-d8-s73` (s10's recipe with
  `train.decision_loss 0` and `selfplay.pool_mode frozen` spelled out)
  wrote the same 50M and 100M checkpoints as `s10-botleague-d8-s73`
  (`d185d9ca…` at 100M). `s7t-declossnomask-d8-s73` (`decision_loss 1`,
  mask off) wrote that checkpoint too. Every Stage 7 arm with the new
  keys at default is the s10 recipe exactly. CPU/GPU agreement 1.0000.
- **Decision loss runs.** `s7t-decloss-d8-s73` (mask on, 10M):
  `n_decision_frac` 0.251, `entropy_decision` 2.87 at the end, fallback
  0.
- **Grow runs.** `s7t-grow-d8-s73` (capacity 10, checkpoint every epoch,
  1M timeout, 10M): ends `pool_size 10 pinned 6 own 4 capacity 10`;
  62 slot loads, own snapshots in policy slots from 7M, bot slots 6 and
  7 never reloaded, no bot token drawn into a policy slot.
- **7.0e binary validated.** The off arm's full ladder and panel v3 with
  the vectorised `env_eval` against the committed s10-s73 cells: 20 of
  20 ladder cells and 14 of 14 panel cells inside the committed
  interval, 15 ladder cells identical to the tenth of an HP (summation
  order flips a few episodes on rungs 2, 5 and 9). Mixed-build
  comparisons are allowed from here. Box timings (32-core box): full
  ladder 441 s (was about 40 min), panel v3 754 s, fast ladder 190–324 s.

## Stage 7 · experiment 1 screen: six PPO knobs on the s10 recipe (sweeps/s15-*.json, 2026-10-11)

Seeds 75, 76, 77, pins `52c7314` (seed 75's first four arms) and
`d0467a2` (host-side CPU-quota fix only; training code unchanged). Fast
ladder, panel v4. Control: `s10-botleague-d8-s{75,76,77}` on the same
cells (their v4 panels re-run on two rentals, 22 cells each). M is the
seat mean; held-out is the panel v4 `held_out` set (7 members). s10
5-seed SD: rung 8 63.8 HP, held-out v4 10.7 HP.

| knob | rung 8 M (Δ vs s10 581.7) | held-out M (Δ vs s10 114.8) | per-seed held-out Δ | screen |
|------|---------------------------|-----------------------------|---------------------|--------|
| `ent3e4` (`ent_coef` 0.0003) | 807.8 (+226.0) | 270.4 (+155.6) | +173, +136, +157 | confirm |
| `entann` (anneal ent_coef) | 836.0 (+254.3) | 240.3 (+125.5) | +137, +91, +149 | confirm |
| `lrhalf` (lr 0.0075) | 626.6 (+44.9) | 165.4 (+50.6) | +80, +29, +43 | confirm |
| `lrfloor` (`min_lr_ratio` 0.1) | 607.7 (+26.0) | 112.5 (−2.3) | −5, −29, +27 | between, dropped |
| `replay2` (`replay_ratio` 2) | 638.5 (+56.7) | 81.7 (−33.1) | −4, −40, −55 | dropped (> 1 SD below) |
| `hor128` (`horizon` 128) | 734.5 (+152.7) | 119.3 (+4.5) | +5, +8, 0 | confirm |

- **Less entropy is the large effect.** Both entropy knobs lift rung 8
  by about 4 seed SDs and held-out by 12–15 seed SDs on every seed. No
  seat below 788 HP on rung 8. The s10 recipe was under-sharpened.
- `hor128` lifts rung 8 (+153) with held-out flat; `lrhalf` lifts both a
  little (and rung 9 +190 on seed 75 only).
- `replay2` buys some rung 8 for held-out; dropped.
- Not a verdict: the two-primary gate runs on five seeds in s16
  (seeds 73 and 78 added for each confirmed knob, plus combined arms on
  all five seeds, since four knobs passed).
- Tooling: `nproc` on a Vast container counts the host, so panels ran
  oversubscribed (and five concurrent s10 panels were killed at
  6170 s with no traceback). With the job count from the cgroup quota
  (`b2b1343`) a v4 panel takes 3–14 min and a whole 6-arm seed rental
  about 70 min.

## Stage 7 · experiment 1 confirm: less entropy is adopted (sweeps/s16-*.json, 2026-10-11)

Five seeds (73, 78 from s16; 75–77 from the s15 screen), fast ladder,
panel v4. Two-primary gate: (1) rung 8 M vs the reference group
`s3-obsv3-d8-s{73,75,76}`, no seat below −100; (2) held-out v4 M
(`@held_out`, 7 members) vs `s10-botleague-d8-s{73,75,76,77,78}`, Welch
on seed means, Holm over seats. Values are seat 0 / seat 1.

| arm | P1 rung 8 vs ref | rung 8 vs s10 | held-out vs s10 (p_holm) | `v3-g999-s76` vs s10 | verdict |
|-----|------------------|---------------|--------------------------|----------------------|---------|
| `ent3e4` | +144 / +140 | +213 / +188 | +143 / +149 (1.2e-4) | +199 / +196 | **pass** |
| `entann` | +132 / +128 | +200 / +176 | +126 / +132 (3e-6, 4e-5) | +176 / +182 | pass |
| `lrhalf` | −44 / −26 | +25 / +21 | +54 / +55 (0.0048) | +60 / +56 (n.s.) | pass, small |
| `hor128` | +48 / +64 | +116 / +111 (n.s.) | −10 / −7 (n.s.) | −40 / −33 | **fails P2** |
| `cmbe3` (ent3e4+lrhalf+hor128) | +216 / +204 | +285 / +251 | +76 / +82 (0.0032) | +23 / +29 | pass |
| `cmbea` (entann+lrhalf+hor128) | +186 / +189 | +255 / +237 | +71 / +79 (0.018) | +20 / +37 | pass |

- **Adopted: `train.ent_coef 0.0003` on the s10 recipe.** It has the
  largest held-out gain, passes both primaries with room, and is one key.
  s17 onward carry it.
- **The combined arms buy rung 8, not people-like play.** cmbe3 vs
  ent3e4 head to head: rung 8 +72 / +63 and rung 9 +94 / +97 (both
  n.s.), held-out −67 / −67 (p_holm 0.009, worse). hor128 is the likely
  cost, since it was flat on held-out alone; the combined arms were
  written before hor128 failed. `ent3e4 + lrhalf` without hor128 is
  untested and is the follow-up (`sweeps/s16b.json`).
- Rung 9 is now the open bot gap: every arm sits about 1060–1190 HP
  against the reference group's 1200; the combined arms close most of it.

## Stage 7 · experiment 2 (decision loss) and the ent3e4 + lrhalf follow-up (sweeps/s17.json, s16b.json, 2026-10-11)

Both on the adopted recipe (s10 + `train.ent_coef 0.0003`), five seeds,
pin `a8ed914`, fast ladder, panel v4. Seat 0 / seat 1.

| arm | P1 rung 8 vs ref | held-out vs s10 (p_holm) | rung 8 vs ent3e4 | held-out vs ent3e4 | verdict |
|-----|------------------|--------------------------|------------------|--------------------|---------|
| `s17-decloss` (mask + decision loss) | +2 / +30 | +158 / +160 (0.005) | −142 / −110 (n.s.) | +15 / +11 (n.s.) | passes vs s10 on ent3e4's gain; adds nothing |
| `s16b-e3lr` (ent3e4 + lr 0.0075) | +108 / +110 | +178 / +178 (0.0012) | −37 / −31 (n.s.) | +35 / +29 (n.s.) | indistinguishable from ent3e4 |

- **The mask is retired.** Paired by seed, decision loss is below
  ent3e4 on rung 8 on all five seeds (−286, −95, −59, −191, −78 HP seat
  0), the Stage 4 pattern, with held-out unchanged and SPS 3.6M. Per the
  pre-registered reading, the ignored frames are harmless and
  `decision_mask` stays 0. The Stage 4 loss was not a normalisation
  artefact.
- **lrhalf is not added.** ent3e4 + lrhalf has the highest held-out M
  of any arm (+178 over s10), but its +32 over ent3e4 alone is inside
  the noise at five seeds. The recipe stays s10 + ent3e4; s18 and s19
  build on it.

## Stage 7 · experiment 3: growing pool (sweeps/s18.json, s18-300m.json, 2026-10-11)

The adopted recipe (s10 + `train.ent_coef 0.0003`) with
`selfplay.pool_mode grow` over s10's six policy anchors and two bot
slots, `base.checkpoint_interval 10`, `selfplay.opp_timeout_steps 10M`,
uniform draw. Five seeds at 100M and 300M, pin `c98eb45`, fast ladder,
panel v4. s14 (`s14-bot300m-d8-s*`) v4 panels re-run for the 300M
comparison (22 cells each). Seat 0 / seat 1.

| arm | P1 rung 8 vs ref | held-out vs s10 (p_holm) | vs ent3e4 @100M: rung 8 / held-out | vs s14 @300M: rung 8 / held-out (p_holm) |
|-----|------------------|--------------------------|------------------------------------|------------------------------------------|
| `s18-grow` 100M | +188 / +197 | +82 / +90 (0.12, fails) | +43 / +57, −62 / −59 (n.s.) | — |
| `s18-grow300m` 300M | +138 / +135 | +167 / +170 (0.0019) | −7 / −6, +24 / +21 (n.s.) | +316 / +307 (n.s.), +159 / +157 (0.0036) |

- **Grow does not improve the recipe.** At 100M it fails held-out; at
  300M it passes and beats s14, but only matches ent3e4 at 100M on
  both primaries. It adds seed forks: `s18-grow-d8-s73` held-out 67
  (ent3e4 seed 73: 281), `s18-grow300m-d8-s78` rung 8 531.
- **The s14 comparison is confounded.** The 300M arm carries ent3e4
  and s14 does not; s14 itself ties s10 on held-out (+8 / +13). Whether
  budget is a lever on the adopted recipe needs an ent3e4 frozen-pool
  300M control, not run.
- Pool diagnostics: 24 entries at 100M, 62 at 300M; 176 slot loads at
  300M. An entry's win-rate estimate moves only while a slot holds it,
  so anchors drawn out after the first 10M (when the learner was near
  random) keep a stale 0.0 under the uniform draw. That is expected; PFSP
  (s19) draws them back by construction.

## Stage 7 · experiment 4 (PFSP) and the 300M frozen control (sweeps/s19*.json, s20.json, 2026-10-11)

All on s10 + `train.ent_coef 0.0003`, five seeds, fast ladder, panel
v4. s19 is s18's grow recipe with `selfplay.pfsp_p 2`; s20 is the
frozen pool at 300M (the control s18-300m and s19-300m lacked). Seat 0
/ seat 1; per-seed SD is of the seat-mean M.

| arm | P1 rung 8 vs ref | held-out vs s10 (p_holm) | rung 8 M / SD | held-out M / SD |
|-----|------------------|--------------------------|---------------|-----------------|
| ent3e4 100M frozen (s15/s16) | +144 / +140 | +143 / +149 (1.2e-4) | 804 / 62 | 262 / 27 |
| `s20-e3300m` 300M frozen | −5 / +7 | +150 / +154 (0.013) | 663 / 139 | 269 / 68 |
| `s18-grow300m` 300M uniform | +138 / +135 | +167 / +170 (0.0019) | 798 / 173 | 285 / 49 |
| `s19-pfsp` 100M PFSP | +137 / +146 | +78 / +80 (0.078, fails) | 803 / 49 | 196 / 62 |
| `s19-pfsp300m` 300M PFSP | +195 / +204 | **+172 / +175 (9.6e-9)** | **862 / 49** | **290 / 8** |

- **Budget drifts on the frozen pool, as in Stage 6.** At 300M, s20
  loses rung 8 against ent3e4 at 100M (−149 / −134; seeds 76 and 77 at
  525 and 509) with held-out unchanged (+7 / +5).
- **PFSP is what makes budget safe.** `s19-pfsp300m` vs s20: rung 8
  +200 / +198 (raw p 0.03, n.s. after Holm), held-out +22 / +21 (n.s.),
  and the lowest seed spread of any arm in the project (held-out SD
  8 HP; every seed 280–299). It beats s14 on both primaries (rung 8
  +374 / +377, p_holm 0.034; held-out +164 / +162, p_holm 0.006).
  Uniform draw at 300M reaches the same means with seed forks (rung 8
  SD 173); PFSP removes them. The pre-registered prediction (rung 8 held
  on both budgets, held-out above s18 at 300M, seed SD under 70) holds
  except "above s18": +5 / +5 on held-out, n.s.
- **At 100M the pool costs held-out** with either draw (PFSP −65 /
  −69 vs ent3e4, uniform −62 / −59, both n.s.; both fail P2 vs s10).

## Stage 7 · summary (2026-10-11)

- **Best known variant: `s19-pfsp300m-d8-s*`** (s10 + ent_coef 0.0003,
  grow pool, PFSP p 2, 300M). Both primaries pass with the largest
  margins measured (rung 8 862 HP, +195 / +204 over the reference;
  held-out +172 / +175 over s10), and its seeds agree to 8 HP on
  held-out. Against ent3e4 at 100M it is ahead on both (+51 / +64 rung
  8, +29 / +26 held-out) but not significantly at five seeds.
- **Cheap recipe: s10 + `train.ent_coef 0.0003` at 100M.** One key,
  67 s of training, passes both primaries. It is the default for any
  new 100M experiment.
- **What moved the score:** entropy (the s10 policy was under-sharp).
  Learning rate halves help a little and do not stack significantly;
  horizon 128 and replay 2 cost held-out; the decision mask stays off.
  The growing pool only pays at 300M and only with PFSP.
- **Tooling:** `nproc` counted the host on Vast containers; with the
  cgroup quota (`b2b1343`) a 6-arm 100M rental takes 70–190 min.
- **Open:** rung 9 (every arm 1040–1190 vs the reference group's 1200;
  the s16 combined arms got closest at 1156–1193); 1B with PFSP; the
  human-play yardstick on `s19-pfsp300m`.

## Stage 8 · 8.0r rung 9 diagnosis (VM, 2026-10-12)

Cells: rungs 8 and 9, both seats, 498 episodes per seat, eval delay 14,
`env_eval` at f94c01b with the Task 8.0 damage split. Raw lines and the
scripts are in `eval/research/8.0r/`. `s19-pfsp300m-d8-s76` rung 8 M is
899, matching its ladder cell (900 / 898).

| checkpoint | rung 9 M | taken | dealt | rung 8 M |
|---|---:|---:|---:|---:|
| `s3-obsv3-d8-s75` (ref) | 1209 | 63 | 1272 | 812 |
| `s3-obsv3-d8-s76` (ref) | 1245 | 29 | 1273 | 803 |
| `s10-botleague-d8-s73` | 1076 | 188 | 1264 | 687 |
| `s10-botleague-d8-s75` | 1065 | 198 | 1263 | 654 |
| `s19-pfsp300m-d8-s76` | 1099 | 164 | 1262 | 899 |
| `s19-pfsp300m-d8-s73` | 1049 | 199 | 1248 | 802 |

- **Verdict, pre-registered rule: mostly damage taken.** The rung 9 gap
  ref − s19 is 153 HP: 136 from damage taken, 17 from damage dealt
  (dealt share 0.11, far below the two-thirds that would retire it).
  Ref − s10 is 156 HP, 147 of it taken. Every arm still wins 100 %.
- **The habit: a long-range `STAND_D_DB_BA` that rung 9 uppercuts.**
  Eight traced rung 9 episodes per checkpoint (seat 0, seed 7): both
  s19 seeds start `STAND_D_DB_BA` about 4 times a match, 3 of them from
  more than 250 px (median start distance 350 px). Rung 9 answers with
  `STAND_F_D_DFB` about 3 times a match, for 120–130 HP. That is about
  90 % of the taken part of the gap. The reference seeds use the move
  0.9–1.4 times a match, almost never from range (median 85–145 px),
  and were never hit out of it.
- **Named target** for 8.2 (do the s19 exploiters find it?), 8.4 and
  8.6: *long-range `STAND_D_DB_BA` into the rung 9 uppercut*. Measure
  it as starts from more than 250 px per match and HP lost during the
  move, from rung 9 traces.

## Stage 8 · 8.1r oracle search ceiling, stage A (VM, 2026-10-12)

Searcher `s19-pfsp300m-d8-s76@299892736` (sidecar `sample`), `--search
3,4,16 --search-threads 4`, eval delay 14, 3 rounds, frame cadence.
Plain and greedy (`--search 1,1,0`, the prior's top action) cells on the
same seeds. 100 episodes per seat (head to head: 200 per seat order).
`env_eval` at f94c01b plus `--seat 1` with `--opponent-weights`
(`eval/research/8.1r/env_eval-seat1.diff`). Mean `search_ms` 8–12 per
decision. Raw lines and scripts in `eval/research/8.1r/`.

| opponent | plain M (W) | greedy M (W) | search M (W) |
|---|---:|---:|---:|
| rung 8 | 897 (0.935) | 1170 (1.000) | 1284 (1.000) |
| `v3-g999-s76` | 304 (0.715) | 652 (0.965) | 722 (0.965) |
| `exp-s93` | 264 (0.690) | 481 (0.840) | 645 (0.965) |
| plain self, seat 0 / 1 | – | 237 / 255 (0.66 / 0.68) | 688 / 667 (0.975 / 0.970) |

- **Verdict, pre-registered rule: continue to 8.9.** Head to head
  against the plain checkpoint, search's W lower bounds are 0.943 and
  0.936 (bar 0.55 in both orders). Its mean panel gain over plain is
  +400 HP (g999 +419, exp +381; bar 11). Stage B is not needed.
- **Search over greedy:** +70 (g999) and +164 (exp) panel M; rung 8
  +114. Of search's +400 panel gain, about +117 is look-ahead and +283
  is simply not sampling. The oracle sees the true present, so honest
  search (8.9) will keep less of the +117.
- **The bigger, free finding: greedy beats sampling.** Taking the top
  action instead of sampling gains +348 and +217 panel M, and beats the
  sampled checkpoint head to head (W 0.66 / 0.68, lower bounds 0.59 /
  0.61). Every ladder, panel and gate number in the project is measured
  at `sampling: sample`. Against deterministic rung 8, greedy plays the
  same match every episode (M 1170, zero spread), so a greedy rung 8
  cell is one sample, not 200. The panel members sample, so those cells
  are real. Caveat: a deterministic policy is easier for an adaptive
  opponent (a person) to learn. This is the 7.1b question (sharpened
  sampling), apparently never run; it should be run properly, with
  five s19 seeds, `~argmax` and `~t0.5`, on panel v4.

## Stage 8 · 8.4 screen, arm `s22-mlp` (sweeps/s22-mlpr.json, 2026-10-12)

`policy.encoder mlp` (Linear, GELU, Linear, LayerNorm) at hidden 256 on
the cheap recipe (s10 + ent3e4, frozen pool, 100M), five seeds, against
the ent3e4 group. CPU/GPU agreement 1.0000 (n = 1088): the mlp encoder
matches between trainer and evaluator.

- **Rung 8 M:** 831 vs 802, +28.5 [−109, +166] (Holm n.s.). Seeds
  847 / 944 / 702 / 783 / 944.
- **Held-out panel v4 M:** 186 / 180 vs 263 / 262, −77 / −82, p_holm
  0.31. Lower and wider than ent3e4, but not significantly.
- **Verdict: fails P2, not adopted.** A deeper encoder at 256 does not
  help at 100M. The 512-wide arms are judged separately.
- Infrastructure on the way (fixed, see commits): the encoder patch
  needed a forward declaration; `fice.ini` needed `policy.encoder` and
  `vec.hist_policy_encoder` declared (`puf_ini_put` refuses missing
  keys); the agreement capture now passes `policy.*` overrides to
  `./puffer eval`. The 512 arms that ran before that fix need a
  recapture before adoption.

## Stage 8 · 8.9r honest search (VM, 2026-10-12)

Searcher `s19-pfsp300m-d8-s76@299892736` (sidecar `sample`), `--search
3,4,16 --search-threads 4 --honest 4`, `env_eval` at 14522d8. The
present is rebuilt from the delayed frame; particles draw the
opponent's 14 unseen frames from the belief model. Plain, greedy and
oracle numbers are 8.1r stage A's (same seeds). Raw lines in
`eval/research/8.9r/`.

| opponent | plain | greedy | oracle | **honest** |
|---|---:|---:|---:|---:|
| `v3-g999-s76` M (W) | 304 (0.715) | 652 (0.965) | 722 (0.965) | **665 (0.945)** |
| `exp-s93` M (W) | 264 (0.690) | 481 (0.840) | 645 (0.965) | **560 (0.890)** |
| plain self, h2h M (W) | – | 246 (0.670) | 677 (0.973) | **586 (0.925)** |
| greedy self, h2h M (W) | – | – | – | **366 (0.720)** |

- **Verdict, pre-registered rule: continue to 8.10.** All four hold:
  - head to head against plain, W lower bounds 0.898 / 0.862 (bar 0.55);
  - panel gain over plain +328 (bar 11);
  - head-to-head M against plain 586, 87 % of the oracle's 677 (bar
    339);
  - head to head against greedy, W 0.75 / 0.69, lower bounds 0.686 /
    0.623 (bar 0.50).
- **Honest search keeps most of the oracle's gain.** Over greedy on the
  panel it adds +13 (g999) and +79 (exp); against the greedy self it
  wins 72 % at M +366. Mean `search_ms` 9–13 per decision at T = 4.
- **For deployment, the order of value is:** greedy (free, about +300
  panel HP) then search on top (about +45 panel HP and a clear win
  head to head against greedy).

## Stage 8 · 7.1b greedy and t0.5 on the held-out panel (2026-10-13)

All five `s19-pfsp300m-d8-s7x@299892736` seeds, panel v4, sampling
cells as committed. The t0.5 cells and the s73/s75/s76 greedy (`~argmax`)
cells ran on boxes. The s77/s78 greedy panels ran on the VM; raw cells
are in `eval/research/7.1b/`. Held-out M is the mean of the 14 held-out
cells (7 members × 2 seats).

| seed | sample HO M (W) | t0.5 HO M (W) | greedy HO M (W) | greedy − t0.5 |
|---|---:|---:|---:|---:|
| s73 | 296 (0.712) | 530 (0.855) | 643 (0.904) | +113 |
| s75 | 287 (0.681) | 515 (0.816) | 600 (0.871) | +85 |
| s76 | 299 (0.714) | 511 (0.845) | 606 (0.884) | +95 |
| s77 | 280 (0.697) | 508 (0.826) | 542 (0.838) | +34 |
| s78 | 290 (0.708) | 546 (0.860) | 645 (0.903) | +99 |

- **Both beat sampling on every seed.** t0.5 gains +232 (SD 16). Greedy
  gains +317 (SD 37).
- **Greedy beats t0.5 on every seed:** paired +85 (SD 30, t ≈ 6.3 on 4
  df).
- **Rung 8 M:** sampling 862, t0.5 1081, greedy 1233.
- **Greedy bot cells are one game each.** Greedy against a deterministic
  bot replays the same match every episode, in both seats and on all
  three seeds. Every greedy bot cell is W 1.0 with zero spread, so its
  M is a single game's margin.
  - Rung 9 M under greedy is 30, 1200, 1035, 1095 and 210 by seed: two
    narrow wins and three wide ones, not a collapse.
  - Any bot-rung gate on a greedy candidate has no variance to test.
    Read the panel's policy cells, not the bots.
- **The greedy self-match is a draw every episode** (mean score 0.5,
  10800 frames, identical lines).
- **The box failures were the boxes, not the code.** The first s77/s78
  greedy panels reported 0 cells past the deadline on three boxes. On
  the VM all 66 jobs ran to 166 episodes in 75–310 s each, and both
  panels finished in about 34 min each. `panel.py` writes cells only
  after every job returns, so one slow box job shows as 0 cells.
- **Recommendation for the released checkpoint: greedy decoding**
  (sidecar `sampling: argmax`), with 8.9 search on top where the bridge
  can afford it.
  - Risk: a deterministic policy is the easiest thing for a learner, or
    a person, to exploit. t0.5 keeps most of the gain (+232 of +317)
    and stays stochastic.
  - Open question: an 8.2-style exploiter trained against the greedy
    checkpoint would decide between them.

## Stage 8 · 8.2 exploiters of `s19-pfsp300m-d8-s76` (sweeps/s21r.json, 2026-10-13)

Three exploiters, `s21-exp-s76-s{91,92,93}`, trained on boxes at 100M
against the frozen `s19-pfsp300m-d8-s76@299892736`.
- CPU/GPU agreement 1.0000 on all three.
- The on-box `match.json` compares each exploiter with its own 50M
  checkpoint, not with the target.
- The head-to-heads were run on the VM with `tools/eval_match.py`: 500
  episodes per seat order, delay 14, exploiter = A, target = B. Raw
  reports are in `eval/research/8.2r/`.

| exploiter | W as seat 0 [95 %] | W as seat 1 [95 %] | mean h2h M | self-check |
|---|---|---|---:|---|
| s91 | 0.720 [0.681, 0.759] | 0.754 [0.716, 0.792] | **+247** | ok (0.53) |
| s92 | 0.422 [0.379, 0.465] | 0.446 [0.402, 0.490] | −99 | **FAILED** (0.452 [0.412, 0.492]) |
| s93 | 0.588 [0.545, 0.631] | 0.590 [0.547, 0.633] | +54 | ok (0.50) |

- **Verdict, pre-registered rule: inconclusive.** One exploiter clears
  0.60 in both orders (s91). One loses to the target (s92). So neither
  "all three lower bounds above 0.60" nor "all three upper bounds below
  0.55" holds.
- **Against Stage 6:** the s3 exploiters reached W 0.62–0.74 and M +171
  to +318. Here the range is W 0.42–0.75 and M −99 to +247.
  - The prediction (lower, because s19 is stronger) holds on average.
  - It does not hold for every seed: one seed in three still finds a
    +247 HP exploit at 100M.
- **s92's self-check fails.** Against itself it scores 0.452 as seat
  0, so the policy is seat-biased by itself. Its two seat orders agree
  (0.422 against 0.446 implied), and the verdict does not depend on
  it.
- **Rung 8 / rung 9 M of the exploiters** (fast ladder, seat mean):
  - s91: 853 / 1198
  - s92: 482 / 1016
  - s93: 557 / 1082
- **8.5 pool members, by the pre-registered rule (highest mean h2h
  M):** `s21-exp-s76-s91` and `s21-exp-s76-s93`, both at
  `@99614720`.

## Stage 8 · 8.5 gen-2 main (2026-10-13)

`s23-gen2-d8-s{73,75,76,77,78}` at 300M is the s19-pfsp300m recipe with
two `frozen_runs` swaps: `s6-exp-s75-s91` → `s21-exp-s76-s91` and
`s7-league-d8-s73` → `s21-exp-s76-s93`. Each arm has a fast ladder and
panel v4, compared with `s19-pfsp300m` (`tools/compare.py`, five seeds
each).

| seed | rung 8 M s19 | rung 8 M s23 | held-out M s19 | held-out M s23 | secondary s19 | secondary s23 |
|---|---:|---:|---:|---:|---:|---:|
| 73 | 802 | 917 | 296 | 151 | 307 | 175 |
| 75 | 889 | 991 | 287 | 234 | 368 | 227 |
| 76 | 899 | 979 | 299 | 302 | 327 | 344 |
| 77 | 903 | **1022** | 280 | **321** | 326 | 332 |
| 78 | 815 | 1001 | 290 | 316 | 299 | 394 |

Rung 8 M is the seat mean. Held-out is the 14 held-out cells. Secondary
drops the two held-out members whose lineage is in the pool, `exp-s93`
and `league-s78`.

- **P1 holds.**
  - Rung 8 M is up on all five seeds: +124 / +117 by seat (raw p 0.004 /
    0.003).
  - After Holm over the full ladder family it is indistinguishable.
  - No seat is below −100.
  - Rung 8 W is 0.968 / 0.978, against 0.928 / 0.941.
  - Rung 9 is unchanged (1074 against 1085).
- **P2 holds; it does not improve.**
  - Held-out M is −28 / −22 (p 0.42 / 0.55, Holm 0.84), indistinguishable.
  - The seed spread grows. s23's held-out interval is about ±60, against
    s19's ±8. Seeds 73 and 75 drop by 145 and 53. Seeds 76, 77 and 78 rise
    by 3, 41 and 26.
  - The secondary is mixed in the same way: −132 and −141 on seeds 73 and
    75, +17 to +95 on the other three.
- **Prediction (P1 held, P2 up):** half right. Swapping in exploiters of
  s19 buys rung 8, not held-out generalisation. It also brings back the
  seed variance that PFSP had removed.
- **By 8.5's rule (P2 holds or improves), run 8.5x.** The best gen-2
  seed on both primaries is `s23-gen2-d8-s77` (rung 8 1022, held-out
  321).
  - Three fresh exploiters of `s23-gen2-d8-s77@299892736`, exactly as
    8.2 (`sweeps/s24.json`).
  - Third primary: their mean head-to-head M is below 8.2's (+247, −99,
    +54; mean +67), by Welch over the three.
- **Adoption:** ladder cells and panel v4 reports for all five arms are
  adopted (`eval/reports/f7/`, `eval/panel-reports/v4/`).

## Stage 8 · 8.4 screen, the two 512-wide arms (VM panel, 2026-10-13)

`s22-h512-d8-s73` (hidden 512) and `s22-mlp512-d8-s77` (mlp encoder at
512) are the two 512 arms whose box panels stalled. Their panel v4 ran
on the VM, at about 70 min per candidate. Raw cells are in
`eval/research/p22-512/`. These are research cells only: they are not
adopted, and the agreement recapture is still owed. Each is compared
with the ent3e4 arm of the same seed.

| arm | rung 8 M | ent3e4 rung 8 | held-out M | ent3e4 held-out |
|---|---:|---:|---:|---:|
| s22-h512-d8-s73 | 804 | 713 | 222 | 281 (−59) |
| s22-mlp512-d8-s77 | 796 | 803 | 137 | 261 (−124) |

- These are single seeds, and seed SD at 100M is about 200 HP, so
  neither is a test. Both move the way `s22-mlp` did at 256: rung 8 is
  the same or up, and held-out is down.
- **Recommendation: close the 512 arms.** Do not launch the eight held
  on cost. Width and depth at 100M have now failed to help held-out play
  three times.

## Stage 8 · 8.5x exploiters of gen 2 (2026-10-14)

`s24-exp-s77-s{91,92,93}` are three fresh 100M exploiters of
`s23-gen2-d8-s77@299892736`, built exactly as 8.2. CPU/GPU agreement
was 1.0000 on all three. The on-box `match.json` again compares each
exploiter with its own 50M checkpoint. The head-to-heads were run on the
VM with `tools/eval_match.py`: 500 episodes per seat order, delay 14,
seed 1, exploiter = A, gen 2 = B. Raw reports are in
`eval/research/8.5x/`.

| exploiter | W as seat 0 [95 %] | W as seat 1 [95 %] | mean h2h M | self-check |
|---|---|---|---:|---|
| s91 | 0.482 [0.438, 0.526] | 0.486 [0.442, 0.530] | −12 | ok (0.50) |
| s92 | 0.512 [0.468, 0.556] | 0.564 [0.520, 0.608] | +19 | ok (0.49) |
| s93 | 0.658 [0.616, 0.700] | 0.692 [0.651, 0.733] | **+166** | ok (0.49) |

- **Third primary fails.**
  - The mean h2h M against gen 2 is +58, against +67 for 8.2's
    exploiters of s19.
  - Welch over three a side: t −0.09, df 3.1, one-sided p 0.47.
  - Gen 2 is not shown to be less exploitable.
- **8.2's rule: inconclusive again.**
  - One exploiter clears 0.60 in both orders (s93).
  - One sits below 0.55 in both (s91).
- **Against 8.2.** The worst exploit is smaller: +166 HP against gen 2,
  where 8.2's worst was +247 against s19. The mean has not moved. This
  is the same pattern as before: one seed in three finds a large
  exploit, and which seed it is changes (s91 in 8.2, s93 here).
- **Rung 8 / rung 9 M of the exploiters** (fast ladder, seat mean):
  - s91: 813 / 1058
  - s92: 694 / 1065
  - s93: 770 / 1169
- **8.5 verdict.**
  - Gen 2 passes P1 (rung 8 +120) and P2 (held-out holds, without
    improving).
  - It fails the exploiter test.
  - The pre-registered verdicts do not list this case. "Adopt and turn
    the loop" needs all three, and "Task 7.6 candidate" needs the
    exploiter test. That leaves **stop the loop at this budget**.
- **The reference does not change.** `s19-pfsp300m` stays the
  best-known variant. The reasons:
  - Gen 2's rung 8 gain is not significant after Holm.
  - Its held-out seed spread is about ±60, against s19's ±8.
  - It is no harder to exploit.
- **Where the score can still come from.** These levers stay open:
  - greedy play at test time (7.1b: +317 held-out over sampling);
  - honest search (8.9 / 8.10a2);
  - the greedy frozen opponent (8.2g).

## Stage 8 · Greedy gen 2 against greedy s19 (VM panel, 2026-10-14)

All five `s23-gen2-d8-s7x@299892736~argmax` seeds, panel v4 on the VM,
about 30 min each. The greedy s19 cells are 7.1b's. Raw cells are in
`eval/research/8.5g/`. Held-out M is the 14 held-out cells; the
secondary drops `exp-s93` and `league-s78`.

| seed | HO s19 greedy | HO gen 2 greedy | secondary s19 / gen 2 | HO W s19 / gen 2 | rung 9 M s19 / gen 2 |
|---|---:|---:|---:|---:|---:|
| 73 | 643 | 602 | 651 / 653 | 0.904 / 0.906 | 30 / 1125 |
| 75 | 600 | 570 | 691 / 622 | 0.871 / 0.890 | 1200 / 1080 |
| 76 | 606 | 653 | 664 / 729 | 0.884 / 0.910 | 1035 / 1125 |
| 77 | 542 | **696** | 650 / **736** | 0.838 / **0.920** | 1095 / 1080 |
| 78 | 645 | 574 | 689 / 655 | 0.903 / 0.875 | 210 / 1020 |

- **Held-out under greedy: a tie.**
  - Mean 619 against 607 (+12; Welch p 0.71, paired p 0.78).
  - The secondary is +10 (p 0.70).
  - The sampled result (8.5: −28 / −22) carries over to greedy.
- **Bot cells under greedy are one game each** (7.1b), so rung 8 / 9
  are not tests.
  - Gen 2 wins rung 9 wide on all five seeds (1020–1125).
  - s19 wins it narrowly on two (30 and 210).
  - Rung 8 is 1133 against 1233.
- **Per member,** gen 2 gains most against `mix50-s77` (199 → 367) and
  gives back a little against `g999-s75` and `v3ref-s77`.
- **Best single checkpoint: `s23-gen2-d8-s77~argmax`.** It is first of
  all ten greedy checkpoints on held-out (696, W 0.920) and on the
  secondary (736).
  - Its seed was chosen on sampled held-out, so 696 is optimistic.
  - It is the only gen-2 checkpoint with an exploiter test (8.5x: mean
    +58, worst +166, sampled).
- **Recommendation for 7.6.** The recipe reference stays
  `s19-pfsp300m`. The shipping candidate is
  `s23-gen2-d8-s77@299892736` with `sampling: argmax`, pending the open
  7.1b question: an exploiter trained against the greedy checkpoint
  (8.2g / 8.2gr) decides greedy against t0.5.

## Stage 8 · 8.10ar honest search through the wire (VM, 2026-10-14)

8.9r's head-to-head cells with the rebuild routed through the real
game's record (`--honest 4 --honest-proto`). The present is now built
as delayed frame → `fice_wire_from_frame` → `fice_state_from_wire`,
then 8.9's catch-up runs on top.
- **Setup:** searcher `s19-pfsp300m-d8-s76@299892736`, `--search
  3,4,16 --search-threads 4`, `env_eval` at 73dcaec, seeds 1 and 2,
  100 episodes per seat and seed.
- **Raw lines and driver:** `eval/research/8.10ar/`.
- **Build check:** 73dcaec is the obs-v4 build. Before the run, an 8.1r
  plain cell (g999-s76, seat 0, seed 1, 50 episodes) was re-run on it.
  It was byte-identical to the committed one, so v3 checkpoints play the
  same under the spec 4 build.

| opponent | seat | 8.9r honest W [95 %] | 8.9r M | **8.10ar proto W [95 %]** | **8.10ar M** |
|---|---|---|---:|---|---:|
| plain self | 0 | 0.940 [0.898, 0.965] | 584 | 0.940 [0.898, 0.965] | 581 |
| plain self | 1 | 0.910 [0.862, 0.942] | 589 | 0.935 [0.892, 0.962] | 587 |
| greedy self | 0 | 0.750 [0.686, 0.805] | 388 | 0.735 [0.670, 0.791] | 367 |
| greedy self | 1 | 0.690 [0.623, 0.750] | 344 | 0.650 [0.582, 0.713] | 344 |

- **Verdict, pre-registered rule: continue to 8.10b.**
  - Against greedy, the W lower bounds are 0.670 and 0.582 (bar 0.50 in
    both orders).
- **The wire costs almost nothing.**
  - Against plain: M 584 against 586.
  - Against greedy: M 355 against 366 (−11, inside ±22). W is 0.693
    against 0.720.
  - The round-trip misses the runner reported (attack block, observer
    projectile slots) do not show up in play.
- **Mean `search_ms` is 8–11 per decision.**
- **Note:** the `--honest-proto` flag must not be the last argument
  (Task 8.6b fixes this). The driver puts it first.

## Stage 8 · 8.10r search in the real game (VM, 2026-10-15)

Pre-registered in ARCHITECTURE_IMPLEMENTATION.md. Real FightingICE 7.1
through the bridge, ZEN mirror, 3 rounds of 3600 frames, delay 14.
- **Setup:** searcher `s19-pfsp300m-d8-s76@299892736`, `--search
  3,4,16 --honest 4`. Baseline is the same checkpoint at `~argmax`.
  Main at 7c1090d (8.10b2), plus `92b31b8` from the third cell on.
- **Lockstep cells:** `--input-sync`, T=4.
- **Raw data and drivers:** `eval/research/8.10r/`. Per-game lines are
  in `ck/`, reports in `reports/`.
- **Bridge bug found and fixed (92b31b8).** The bridge rebuilt the
  search object every match with the same seed. In lockstep against
  greedy, which is deterministic, the first 100-game cells were 100
  copies of one match: HP +15 and 6827 frames every game, and greedy
  winning every game in the other order. Those two cells
  (`ck/h2h-search-p1`, `-p2`) are void. Match n now seeds with
  search_seed + n − 1. The MCTS cells ran with the fix. MCTS is
  stochastic anyway.

| cell | n | W [95 %] | M [95 %] | sim (8.10ar) |
|---|---:|---|---|---|
| search P1 vs greedy | 100 | 0.565 [0.467, 0.658] | +24 [−5, +54] | W 0.735, M 367 |
| search P2 vs greedy | 100 | 0.690 [0.594, 0.772] | +87 [+60, +115] | W 0.650, M 344 |
| search vs MctsAi23i | 50 | 1.00 | 1089 [1065, 1113] | |
| greedy vs MctsAi23i | 50 | 1.00 | 992 [962, 1021] | |
| search vs MctsAiZoning | 50 | 1.00 | 1055 [1032, 1077] | |
| greedy vs MctsAiZoning | 50 | 1.00 | 1003 [975, 1031] | |

Real time (no `--input-sync`), search against MctsAi23i, per-frame
`processing()` times:

| T | games | p50 ms | p99 ms | max ms | frames over 16.67 ms | M |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 9 | 0.61 | 41.0 | 174 | 24.7 % | 1010 |
| 2 | 10 | 0.68 | 34.6 | 310 | 19.1 % | 1019 |
| 4 | 10 | 0.64 | 27.6 | 339 | 12.1 % | 1045 |

The T=1 cell has 9 games; one did not finish and was not retried.

- **Verdict, pre-registered rule: deploy greedy alone.**
  - Against greedy, the W lower bound is above 0.50 in the P2 order
    (0.594) and below it in the P1 order (0.467).
  - Against MCTS, search is better, not worse: +97 and +52 HP. The
    non-inferiority test passes easily.
  - Real-time overruns are 12.1 % of frames at the best T (bar < 1 %).
    About half of decision frames run late. The VM shares 4 cores with
    the Java game and the MCTS opponent, so this is a pessimistic box.
    Overruns cost little against MCTS: M is 1045 in real time against
    1089 in lockstep.
- **What failed: sim-to-real, not information.** 8.10ar showed the
  honest wire rebuild costs ~nothing in the simulator (M 355 against
  366 with truth). In the real game the same search beats greedy by a
  mean of +56 HP (W 0.63), against +355 (W 0.69) in `env_eval`. The seat
  pattern also flips: the simulator favoured seat 0, the real game
  favours P2. Either the rollouts mispredict Java frames, or the
  bridge's search path differs from `env_eval`'s on real frames. 8.10b2's
  parity test feeds the `.so` wires built from simulator frames, so it
  cannot tell these apart. The pre-registered next check is the
  fixture comparison: do rollouts predict Java frames as well as the
  differential tests say (PLAN.md §0.8)?
- **Latency also failed** and stays a separate problem. Mean decision
  time is ~13 ms, but the tail on a shared 4-core box is not close.

## Stage 8 · 8.2gr exploiters of greedy s19 (sweeps/s24g.json, 2026-10-15)

8.2's three arms (s21r overrides, seeds 91–93, 100M, obs spec 3) with
`selfplay.frozen_argmax 1`. Every env plays greedy
`s19-pfsp300m-d8-s76@299892736`.
- **Box check:** the effective ini on the box has `frozen_argmax = 1`.
  CPU/GPU agreement is 1.0000 on all three arms.
- **Head to head:** `eval_match.py` on the VM against
  `s19-pfsp300m-d8-s76@299892736~argmax`, 500 episodes per order, delay
  14, seed 1. Reports are in `eval/research/8.2gr/`. M = (a_vs_b −
  b_vs_a)/2.
- **Pre-launch fix:** the first `--smoke --build` showed every arm would
  have died at start on `missing key [vec] hist_policy_obs_size`. Fixed
  in 3c00727.

| exploiter | W as seat 0 [95 %] | W as seat 1 [95 %] | M vs greedy s19 | rung 8 M (seats) | rung 9 M |
|---|---|---|---:|---|---|
| s24g-exp-s76-s91 | 0.376 [0.335, 0.419] | 0.366 [0.325, 0.409] | −202 | −9 / 37 | 990 / 1047 |
| s24g-exp-s76-s92 | 0.478 [0.435, 0.522] | 0.484 [0.440, 0.528] | −34 | 74 / 103 | 1010 / 1027 |
| s24g-exp-s76-s93 | 0.486 [0.442, 0.530] | 0.468 [0.425, 0.512] | −63 | −41 / −18 | 969 / 1016 |

- **Verdict, 8.2's pre-registered rule: not exploitable at this
  budget.**
  - All six W upper bounds are below 0.55 (the highest is 0.530).
  - No exploiter beats greedy s19 at all: M −202, −34, −63.
- **Against 8.2's exploiters of the sampling policy:**
  - Mean M is −100 here, against +67 there (+247, −99, +54).
  - The difference is −167 (Welch t −1.48, df 3.0). Three seeds each,
    so it is not significant, but the direction is the opposite of the
    worry.
  - 8.2 was inconclusive, with one seed clearing +247. Here every seed
    loses.
- **The exploiters are narrow.** Rung 8 is about 0 (s19 itself is
  ~900), and rung 9 is ~1000.
- **Shipping decision (8.2g rule): ship greedy.** Greedy is not more
  exploitable than sampling; on this evidence it is less exploitable.
  The 7.6 candidate stands: `s23-gen2-d8-s77@299892736~argmax` (HO 696,
  W 0.920, secondary 736; FINDINGS "Greedy gen 2 against greedy s19").
  - Caveat: 8.2gr tested greedy s19, not greedy gen 2.
  - 8.5x found gen 2 (sampling) no easier to exploit than s19 (mean
    +58 against +67).

## Stage 8 · 8.10c sim-to-real diagnosis and the catch-up fix (VM, 2026-10-15)

Task 8.10c (runner) plus review. Same setup as 8.10r: searcher
`s19-pfsp300m-d8-s76@299892736`, `--search 3,4,16 --honest 4`, T=4,
lockstep, ZEN mirror, 3 × 3600, delay 14, against the same checkpoint
at `~argmax`.
- **Runner's checks (20 recorded real games): all clean.**
  - Bridge search against in-process and `.so` copies on Java wires:
    26934 decisions, no mismatch.
  - Wire rebuild against the Java log: 0 mismatches.
  - 64-frame rollouts on the keys Java applied: 0 divergences.
  - Plain sampling vs greedy: sim M −244, real −171 (50 per order).
    Opponent pairing does not explain the search's drop.
- **Review found a bridge-only bug those checks share.**
  - A twin game (`env_eval`, same seed, seat and deterministic opponent
    as recorded game `seat0-seed1`) splits from the real one at
    decision 24.
  - Java's round has an extra frame 0 before any input. The real
    game's frame label is one ahead of the simulator's for the same
    state.
  - `honest_rebuild` looked its decision records up by that label.
    On Java frames it found 0 of 20000, so the catch-up played action 0
    for both players across the delay window in every real game.
  - Fixed in `c6bfe08` (lookup by `decision_tick`). `env_eval` output
    is byte-identical. `make diag-810c` (gate) replays a Java record
    with a tiny checkpoint and fails on any miss.
- **Rerun of 8.10r's head-to-heads on the fixed tree.**

| cell | n | W [95 %] | M [95 %] | before fix (8.10r) | sim (8.10ar) |
|---|---:|---|---|---|---|
| search P1 vs greedy | 100 | 0.545 [0.448, 0.639] | +44 [+11, +78] | 0.565, +24 | 0.735, +367 |
| search P2 vs greedy | 100 | 0.650 [0.553, 0.736] | +73 [+40, +105] | 0.690, +87 | 0.650, +344 |

- **Verdict: the fix is real but not the cause.** Mean M is +58,
  against +56 before and +355 in the simulator. Deploy greedy alone
  stands (8.10r's rule: the P1 W lower bound is below 0.50).
- **What is left.** Every component matches Java when it is checked
  alone. The whole game still does not. The simulator also drops each
  round's first key, and its frame labels run one behind Java's. That
  offset sends twin games apart within the first second, so a twin
  cannot yet point at a later divergence. Making the simulator's round
  start Java-exact would let a twin game track a real one until the
  first real difference.
- **Raw data:** `eval/research/8.10c/` (records, `plain/`,
  `rerun/ck`, `rerun/reports`, `gate-fixed/`).

## Stage 8 · 8.10d sim and real agree; the sim's search edge was a leak (VM, 2026-10-16)

Task 8.10d (runner) plus review. Same setup as 8.10r and 8.10c.
- **Runner: twin games match.** The simulator's round clock is now
  Java's (`[env] java_round_start = 1`, the default; 0 is the old
  environment byte for byte). Five bridge-search fixes followed: key
  history order, sliding command window, belief observation, whole
  macro latch, and `fice_search_set_match`. Then `env_eval` replays all
  20 recorded real games to the last frame. The review re-twinned the
  400-frame gate game and `seat1-seed9` (9006 frames): both match.
- **Review: the sim's +355 was an information leak.** In `env_eval`
  the search's opponent model observed the opponent's own observation
  vector, which carries its controller state and the macro it has
  already committed to. The bridge never had that. 8.10d's fix gives
  the model only the delayed view on both sides. One cell (seat 0, seed
  1, first 40 episodes) splits the two changes:

| sim setup | M vs greedy |
|---|---:|
| old clock, model sees the opponent's observation (8.10ar) | +363 [SE 34] |
| old clock, model sees only the delayed view | +116 [SE 35] |
| new clock, delayed view only (8.10d baseline) | +73 [SE 27] |

  The leak is about 250 HP. The clock is about −40, inside the noise.
  Every sim search number before 8.10d (8.9r, 8.10ar) carries the leak.
  8.10r's "sim-to-real, not information" was wrong: it was information.
- **Real-game rerun on the 8.10d tree,** 100 games per order:

| cell | n | W [95 %] | M [95 %] | sim (8.10d) |
|---|---:|---|---|---:|
| search P1 vs greedy | 100 | 0.590 [0.492, 0.681] | +49 [+15, +83] | +89 |
| search P2 vs greedy | 100 | 0.655 [0.558, 0.741] | +79 [+47, +111] | +78 |

- **Verdict.** Sim and real agree: search is worth about +60 to +80 HP
  over greedy in both. 8.10r's rule still says deploy greedy alone (the
  P1 W lower bound is 0.492, below 0.50), and the real-time overruns
  are unsolved. Search is a modest real lever, not the +355 it looked
  like.
- **Consequence.** The simulator is now trustworthy for whole games.
  Future training runs on the Java clock by default (ladder shift on
  one cell −10 HP).
- **Raw data:** `eval/research/8.10d/` (twin records, `baseline/`,
  `leak/`, `rerun/ck`, `rerun/reports`).

## Stage 8 · 8.10e search fits the frame; deploy rule passes (VM, 2026-10-17)

Task 8.10e (runner) plus review. Same setup as 8.10r and 8.10d:
searcher `s19-pfsp300m-d8-s76@299892736`, `--search 3,4,16 --honest 4`,
T = 4, greedy is the same checkpoint at `~argmax`.
- **Runner: search starts L frames early.** `fice_search_begin` at frame
  t − L snapshots the env, policies, honest tables and RNG; a
  coordinator thread runs the search on the existing pool;
  `fice_search_collect` at frame t returns the action. The live act and
  its RNG draw stay on frame t, so twins still match (the L = 1 twin
  matches). L = 0 is byte-identical to 8.10d on all 400 sim episodes.
- **Simulator cost of L** (200 episodes per seat, SE about 14 HP per
  cell, about 19 HP on a difference):

| L | seat 0 M | seat 1 M |
|---:|---:|---:|
| 0 | +89 | +78 |
| 1 | +78 | +66 |
| 2 | +94 | +95 |
| 3 | +36 | +38 |

  L = 1 and L = 2 cannot be told from L = 0. L = 3 costs about 45 HP.
- **Real time at L = 1,** against MctsAi23i, 10 games: frames over
  16.67 ms are 0.094 % at T = 4 (p99 10.1 ms; 8.10r was 12.1 %), and
  1.04 % at T = 2. The bar is 1 %: T = 4 clears it. Those two reports
  predate the review's `search_lead` field in bridge reports.
- **Deploy test at L = 1, lockstep** (reviewer, `deploy/run.sh`):

| cell | n | W [95 %] | M [95 %] | 8.10d, L = 0 |
|---|---:|---|---|---|
| search P1 vs greedy | 200 | 0.640 [0.571, 0.703] | +71 [+47, +95] | 0.590, +49 |
| search P2 vs greedy | 200 | 0.578 [0.508, 0.644] | +66 [+43, +89] | 0.655, +79 |
| search vs MctsAi23i | 50 | 1.00 | 1107 [1085, 1130] | greedy 992 (8.10r) |
| search vs MctsAiZoning | 50 | 1.00 | 1054 [1035, 1072] | greedy 1003 (8.10r) |

- **Verdict, 8.10r's rule: deploy search at L = 1, T = 4.**
  - The W lower bound is above 0.50 in both orders (P2 by 0.008).
  - Against MCTS, search is not worse than greedy: +115 and +51 HP. The
    greedy MCTS cells are 8.10r's, on the old round clock, which moved
    one plain-policy ladder cell by about 10 HP.
  - Real time is under 1 % of frames over budget at 4 threads. 2
    threads is not enough.
  - Search is worth about +70 HP over its own greedy policy in the real
    game, at no measured cost from the one-frame lead.
- **Open: the shipping checkpoint.** All search tests used s19-s76. The
  greedy shipping candidate is `s23-gen2-d8-s77~argmax` (8.2gr), and
  8.11 may replace it. Shipping search on that checkpoint needs one
  head-to-head (search against its own greedy, both orders) on the
  final choice.
- **Raw data:** `eval/research/8.10e/` (sim cells, `rt-L1-T*`, `twin/`,
  `reports/`, `deploy/ck`, `deploy/reports`).

## Stage 8 · 8.11 the s19 recipe at 1B (box, 2026-10-17)

`s26-pfsp1b-d8-s{73,75,76,77,78}` is `s19-pfsp300m`'s recipe (growing
pool, PFSP, entropy 3e-4) at 1B steps. `s26c-pfsp300m-d8-s*` is the same
recipe at 300M on the same tree (Java round clock), the control. Both
pinned at `befec77`, fast ladder and panel v4, CPU/GPU agreement 1.0000.
Judged with `tools/compare.py`, five seeds a side; held-out is
`--panel v4 --members @held_out` (14 cells).

| seed | rung 8 M s19 | s26c | s26 | held-out M s19 | s26c | s26 |
|---|---:|---:|---:|---:|---:|---:|
| 73 | 802 | 847 | 787 | 296 | 350 | 196 |
| 75 | 889 | 789 | 535 | 287 | 323 | 294 |
| 76 | 899 | 781 | 909 | 299 | 229 | 332 |
| 77 | 903 | 488 | 659 | 280 | 351 | 118 |
| 78 | 815 | 1013 | 229 | 290 | 316 | **487** |
| mean (SD) | 862 (49) | 784 (190) | 624 (261) | 290 (8) | 314 (50) | 285 (140) |

Rung 8 M is the seat mean.

- **P1 fails.** Rung 8 M, s26 against s26c, is −153 / −166 by seat
  (p 0.32 / 0.29, Holm 1). It is past the −100 floor. Seed 78 drifts to
  +229. Rung 9 is up (+71 / +59, n.s.).
- **P2 does not increase.** Held-out M is −30 / −26 (p 0.67 / 0.71),
  indistinguishable.
- **Seed spread grows with budget.** The held-out SD is 140 at 1B,
  against 50 for s26c. The 1B seeds go different ways:
  - s78 reaches 487 held-out, the highest sampled held-out in the
    record (s23-s77 is 321), while its rung 8 collapses.
  - s77 falls to 118.
  - The 1B games are longer (rung 8 episode length 5146 against 3652),
    with more fireballs and more distance. Some seeds learn a zoning
    style that beats policies and loses to bot 8.
- **Control check (not a gate): the clock did not change the mean.**
  s26c against committed s19:
  - Rung 8 M is −88 / −68 (p 0.37 / 0.48).
  - Held-out is +24 / +23 (p 0.32 / 0.39).
  - Rung 9 is +95 / +93 (p 0.048 / 0.055 raw, Holm 1).
  - None of this survives Holm. But s26c's spread is about six times
    s19's (held-out SD 50 against 8; rung 8 SD 190 against 49). Either
    s19's ±8 was a lucky draw of five seeds, or the clock widened the
    spread. These data cannot tell which. Read s19's ±8 as optimistic.
- **Verdict, by the pre-registered rule: the recipe stays at 300M.**
  1B with PFSP drifts the way 1B with a frozen pool did (exp 9), more
  slowly and on fewer seeds.
- **Proposal for the next policy step.** More budget on this recipe does
  not help, so the next lever is not the gen-2 pool swap at 1B (8.5
  already showed exploiter swaps buy rung 8 only). It is a 1B run that
  keeps the bots in the opponent mix: the bot league (exp 6) held rung 8
  where the policy-only pool drifted. Alternatively, checkpoint
  selection inside a run. s26-s78 at 487 says that some 1B
  checkpoints are better on policies, but the final step is not chosen
  for that.
- **Adoption:** ladder cells and panel v4 reports for all ten arms
  (`eval/reports/f7/`, `eval/panel-reports/v4/`). s26c is now the
  same-clock reference for `s19-pfsp300m`.
- **Greedy check (VM panel v4, `~argmax`),** run on the two s26 seeds
  that held held-out up. Raw cells are in `eval/research/8.11g/`.

| checkpoint | HO M | HO W | secondary | rung 8 M | rung 9 M |
|---|---:|---:|---:|---:|---:|
| `s23-gen2-d8-s77~argmax` (shipping) | 696 | 0.920 | **736** | **1170** | 1080 |
| `s26-pfsp1b-d8-s78@999817216~argmax` | **724** | **0.944** | 707 | 0 | 1200 |
| `s26-pfsp1b-d8-s76@999817216~argmax` | 676 | 0.929 | 687 | 1075 | 1260 |

  - s26-s78's +28 held-out comes from `league-s78` (+243) and `exp-s93`
    (+101), the two members whose lineage is in the pool. On the
    secondary it is −29. It draws rung 8 (bot cells are one game each
    under greedy). It was also picked as the best of five on sampled
    held-out.
  - **The shipping checkpoint stays `s23-gen2-d8-s77~argmax`.**

## Stage 8 · 8.10e ship test: search on the shipping checkpoint (VM, 2026-10-17)

The head-to-head 8.10e left open. Searcher `s23-gen2-d8-s77@299892736`
(sidecar `sample`), `--search 3,4,16 --honest 4`, L = 1, T = 4,
lockstep, against the same checkpoint at `~argmax`, 200 games per seat
order, seed 1. Driver `eval/research/8.10e/ship/run.sh`; per-game rows
in `ship/ck`, bridge reports in `ship/reports`. Wilson 95 % intervals
on W, normal intervals on M (`hp_diff_sum` per game, SD 225–232; the
s19 cells of the deploy test had SD 164–173).

| cell | n | W [95 %] | M [95 %] | s19-s76 deploy test |
|---|---:|---|---|---|
| search P1 vs greedy | 200 | 0.555 [0.486, 0.622] | +28 [−4, +60] | 0.640 [0.571, 0.703], +71 |
| search P2 vs greedy | 200 | 0.560 [0.491, 0.627] | +70 [+39, +101] | 0.578 [0.508, 0.644], +66 |
| pooled | 400 | 0.557 [0.509, 0.605] | +49 [+27, +71] | – |

- **8.10r's rule, by the letter: not met.** The W lower bound is below
  0.50 in both orders (by 0.014 and 0.009). The rule's verdict is
  "deploy greedy alone" on this checkpoint.
- **Search is still positive.** M is +49 pooled, significant, and +70
  significant as P2; both W point estimates are above 0.55 and the
  pooled W lower bound is 0.509. Nothing in the cells says search costs
  anything; it buys about 50 HP here against about 70 on s19-s76.
- **Why smaller than on s19.** Games on s23-s77 are more volatile (SD
  up about a third), so the same n gives wider intervals, and the
  greedy s23-s77 policy is the stronger baseline (held-out 696 against
  606). Both reduce what look-ahead adds.
- **Real time is unchanged:** the search cost does not depend on the
  checkpoint (8.10e: 0.094 % of frames over 16.67 ms at T = 4).
- **Open: the shipping configuration.** Three candidates, none tested
  against each other: greedy s23-s77 alone (the rule's answer),
  s23-s77 with search (M +49 here), and s19-s76 with search (passes the
  rule, +70 over its own greedy, from a baseline about 90 HP lower on
  greedy held-out). One head-to-head, s19-s76 search against greedy
  s23-s77 in both orders, would settle the last two.

## Stage 9 · runner measurements (VM, 2026-10-17)

Code landed for 9.1–9.2, 9.4a, 9.5a and 9.6a. What was measured is below. Nothing here is a win rate, and nothing was run on a GPU.

- **9.1b, spec 5 cost.** `sizeof(FiceGame)` is 103320 bytes. A memcpy of one is 1.831 µs. `puf_step` at delay 14 was 2.62 µs, so a scratch game inside `Env` would be about 7.9 % of an 8-frame rollout. The scratch is a pointer. Bench, delay 8, 300000 steps, this VM, `nproc` 4:

| spec | cores | frames/s | time vs spec 4 |
|---|---:|---:|---|
| 4 | 1 | 381849 | – |
| 5 | 1 | 195116 | 1.96× |
| 4 | 4 | 1204666 | – |
| 5 | 4 | 666848 | 1.81× |

  The one-core timer includes setup. The four-core timer starts after the envs are built, because character load is not safe on several threads at once. Extra time is about 2.5 µs per frame. s27's `wall_clock_s` should use the one-core ratio, about twice spec 4. `fixtures/BENCH.md` was not rewritten. A GPU training step was not run.
- **Spec 3 still matches `ecbc170`.** 201 rows, 2 seats, 264 floats, 424512 bytes, `cmp` matched, on the CPU `puf_init` path at delay 8, `java_round_start` 1, the s19 recipe.
- **9.1d, wire projection.** The bridge tail is not the env's projected tail. `make gate` on 2026-10-18 printed `OBS PROJ TWIN` and did not fail. Mismatches are float counts on decision frames, not a score:

| fixture | decisions | mismatches |
|---|---:|---:|
| smoke | 150 | 61 |
| cov_guard_zen_zen | 225 | 92 |
| cov_proj_nez_zen | 225 | 304 |
| cov_rush_garnet_lud | 225 | 8 |
| cov_air_lud_zen | 225 | 390 |
| cov_throw_zen_garnet | 225 | 80 |
| total | | 935 |

  The smoke fixture's first mismatches include energy, hit count, position, speed, state, action and the opponent delta. A spec-5 checkpoint trained on the frame path and played on the bridge would see a different tail. v3 and v4 goldens were not regenerated. 9.1e, in the next section, trains on the wire path. This 935-float count is the frame path against that wire path, measured before training switched.
- **9.2c, tournament clock.** The self-test passed in 7.2 s and picked `0000000000000020.bin`, mean M −2.250. The EMA file was not the pick. That pick is whatever the short fabricated matches scored. The "about ten minutes" figure for a real round robin was not measured: this checkout has no s26 `.bin` files. The 12-hour scale of that self-test is retired in the next section.
- **9.5a.** The frozen seat's value is already stored by its rollout forward, so the minimax reward does not need a second forward. `selfplay.minimax_coef` 0 skips the kernel. Bit-identity against a build without the patch was not measured. No GPU step was run.
- **9.6a.** No code changed. `Env` has one `action_repeat` for both seats, so a cadence-6 learner also makes the frozen pool and the bots decide every 6 frames. Outside training the repeat is fixed at 4 (`eval.py`, `panel.py`, `bridge/agent.py`). Shipping cadence 6 on today's latch measures a slower opponent.

## Stage 9 · 9.1e and 9.2e (VM, 2026-10-18)

`make gate` passed (exit 0) after both pieces. No GPU step was run. `fixtures/BENCH.md` was not rewritten.

### 9.1e · Training uses the wire projection

Spec 5 training packs the delayed frame into the 439-byte wire and calls `fice_obs_project_wire`, which is the body of `fice_proj_obs`. The hard twin compares that training path with `fice_proj_obs`. It is 0 mismatches on every fixture. `obs-golden` fails otherwise.

| fixture | decisions | train vs `fice_proj_obs` |
|---|---:|---:|
| smoke | 150 | 0 |
| cov_guard_zen_zen | 225 | 0 |
| cov_proj_nez_zen | 225 | 0 |
| cov_rush_garnet_lud | 225 | 0 |
| cov_air_lud_zen | 225 | 0 |
| cov_throw_zen_garnet | 225 | 0 |

The frame path still differs. The names below are the twin's first mismatch per seat, from stderr, labelled by `field_name`. They are the first field that differs, so a later float in the same vector can also differ and not appear here. The idle-opponent exactness script printed no `wire-vs-frame field` line: those scripted frames matched. The fixture twin is the loss list.

`fighter[0]`: hp, energy, speed.x, speed.y, state[0], state[2], action[1], action[9], action[10], action[13], action[16], action[18], action[42], remaining_frame, control, hit_confirm, hit_count, attack.active, attack.left, attack.right, attack.top, attack.bottom, attack.current_frame.

`fighter[1]`: hp, energy, centre.x, centre.y, hitbox.left, hitbox.right, hitbox.top, hitbox.bottom, speed.x, speed.y, action[1], action[9], action[16], action[18], remaining_frame, control, hit_confirm, hit_count.

`global.opponent_dx`, `global.opponent_dy`.

Projectiles: `[0][0]` and `[1][0]` active, x, y, speed_x; `[0][1].x`, `[0][2].x`, `[1][1].x`, `[1][2].x`.

That list is the rebuild work. The bridge search rolls out from the same rebuild, so 8.10e searches a state that is missing these fields too.

`fixtures/obs_golden.json.gz` was regenerated at version 5 (22280 bytes to 22245). `fixtures/obs_golden_v3.json.gz` and `fixtures/obs_golden_v4.json.gz` were not rewritten. The same `obs-golden` run printed `OBS V4 MATCH 204`, `OBS V3 MATCH 204`, and `OBS MATCH 10200`. A fresh spec-3 dump against `ecbc170` was not taken. The observation change is the spec-5 branch.

Bench, delay 8, 300000 steps, this VM, after the Java games had finished. The one-core timer includes setup. The four-core timer starts after the envs are built.

| spec | cores | printed line | frames/s | vs spec 4 in this run |
|---|---:|---|---:|---:|
| 4 | 1 | `BENCH 0.808028230 300000 126312` | 371299 | – |
| 5 | 1 | `BENCH 1.506697392 300000 126312` | 199111 | 1.86× |
| 4 | 4 | `THREADS 4 4 1.158418667 1200000` | 1035903 | – |
| 5 | 4 | `THREADS 5 4 2.160596477 1200000` | 555401 | 1.86× |

9.1b's spec 5 rates on this VM were 195116 frames/s (one core) and 666848 (four cores, 1.800 s). This run's four-core spec 5 time is 2.161 s, 1.20× that 9.1b time. The one-core rate is within a few percent of 195116. s27's `wall_clock_s` should still use about twice spec 4 on one core. The wire path is the training path from here.

### 9.2e · Each unordered pair is played once

`run_tournament.py` builds `i < j` only, plays both seat orders, and stores `(j, i)` as the negation of M. The self-test requires n×(n−1) directed cells and each opposite equal to that negation.

The self-test pick is `0000000000000020.bin`, mean M −3.125, in 7.3 s. It is a live file. The EMA file played and was not the pick. The 9.2c self-test, before the spec-5 wire projection, picked the same file at mean M −2.250. The old `i != j` pairing, re-run on the new observation, also picks `0000000000000020.bin` at −3.125. The two live nets tie, and the later step wins. The mean moved with the observation. The fabricated nets are obs spec 5, because `fabricate_checkpoint` writes the current `FICE_OBS_SPEC_VERSION`.

Cost of the real tournament: 55 pairs × 2 orders × 200 episodes. The reviewer's measurement on this VM, real nets s23-s77 against s19-s76, 3600-frame rounds, is 0.54 s per episode on one core. That is about 3.3 core-hours, about 6 minutes on a 32-core box with `--jobs` at `usable_cpus()`, the default. This checkout did not re-time that pair, and it has no s26 `.bin` files, so an 11-candidate s26 tournament was not run. The earlier "about 12 hours" was a serial scale of the 180-frame fabricated self-test. A net that ends a round early is faster than 0.54 s.

## Stage 9 · 9.4b past competition entries (VM, 2026-10-18)

Standard-track Java top three, newest year first, from the official yearly zips at `https://www.ice.ci.ritsumei.ac.jp/~ftgaic/Downloadfiles/`. One game each, seed 1, ZEN vs ZEN, 3 rounds, 3600 frames, weights `eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin`. A pass is a finished game, our HP lost above 0, and no exception in the Java stderr. `hp_lost` is the sum over rounds of `(400 − our remaining HP)`. It is not a win rate.

**Verdict: stop, at the time of this smoke.** One of twenty-two jars passed. The reviewer's 30 games per entry were not run, so there is no figure beside Kim, Park and Yang (CoG 2020). No jar was patched or recompiled. BlackMamba's published weight CSVs were not installed, and log4j was not added for the PI jars. 9.4c, in the next section, replaced the set on disk. The tables here are this smoke.

Passed in this smoke. At the end of 9.4b the checksum file named only this jar. 9.4c replaced that file; see the next section.

| Name | Year | Track | Rank | sha256 | Result | Seconds |
|---|---|---|---|---|---|---|
| ReiwaThunder | 2019 | standard | 1 | `09b932a24ede5e1455b227dbb565800e83204f8b2e7cba1d8a424f00d0aa5294` | loaded, acted, `hp_lost=515` | 17 |

`make comp-smoke` rechecked that jar and passed with the same `hp_lost`. One smoke game is not a yardstick.

Dropped. Each failed in about 1 s except BlackMamba (11 s). FightingICE 7.1's interface is `aiinterface.AIInterface` with `getInformation(FrameData, boolean)`. It has no `gameInterface.AIInterface`.

| Name | Year | Track | Rank | sha256 | Why |
|---|---|---|---|---|---|
| BlackMamba | 2021 | standard | 1 | `99cbf45b4e64d841e6e04ce3449b8fea4774f85f4e52587b64014a8961b80ab7` | finished, `hp_lost=0`; `FileNotFoundException` for `data/aiData/BlackMamba/ZEN/normal/*.csv` (the zip has those files; the fetch installs the jar only) |
| Thunder2021 | 2021 | standard | 3 | `d360ce4beaacaa06eddc5c5dbe56fe9807bec928b2ee5f3492130defd575fb74` | `AbstractMethodError`, no `getInformation(FrameData, boolean)` |
| ERHEA_PI | 2020 | standard | 1 | `e4aa67d0e5489860463af8fcc8ad146ee1ba7febfbbad8ec459ccb03a0646189` | `NoClassDefFoundError: org/apache/log4j/BasicConfigurator` |
| TeraThunder | 2020 | standard | 2 | `9b202660b7937f90dbe9e3dad88c8374ea3adc82d7cc952a0337a22e1056d358` | same `getInformation(FrameData, boolean)` mismatch |
| RHEA_PI | 2019 | standard | 2 | `0677ccc064cdab493bc7f0a553b3e24de91b39910677e8e970976c4b51f06e55` | same missing log4j class |
| Toothless | 2019 | standard | 3 | `74adebe54e6a28a694a513b520cffd093dc6791cf47909b8dda49b4399eea157` | `NoSuchMethodError` on `getInformation(FrameData)` |
| Thunder | 2018 | standard | 1 | `04cae5d68d01db3f738f35b87cc5d8419b688631c558b555f85db765b8ea53db` | same `getInformation(FrameData, boolean)` mismatch |
| KotlinTestAgent | 2018 | standard | 2 | `6252321ab8aa7a06f115f536305cfbe28bdd056282e923f7be36fb4ac1d4a42c` | same mismatch |
| JayBot_GM | 2018 | standard | 3 | `64b032231f66652525cefb5a02ced76306290769459e579be868b9bf69c54c3d` | same mismatch |
| GigaThunder | 2017 | standard | 1 | `434ebae063fa92ac94457da9642dd0a527b48c3c02c12fb9c53d342b00243af3` | `NoClassDefFoundError: gameInterface/AIInterface` |
| FooAI | 2017 | standard | 2 | `1786f8a08ffaf8d3da2f78dbe47e5ff46d7d1e43e56474ae87005df2da34a9cb` | same old interface |
| JayBot_2017 | 2017 | standard | 3 | `4e644da471e8de1c3b236d2c3ec066ba11549a9c4f4cab1bdec2a60a67be40fc` | same old interface |
| Thunder01 | 2016 | standard | 1 | `7ba9746d0e42254318b279eb9646e116bcc3689ce585551347d7a015c11e5fbb` | same old interface |
| Ranezi | 2016 | standard | 2 | `bc1e7212d4fd3e1ee0c695667397014a126edd78e26d102aab96c6d2c5d2204c` | same old interface |
| MrAsh | 2016 | standard | 3 | `fd2cfa52c580bbe65e4c57f0296bccad63dc64109b577bb1274fefb09f0b6584` | same old interface |
| Machete | 2015 | standard | 1 | `ba4812d96a62f16f794e28180c4af6d579b52854f7a56d210365140eb6edcf2e` | same old interface |
| Ni1mir4ri | 2015 | standard | 2 | `3a9cbfc59a5e40675b19c795c471277443c4e60c73a07712564c86aef1ac4e11` | same old interface |
| Jay_Bot | 2015 | standard | 3 | `2c257cbe92181fa09597b2d24c7dc5e10ef5b0a260685d6d7eaccb072e7aa368` | same old interface |
| T3c | 2014 | 3C | 1 | `6eaedbbb9a191814678e6ed601fa0ca7895f4470b0966ce17fcba91b374c1112` | same old interface |
| ATTeam2 | 2014 | 3C | 2 | `32c8ad787c861ec3662492f051f1d2cff013b46f541e27ba4b45e215a63fa9e2` | same old interface |
| DragonKing3C | 2014 | 3C | 3 | `ea399fa921353259c0fef27bbb16f6d013612709009bbc209287fae6f043e3d2` | same old interface |

2021 rank 2 and 2020 rank 3 are Python, so those years contributed two jars. No fourth place was fetched.

**Not fetched, later.** 2021 standard rank 2 WinOrGoHome and 2020 standard rank 3 ButcherPudge are Python. The DareFightingICE AI track from 2022 is the blind track: 2025 rank 1 Pythunder, rank 2 Mana Ropé 25, rank 4 tie 8625AI (rank 3 is BlindAI; the zip has `.py` and no jars); 2023 rank 1 PyThunder, rank 2 CAS, rank 3 BAISIK (`.py`, no jars); 2022 rank 1 Sounder is a jar, rank 2 MctsAi65, rank 3 BlindAI. 2024 rank 1 PyThunder2024, rank 2 blaze, rank 3 TrainerA were not confirmed: `2024AI.zip` was not opened. 2026 is an LLM competition, not the standard Java track. 2014's other full-observation league (1C: CodeMonkey, VS, T1c) has jars in `2014AIs.zip` and was not fetched. 2013 published source zips under `Downloadfiles/2013AIcodes/`, not a jar archive.

A jar that fails to load throws on the main thread while other threads keep the JVM up. The first FooAI smoke hung for that reason. `eval_bridge.py` now ends the batch on `Exception in thread` and kills the process. The tooling contract is in the 9.4b note in `ARCHITECTURE_IMPLEMENTATION.md`.

**Reviewer's measurement, ReiwaThunder (VM, 2026-10-18).** `tools/eval_bridge.py --opponents ReiwaThunder --games 30 --seed 1`, ZEN mirror, delay 14, 3 rounds of 3600 frames, policy in seat 0, s23-gen2-d8-s77 @ 299892736. M is the per-game `hp_diff_sum`; ± is 1.96 SE over games.

| policy | W | M (HP) | HP lost per game | frames | distinct games |
|---|---|---|---|---|---|
| greedy (`s23-s77-argmax` sidecar) | 30/30 | +1080 | 120 | 1905 | 1 |
| sampled (`s23-gen2-d8-s77` sidecar) | 30/30 | +713 ± 70 (min +237) | 465 | 3836 | 30 |

- **Greedy is one game thirty times.** Argmax play against a deterministic jar AI, with the same seed, repeats the same match. A greedy row against a deterministic opponent is n = 1; read the sampled row.
- **We beat the 2019 champion every game.** It is harder than the jar's MCTS agents (sampled M +713 here vs +940 against `MctsAi23i` for the Stage 6 reference, and about four times the HP lost), but W is saturated again.
- **Beside Kim, Park and Yang (CoG 2020), ~94 % against competition entries:** one entry, one character, n = 30, so this is level with or above their figure, and it is not a ranking against it. 9.4c added six more entries that finish a smoke game. Their 30-game rows were not run, so the figure beside Kim, Park and Yang is still this ReiwaThunder sample.
- Raw: `eval/research/9.4b/{greedy,sample}/ReiwaThunder.jsonl`; reports `eval/reports/*-bridge-checkpoint-vs-ReiwaThunder.json` (untracked).

## Stage 9 · 9.4c competition entries that needed setup (VM, 2026-10-18)

Same smoke as 9.4b: one game, seed 1, ZEN vs ZEN, weights `eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin`. A pass is a finished game, `hp_lost > 0`, and no `Exception` in the Java stderr. `hp_lost` is the sum over rounds of `(400 − our remaining HP)`. It is not a win rate. Seconds include JVM startup. The sha256 is the published jar. The five shimmed names load our jar from `data/ai`; the original stays in `comp_ais`.

`make comp-smoke` passed on these seven. The reviewer's 30 games were not run.

| Name | Year | Track | Rank | sha256 | Result | Seconds |
|---|---|---|---|---|---|---|
| BlackMamba | 2021 | standard | 1 | `99cbf45b4e64d841e6e04ce3449b8fea4774f85f4e52587b64014a8961b80ab7` | data installed, `hp_lost=1200` | 21 |
| Thunder2021 | 2021 | standard | 3 | `d360ce4beaacaa06eddc5c5dbe56fe9807bec928b2ee5f3492130defd575fb74` | shim, `hp_lost=1185` | 29 |
| TeraThunder | 2020 | standard | 2 | `9b202660b7937f90dbe9e3dad88c8374ea3adc82d7cc952a0337a22e1056d358` | shim, `hp_lost=692` | 25 |
| ReiwaThunder | 2019 | standard | 1 | `09b932a24ede5e1455b227dbb565800e83204f8b2e7cba1d8a424f00d0aa5294` | no shim, `hp_lost=515` | 17 |
| Thunder | 2018 | standard | 1 | `04cae5d68d01db3f738f35b87cc5d8419b688631c558b555f85db765b8ea53db` | shim, `hp_lost=1160` | 33 |
| KotlinTestAgent | 2018 | standard | 2 | `6252321ab8aa7a06f115f536305cfbe28bdd056282e923f7be36fb4ac1d4a42c` | shim, `hp_lost=466` | 24 |
| JayBot_GM | 2018 | standard | 3 | `64b032231f66652525cefb5a02ced76306290769459e579be868b9bf69c54c3d` | shim, `hp_lost=527` | 44 |

BlackMamba's `hp_lost=1200` is 400 missing HP in each of three rounds. We were KO'd every round. That is damage, not a win.

Dropped after the setup the task asked for. nd4j and dl4j were not vendored. No second method was forwarded.

| Name | Year | Track | Rank | sha256 | Why |
|---|---|---|---|---|---|
| ERHEA_PI | 2020 | standard | 1 | `e4aa67d0e5489860463af8fcc8ad146ee1ba7febfbbad8ec459ccb03a0646189` | log4j got it past `BasicConfigurator`; then `NoClassDefFoundError: org/nd4j/linalg/learning/config/IUpdater` |
| RHEA_PI | 2019 | standard | 2 | `0677ccc064cdab493bc7f0a553b3e24de91b39910677e8e970976c4b51f06e55` | log4j got it past `BasicConfigurator`; then `NoClassDefFoundError: org/deeplearning4j/nn/api/Model` |

`log4j-1.2.17.jar` (sha256 `1d31696445697720527091754369082a6651bd49781b6005deb94e56753406f9`) is on `run_java.sh`'s classpath only. Its known CVEs are in the network appenders and `SocketServer`, which a local game does not open. No kept entry imports it. The jar stays because the two dropped entries needed it to get past `BasicConfigurator`.

The checksum file is 79 lines: these seven published jars plus BlackMamba's 72 csv files. The csvs are installed at `data/aiData/BlackMamba/`. The five shimmed names keep the published jar in `comp_ais` and load our class from `data/ai`. A smoke report's `jar_sha256` for those five is the shim jar. The table above is the published jar. ReiwaThunder and BlackMamba load the published jar. The shim forwards one method, `getInformation(FrameData, boolean)` to `getInformation(FrameData)`. KotlinTestAgent's jar bundles its own `struct.*` and `simulator.Simulator`. The child loader asks the game for `struct`, `aiinterface`, `simulator`, and the other game packages, so that one forward resolves against the game's classes. The shim jar also contains `CompShim$1`, the loader class. Omitting it throws `NoClassDefFoundError: CompShim$1`.

Toothless was left out. Its 9.4b error is `NoSuchMethodError` on the one-argument `getInformation(FrameData)`. The twelve 2014–2017 jars on `gameInterface.AIInterface` were not fetched again. `make gate` passed. `comp-smoke` is outside `gate`. `make comp-smoke` is the table above.

**Reviewer (2026-10-18).** log4j was removed again: `third_party/fetch.sh`, `third_party/checksums.sha256`, `tools/fetch_comp_ais.sh` and `tools/run_java.sh` are back to having no log4j. Only the two dropped entries needed it, and a 1.2.17 jar with known CVEs should not sit on every Java game's classpath for nothing. `make comp-smoke` re-run without it: all seven pass (JayBot_GM `hp_lost=174` this time; that opponent is not deterministic).

The log4j-on-classpath sentence and the 79-line checksum sentence above describe the tree before that removal. 9.4d is the current checksum and the current smoke.

### 9.4c · 30 sampled games, BlackMamba (reviewer, VM, 2026-10-18)

Same setup as the ReiwaThunder row: `s23-gen2-d8-s77` @299892736, sampled sidecar, seed 1, ZEN vs ZEN, 3 rounds of 3600 frames, 30 games.

| Opponent | n | games ahead on HP | M (95% CI) | best game M | HP lost / game | frames / game |
|---|---:|---:|---:|---:|---:|---:|
| ReiwaThunder (2019 #1) | 30 | 30 | +713 ± 70 | | 465 | 3836 |
| **BlackMamba (2021 #1)** | 30 | **0** | **−616 ± 99** | −13 | 1162 of 1200 | 4488 |

- **BlackMamba is the first opponent of any kind that clearly beats the shipping checkpoint.** It KOs us in nearly every round. The paper comparison (Kim, Park and Yang, ~94 %) is now one entry each way, not a lead.
- The five shimmed rows are not reported. The 9.4c shim never forwarded `roundEnd`, and all five declare it (9.4d Part 1). The run was stopped during the third opponent with Henry's go. The Thunder2021 and TeraThunder partial rows were set aside, not committed.
- A few minutes of the BlackMamba run overlapped zip downloads and `javap` on the VM. BlackMamba is time-limited, so contention would weaken it, not us.
- Raw: `eval/research/9.4c/sample/BlackMamba.jsonl`.

### 9.4c · Why BlackMamba beats s23-s77 (reviewer, VM, 2026-10-18)

From the per-frame JSON replays the game writes (`third_party/FightingICE7.1/log/replay/`, untracked), for the same 30 sampled games as the row above, against the 30 sampled ReiwaThunder games from 9.4b. Scripts: `eval/research/9.4c/diag/{replay_diag,openers,confirm}.py`. A hit is a frame where a side's HP drops, credited to the attacker's action on that frame. A sequence is hits less than 40 frames apart. The opener is its first hit.

| | vs BlackMamba | vs ReiwaThunder |
|---|---:|---:|
| rounds KO'd us / KO'd them (of 90) | 80 / 10 | 6 / 84 |
| HP taken / dealt | 35926 / 16413 | 14065 / 36613 |
| sequences against us / for us | 1011 / 688 | 554 / 1044 |
| HP per sequence against us / for us | 35.5 / 23.9 | 25.4 / 35.1 |
| share of our HP loss after the opener | **68 %** | 38 % |
| frames we spend guarding | 0.4 % | 0.3 % |

**BlackMamba's whole game is one hit-confirm.** A cheap opener for 5–10 HP, then `STAND_F_D_DFB` for 40 while we are still in hit-stun. The top strings are `STAND_B > DFB` (130), `AIR_DB > DFB` (100), `AIR_DB > STAND_D_DB_BB` (95), `CROUCH_B > DFB` (72) and `CROUCH_A > DFB` (63). `STAND_F_D_DFB` alone is 51 % of all HP we lose. Of its 459 starts, every one began while we were in `CROUCH_RECOV` or `STAND_RECOV`, and 455 landed (99 %). It never throws the move blind. FightingICE gives every AI a delayed frame, so a perfect confirm means BlackMamba is acting on a forecast of the present, not on what it sees. Our own `DFB` against ReiwaThunder lands 87 %, and 148 of 485 starts were blind. Against BlackMamba we start it only 118 times.

**Where the openers land.** BlackMamba's openers are jump-ins (`AIR_DB` 221, `AIR_B` 135, `AIR_DA` 45) and close pokes (`STAND_B` 190, `CROUCH_B` 85, `CROUCH_A` 85). At the opener we were standing still 245 times, or in our own slower attacks: `STAND_D_DB_BB` 150, `CROUCH_A` 131, `STAND_D_DB_BA` 100. Almost all damage lands at a centre distance under 150. We do hit its jumps sometimes: 205 of our 688 openers caught it in `FOR_JUMP`. We almost never guard, against either opponent.

**Reading.** Once the opener lands, nothing can be done in this engine; the follow-up is a true combo. So the loss is in the neutral: standing at poke range, and committing slow attacks there, against an opponent that predicts through the delay and only spends its big move when it is guaranteed. Two of our levers aim at exactly that, and neither touched `s23-s77`:
- **Prediction through the delay.** Spec 5 (9.1, s27) gives the policy a projected present. 8.10e search rolls forward from the same rebuild. `s23-s77` is spec 4 and greedy, with no search.
- **An opponent that finds this exploit.** 9.5's minimax exploiters are trained against the shipping checkpoint. BlackMamba is an existence proof that a poke-into-confirm plan beats it. Whether the 9.5 exploiter finds the same plan is a check on 9.5.

Per the held-out decision (Henry, 2026-10-18), BlackMamba stays out of training and out of checkpoint selection. It is measured once per stage, on the chosen checkpoint, with a pre-registered n.

## Stage 9 · 9.4d round ends, ERHEA_PI and RHEA_PI (VM, 2026-10-18)

The 9.4c shim did not override `roundEnd`, so the five shimmed entries never saw one. 7.1's `AIController` calls `roundEnd(RoundResult)` once per round, and the interface default would then call `roundEnd(int, int, int)`. The shim now forwards exactly one declared form and prints `comp shim roundEnd <name>` each time. A captured Thunder game printed that line three times and finished with `hp_lost=1160`.

ERHEA_PI and RHEA_PI load from `comp_ais/deps/<Name>/` on their own child loader. The global classpath is unchanged. Linux natives fetched beside the shipped jars: `nd4j-native` 1.0.0-beta3, openblas 0.3.3-1.4.3, mkl-dnn 0.16-1.4.3, mkl 2019.0-1.4.3. The last two are the javacpp-presets 1.4.3 versions; `libjnind4jcpu.so` needs `libmkldnn.so.0` and `libmklml_intel.so`. `PILoss.jar` is 5783 bytes for ERHEA_PI and 4375 for RHEA_PI. No Windows classifier is in the tree. `comp_ais.sha256` is 227 lines and `sha256sum -c` passed. JavaCPP's extract directory stays `~/.javacpp/cache`. `run_java.sh` sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` and `MKL_NUM_THREADS` to 1. No `--add-opens` was required. The context classloader is set to the child loader for the duration of each forwarded call so nd4j's `ServiceLoader` sees `CpuBackend`.

Both write `data/aiData/<Name>/<Name>-PufferAgent-pi-oppModel.zip`. Fresh mode, the default, deletes that directory and starts a new JVM before each game. The report field is `opponent.state` = `fresh`. `--keep-opponent-state` records `kept`.

`make comp-smoke` passed on all nine. Same setup as 9.4c: one game, seed 1, ZEN vs ZEN, sampled `s23-gen2-d8-s77` @299892736. `hp_lost` is the sum over rounds of `(400 − our remaining HP)`. It is not a win rate. Seconds include JVM startup. The policy is sampled, so the number moves between runs.

| Name | Result | Seconds |
|---|---|---|
| BlackMamba | `hp_lost=1200` | 20 |
| JayBot_GM | shim, `hp_lost=537` | 33 |
| KotlinTestAgent | shim, `hp_lost=466` | 25 |
| ReiwaThunder | `hp_lost=515` | 18 |
| TeraThunder | shim, `hp_lost=758` | 23 |
| Thunder | shim, `hp_lost=1160` | 34 |
| Thunder2021 | shim, `hp_lost=1198` | 30 |
| ERHEA_PI | shim plus deps, `hp_lost=1152`, fresh | 50 |
| RHEA_PI | shim plus deps, `hp_lost=299`, fresh | 27 |

Captured games just before that smoke, same command. ERHEA_PI round durations 15.827 s, 11.743 s, 12.030 s; `Round End!` and `Finish Training Batch!` three times; its log said LOSE, LOSE, WIN; `hp_lost=1106` on that game. RHEA_PI 19.730 s, 8.097 s, 16.835 s; the same two lines three times; `hp_lost=1025` on that game. Both saved the model after round 1. The game log had no missed-frame line. The smoke's stderr was checked for `Exception` and then discarded, so the durations are from the captured games and the table is from `make comp-smoke`. RHEA_PI's two `hp_lost` values, 1025 and 299, are the same seed a minute apart.

The 30-game rows were not run: the five shimmed entries still need a re-measure now that round ends arrive, and ERHEA_PI and RHEA_PI have no 30-game row in either fresh or keep-state mode. `make gate` passed (exit 0). `comp-smoke` is outside `gate`.

### 9.4c · Search against BlackMamba (reviewer, VM, 2026-10-18)

`s23-gen2-d8-s77` @299892736, sampled sidecar, seed 1, 30 games per arm. Search arm: the 8.10e config, `--search 3,4,16 --honest 4 --search-lead 1`, with `--search-threads 2` instead of 4. Both arms pinned: our process on cores 0–1, the game JVM (and so BlackMamba) on cores 2–3, so search threads cannot take the jar's think time. `eval_bridge`'s Java lock kept the runner's smokes from overlapping. Driver `eval/research/9.4c/search/run.sh`, rows in `search/{search,greedy}/BlackMamba.jsonl`.

| arm | n | games ahead | M (95% CI) | SD | rounds KO'd us / them | HP taken / dealt |
|---|---:|---:|---:|---:|---:|---:|
| no search, pinned | 30 | 0 | −616 ± 99 | 277 | 80 / 10 | 35926 / 16413 |
| **search** | 30 | 4 | **−284 ± 127** | 354 | 57 / 33 | 31901 / 23217 |
| difference | | | **+332 ± 161** | | | |

- **The no-search arm reproduced the unpinned 9.4c row game for game** (30/30 identical `hp_diff_sum`). BlackMamba is deterministic at this seed, and neither the pinning nor the machine load moved it. The pinning concern is moot for this jar.
- **Search halves the gap and is significant** (+332, interval excludes 0). It still loses: 4 of 30 games ahead, best +602.
- **Search fixes offence, not defence.** HP taken falls 11 %, from 35926 to 31901. HP dealt rises 41 %, from 16413 to 23217. Our `STAND_F_D_DFB` starts go from 118 to 220, landed from 87 to 211 (96 %). 168 of those 220 start while BlackMamba is not in hit-stun: search finds DFB as a predicted punish or anti-air, the same forecast-through-the-delay skill BlackMamba uses. BlackMamba's DFB is still 54 % of what we lose, and we still guard 0.4 % of frames.
- **So the delay forecast is the lever on offence.** The defensive gap (eating the opener at poke range) is untouched by a three-candidate, 16-frame search on top of this policy. That is the part to watch in s27's spec-5 checkpoints and in 9.5.
- Held-out rule: this is one measurement on the shipping candidate. It is not used to choose between candidates. It adds to the open 9.0r question, though: against the strongest outside opponent, search is worth +332, against +49 in the 8.10e mirror.

### 9.4d · 30 sampled games per entry, round ends fixed (reviewer, VM, 2026-10-18)

`s23-gen2-d8-s77` @299892736, sampled sidecar, no search, seed 1, ZEN vs ZEN, 3 rounds of 3600 frames, 30 games each. Driver `eval/research/9.4d/run.sh`; rows in `eval/research/9.4d/sample/`; summary `eval/research/9.4d/summary.py`. W is the bridge's `perf` (game result by rounds). Ahead is `hp_diff_sum > 0`. ERHEA_PI and RHEA_PI are fresh: one JVM per game, saved model deleted first. Every shimmed game printed its round ends (630 `comp shim roundEnd` lines = 7 × 30 × 3).

| Opponent | Year, rank | W | Ahead | M (95% CI) | worst game M | HP lost / game |
|---|---|---:|---:|---:|---:|---:|
| BlackMamba (9.4c) | 2021 #1 | 0.07 | 0 | −616 ± 99 | −1125 | 1162 |
| **Thunder2021** | 2021 #3 | 0.07 | 4 | **−278 ± 82** | −622 | 1154 |
| **ERHEA_PI**, fresh | 2020 #1 | 0.50 | 10 | **−22 ± 85** | −510 | 1035 |
| TeraThunder | 2020 #2 | 0.60 | 20 | +205 ± 97 | −392 | 891 |
| ReiwaThunder (9.4b) | 2019 #1 | 1.00 | 30 | +713 ± 70 | +237 | 465 |
| RHEA_PI, fresh | 2019 #2 | 0.80 | 26 | +350 ± 96 | −333 | 759 |
| Thunder | 2018 #1 | 0.57 | 17 | +66 ± 64 | −228 | 949 |
| KotlinTestAgent | 2018 #2 | 0.93 | 30 | +731 ± 90 | +79 | 432 |
| JayBot_GM | 2018 #3 | 1.00 | 30 | +809 ± 58 | +487 | 391 |
| **all nine** | | **0.62** | 167 / 270 | | | |

- **Three opponents beat or match the shipping checkpoint**: BlackMamba, Thunder2021 and ERHEA_PI. The 2021 field is clearly ahead of us, and the Thunder line is far stronger with its round ends delivered than the 9.4c smokes suggested.
- **Beside Kim, Park and Yang (CoG 2020), ~94 %**: across these nine entries W is 0.62, so we are well below that figure on today's field. One character (ZEN), one seed, 30 games an entry. The held-out set is now BlackMamba, Thunder2021 and ERHEA_PI, which still separate checkpoints; the other six are near ceiling.
- **Contention.** The s27 dry-run's `make gate` (10:37–10:51Z) overlapped the whole TeraThunder row (10:37–10:49Z). TeraThunder thinks on a time budget, so that row may flatter us. BlackMamba was shown insensitive to load (9.4c); the Thunder line was not checked.
- **Correction to the 9.4c diagnosis.** `s23-gen2-d8-s77`'s sidecar is `obs_spec` 3, not 4 as written in "Why BlackMamba beats s23-s77". The reading is unchanged: it has no projected present.
- **Shim fix (reviewer).** `--keep-opponent-state` failed on its second game: `UnsatisfiedLinkError` for `jniopenblas_nolapack`, from `Nd4j.<clinit>`. The game loads `data/ai/<Name>.jar` in a new class loader every game, so the shim and its child loader were new each game, and JNI will not load a native library into a second loader. `CompShim` now keeps the child loader of a deps entry (ERHEA_PI, RHEA_PI) in the JVM's system properties, so it outlives the game's per-game loader. The other entries still get a fresh loader each game, as before, so their rows are unaffected (all nine `comp-smoke` results match the runner's for the five Thunder-line entries, ReiwaThunder and BlackMamba). Three kept games then ran cleanly, with 9 `Save Model!` lines.

### 9.4d · Does ERHEA_PI learn us? (reviewer, VM, 2026-10-18)

ERHEA_PI trains an opponent model at every round end and saves it. Same checkpoint and seed as the fresh row, 30 games in one JVM with `--keep-opponent-state`, starting from no saved model (rows `eval/research/9.4d/kept/`). It ran after the shim loader fix.

| mode | n | W | Ahead | M (95% CI) | M, games 1–10 / 11–20 / 21–30 |
|---|---:|---:|---:|---:|---|
| fresh (model deleted each game) | 30 | 0.50 | 10 | −22 ± 85 | −84 / −34 / +51 |
| kept (model carried across games) | 30 | 0.50 | 13 | −85 ± 105 | −264 / +4 / +4 |

- **No sign that the carried model helps it.** Kept and fresh are within noise of each other (difference −63, intervals overlap widely). In the kept run our margin rises across the 30 games rather than falling, so its model does not learn to beat us over a 30-game match. The model file grew from 8.3 kB after 3 games to 13.8 kB after 30.
- It stays a held-out boss on the fresh row: roughly even with the shipping checkpoint.

## Stage 9 · 9.0r the shipping configuration (reviewer, VM, 2026-10-18)

`s19-pfsp300m-d8-s76` with search (`--search 3,4,16 --honest 4 --search-threads 4 --search-lead 1`) against greedy `s23-s77-argmax`. Lockstep, 200 games per order, seed 1. Driver `eval/research/9.0r/run.sh`, rows `eval/research/9.0r/ck/`, summary `eval/research/9.0r/h2h.py` (searcher's side; Wilson 95 % on W, normal 95 % on M).

| cell (s19 + search's side) | n | W [95 %] | M [95 %] | SD |
|---|---:|---|---|---:|
| s19 search as P1 | 200 | 0.287 [0.229, 0.354] | −184 [−216, −152] | 230 |
| s19 search as P2 | 200 | 0.315 [0.255, 0.382] | −208 [−238, −179] | 215 |

- **By the rule, greedy s23-s77 wins this head-to-head**: its W lower bound against s19 with search is 0.646 and 0.618, above 0.50 in both orders. **s19-s76 with search is out.** Search does not make up the gap between the two checkpoints: about 200 HP a game.
- **What 9.0r leaves:** s23-s77 greedy against s23-s77 with search. 8.10e's ship test has search at M +49 pooled (significant), with W lower bounds 0.486 and 0.491, just under the bar. Against the outside bosses, search is worth +332 on BlackMamba (9.4c).
- **Reviewer's recommendation: ship s23-s77 with search** (the spec's own fallback, now with the BlackMamba evidence). The rule's letter, read on 8.10e's cells alone, says greedy. Henry decides.
- **Decision (Henry, 2026-10-18): ship s23-s77 with search** (8.10e config: K 3, N 4, H 16, honest 4, lead 1).

### 9.4d · Search against Thunder2021 and ERHEA_PI (reviewer, VM, 2026-10-18)

Same setup as the BlackMamba search row (9.4c): `s23-gen2-d8-s77` @299892736, sampled sidecar, seed 1, 30 games, `--search 3,4,16 --honest 4 --search-threads 2 --search-lead 1`. Our process on cores 0–1, the game JVM on 2–3. Drivers `eval/research/9.4d/search/run.sh` and `run_control.sh`; rows in `search/{search,nosearch}/`.

| opponent | no search | search | difference | W, no search → search |
|---|---:|---:|---:|---|
| BlackMamba (9.4c) | −616 ± 99 | −284 ± 127 | +332 ± 161 | 0.07 → 0.33 |
| **Thunder2021** | −278 ± 82 | **+108 ± 62** | **+386 ± 103** | 0.07 → **0.67** |
| ERHEA_PI (fresh) | −22 ± 85 | −62 ± 80 | −39 ± 117 | 0.50 → 0.40 |

- **With search, the shipping checkpoint beats Thunder2021**: W 0.67, 22 of 30 games ahead. It is the first held-out boss to fall.
- **The pinning is not a confound for Thunder2021 either.** The pinned no-search control reproduced the unpinned 9.4d row game for game (30/30 identical `hp_diff_sum`). Thunder2021 is deterministic at this seed and insensitive to the two-core pin. That also makes the TeraThunder contention note above less likely to matter, though TeraThunder itself was not rerun.
- **ERHEA_PI is not moved by search** (−39 ± 117, n.s.). It is the one boss where look-ahead adds nothing, plausibly because its own rolling-horizon planner answers ours. It stays roughly even with us.
- For 9.0r: against the three held-out bosses, search is +332, +386 and −39. That is two large wins and one null, which strengthens the recommendation to ship with search.

## Stage 9 · s27 screen: observation v4 and v5 at 100M (two boxes, 2026-10-18)

`sweeps/s27a.json` (obs spec 4) and `sweeps/s27b.json` (obs spec 5), five seeds each (73, 75–78) on the cheap recipe at 100M, fast ladder, panel v4, `train.ema_decay` 0.99, `base.checkpoint_interval` 10, pin `cb97c73`. Control: the ent3e4 group. Two rentals: s27a on instance 56540484 (RTX 3060, 104 threads, $0.67/h), and s27b on instance 56541758 (RTX 4500 Ada, 48 cores, $0.48/h), after a first s27b host failed container networking and was destroyed by the launcher. CPU/GPU agreement 1.0000 on both (n 896 and 1088). Judged with `tools/compare.py`, Welch on seed means, Holm. Held-out is panel v4 `@held_out`.

| | rung 8 M, seat 0 / 1 | rung 9 M, seat 0 / 1 | held-out panel M, seat 0 / 1 | full panel M |
|---|---|---|---|---|
| ent3e4 control | +802 / +807 | +1062 / +1079 | +263 / +262 | +504 / +504 |
| s27a, obs v4 | +826 / +863 | +1218 / +1231 | +308 / +294 | |
| **s27b, obs v5** | +715 / +770 | +1241 / +1248 | **+447 / +437** | **+630 / +629** |
| v4 − control | +24 / +56, n.s. | +156 / +152, n.s. after Holm | +45 / +32, n.s. | |
| **v5 − control** | −87 / −37, n.s. | **+180 / +169, better** | **+184 / +175, better** (p_holm 0.0009, 0.0013) | **+127 / +125, better** |
| v5 − v4 | −112 / −93, n.s. | +23 / +17, n.s. | **+139 / +143, better** (p_holm 0.018) | |

- **Gate (8.4 form): v5 passes.** P1: rung 8 holds (both seats n.s.; the point estimates are lower, −87 and −37). P2: held-out M up by about 180 in both seats, Holm-significant, and also significantly above v4. **The projected present is the lever; the in-flight keys alone (v4) are not.**
- **Prediction scored:** v5 held-out up by more than the ent3e4 seed SD, yes. v5 rung 8 up, no: it holds but does not rise. v4 within noise of the control, yes.
- Size: +180 held-out at 100M is about what the growing-pool and PFSP recipe bought at 300M in Stage 7 (s19, +172 over s10).
- **Tournament and EMA did not run in the sweep flow** (9.2f: no sidecars in the trainer's directory). The reviewer ran s27a's on the s27a box and s27b's on the VM from the run branches. Results are in the next subsection.
- **Next: s28** (Task 9.1 confirm), v5 on the s19-pfsp300m recipe at 300M against s26c. It needs Henry's go. 9.2g should land first so the EMA half of 9.2's s28 gate means something; 9.2f should land first so the tournament runs in the flow.

### s27 · tournament, EMA and pick panels (reviewer, 2026-10-18)

Tournaments: the ten live checkpoints (52M–100M, every 5.2M) plus the EMA, all pairs, 200 episodes per order, delay 8, greedy. s27a's ran on the s27a box and s27b's on the VM, from the run branches. Files: `eval/research/s27/tournament/`, table by `eval/research/s27/summary.py`. Mean M is the candidate's margin averaged over the other ten.

| arm | pick | pick M | last M | EMA M |
|---|---|---|---|---|
| v4 s73 | 94M | +163 | +162 | −370 |
| v4 s75 | 100M (last) | +153 | +153 | −416 |
| v4 s76 | 94M | +214 | +205 | −485 |
| v4 s77 | 100M (last) | +182 | +182 | −436 |
| v4 s78 | 94M | +209 | +191 | −371 |
| v5 s73 | 89M | +213 | +200 | −369 |
| v5 s75 | 100M (last) | +224 | +224 | −476 |
| v5 s76 | 100M (last) | +158 | +158 | −342 |
| v5 s77 | 94M | +172 | +162 | −300 |
| v5 s78 | 100M (last) | +171 | +171 | −245 |

Panels (s27a box, panel v4, same harness as the sweep's panel): the EMA weights for all five v4 arms, and the pick for the three v4 arms where the pick is not the last checkpoint. They were compared with `tools/compare.py --panel v4 --members @held_out` against the arm's own last-checkpoint panel from `run/<id>`. Welch on seed means, five against five; the pick group uses the last checkpoint's panel for s75 and s77.

| held-out panel M, seat 0 / 1 | arm | last | diff |
|---|---|---|---|
| EMA | −325 / −323 | +308 / +294 | **−633 / −617, worse** (p_holm 1.5e-6) |
| tournament pick | +306 / +296 | +308 / +294 | −2 / +3, indistinguishable |

- **The EMA is broken as built, as 9.2g predicted.** It is last in every one of the ten tournaments, and on the held-out panel it is 620 HP worse than the plain last checkpoint. The cause is that it starts from the random init: at decay 0.99 and 190 updates, about 15 % of the weights are still the init. The bars for strike-s73 (+650 against +940) show it is a weaker policy, not a broken one. 9.2g's fix (bias correction or a warm start) is required before the EMA half of 9.2 can be judged. **s27 says nothing yet about whether a working EMA helps.**
- **At 100M the tournament adds nothing.** The pick is the last checkpoint or one 5M before it in all ten arms, and the last checkpoints are within 20 HP of the pick in the tournament. On the panel the pick is level with the last (−2 / +3). This is expected while training is still climbing: the late checkpoints are the best. The test that matters is at 300M (s28), where the Stage 6–8 drift could make an earlier checkpoint better. Keep the tournament in s28 and judge it there.
- Cost: about 70 min per arm for the tournament on the VM, and 25 min per panel on the box.

### s28 canary · refused before training (2026-10-19)

The s28a canary (instance 56665347, RTX 4090, 64 cores, $0.67/h) built and stopped at the trainer's pool check: `selfplay.pool_mode grow needs one architecture for the learner and the pool (Task 8.7)`. The launcher destroyed the box; cost about $0.70. s28 puts obs spec 5 on the grow/PFSP recipe, whose six frozen members are spec 3. 9.1c's prefix gather is frozen-mode only, which is why s27 (frozen mode) ran. The dry-run checks network shape, not observation spec, so it passed. Fix specified as 9.1f: zero-pad lower-spec members to the learner's width at staging (exactly the same function), and make the dry-run refuse anything the trainer's pool check would refuse. s28b–e were not launched. s28 needs a new pin after 9.1f.

**Second canary (pin ff5c75f, 9.1f).** Refused at staging: `pad_staged_member` read the staged member on the VM's disk, but `resolve_frozen_run` stages through `host.run`, i.e. on the box (`FileNotFoundError .../oice-frozen/0/s3-obsv3-d8-s75/...json`). The sweep self-test ran its host locally, so both sides were the same disk. The launcher destroyed the box; cost about $0.70 more. Fix (reviewer): the sidecar read, the pad (`python3 tools/pad_obs.py --pad SRC DST SPEC`, printing `padded_from`) and the hashes all go through `run`; the self-test now fails if the pad does not go through the host's run.


### s28 · observation v5 at 300M on the best recipe: no gain (2026-10-20)

Five seeds of `s28-obsv5-pfsp300m-d8-s*` (s19-pfsp300m recipe, `env.obs_spec` 5, the six spec-3 frozen members zero-padded by 9.1f, EMA 0.99 bias-corrected, tournament on) against `s26c-pfsp300m-d8-s*`, Welch on seed means, Holm. Pin 4452f58. All five boxes collected with CPU/GPU agreement 1.0000. Reports: `eval/panel-reports/v4/s28-*`, `eval/reports/f7/s28-*` (fast ladder, rungs 8 and 9).

| Comparison (seat 0 / seat 1) | Diff | p_adj | Verdict |
|---|---|---|---|
| Held-out M, s28 vs s26c | +14 / +21 | 1 / 1 | indistinguishable |
| Bots 8+9 M, s28 vs s26c | +48 / +46 | 0.84 / 0.84 | indistinguishable |
| Rung 8 M (seat 0), s28 vs s26c | +70 | 1 | indistinguishable (W 0.927 vs 0.896) |
| Held-out M, s28 vs s23-gen2 | +66 / +67 | 0.46 / 0.46 | indistinguishable |
| Held-out M, EMA vs last | −33 / −37 | 1 / 1 | indistinguishable |
| Held-out M, tournament pick vs last | +4 / +3 | 1 / 1 | indistinguishable |

Held-out M per seed (last / pick / EMA / s26c / s23): s73 +203 / +215 / +170 / +350 / +151; s75 +363 / +370 / +322 / +323 / +234; s76 +310 / +317 / +322 / +229 / +302; s77 +453 / +453 / +391 / +351 / +321; s78 +326 / +317 / +274 / +316 / +316. Seed means and SD: s28 last 331 (SD 91), EMA 296 (82), s26c 314 (50), s23 265 (73).

- **9.1 confirm fails.** The prediction was held-out and rung 8 both up by more than the seed SD. At 300M on the grow/PFSP recipe, v5 is level with v3 on every measure. The +180 held-out lift seen at 100M on the cheap frozen recipe (s27) does not carry over: s26c already reaches that level with v3, so v5 added nothing the stronger recipe hadn't already given. v5 is not adopted as the recipe reference; s26c stays.
- **9.2 fails both halves.** The EMA (now bias-corrected; the 620 HP s27 bug is gone) is 35 below the last checkpoint and its seed SD is not lower (82 against 91). The tournament pick is level with the last checkpoint (+3). The shipping rule stays "the last checkpoint". The tournament can come out of the default flow; it costs about 30–180 minutes a box.
- **Not measured.** BlackMamba was not run: no checkpoint was chosen, and picking the best seed by held-out would make held-out the selector. The shipping configuration stays s23-s77 with search.
- **Cost.** Four canaries (two code faults, one dead host, one success) and four more boxes. The s28b–e launch was about 16 h late because the reviewer's watcher only matched failure text.

### s30 canary · trainer link failure (2026-10-21)

The s30a73 canary (pin `1dd2a35`: 9.3, 9.3w, 9.3h) failed in the box's `./build.sh fice` at link time. The CPU teacher object `fice_policy_train.o` is compiled as C and needs `fice_abi_version`, `fice_obs_size` and `fice_obs_spec_version`. The trainer translation unit defines them, but nvcc compiles it as C++, so their names are mangled. The launcher destroyed the box; the account shows no instances. The VM gate could not see it: `cxx-check` parses without linking, and there is no nvcc here. Fix and a VM link check specified as 9.3i (runner). s30 stays unlaunched beyond the canary. The CUDA kernel change from 9.3h is still uncompiled, because the build stopped before or at the link.

**Second canary (pin `9997681`, 9.3i).** It built, so the 9.3h kernel compiles, and it trained, but at 1.2K SPS (first epoch 7 min 27 s, Env 99 %, GPU 0 %; projected 2 d 23 h to 300M). Only 9 of 128 cores were busy: `num_threads = 8`, about 55 ms a search per thread. `distil_kl` was 0.000045, because b is divided by max_hp 400, so a 5 HP edge moves a logit by 0.07. The reviewer stopped the launcher after 8 minutes of training, at Henry's OK; its cleanup destroyed the box, and the v1 instance list is empty. Fix specified as 9.3j: threads from the box's effective cores, `distil_every` 32 for s30, a fixed q scale of 40 HP, and a logged mean |b|. Correction: after the first canary, "no instances" was read from the retired v0 endpoint, whose error the check took as an empty list. The v1 list (the launcher's client) confirms only the second canary was live, so the first box was destroyed.

**Third and fourth canaries (pin `ecdba7f`, 9.3j).** The third was refused on the box before training: `proposal already frozen and differs`. The second canary had frozen the old run id's proposal, and 9.3j changed the overrides, so s30a and s30b got new ids (`distil32`). The dry-run cannot see this, because `freeze` writes in the launch checkout at launch. The box was destroyed. The fourth trains at 141K SPS on 104 cores (300M in about 40 minutes), so throughput is fixed. But at 94M, `distil_b` is 0.014 (a mean candidate gap of about 0.1 HP at q_scale 40) and `distil_kl` 0.0027: at delay 8 a 16-frame rollout rarely lets any of the top 3 keys land. Henry chose a longer horizon (9.3k: `train.distil_horizon`, H 32 with a search every 16th decision, plus a logged informative-search fraction) over launching as is or only searching more often. The canary is left to finish under its registered settings as a single data point.

**Fourth canary result (single seed, s30a-distil32-pfsp300m-d8-s73: H 16, every 32nd decision, coef 0.5, q_scale 40).** 300M in about 40 minutes at 140K SPS; CPU/GPU agreement 1.0000. `distil_b` fell from 0.014 at 94M to 0.0045 at 300M, and `distil_kl` from 0.0027 to 0.00088. Against s26c seed 73: held-out 278 against 350 (−72), rung 8 726 against 847 (−121), bot 9 1236 against 1239. One seed is inside the seed SD (about 80–200), so this is not a verdict. It is kept as a data point for the H 16 setting, which 9.3k replaces. Reports are committed under `eval/panel-reports/v4/` and `eval/reports/f7/`.

**H 32 canary stopped before training (pin `2004596`).** It launched at H 32 with a search every 32nd decision, cut from Henry's every-16th by the 2-hour rule. Henry then said the rule is not hard for a run that can win. The reviewer stopped the launcher during setup: SIGTERM, because a background launcher ignores SIGINT. The launcher destroyed the box, and the v1 instance list is empty. Henry asked whether the search can be optimised. The teacher is built with plain `-O2` and the exact kernel, while the shipped search uses AVX2 and FMA and the fast kernel: about 19 ms against 238 ms at `3,4,16`. Specified as 9.3l (fast flags, batched rollouts, an optional skip of searches that cannot change HP).

**9.3l teacher is 10× faster (runner, reviewed; VM only).** At H 32, K 3, N 4 (median of 1000 calls) a search went from 486 ms to 47.8 ms with the fast build and lockstep rollouts. Serial rollouts with the fast build take 55.8 ms. The informative counts are unchanged at 176/1000 for H 16 and 418/1000 for H 32. On the box only the policy object gets the fast flags. A VM build with that split, the engine at `-O2` and the policy fast, also ran 47.9 ms, so the policy forward was the cost. The reach skip was not added, because no proof covers projectiles. Gate passes, including `train-link-check`. Minor: the per-thread workspace is keyed on each env's policy pointer, so it is rebuilt (two small allocations) whenever a thread moves to another env. The weights are shared, so this costs time, not correctness. Estimated search time for s30a at 300M: about 16 min at every 16th decision, about 33 min at every 8th.

**Every-8th canary aborted at the first searches (pin `3e1b9a4`).** `s30a-distil-h32e8-pfsp300m-d8-s73` loaded the pool and then hit `puffercpu.c:55 get_weights_aligned` (`weights->idx <= weights->size`), trainer exit 134. The launcher destroyed the box, the v1 instance list is empty, and no run branch was pushed. Cause: 9.3l made each worker thread build its K·N teacher shares lazily, and `policy_adopt` walks the source's own `Weights` cursor, so about 100 threads race on one `idx`. A 32-thread VM repro hits the same assertion on 3 of 3 runs. An interleaving that does not assert would silently misplace layers. The 9.3l tests were single-threaded. Specified as 9.3m: a private cursor per share, a workspace keyed on the source weights, and multi-threaded bitwise tests in the gate.

**e8 canary trained, but the search signal is far below the bench (pin `66b6281`, single seed).** `s30a-distil-h32e8-pfsp300m-d8-s73`: H 32, every 8th decision. 300M in about 15 minutes on a 384-core box at 2.0M SPS (about 4.7M searches × 48 ms / 382 threads). End of run: `distil_informative 0.014`, `distil_b 0.0097`, `distil_kl 0.0016`. The VM bench with this run's final checkpoint gives 0.161 at H 16 and 0.321 at H 32. The teacher weights are not the cause: they come from the same buffer as the checkpoints, and those agree on CPU and GPU at 1.0000. Something on the training path differs, and 9.3n is specified to find it. Panel v4 against s26c seed 73: held-out 338 against 350, rung 8 1052 against 847 (+205), bot 9 1099 against 1239 (−140). Earlier canary, H 16 every 32nd: 278 / 726 / 1236. Not a verdict: one seed, and a teacher whose signal is in question. The other 14 boxes are held.

**9.3n reviewed; the cause is a stale episode-end flag, not the search (2026-10-21).** The runner's VM repro sat on the bench (self-play 0.27–0.29, bots 0.06 and 0.16, `nk < K` 0) but never crossed an episode end: its walk stops at `boundary_reached`. The canary log does cross it. Cumulative informative rises to 0.429 at 5.2M steps, then decays like 1/t to 0.015, while SPS climbs from 105K to 1.1M between 6M and 26M steps, about one 3600-frame episode per env.

Cause: `fice_env_close_episode` sets `boundary_reached = 1`, and nothing in training clears it. Each search copy inherits it, so every rollout stops after one frame with equal q, and b is 0. VM, e8 checkpoint, flag left as the trainer leaves it: episode 0 0.267, episodes 1 and 2 0.000. With it cleared: 0.367 and 0.271. `env_eval` clears the flag per episode (`env_eval.c:889`), so shipped search and every panel stand.

Consequence: both s30a canaries distilled only during each env's first episode, roughly the first 2–8% of training. Their panels (e8 rung 8 +205) say nothing about distillation. 9.3n's logs and test are kept. `loss/distil_hp_moved` would have read about 0 here, so the next canary would have flagged it. Fix specified as 9.3o.

**s30a fixed canary (9.3o, pin `7063ae9`, single seed, 2026-10-22).** `s30a-distil-h32e8o-pfsp300m-d8-s73` supersedes the e8 arm (9.3p).
- **Signal held.** Cumulative `distil_informative` went 0.43 at 30M, 0.39 at 134M, 0.35 at 258M. `distil_hp_moved` stayed 0.39–0.50 and `distil_nk_short` 0 throughout. CPU/GPU agreement 1.0000.
- **True cost.** 28K SPS, against e8's 2.0M, which was free searches. 300M took about 3 hours on a 208-core box.
- **Panel v4 against s26c-s73:**

| | s26c | e8 (broken) | **e8o** |
|---|---:|---:|---:|
| held-out | 350 | 338 | **440** |
| rung 8 | 847 | 1052 | **1238** |
| bot 9 | 1239 | 1099 | **1272** |

  Held-out cells: exp-s93 423 against 418, league-s78 446 against 279, mix50-s77 220 against −37, g999-s78 543 against 500.
- **Not a verdict.** One seed, and seed SD is about 205. It is the first distil run where the teacher was live all run, and the largest single-seed rung 8 lift we have seen on this recipe.
- **Next.** The other 14 boxes launched (cap 6, queued) for gate A (s30a against s26c, 5v5) and gate B (s30b against s30c, paired).

**s30 14-box launch stopped (2026-10-22).** The 9.3p sweep self-test reads the live s30a73 sweep and run records. Once the superseding canary was collected, the test refused, so `make gate` failed. The gate runs on the box after rental. s30a76 rented, failed, and destroyed its box. The reviewer sent SIGTERM to the other four (s30a75, s30a77, s30a78, s30b73). Three destroyed their boxes. s30a75's launcher exited and left instance 57151387 up; the reviewer destroyed it with Henry's OK. 0 instances. No training ran. Fix and the two launcher bugs (SIGTERM leak, rc 0 on failure) are 9.3q.

**s30 interim (pins `59a4604` and `52df84b`, 2026-10-22).** The queue ran 14 boxes, at most 6 at a time. Machine 59090 (NY) refused SSH twice and is now in `BAD_MACHINES`. Then the Vast account ran out of credit (credit 0, balance −$0.16), and Vast stopped every live box at about 07:40 UTC. Lost: s30a75, s30a76, s30a77 (no checkpoints), and s30c78's panel (its checkpoints are on the run branch). 0 instances.

Every collected distil arm kept its teacher live. s30a78's informative share went 0.43 to 0.34 over 300M steps, and about 0.48 of its look-aheads saw HP change.

- **Gate B, s30b (warm start + distil, 100M) against s30c (warm start, 100M), paired, n=4 of 5:**

| seed | held-out | rung 8 | bot 9 |
|---|---:|---:|---:|
| 73 | +129 | +314 | −25 |
| 75 | +267 | +359 | +149 |
| 76 | +232 | +105 | +38 |
| 77 | +82 | +225 | +138 |
| **mean** | **+178** | **+251** | **+75** |

  Distillation wins held-out and rung 8 on every pair. Seed 78 waits on s30c78's panel.

- **Gate B final (2026-10-22).** After the top-up, s30c78's panel ran on its own rental (22 cells, exit 0). Seed 78: held-out +29, rung 8 +110, bot 9 −17. Over n=5 the means are held-out **+148**, rung 8 **+223**, bot 9 +57. Both primaries are up on 5 of 5 pairs (one-sided sign test p = 0.031). Judged by the gate's own rule further down. s30a75, s30a76 and s30a77 were relaunched under their own ids. s30a75 and the finished arms a73, b73, b75 and b76 were re-pinned to `52df84b`, which is the same code apart from the BAD_MACHINES line, because dry-run checks every box sweep's pin.

- **Gate A, s30a (distil, 300M) against s26c, n=2 of 5:**

| seed | held-out | rung 8 | bot 9 |
|---|---:|---:|---:|
| 73 | +90 | +391 | +33 |
| 78 | −38 | −104 | +182 |

  Undecided. It needs s75, s76 and s77.

**s30 final, both gates (2026-10-22).** All 15 arms collected. s30a76 and s30a77 first hit the sweep's `wall_clock_s` 3 h cap at 203M and 184M on 16–18K SPS boxes. The cap was raised to 7 h for those two, and the third launches finished. s30a75's first relaunch died silently at 51M (trainer exited without a sentinel, box destroyed by the launcher); its second finished. Judged as pre-registered: `tools/compare.py --panel v4 --members @held_out`, Welch on seed means, Holm over seats; rung 8 from the panel's bot8 cells, bound −100 per seat.

| Gate | Held-out M, seat 0 / seat 1 | p_adj | Rung 8, seat 0 / seat 1 | Verdict |
|---|---|---|---|---|
| A: s30a (distil, 300M) vs s26c, 5v5 | +83 / +99 | 0.127 / 0.127 | +269 / +268 | P1 holds, P2 indistinguishable: **fails** |
| B: s30b (warm + distil, 100M) vs s30c (warm, 100M) | +148 / +147 | 0.0078 / 0.0078 | +230 / +215 | **passes** |

- **Gate A per seed** (held-out / rung 8 against s26c at the same seed): s73 +90 / +391, s75 +186 / +277, s76 +158 / +368, s77 +58 / +412, s78 −38 / −104. Group means: s30a held-out +404, rung 8 +1052, bot 9 +1265; s26c +314, +784, +1176. The direction matches the prediction (+50 to +100), but five seeds against s26c's spread is not significant.
- **Gate B, paired t as a check:** held-out +148 / +147, p 0.028 / 0.032, Holm 0.057. The gate's rule is the Welch one above.
- **Secondary, s30c against the ship.** Both warm arms start from `s23-gen2-d8-s77@299892736` (held-out +321, bot8 +1022, bot9 +1076). Without distil, 100M more steps drift down: s30c held-out mean +158, bot8 +854. With distil, s30b holds the ship's level: held-out +306 (−15), bot8 +1077 (+55), bot9 +1231 (+155). **Gate B's effect is distillation preventing the warm-start drift, not a gain over the ship.**
- **Best absolute held-out** is gate A's s30a group (+404, about +83 over the ship), though it does not pass its own gate.
- **Boss pick (pre-registered rule):** the only passing gate is B. Within it, best bot8 + bot9: s30b seed 75 (+1166 + +1217 = +2383; the others +2210 to +2332). Its held-out is +383 against the ship's +321. Next per the spec: greedy s30b-s75 against s23-s77 with search, 200 games, then BlackMamba once, greedy and with search, 30 games each.


### s30 boss pick: second question and BlackMamba (reviewer, VM, 2026-10-22/23)

`s30b-warm-distil-h32e8o-100m-d8-s75` @99614720 (sha `9d217b3`, the checkpoint the panel scored). Driver `eval/research/s30-boss/run.sh`, rows in `ck/` and `bm/`. The first attempt at the second order died at game 41 on a full VM disk (21:31 UTC); BlackMamba had not started. Those 41 games are kept as `ck/h2h-distil-p2.diskfull-41` and not counted. The order was rerun from game 1, then BlackMamba ran once.

**Second question: distilled greedy (argmax) against s23-s77 with the 8.10e search** (3,4,16, P 4, L 1, T 4), 200 games per order, seed 1. Student's side:

| order | n | W [95 %] | M [95 %] |
|---|---:|---|---|
| student P1 vs search P2 | 200 | 0.448 [0.380, 0.517] | −28 ± 40 |
| search P1 vs student P2 | 200 | 0.375 [0.311, 0.444] | −140 ± 42 |

- **Fails.** The bar was a W lower bound above 0.50 in both orders. The search-equipped ship beats the student; the policy has not absorbed the search. (The order asymmetry is the reverse of 8.10e's; not investigated.)

**BlackMamba, measured once** (30 games per arm, seed 1, sampled sidecar, pinned as 9.4c/search):

| arm | games ahead | M (95 %) |
|---|---:|---:|
| s30b-s75, no search | 1 | −563 ± 88 |
| s30b-s75, search | 8 | −224 ± 126 |
| s23-s77, no search (9.4c) | 0 | −616 ± 99 |
| s23-s77, search (9.4c) | 4 | −284 ± 127 |

- Student against ship: +53 ± 133 without search, +60 ± 179 with search. Neither is significant.
- Search on the student is worth +340 ± 154, the same as on the ship (+332). Distillation did not take any of the search's value into the weights.
- **BlackMamba still wins clearly.** The best configuration we have, s30b-s75 with search, is −224 per game and ahead in 8 of 30.
- **Stage reading.** Distillation at this strength (K3 N4, H32, every 8th decision) prevents warm-start drift (gate B) and leans positive from scratch (gate A, not significant). It does not compress the search into the policy, and it does not close the BlackMamba gap.

## Stage 10 · TAL review and retrospective scoring audit (2026-10-23)

**Status.** Completed: independent results/code/research review, reconstruction from existing logs, parent implementation plan, and small-model task scoping. Not started: Stage-10 feature code, corpus collection, new teacher probes, CUDA validation, new training or runtime experiments. No rental or new boss game was started for this review. The shipped agent remains `s23-gen2-d8-s77@299892736` with search; no score improvement is attributed to these documentation changes.

The review, its implementation plan and the Stage-10 ticket queue were internal planning documents and are not published. The first task was **10.0a**, a pure round-scoring helper with offline tests.

### Score semantics: final-round score, total HP and round-majority outcomes differ

Code inspection: `TrackingAgent.game_end` in `tools/eval_bridge.py` calculates `perf` from `_last_round.remaining_hps`, awarding 1/0.5/0. `build_report` averages this into `results.win_rate`. Thus historical **bridge W is mean final-round score**, not whole-match win probability. Summed `hp_diff_sum` is a separate metric; "games ahead" counts positive summed HP. This finding does not change old raw files or registered historical verdicts. A half-credit draw score also is not a Bernoulli proportion to which Wilson intervals directly apply.

All three rounds can be recovered from existing stdout logs for the four BlackMamba cells. Parse standalone signed integer lines into `(P1 HP,P2 HP,elapsed frames)` triplets. Each log contains exactly 270 integers = 90 rounds = 30 three-round games. For **every one of 120 games**, the reconstructed sum of round HP differences equals JSONL `hp_diff_sum`, the last difference equals `hp_diff`, and the sum of durations equals `episode_length`. This is retrospective rescoring, not another evaluation of the boss.

| Configuration | n | Mean summed HP | Positive summed HP | Historical final-round mean score | Round wins / 90 | Round-majority wins / 30 |
|---|---:|---:|---:|---:|---:|---:|
| Ship, no search | 30 | −616.367 | 0 | 0.0667 | 10 | 0 |
| Ship, search | 30 | −283.600 | 4 | 0.3333 | 33 | 8 |
| s30b-s75, no search | 30 | −563.433 | 1 | 0.1333 | 9 | 0 |
| s30b-s75, search | 30 | −223.800 | 8 | 0.4000 | 28 | 7 |

Here round-majority means more rounds won than lost in the recorded three-round game. It is a clearly named diagnostic/proposed future match rule; this audit does not assert that it is the competition organizer's official ranking rule. There are no round or match draws in these four cells. No uncertainty or superiority claim is inferred merely from the 8-versus-7 win counts.

Inputs (stdout / matching rows):

- `eval/research/9.4c/search/greedy.log` / `eval/research/9.4c/search/greedy/BlackMamba.jsonl`.
- `eval/research/9.4c/search/search.log` / `eval/research/9.4c/search/search/BlackMamba.jsonl`.
- `eval/research/s30-boss/bm-greedy.log` / `eval/research/s30-boss/bm/greedy/BlackMamba.jsonl`.
- `eval/research/s30-boss/bm-search.log` / `eval/research/s30-boss/bm/search/BlackMamba.jsonl`.

Reproduction, from the repo root; read-only and independent of Java/CUDA:

```python
import json, re, statistics
from pathlib import Path

cells = [
    ("ship plain", "eval/research/9.4c/search/greedy.log",
     "eval/research/9.4c/search/greedy/BlackMamba.jsonl"),
    ("ship search", "eval/research/9.4c/search/search.log",
     "eval/research/9.4c/search/search/BlackMamba.jsonl"),
    ("student plain", "eval/research/s30-boss/bm-greedy.log",
     "eval/research/s30-boss/bm/greedy/BlackMamba.jsonl"),
    ("student search", "eval/research/s30-boss/bm-search.log",
     "eval/research/s30-boss/bm/search/BlackMamba.jsonl"),
]
for name, log, rows in cells:
    nums = [int(s.strip()) for s in Path(log).read_text().splitlines()
            if re.fullmatch(r"-?\d+", s.strip())]
    games = [json.loads(s) for s in Path(rows).read_text().splitlines() if s.strip()]
    assert len(nums) == 9 * len(games) == 270
    round_wins = match_wins = 0
    for i, game in enumerate(games):
        values = nums[9*i:9*i+9]
        margins = [values[k] - values[k+1] for k in (0, 3, 6)]
        assert sum(margins) == game["hp_diff_sum"]
        assert margins[-1] == game["hp_diff"]
        assert sum(values[k] for k in (2, 5, 8)) == game["episode_length"]
        round_wins += sum(m > 0 for m in margins)
        match_wins += sum(m > 0 for m in margins) > sum(m < 0 for m in margins)
    print(name, len(games), statistics.mean(g["hp_diff_sum"] for g in games),
          sum(g["hp_diff_sum"] > 0 for g in games),
          statistics.mean(g["perf"] for g in games), round_wins, match_wins)
```

**Interpretation.** The selected student's observed total HP deficit is smaller, while it wins fewer rounds in this sample. Neither comparison establishes a stronger replacement. The earlier "8/30 ahead" must not be quoted as a match win rate. Search compression was not demonstrated; failure to replace search and a similar search uplift do not prove that exactly zero of its behavior was learned. Gate B remains a registered pass over continued training, with its already-recorded paired sensitivity check (Holm about 0.057); its substantive benefit is preserving the ship's strength rather than exceeding it.

### Teacher diagnosis: competing hypotheses, not an established softness failure

Code inspected: `engine/fice_distil_impl.h`, `engine/fice_search_impl.h`, `env/ocean/fice/fice.h`, `tools/puffer_distil.patch`, `third_party/PufferLib/src/algo.cu`, and `env/config/fice.ini`.

- Training candidate selection and rollouts reset recurrent memory; deployed search uses accumulated policy/belief memory. Training has the true simulator state, delay 8 and H32; deployment uses honest reconstruction, delay 14 and H16/lead 1. A stronger deployed search is not proof that the training teacher supplies the same labels.
- Neural frozen/history opponents are replaced by the live network in training-teacher continuations. Scripted-bot episodes are an exception: copied `bot_seat` remains and `puf_step` applies the script. The shorthand "live learner on both seats" needs this qualification.
- The loss uses the current learner's stopped-gradient log probabilities plus stored bonuses. Zero bonuses already give zero auxiliary gradient. Simply excluding those rows changes learning only if sampling/normalization also changes.
- With action repeat 4, every-eighth-decision searches and informative fraction 0.365, approximately `0.365 / (4*8) = 1.14%` of frame rows carry a nonzero teacher update under all-frame normalization. This is an approximate update-density calculation, not a measured auxiliary/PPO gradient-norm ratio.
- Mean absolute bonus 0.31 includes uninformative searches. At fixed K the corresponding conditional mean is about `0.31 / 0.365 = 0.85`. Converting the unconditional number into HP does not produce a best-versus-runner-up action gap. Logged auxiliary KL is not an imitation accuracy score.
- "Informative" means unequal averaged Q values; N4 candidate values use different stochastic continuation seeds. Label stability, independent reference advantage and regret-bearing action omissions need measurement before stronger/hard targets.

These are code observations and diagnostic hypotheses, not new measured policy effects. The Stage-10 probe tests fidelity, coverage and sparse learning signal before the reviewer chooses one implementation branch.

### Defence and external-research qualifications

The original 9.4c diagnosis says the follow-up is a true combo: the defensive opportunity precedes the opener. Generic poke/confirm, jump-in, whiff-punish and guard/throw pressure are proposed development opponents; no such new bot has been implemented here. 68% is all post-opener damage; DFB specifically accounts for 51% in the original analysis. Search's observed HP-dealt increase is 41%, with HP taken falling 11%, so "predominantly offensive" is more precise than no defensive benefit.

The [2021 organizer presentation](https://www.slideshare.net/slideshow/2021-fighting-game-ai-competition-250070201/250070201) describes BlackMamba as PPO with a six-layer MLP, historical-opponent/self-play training, opponent selection and character-data noise. Effective confirms do not identify an online search implementation. [Kim, Park and Yang's 2020 paper](https://ieee-cog.org/2020/papers/paper_207.pdf) evaluates a different older field, excludes ReiwaThunder for compatibility, and plays 18 games per opponent. Its 94.4% cannot be directly ranked against our later field's historical bridge percentage. Expert Iteration, DAgger, Gumbel policy improvement and AWR motivate hypotheses in the review; their guarantees are not claimed for our finite noisy rollout estimates.

### Provenance and runtime remain explicit follow-ups

The existing report `eval/reports/20261023T004427Z-bridge-checkpoint-search-vs-BlackMamba.json` identifies observation spec 5, whereas the actual s30b-s75 sidecar identifies spec 3 and sampling mode `sample`. `build_report` currently uses the engine's global observation-spec query; Stage 10 will report the loaded policy's metadata separately. This is a provenance-label defect; it does not by itself invalidate the raw scores.

That T2 report records p99 processing time 21.9304 ms and 5,537 of 160,996 calls over 16.67 ms (about 3.44%). This is not a new realtime experiment or a rejudgment of the earlier T4 deployment pass. Any claimed changed-search deployment must state its CPU/thread allocation, input-sync mode and fresh timing evidence; T2 cannot inherit a T4 pass.

### Current handoff and checks

- Canonical Stage 10 contains small-model tickets 10.0a–f, 10.1a–d, 10.2a/b/c1–c5/d/e, conditional 10.3a/b-W-or-S/c, 10.5a–c and 10.6a–d, with bounded file scopes, offline tests, defaults, dependencies and reviewer decision points. Memory, honesty, opponent continuation and orchestration are separate tickets rather than one large probe implementation.
- Next action: dispatch 10.0a using TAL_RUNNER_TASKS. The reviewer owns corpus freezing, interpreting the probe, allocating sweep IDs, approvals for rentals, canary/confirmation and the once-per-stage boss audit.
- Executed for this update: the read-only reconstruction above (all 120 games reconcile), code/report/sidecar inspection, and documentation validation. No feature gate or CUDA test was run for documentation-only changes; future tickets explicitly name their required checks.
- Historical raw reports, checkpoint files and gate verdicts are preserved. The review is saved verbatim; later qualifications are appended here and in the current handoff. No new strength or deployment result is claimed.

### R0 · Tool-verified audit after 10.0a–f (reviewer, VM, 2026-10-23)

The scoring group (10.0a–f, commits 1a8ecd7 → this one) is accepted. `make gate` passes on the VM, including the new offline `bridge-score-test`. A real 2-game bridge run (ship vs MctsAi23i, 600-frame rounds) wrote round records, the resume manifest and the new report fields; game 2 lost the final round (`perf` 0) but won the match 2–1, the bug above in one game.

`tools/rescore_bridge.py` reproduces the hand reconstruction exactly on all four cells, with all three per-game invariants checked (summed HP, final HP, duration) on 120/120 games. Derived reports: `eval/research/tal-r0/{ship-plain,ship-search,student-plain,student-search}.json`.

| Cell | Rounds W/L | Match W/L | HP ahead | match_win_rate [Wilson 95%] | Final-round mean | M |
|---|---:|---:|---:|---|---:|---:|
| Ship, no search | 10/80 | 0/30 | 0 | 0.000 [0.000, 0.114] | 0.067 | −616 |
| Ship, search | 33/57 | 8/22 | 4 | 0.267 [0.142, 0.444] | 0.333 | −284 |
| s30b-s75, no search | 9/81 | 0/30 | 1 | 0.000 [0.000, 0.114] | 0.133 | −563 |
| s30b-s75, search | 28/62 | 7/23 | 8 | 0.233 [0.118, 0.409] | 0.400 | −224 |

Reading: on the match rule, search takes us from 0/30 to about a quarter of BlackMamba games, for both the ship and the student, and the two are indistinguishable. Historical verdicts are unchanged. From here, bridge gates use `match_win_rate` (Wilson LB) and summed HP as separately named claims.

### R1 · Probe corpus collected and frozen (reviewer, VM, 2026-10-23)

The capture group (10.1a–e) is accepted. The first real simulator capture showed that 10.1b–c inferred the policy's chosen action from issued keys, and 26 actions matched; fix ticket 10.1e records the decision inside `env_eval`. After 10.1e, a full 3×3600 capture is byte-identical twice (328 KB gzip, 0.8 s) and replays to the last decision of round 3 on both seats. `make gate` and `make twin-810d` pass.

Corpus `tal-probe-v1`: 132 games, comprising 120 simulator and 12 bridge games. Behaviours are the ship, distilled s30b-s75 and its plain twin s30c-s75. Opponents are bot8, bot9, s3-obsv3-d8-s75 and s6-exp-s75-s91, over both seats and seeds 41–45. Every game was replayed at its 32 hash-selected rows, giving 4,224 rows (simulator 2,304 discovery / 1,536 validation, bridge 384 discovery). Each row's replay state hash is frozen in `eval/research/tal-probe-v1/rows.jsonl`, with file hashes in `SHA256SUMS`. One collection bug (bridge `--game-id` ignored, so ship and distilled ids collided) was fixed, and the bridge games were re-collected before freezing. No Q value has been looked at. Details: `eval/research/tal-probe-v1/FORMAT.md`, "Frozen corpus R1".

### R2-prep · 10.2c1–c5 review: true-state adapter fixed before any probe (reviewer, VM, 2026-10-23)

10.2c1–c5 are accepted with reviewer fixes. Two defects in the true-state adapter would have made every simulator-truth arm, the training-teacher baseline among them, measure noise:

1. **Candidate never applied.** The truth replay counted the round-opening frame 0 as a tick, so at every decision row `decision_tick` was one past the decision. Rollouts treated frame 0 as mid-macro and never latched the candidate, so with matched seeds every candidate returned identical values. `fice_probe_step_keys` now follows the env's counter: frame 0 doesn't advance it. The env self-test asserts `decision_tick` 19 after frames 0–19.
2. **Wrong controller context.** The truth observation lacked each seat's recorded controller context: the key phase (entry 214), the opponent's last macro (215–256), and the key and macro history (264–473). On 12 of 12 seat checks it differed from what the policy saw, in 7–18 entries. The new `fice_probe_set_context` sets each seat's recorded context per frame. `_probe_replay_sim` now raises `ProbeTruthMismatch` unless the truth observation (entries 0–515) equals the bridge-path observation for every seat with a full decision record. All smoke rows pass, both seats on checkpoint-opponent rows. Spec-5 rows are refused, since entries 516+ are not checked; the whole corpus is spec 3.

Other fixes:
- **Live-learner memory.** The prefix arm's live-learner opponent was loaded with the frozen opponent's replayed hidden state. It now replays the learner's own checkpoint over the opponent seat. The frozen arm still uses the opponent's own state.
- **Teacher horizon.** The training-teacher arm was H16, but s30b's run ini has `distil_horizon = 32`. `exact` is now K3/N4/H32, with H16 and H64 as single-factor arms.
- **Seeds.** Seeds were `base + row position`, so streams overlapped beyond about 4,096 rows and depended on row order. They are now `sha256(stream, game_id, frame_id)`.
- **Reference set.** The N32 reference evaluates the K8 union, so every arm's choice is scoreable.
- **Bridge rows.** Their honest arm now runs, on its own top-K, labelled `matched: false`.
- **Timing.** Per-line `elapsed_s`/`cpu_s` and peak RSS are now recorded.

`expensive_rows.json` is frozen: 256 rows, all validation simulator rows, 64 per seat × {ship, distilled}, from 32 games, chosen by hash before any Q. A 4-row smoke of all 15 arms took 104 s (about 26 s per row, single process, 210 MB peak). `make gate` passes.

Observed while debugging, on three discovery rows of `sim-ship-s3-obsv3-d8-s75-seat1-seed41` (0:284, 1:68, 1:360): with the fixed adapter, most candidates still return identical values, even at H64. At those frames the fighter is mid-special or rising, and inputs are ignored. 10.2d therefore reports such rows as `uninformative`. No threshold was chosen from these values, and no validation row was inspected.

### R2 · Teacher probe verdict: no branch passes; unresolved/noisy (reviewer, VM, 2026-10-23)

The 10.2d/e command ran the frozen `tal-probe-v1` corpus on the VM with 4 jobs. The matrix ran all 15 arms over the 256 expensive validation rows; the baseline ran the `exact` arm (s30b's training teacher, K3/N4/H32, true state, reset memory, live opponent) over all 4,224 rows. Neither run had an error. Outputs are in `eval/research/tal-probe-v1/probe/{r2-matrix,r2-baseline}/`, as `summary.md`, `summary.json`, `config.json` and `rows.jsonl.gz`.

Reviewer fixes made while running it:
- Two matrix rows, at ticks 8 and 12, are before the 14-frame delay fills, so the honest reconstruction does not exist there. They are now labelled unavailable instead of crashing the run.
- Any other arm error is now a labelled line, and the run's config counts them.
- The stats now recognise the plain behaviour, whose missing label broke the summary's sort.

**Pre-registered screens (validation, 137 informative rows of 256, 32 games):**

| Screen | Measured | Rule | Verdict |
|---|---|---|---|
| Underlearning: stable positive-advantage rows | 7 rows, 7 games, both seats; positive share 7/75 = 9% of rows with a 3/4 repeat winner | ≥ 20 rows, ≥ 10 games | Fails |
| Fidelity: prefix (replayed memory) vs exact | regret reduction 1.7% [−6.8, 10.0] | ≥ 20%, CI > 0 | Fails |
| Fidelity: honest vs true state | 0.5% [−11.6, 10.0] | ≥ 20%, CI > 0 | Fails |
| Coverage: top-3 + greedy + defensive (`union`) | 6.7% [−8.1, 21.6] | ≥ 20%, CI > 0 | Fails |
| Coverage: K8 + defensive (`k8`) | 19.7% [3.2, 34.2] | ≥ 20%, CI > 0 | Fails by letter (0.3 pt short) |

Underlearning's "disagreement ≥ 20%" half is always met, because a stable label must beat greedy by 5 HP. The 10.2d fix reports positive share instead.

**Why k8's near-pass is not evidence.** The seed-only `reference` arm has the same candidates as `union` and only a different seed stream, yet it "reduces" regret by 21.2% [6.1, 35.6] against `union`'s 6.7%. At 137 rows, seed noise alone moves these reductions by about 15 points. k8's 19.7% is inside that noise. H16 (−20.0%) and H64 (−17.7%) "lose" by similar amounts. The frozen-opponent arm gives −4.1% [−32.6, 13.3] (73 rows, 16 games).

**Descriptive facts (not screens):**
- **The training teacher mostly produces no signal.** On 61% of all 3,840 simulator rows, the three K3/N4/H32 Q values are exactly equal (discovery 61.4%, validation 61.0%). Even the K8/N32 reference finds no difference on 46.5% of the expensive rows. The usual cause is a fighter locked in an animation.
- The composed target picks a move other than greedy on 13–15% of rows; the mean target probability on its pick is 0.35–0.37.
- **The cheap search is noisy.** Two N4 repeats share a winner on 55.6% of 822 pairs. The training teacher matches the N32 reference choice on 24.8% of informative validation rows, at a mean finite-reference regret of 4.05 HP per decision; k8 and n32-cheap reach 29%, at 3.3–3.4 HP.
- Memory reset (prefix) and true-state information (honest) change nothing measurable.

**Verdict:** the unresolved/noisy branch of TAL-02. No trainer change, no TAL-03 arm and no rental follow from this probe. The two claims it rules out are that s30's teacher was hurt by its reset memory or by true-state information. What it leaves open is whether wider candidates help. At this sample size the probe cannot resolve a 20% effect, because each candidate's rollouts use different seeds. Per the plan, any further measurement needs a new frozen corpus version and a pre-registered rule.

CPU per row, net of replay: K3/N4 about 0.08 s, K8/N32 about 1.0 s, prefix replay about 6–9 s. Peak RSS is recorded in `config.json`. No BlackMamba data was used.

### R2b · Probe v2 (common random numbers): coverage null; the teacher line closes (reviewer, VM, 2026-10-24)

10.2f is accepted (`fcbc9dd`). The runner shared one random stream between the two seats under CRN; the reviewer fixed that. The reviewer also fixed two v1 paths left in the runner's version wiring, both caught before any data was read:
- the v2 run validated its inputs against v1's `probe_hashes.json`; it refused to start, so nothing ran;
- `probe_row` read captures from v1's directory, so every arm was labelled unavailable.

A regression test covers the first.

`tal-probe-v2` holds 120 simulator games on new seeds 46–50, all validation, as 3,840 replay-verified rows. Its 480-row expensive subset has 80 per seat × behaviour across 118 games. It was frozen and committed (`97c8af9`) before the run. The run covered 480 rows, 5 arms and 2,400 records, with 0 errors and every capture hash verified. Every arm uses common random numbers, so within an arm every candidate shares each rollout's streams.

**Pre-registered rule (10.2f).** Coverage passes only if all three hold:
- regret reduction ≥ 20% against `exact`, with a game-cluster CI excluding 0;
- the noise control `exact-seed2` has a CI containing 0;
- the arm's interval lies wholly above the control's.

| Arm vs `exact` (169 informative rows, 92 games) | Reduction [95%] | ≥ 20% | CI > 0 | Separated from noise | Verdict |
|---|---|---|---|---|---|
| `union` (top-3 + greedy + 3/8/9) | 1.4% [0.0, 4.3] | no | no | no | null |
| `k8` (top-8 + defensive) | 9.9% [0.4, 22.8] | no | yes | no | null |
| `exact-seed2` (noise control) | −0.1% [−26.2, 20.4] | — | contains 0 | — | as expected |

Descriptive results:
- **Uninformative rows.** 311 of 480 (64.8%) have identical reference Q for every candidate, even with shared seeds.
- **Agreement and regret.** On the 169 informative rows, the training teacher matches the reference choice on 43.8%, with a mean finite-reference regret of 1.92 HP per decision. k8 reaches 45.6% at 1.73 HP.
- **Seeds changed the v1 picture.** With shared seeds, v1's apparent 25% agreement and 4 HP regret were largely seed noise.

**Verdict.** The coverage branch is null at this budget. The teacher line closes, as pre-registered: TAL-03 and TAL-05 are not opened from the probe. A wider candidate set is worth at most about 0.2 HP per informative decision. The cheap teacher's choice is almost as good as a K8/N32 reference wherever any choice matters. Most positions have no choice to make, because the fighter is locked. The remaining gap to BlackMamba is not a teacher-quality problem. The pressure-opponent line (10.6) continues. Outputs are in `eval/research/tal-probe-v2/probe/v2-matrix/` (`summary.md`, `summary.json`, `config.json`, `rows.jsonl.gz`).

### R6-prep · 10.6a–c review: pressure bots landed but not accepted; fix ticket 10.6e (reviewer, VM, 2026-10-24)

The runner implemented 80 pressure ids (10–89), the per-seat `FiceBotState`, state-aware dispatch in the env, `env_eval` and the distil rollouts, and train/validation manifests. The reviewer traced bots 14, 22, 30 and 46 in `env_eval` against IDLE, BLOCK and RANDOM over 3 seeds. Findings and fixes:

- **Ladder blow-up, fixed.** `--bots all` and every full ladder enumerated `num_bots()`, so a sweep's ladder went from 20 cells to 180, and old ladders stopped matching. The runner had edited the self-tests to expect `num_bots() * 2`. `tools/eval.py` now has `LADDER_RUNGS = 10` and `ladder_bots()`; pressure ids are valid only when named explicitly.
- **Blind follow-ups, fixed for `STAND_B`.** The frozen offsets (6/4/5 decisions) were each one too late. Engine-level measurement shows `STAND_B` → `STAND_F_D_DFB` cancels at d = 4–5 and is blind from 6; `CROUCH_A` cancels at 3; `CROUCH_B` never cancels. In addition, openers issued while the bot was still in its previous attack were dropped, and the timed follow-up then fired from control. The fixes: offsets 4/3/none, a busy timer from the motion table (attacks only), and skipping the follow-up when the delayed view shows the opener was not pressed. After the fix, `STAND_B` variants show 0 blind follow-ups in 9 games, against 9–63 per cell before.
- **Not fixed, sent to 10.6e:**
  - `CROUCH_A` follow-ups still fire blind against BLOCK (69/72), because their offset is under the 14-frame delay.
  - Every distance in the frozen grid is on the wrong basis, so pokes trigger out of reach. Measured contacts are at centre distance ≤ about 120, while the triggers are 170/220. This is the reviewer's own table error, from `FICE_RANGE_CLOSE`.
  - The cancel accepts blocked contact (`hit_confirm` is set on guard), so it confirms contact, not a hit.
  - The fixture's whiff case was vacuous and its guard case was never run.

`make gate` passes, with rungs 0–9 unchanged (wrapper-diff and the telemetry pin). Nothing in the pressure family is used by any training config yet. 10.6d stays unwritten until 10.6e and R6 pass.

### R6 · Pressure-suite development gate: fails, the suite does not threaten the ship (reviewer, VM, 2026-10-24)

10.6e is accepted. The runner's calibration agrees with the reviewer's own measurements (`STAND_B` contact up to a centre distance of 140, `CROUCH_A` up to 125). The runner's audit passes all 80 ids, and the reviewer's independent re-trace agrees: `STAND_B` follow-ups are 100% cancels with 0 blind starts in 36 games, including against BLOCK. `CROUCH_A`/`CROUCH_B` are poke-only, because their follow-ups are inert. The reviewer fixed one contradictory BOTS.md paragraph. `make gate` passes.

**R6 run** (`eval/research/tal-pressure-r6/run.py`, `results.json`):
- **Players:** the ship (s23-gen2-d8-s77@299892736) and plain s30c-s75@99614720.
- **Opponents:** all 20 `tal-pressure-v2` validation ids, plus bot8 as reference.
- **Format:** both seats, 20 games per cell, 3 × 3600 frames, delay 14, action repeat 4, ZEN mirror, seed 61; 1,680 games in all. One traced game per cell counts the bots' mechanics against the real agent.

| Opponent | Ship win | Ship mean margin | s30c win | s30c mean margin |
|---|---:|---:|---:|---:|
| bot8 (reference) | 38/40 | +938 | 38/40 | +846 |
| poke/confirm (12 ids) | 480/480 | +1,220 (worst cell +1,158) | 480/480 | +1,171 (worst +1,105) |
| jump-in (4) | 160/160 | +1,277 | 160/160 | +1,254 |
| whiff punish (2) | 80/80 | +1,292 | 80/80 | +1,257 |
| guard/throw (2) | 80/80 | +1,275 | 80/80 | +1,249 |

**Verdict.** The gate fails on its second condition. Every pressure style is easier for the ship than bot8; the worst validation cell is still +220 HP above bot8.
- **The first condition holds where it applies.** In traced games against the ship, 18 follow-ups were all cancels and 17 landed.
- **The bots rarely get the opener.** The ship hits them first in neutral. Scripted approach rules (walk in, poke at a calibrated range) are predictable, and the policy has already learned to beat walk-ins, the same way it beats bots 2–7.

Per TAL-06's development gate, no pressure-curriculum rental follows and 10.6d is not written. Copying BlackMamba's mechanism is not enough. What makes it dangerous is its neutral game: it forecasts through the delay to start the opener when we cannot respond. A scripted bot that only reads the delayed view does not have that. Possible next steps, each a new decision for Henry:
1. Give the pressure family a forecasting neutral: an honest reconstruction, like our search's, to time openers. This is a substantial new bot.
2. Use stronger learned opponents with pressure-shaped rewards instead of scripts.
3. Close the TAL line and return to search/deployment work, where search already turns BlackMamba from 0/30 to about 8/30 match wins.

### R7b · s32 learned pressure opponent: passes the pre-registered rule (reviewer, rental + VM, 2026-10-24)

**Launch fixes, all caught by the dry run before anything was rented.**
- `tools/vast.py` `BOX_SWEEPS` still listed the 15 finished s30 sweeps, whose pins failed the dry run's check. It now lists only the live box sweep.
- Eight probe tests needed the gitignored `eval/bridge_checkpoints/`, so `make gate` failed on any fresh clone. They now skip when the checkpoints are absent.
- `bridge-score-test` ran before anything built `env_eval`. It now builds `libfice.so` and `env_eval` first.

The final dry run, from a deleted build directory, passed. s32 ran on one rental (pin `9a2040e` on main) and was collected and verified: CPU/GPU agreement 1.0000 (n = 1,216), the account showed 0 live instances afterwards, and the staged checkpoint's sha matches the run's `SHA256SUMS`.

**s32-exp-ship-s94 @ 99614720.** The ship s23-gen2-d8-s77 @ 299892736, fine-tuned for 100M steps against only the frozen ship. It is still strong against bots: bot8 W 0.960/0.964, bot9 1.000/1.000.

| vs the frozen ship (`eval_match`, 500 eps per order, delay 14, frame cadence) | W [95%] | M |
|---|---|---|
| s32 as seat 0 | 0.714 [0.673, 0.752] | +364 |
| s32 as seat 1 | 0.740 [0.700, 0.777] | +359 |

Traced games, 20 per order (`eval/research/s32/strings.py`), measured the share of HP dealt by opener → `STAND_F_D_DFB`/`STAND_D_DB_BB` strings within 40 frames:

| Player | Seat 0 | Seat 1 |
|---|---|---|
| s32 | 60.4% | 63.0% |
| ship | 40.6% | 38.3% |

**Verdict: passes 10.7b** (both W lower bounds > 0.55, string share ≥ 30%). One caveat recorded: the ship itself scores about 40% from strings, so the 30% bar was loose. The evidence for "pressure-shaped" is the roughly 20-point gap over the ship, not the bar itself.

s32 is the first opponent that beats the ship decisively, and it does so with BlackMamba's mechanism. Next is the matched canary (Task 10.7c, `sweeps/s33.json`, needs Henry's go). No BlackMamba game was played.

### R6′ · forecasting pressure bots: fails, spike A closes (reviewer, VM, 2026-10-24)

**Review of 10.7a (runner).** `fice_project_present` is the single catch-up, and `fice_obs_project` now calls it. The obs bytes match on the obs/golden fixtures, and the honesty test (a different live scratch with the same delayed view and keys gives the same frame) is in `test_state.c`. The bot keeps a 30 + delay own-key ring, which is zeroed at round and episode reset. The scratch is thread-local, and the `nm` checks exempt only `fice_forecast_*`. One reviewer fix:
- **The jump take-off cap changed v2.** The runner tightened the `AIR_B` take-off cap from 200 to 120 for every jump id, so v2 ids 58–61 changed behaviour, which the ticket forbids (ids 10–89 unchanged). It now applies to the forecast ids only. A rerun of the full v2 audit is identical to the committed `audit.json` on all 80 ids.

**Forecast accuracy (reviewer check, `fice_step` harness, bot 90, ~5,900 decision rows).** Against IDLE, the projected present matches the true present exactly on every row (positions, action, HP), so the key ring is aligned. Against a moving bot, the mean distance error is 6 px for the forecast against 31–45 px for the delayed view. The env path latches keys the same way (4 per decision, the fourth 0) and resets the bot state on each round.

**Audit (`engine/pressure/audit-v3.json`).** All 64 v3 ids pass, and the forecast pokes made 0 blind follow-ups. Mean contact against RANDOM is 0.661, against 0.616 for v2 (the v2 rates come from the reviewer's rerun, since the committed v2 audit had none). By letter, 19 of the 48 poke ids are below their v2 twin, mostly by 1–5 points on 40–130 openers each. This is recorded, not treated as a blocker: R6′ is the decision.

**R6′.** The R6 harness, unchanged apart from `--version 3`, ran on the 16 v3 validation ids (each the v2 validation combination + 80): ship s23-gen2-d8-s77 @ 299892736, 20 games per cell, both seats, seed 61. Output is `eval/research/tal-pressure-r6/results-v3.json`. bot8 reproduces R6 exactly (+973/+902).

| Ship vs | Seat 0 | Seat 1 | Pooled | Rule |
|---|---|---|---|---|
| v3 forecast ids (mean M) | +1,209 | +1,209 | +1,209 | ≤ +838 pooled, ≤ +938 per seat |
| bot8 | +973 | +902 | +938 | reference |
| paired v3 − v2, same combination | | | −25 (−101 … +66) | |

The ship won 640/640 games. plain-s30c shows the same pattern (+1,173 pooled, paired −19). In the traced games, the forecast pokes made 22 follow-ups against the ship, all genuine cancels, and 9 landed.

**Verdict: fails, and spike A closes.** Forecasting through the delay makes the scripted pokes about 25 HP harder, not the ≥ 270 the rule needed. The reason scripted pressure loses is not the stale view alone: the bots' openers still rarely connect against an agent that keeps moving. With 10.7b passed, the pressure line continues only through the learned opponent, s32 (canary 10.7c, `sweeps/s33.json`, awaiting Henry's go). No BlackMamba game was played.

### s33 canary launch 1 · refused at trainer start (reviewer, rental, 2026-10-25)

On Henry's go, `sweeps/s33.json` (pin `e3ecbe1`) passed the dry run from a clean build and rented one box. The trainer exited at start with `selfplay.frozen_path: more than 8 opponents`: s30c's pool already has 8 members (six policies, bot8, bot9), and s32 makes nine. `pufferl.cu`'s `SELFPLAY_MAX_HIST` is 8, and it sizes the per-slot arrays and the PFSP score tables. vast.py destroyed the box after the failed collection, and the account shows 0 instances. No training happened.

**Fix (tooling).** `tools/sweep.py` `frozen_override_problem` now refuses more than 8 `frozen_runs` entries, naming the trainer's limit, and the self-test covers 8 (accepted) and 9 (refused). Of every committed sweep, only s33 trips it.

**Canary design is open.** Henry chooses between swapping one pool member for s32 (with or without a fresh matched control) and raising the trainer's cap (a CUDA change that can't be compiled on the VM). Reviewer tool for screens 2 and 3: `eval/research/s33/panel_score.py`, which reproduces the ship's recorded panel exactly (+321 held-out, bot8 +1,022). Control s30c75: held-out +116, bot8 +807.

**Relaunch 2 (2026-10-25).** Henry chose swap + new control. The variant `s33-warm-s32swap-d8-s75` (s32 in s3-obsv3-d8-s76's slot, 8 opponents) is training. The control `s33-warm-drop76-d8-s75` (7 opponents) died at trainer start: `selfplay.frozen_path: a buffer has 1024 hist envs, not a multiple of 14`, because pufferl.cu needs a buffer's hist envs to divide by 2 × opponents. `tools/sweep.py` now refuses both trainer limits before a build. It reads `vec.total_agents`, `num_buffers` and `hist_policy_percent` from the overrides or `fice.ini`, and the self-tests cover 7, 8 and 9 opponents. Henry then chose **s30c75 as the control**. It differs from the variant in exactly one of eight slots.

### R7c · pressure-pool canary s33: screens 1–3 pass, screen 4 fails by letter, so the line closes (reviewer, rental + VM, 2026-10-25)

**Run.** `s33-warm-s32swap-d8-s75 @ 99614720` is s30c75's recipe (ship + 100M, grow/PFSP, seed 75, delay 8) with s32 in s3-obsv3-d8-s76's pool slot. It ran on one box with pin `5c7cc44`. Collected: CPU/GPU agreement 1.0000 (n = 1,216), sha verified, staged to `eval/bridge_checkpoints/s33-warm-s32swap-d8-s75/`, 0 instances afterwards. The control is s30c75 (Henry's choice, after the 7-member control could not run).

**Box panel hang (open tooling issue).** On the box, panel v4 finished its 4 bot cells and then made no progress on any policy-opponent cell for 4 hours, until the 5-hour deadline killed it. Nothing from the panel was pushed, so about four box-hours were idle. The same panel on the VM (`tools/panel.py --weights-local`, `--jobs 4`) wrote all 22 cells in 29 minutes, with bot cells identical to the box's ladder. The cause is on the box side and is not yet diagnosed. The 30-minute progress lines showed the stall, but nothing acts on a stalled count.

| Screen (vs control s30c75) | Bar | s33 | Control | Verdict |
|---|---|---|---|---|
| 1. vs s32 head to head (`eval_match`, 500 eps per order) | W above the control's, both orders | W 0.482 [0.439, 0.526], M +5 / W 0.518 [0.474, 0.561], M 0 | W 0.246 [0.210, 0.286], M −411 / 0.274 [0.237, 0.315], M −389 | **pass** |
| 2. Panel v4 held-out mean M (VM panel, `eval/research/s33/panel-v4/`) | ≥ +66 | **+227** | +116 | **pass** |
| 3. bot8 M | ≥ +707 | +772 (bot9 +1,238) | +807 (bot9 +1,068) | **pass** |
| 4. vs ship s23-gen2-d8-s77 head to head | W lower bound > 0.50, both orders | 0.502 [0.458, 0.546], M +75 / 0.568 [0.524, 0.611], M +86 | — | **fails (seat 0)** |

Held-out by member, variant against control: exp-s93 +207/+14, v3-g999-s76 +92/+132, league-s78 +301/+91, g999-s75 +405/+429, g999-s78 +329/+78, v3ref-s77 +269/+344, mix50-s77 −11/−276.

**Verdict by the pre-registered rule: fails (screen 4), so the pressure-pool line closes.** Recorded beside it, without changing the verdict:
- s32 in the pool closes the hole s32 found, from −400 HP a game to level.
- On a single seed, the variant drifts much less than plain continued training: held-out +227 against +116 (the ship is +321).
- It beats the ship on average in both orders (M +75/+86), but in the seat-0 order its win rate is a coin flip.

This is one seed. The four-way screen asked for the variant to be clearly stronger than the ship in head-to-head play, and it is not. Any follow-up (for example, five seed pairs judged on held-out drift) would be a new pre-registered experiment and Henry's call. By the plan, work returns to option 3 (search and deployment). No BlackMamba game was played.

**Why the line stops here (Henry, 2026-10-25).** Henry asked whether the drift result deserves its own follow-up (five seed pairs judged on held-out drift). The reviewer recommended against it, and Henry agreed:
- **The best case does not beat the ship.** s33's held-out +227 is still below the ship's own +321. A confirmed drift result would give a better way to keep a policy level, not a stronger policy.
- **One seed is weak evidence.** The +111 gap over the control is about half the seed SD (~205 HP), so five pairs could easily return noise, for several rentals.
- **The training-distribution line has a ceiling.** Experiments 7–10, the 1B run, s28, s30 and s33 all end at or below the ship. Search is the only change that has clearly moved BlackMamba (−616 → −284 ship, −224 student).

What is kept: if any later run warm-starts from the ship (for example, search distillation), the strongest recent exploiter goes in its frozen pool as a default, with the pool sized to 1, 2, 4 or 8 members. Stage 10's pressure line, and with it the TAL queue, is closed. Work moves to option 3, search and deployment.

## Stage 11 · Search and deployment

### 11.0 · The shipped search closes the s32 hole, and then some (reviewer, VM, 2026-10-26)

`eval/research/11.0/run.sh`: the ship s23-gen2-d8-s77@299892736 (sampled sidecar) with and without the shipped search (`3,4,16`, honest 4, T4, lead 1) against s32-exp-ship-s94@99614720. Lockstep, 200 games per cell, seed 1. Rows are in `eval/research/11.0/ck/`, summarised with `eval/research/9.0r/h2h.py` from the ship's side. Match wins are round-majority.

| Ship side | Order | Final-round W [95%] | Match wins [95%] | M [95%] |
|---|---|---|---|---|
| greedy | ship seat 0 | 0.273 [0.216, 0.338] | 0.200 [0.150, 0.261] | −302 [−345, −259] |
| greedy | ship seat 1 | 0.270 [0.213, 0.335] | 0.185 [0.137, 0.245] | −333 [−377, −289] |
| search | ship seat 0 | 0.752 [0.688, 0.807] | 0.835 [0.777, 0.880] | **+348** [+306, +390] |
| search | ship seat 1 | 0.757 [0.694, 0.812] | 0.845 [0.788, 0.889] | **+363** [+321, +406] |

- **The greedy rows reproduce the s32 hole on the bridge.** s32 beats the greedy ship about 73% of the time, as in the simulator (10.7b).
- **Search turns it around by about +670 HP a game.** That is twice what search is worth against BlackMamba (+332) and Thunder2021 (+386), and search is worth nothing against ERHEA_PI.

**What this means for Stage 11.** By 11.0's rule, s32 is not a proxy for what still beats us under search. It is also the worst possible test of an opponent model. s32 is the ship fine-tuned for 100M steps, so the search's self model is already close to exact for it. The pattern is consistent with the Stage 11 hypothesis, that search gains most when its rollouts predict the opponent well, but it does not test it. Opponent strength and style are confounded with model accuracy here. 11.3's opponents are changed to ones whose weights differ from ours (ticket note). 11.1 and 11.2 are unaffected.

### 11.1 and 11.2 review: both accepted with reviewer fixes (reviewer, VM, 2026-10-26)

**11.2 (opponent-model weights).** The runner added `fice_search_set_opponent_model`, the bridge and `eval_bridge` plumbing, and a refusal-after-begin test.
- **Fixed: the opponent model only half worked.** The default batched rollout path (`batched = 1`, any thread count) ran both seats on one shared batch net built from `roll_self`. Setting a model replaced `belief`, which tracks the opponent's state and samples its first reply, but inside the rollouts the opponent still played our weights. 11.3 would have measured the belief swap alone. Each worker now gets a second shared net over `roll_opp` for the opponent rows when a model is set. With no model, the single-batch path is unchanged.
- **Added: a real equivalence test** (`search model` in `--search-hist-self-test`). Over 400 decisions, at T1 and T2:
  - the self model matches the default bit for bit, in actions and every rollout return;
  - another model changes returns;
  - the batched path matches the scalar path (which always used `roll_opp`), with and without a model;
  - a hidden-16 model is refused.
  The test fails on the runner's version ("batched rollouts ignore the opponent model").
- **Fixed: resume fingerprint.** It gained the new keys only when a model is set, so manifests written before 11.2 still match.

**11.1 (box panel stall).**
- **Fixed: missing import.** `panel.py` called `multiprocessing.get_context` without importing `multiprocessing`, so every real panel would have died. The self-tests only take the in-process `play` path.
- **Fixed: timeout from submit time.** The per-payload timeout counted from submission, with every payload queued at once, so a normal 4-job panel would have timed out. Payloads are now handed out at most `jobs` at a time, and on a timeout the pool's workers are killed.
- **Fixed: budget too tight.** The expected payload time was 120 s, but the VM panel averaged about 120 s a payload. It is now 300 s, with a 900 s timeout.
- **Fixed: stall rule on one path only.** The runner put it only in `vast._poll_panels` (panel-only rentals). The sweep path, which s33 used, had none. The rule and diagnostic are now shared helpers in `tools/sweep.py` (`PANEL_STALL_MIN_S`, `parse_panel_progress`, `panel_stall_diagnostic`), used by both pollers.
- **Changed: diagnostic location.** It is printed into the launcher's log on this VM. The runner's commit on the box was never pushed and would have died with the box.
- **Added: tests.** The pool path writes the same cells as the in-process path and logs every payload, and a slow payload fails by name within seconds. In the sweep path, a stalled panel is killed with its diagnostic after 20 minutes without progress, and a moving one is not.

`make gate` passes. The box-side root cause of the stall is still unknown; the next stall will leave its process tree in the launch log.

### 11.3 · Exact-opponent ceiling: +51 HP, below the +100 bar, so the opponent-model line closes (reviewer, VM, 2026-10-26)

`eval/research/11.3/run.sh` (summary `summary.py`): the ship with the shipped search, its opponent model either its own weights (self, as shipped) or the true opponent's (exact, via 11.2), against the three held-out members the ship's greedy panel cells rank lowest. Lockstep, both orders, 100 games per cell, seed 1. M is from the ship's side; wins are round-majority matches.

| Opponent (ship greedy panel M) | Order | Self M, wins | Exact M, wins | Exact − self [95%] |
|---|---|---|---|---|
| mix50-s77 (−86/−46) | ship seat 0 | +435, 91/100 | +496, 95/100 | +61 ± 74 |
| | ship seat 1 | +394, 88/100 | +509, 91/100 | +115 ± 79 |
| exp-s93 (+283/+270) | ship seat 0 | +604, 98/100 | +544, 97/100 | −61 ± 56 |
| | ship seat 1 | +558, 99/100 | +544, 98/100 | −13 ± 55 |
| league-s78 (+316/+305) | ship seat 0 | +639, 99/100 | +760, 100/100 | +120 ± 56 |
| | ship seat 1 | +671, 99/100 | +755, 99/100 | +84 ± 61 |
| **Pooled** (600 games per arm) | | **+550** | **+601** | **+51 [+22, +80]** |

**Verdict by the pre-registered rule: fails.** The interval excludes 0, but +51 is below the +100 bar. The opponent-model line closes, and 11.4 is not opened.

What it shows:
- **A perfect opponent model is worth about +50 HP** against these policies, and it is not uniform: against exp-s93 it is level or slightly worse. A deployable approximation would be worth less than the ceiling.
- **Search already crushes every development opponent we have.** The greedy ship loses to mix50-s77, but with search it wins 88–91% of matches by about +400. Against s32 the swing is +670 (11.0). The pattern search fails on is specific to BlackMamba (−284 with search) and, more weakly, ERHEA_PI (search adds nothing, about level). Neither has weights we could model.
- So no development opponent we hold reproduces the problem left under search. That, not the search's quality, is now the bottleneck for option 3.

### 11.4 · Outside development opponents: search is worth +483 against Thunder2021 and nothing against ERHEA_PI, because of one wake-up trap (reviewer, VM, 2026-10-26/28)

`eval/research/11.4/run.sh` (summary `summary.py`, diagnosis `diag.py`, `down.py`, `super.py`, output `diag.txt`). The ship `s23-gen2-d8-s77@299892736`, sampled, with and without the shipped search (3,4,16, honest 4, lead 1, T 2). Seed 1, 100 games per cell, ZEN vs ZEN, we are P1, input sync on. ERHEA_PI is fresh. The 9.4d harness: our process on cores 0–1, the game JVM re-pinned to cores 2–3. W is round-majority, with a Wilson 95% interval; M has a normal 95% interval.

| Opponent | Arm | W [95%] | Games ahead | M [95%] | SD |
|---|---|---|---:|---|---:|
| Thunder2021 | no search | 0.14 [0.09, 0.22] | 6 | −343 [−384, −301] | 210 |
| Thunder2021 | search | **0.68** [0.58, 0.76] | 79 | **+140** [+104, +176] | 184 |
| ERHEA_PI | no search | 0.49 [0.39, 0.59] | 51 | −25 [−83, +33] | 296 |
| ERHEA_PI | search | 0.45 [0.36, 0.55] | 47 | −17 [−63, +28] | 233 |

- **Search minus no search:** Thunder2021 **+483** [+428, +538]; ERHEA_PI **+8** [−66, +81]. At 100 games the 9.4d reading holds: search is worth a great deal against Thunder2021 and nothing against ERHEA_PI.
- **The harness reproduces.** Games 1–30 of both Thunder2021 cells repeat 9.4d's 30 `hp_diff_sum` values exactly (30/30, in both arms). ERHEA_PI does not repeat game for game, because it plans on a clock. Its means are in line with 9.4d's (games 1–30: −6 and −34, against −22 and −62).
- **Against Thunder2021, search fixes both ends.** HP taken falls from 1196 to 992 a game, and HP dealt rises from 829 to 1149. Thunder2021's damage runs fall from 4495 to 3663, mostly fewer `CROUCH_A` openers, and ours rise from 3118 to 4301. Our `STAND_D_DB_BB` does 95k damage instead of 66k. Thunder2021 still takes 72% of its damage on follow-ups, so a run that starts is still a true combo.
- **Against ERHEA_PI, search trades one gain for one loss.**
  - **The gain:** our `STAND_D_DB_BB` lands much more, dealing 72k instead of 44k. Our other specials deal less (DFB 21k → 14k, DF_FC 10k → 3k), so total damage dealt rises only from 1017 to 1038 a game.
  - **The loss:** 12,960 HP is taken while ERHEA_PI is down with no live projectile, against 2,760 without search.
- **That loss is one trap: ERHEA_PI's super on our wake-up** (`down.py`, `super.py`).
  - **What the hits are.** Each of those hits is 120 HP, its `STAND_D_DF_FC` super projectile. ERHEA_PI fires it as we rise from a knockdown: under search, 245 of its 253 supers start during our `RISE`. Our hit then knocks it down before the projectile arrives, 21–33 frames after the start.
  - **How often it lands.** With search, 116 of 253 supers hit us (46%), about 139 HP a game. Without search it is 55 of 206 (27%), about 66 HP a game.
  - **What we were doing.** Every one of the 116 hits under search lands during our wake-up `STAND_D_DB_BB`. The one-frame `CROUCH_GUARD` before it is the down-back input of that special's motion, not a block. A `CROUCH_GUARD` held through the impact would block it (attack type HIGH, `engine/fice_engine.c`).
  - **Why search falls for it.** The super starts 5–7 frames before we can act. Our observation is 14 frames late, so the projectile is not in what we see when we choose (it is visible in 1 of 245 cases). Search then picks the reversal more often than the policy, because in its rollouts the opponent, played by our own policy, never fires a super at our wake-up.

What it means:
- **ERHEA_PI is the development opponent 11.3 lacked.** Its loss is a decision the opponent makes inside our delay window, which our self-model does not predict. BlackMamba's damage (9.4c) is the same class of problem: a confirm that works because it is timed off a forecast through the delay. The two are different moves, and fixing the ERHEA_PI trap may not move BlackMamba.
- **A longer horizon cannot fix this trap.** Our choice is made before the threat is visible, so the impact is not a horizon problem: H16 from that decision already covers it. The problem is what the search assumes the opponent did during the frames it cannot see. 11.5 runs as pre-registered, since its candidates are cheap and may still matter against Thunder2021. But the diagnosis predicts that none of them moves ERHEA_PI.
- **How much the trap is worth.** Avoiding the super entirely would recover at most about 139 HP a game against ERHEA_PI under search. The realistic gain is smaller, since a wake-up guard gives up the reversal's damage when no super comes. The next candidate, which needs Henry's decision: a pessimistic belief, where some particles assume the opponent spent its biggest affordable move in the hidden frames. It is screened on ERHEA_PI, Thunder2021 and the dev policies.

### 11.5 and 11.7 · Neither threat particles nor a bigger search budget pass the seed-2 confirm; ERHEA_PI's strength depends on the host (reviewer, VM + rental, 2026-10-28/29)

Drivers: `eval/research/11.7/run.sh` (VM: real time, the 11.7 seed-1 screen, guard Q1) and `eval/research/11.7/box.sh` (one rented 128-thread AMD EPYC box, $3.30: everything else, 26 jobs at once, each in its own tree, port and physical cores, the 11.4 harness per cell). Summary `box_summary.py` → `box_summary.txt`; wake-up supers `super.py` (VM, → `super.txt`) and `super_box.py` (box, → `super_box.txt`). Ship s23-s77@299892736, 100 games a cell, ZEN vs ZEN, P1. Search 3,4,16, honest 4, lead 1 unless named. M is the mean per-game summed HP difference, normal 95%.

**Real time (11.7 step 1, 11.5's K4 retry).** 10 games vs MctsAi23i, `--no-input-sync`, T4. Frames over 16.67 ms: ship 0.09% (p99 7.6 ms), Q2 0.16% (8.2), K4 0.49% (13.0), ship again 0.03% (6.8). The VM was quiet enough this time: the ship matches 10-17's 0.094%. Q2 and K4 pass the 1% bar. K4 recorded 9 of 10 games with no error in its log (10 agent resets); not chased, since K4 is not adopted.

**11.7 step 2, seed-1 screen on the VM, against 11.4's VM search cells.**

| Arm | ERHEA_PI M | vs 11.4 search (−17) | Thunder2021 M | vs 11.4 search (+140) | pooled |
|---|---|---|---|---|---|
| Q1 | +66 [+20, +113] | +84 [+18, +149] | +136 | −4 [−57, +48] | +40 [−2, +82] |
| Q2 | +65 [+26, +104] | +82 [+22, +142] | +131 | −9 [−59, +41] | +37 [−2, +76] |

Mechanism, ERHEA_PI's wake-up super hitting us: 116 per 100 games under 11.4's search, 65 under Q1, 61 under Q2. Our first free frame still never sees it (0 of 261 and 0 of 191 visible); the hits that remain all land in our wake-up `STAND_D_DB_BB`, as before. Q1 is the better arm by pooled M and goes to the confirm.

**The box baseline overturns the screen's reference.** The ship's own search, rerun on the box at seed 1, matches 11.4's VM cell against Thunder2021 game for game (100/100 identical `hp_diff_sum`), so our side is bit-exact across hosts. Against ERHEA_PI no game repeats, and the mean is **+64** [+15, +113] on the box against −17 on the VM in 11.4. At seed 2 it is +63. ERHEA_PI plans on a clock, so its strength depends on the host and its load, not just on our policy. Q1's VM cell (+66) sits on the box baseline. The screen's +84 compared cells from two VM sessions under different load, and most or all of it is that difference, not Q1.

**Step 3 confirms (box, seed 2, against the box's ship search at seed 2).** Rule: pooled ≥ +50 with a 95% interval excluding 0, no opponent worse than −50.

| Arm | ERHEA_PI vs ship | Thunder2021 vs ship | pooled | rule |
|---|---|---|---|---|
| Q1 (11.7) | −29 [−94, +36] | −8 [−61, +45] | −19 [−61, +23] | fail |
| H24 (11.5 pick) | +62 [+2, +123] | +5 [−48, +58] | +34 [−7, +74] | fail |

**11.5 step 2 (box, seed 1, against the box's ship search at seed 1).** H24 +69 [+1, +136] vs ERHEA_PI and +6 vs Thunder2021, pooled +37 [−5, +80]. N6 +19 / +23, pooled +21. K4 −15 / −6, pooled −10. H24 is the pick. The losers' seed-2 cells ran in the same batch and are reported only: N6 pooled +3, K4 +27 (ERHEA_PI +60 [−1, +121]).

**Head-to-head guard** (candidate vs ship search, lockstep, 100 games in each order; pooled M ≥ 0): Q1 +11 [−26, +49] (VM), Q2 +6 [−29, +41], H24 **−31** [−69, +7], N6 +17, K4 −1. Q1 passes. H24 would fail on its point estimate as well as on the bot rule.

**Wake-up supers on the box** (hits per 100 games): ship 86 / 80 (seeds 1 / 2), Q1 51, H24 51 / 54, K4 72 / 70, N6 90 / 91.

What it means:
- **Nothing ships.** Q1 fails its confirm outright, and H24 fails the +50 bar and the guard. The ship's search stays 3,4,16, honest 4, lead 1, with no threat particles. The shared BlackMamba audit is not triggered.
- **Threat particles do what they were built for, and it doesn't pay.** On both hosts Q1 cuts the wake-up super hits by about 40% (116 → 65 on the VM, 80 → 51 on the box). But on the box its seed-2 M is lower than the ship's, not higher. The guard against the dev policy is level, so it isn't timid in general. Against ERHEA_PI it gives back the HP elsewhere. Per the ticket, the hidden-frame line is reported to Henry with these numbers.
- **11.4 was wrong about the horizon.** It predicted no 11.5 candidate would move ERHEA_PI. H24 is the most consistent result here: +69 and +62 against ERHEA_PI on two seeds, each interval just clear of 0, with super hits down as much as Q1's. It is flat against Thunder2021 and −31 head to head, so it is an ERHEA_PI-specific gain, not a better search.
- **ERHEA_PI comparisons must be made inside one session on one host.** 11.4's search-vs-no-search reading was within one session, so it stands as measured. But its −17 is not a reference for any later cell. Future ERHEA_PI screens run their baseline in the same batch, as box.sh does.

## Stage 12 · Outside review adopted; cost of a searching training opponent (reviewer, VM, 2026-10-29)

**Review.** An outside review (internal document, not published) of Stages 1–11. No games, files or rentals were involved.
- **Its correction stands.** Against BlackMamba, the ship with search is ahead on summed HP in **4/30** games and wins **8/30** round-majority matches (this file, Stage 10 scoring audit). The handover's "8 of 30 ahead" mixed the two metrics.
- **Its main recommendation** is adopted as Stage 12 in ARCHITECTURE_IMPLEMENTATION: train exploiters against the deployed agent (policy plus search), because every learned adversary so far faced the plain policy. 11.0 shows why that matters: s32 beats the plain ship but loses 83–85% of round-majority matches to the ship with search.

**Cost bench.** One shipped-search decision at one thread, as a training opponent would run it:

```
engine/build/env_eval --bot 8 --episodes 1 --seed 1 --policy checkpoint \
  --weights eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin \
  --search 3,4,16 --honest 4 --search-threads 1 --delay 14 --search-bench 300
search_bench 300 mean 21.548224 p50 21.467275 p99 39.144343 max 43.235157
```

- Training steps are frames, with a decision every 4. That is about 5.4 ms of CPU thread per learner frame.
- Projected: roughly 37K SPS on a 200-thread box (100M steps in about 45 minutes) and 12K SPS on 64 threads.
- This is a projection, not a training measurement. Task 12.1's canary measures it.

### 12.1 review: the training env can face ship+search (reviewer, VM, 2026-10-29)

`selfplay.frozen_search K,N,H,P,L` hands the one frozen opponent's decisions to the deployed `FiceSearch`, which runs on the CPU in each env with shared weights and the inline lead.
- **Accepted** after one rework, with five binding notes:
  - the trainer install was missing;
  - episode ends were read from a log the trainer clears;
  - a round-reset change would have altered the deployed bridge search;
  - each env started its own lead thread;
  - the thread-count test was too small.
- **One reviewer fix.** The trainer half was not packaged as a PufferLib patch, so boxes would have built without it. That is now `tools/puffer_frozen_search.patch`.
- **Measured on the VM:**
  - the env's decisions match a standalone search bit for bit at delay 8 and 14, on both seats;
  - inline and threaded lead agree;
  - threads 1 and 4 disagree on 0 of 1,000 decisions;
  - 3.18 MB of private heap per env, about 13 GB at 8,192 agents.
- `make gate` passes.
- **Not measured:** the CUDA build, training throughput and peak RSS. Those come from the 12.1 canary, which needs Henry's go.

### 12.2 launch 1: the searching opponent works on the box; the 8-thread default stopped it (reviewer, 2026-10-30)

Both s34 boxes (256 and 384 threads) built the trainer from `tools/puffer_frozen_search.patch` and trained. This is the first on-box measurement of the 12.1 searching opponent, so it serves as the 12.1 canary.

**What passed:**
- `frozen_search on 3,4,16,4,1 envs 4096 seats 2048/2048`, with owner sha `e588db49…`, which is the ship's.
- First epoch: 131,072 searches, 16,384 warm-up, 0 locked, 0 failed, served 1.000, 0 honest misses.
- Search time: mean 20.4 ms and p99 23 ms per search, in line with the VM bench's 21.5 ms.
- Memory: 3.68 MB private per env, and the trainer's RSS was 15.5 GB.

**What failed:**
- Training ran at 1.6K SPS, projecting 17 h per 100M steps.
- The arms lacked `vec.num_threads auto`, which s30 used, so the trainer ran on the ini's 8 threads with the box otherwise idle.
- By the early-abort rule the reviewer stopped both launchers about 5 minutes into training. The cleanup destroyed both boxes, the account shows 0 instances, and nothing was pushed.

**Follow-up:**
- About 200 SPS per thread projects to roughly 75K SPS across about 380 threads, before hyperthread losses. Launch 2 measures it.
- `tools/sweep.py` now refuses `frozen_search` without `vec.num_threads auto`.

### 12.3 screen: both exploiters beat ship+search; s34a2 wins 200 of 200 (reviewer, rented box, 2026-10-30)

**Harness.** The 11.0 harness: `eval_bridge` lockstep, the ship with the shipped search (3,4,16, honest 4, T4, lead 1) against each s34 arm plain (sampled), 200 games per order, seed 1. Driver: `eval/research/12.3/run.sh` (`PAR=1`, one box, its own tree, port and cores per cell). Summary: `eval/research/12.3/summary.py`. Match wins are round-majority, draws are non-wins, Wilson 95%.

**Cross-host check.** The VM's first 88 games of `screen-s34b2-p1` (`eval/research/12.3/vm-check/`) are identical to the box's, game for game.

| Arm (exploiter's side) | Order | Match wins [95%] | M [95%] |
|---|---|---|---|
| s34a2 (from the ship) | exploiter P1 | **200/200** [0.981, 1.000] | **+1,087** [+1,068, +1,105] |
| s34a2 | exploiter P2 | **200/200** [0.981, 1.000] | **+1,065** [+1,041, +1,088] |
| s34b2 (from s32) | exploiter P1 | 190/200 [0.910, 0.973] | +668 [+625, +711] |
| s34b2 | exploiter P2 | 186/200 [0.886, 0.958], 2 draws | +682 [+638, +726] |

**By the rule, both arms qualify,** and s34a2 is the pick on pooled M (+1,076 against +675). It goes to the seed-2 confirm (200 new games per order). For comparison, s32 in the same harness was −363/−348.

**The ship was searching.** The cell reports record `opponent_search 3,4,16`, honest 4, lead 1, and the p2 report is `search-vs-checkpoint`. An independent simulator replay (`env_eval`, delay 14, 3 rounds, seed 7, 6 episodes) shows the same. The ship with search, with 4,716 lead collects at about 15 ms, loses every episode to s34a2 by −1,000 to −1,070. Without search it also loses every episode, by −455 to −1,142.

**It is not a narrow trick, as far as the plain-policy panel shows** (diagnostic, not a gate). Panel v4 is played at delay 14, frame cadence:

| Run | Held-out mean M | bot8 | bot9 |
|---|---|---|---|
| Ship s23-s77 | +321 | +1,022 | +1,076 |
| s32 | +323 | +860 | +1,185 |
| s34a2 | **+698** | +1,060 | +1,170 |
| s34b2 | **+713** | +1,137 | +1,057 |

**Confound.** s34 trained at delay 14, the panel's delay, while the ship and s32 trained at 8. One run would separate delay from opponent: the s32 recipe at delay 14 against the plain ship.

**Pending:** the confirm, the diagnostic cells (each arm against the plain ship and against s32), and HP-source traces.

### 12.3 confirm: s34a2 is EXP1. Search makes the ship worse against it (reviewer, rented box, 2026-10-30)

**Confirm (pre-registered).** s34a2, frozen, played 200 **new** games per order at seed 2 against the ship with the shipped search.
- Exploiter P1: **200/200** [0.981, 1.000], M **+1,092** [+1,072, +1,113].
- Exploiter P2: **200/200** [0.981, 1.000], M **+1,097** [+1,079, +1,115].

Both Wilson lower bounds are above 0.50, so **s34a2-exp-shipsearch-s95@99614720 is frozen as EXP1.**

**Diagnostics** (seed 1, 200 per order, exploiter's side; not gates):

| Arm | vs plain ship (match wins, M) | vs s32 (match wins, M) |
|---|---|---|
| s34a2 | 190 / 187, +639 / +636 | 179 / 174, +467 / +499 |
| s34b2 | 178 / 174, +503 / +452 | 149 / 144, +247 / +234 |

**Search makes the ship worse against EXP1.** EXP1 beats ship+search by about +1,090 a game and the plain ship by about +637. Against every earlier opponent, search was worth +330 to +670, or nothing against ERHEA_PI. Against EXP1 it costs about 450 HP a game.

**How EXP1 wins.** This is one traced simulator game: 3 rounds at delay 14, ship+search as P1, which lost 1,230 HP.
- 91% of EXP1's damage comes from two specials: `STAND_F_D_DFB` 65% and `STAND_D_DB_BB` 26%. `CROUCH_A` adds 7%.
- It spends 45% of its frames in `STAND_F_D_DFB` and 23% in `STAND_D_DB_BB`.
- These are the follow-up specials from BlackMamba's strings, but EXP1 throws them almost continuously instead of after an opener.
- The search's rollouts model the opponent as our own policy. A near-constant special stream is far from that model, and the search commits into it.
- One game is a first look. The full 20-game-per-order trace is still to do.

**Also measured.**
- The plain-policy panel (held-out +698/+713 against the ship's +321) says our learned population mostly doesn't punish this either. The delay-14 confound from the screen entry still applies.
- Box: instance 58340162, 112 vCPU, $0.87/h, about 4 h, destroyed, 0 instances afterwards. Rows are in `eval/research/12.3/ck/`, box logs in `eval/research/12.3/box-logs/`.

### 12.4 outcome: the defender fails retention, while the exploiters are stronger than the ship on everything plain (reviewer, 2026-10-30)

**The canary.** s35-def-exp1-d8-s75 is s30c75's recipe with EXP1 in s3-obsv3-d8-s76's slot: ship + 100M, delay 8, grow/PFSP. One box, collected, CPU/GPU agreement 1.0000, destroyed. **It fails screen 4 on its plain panel v4 alone**, so the canary fails as registered and screens 1–3 (a box) were not run.

| Plain panel v4 (from run branches) | Mean, seat 0 / 1 | Held-out, seat 0 / 1 | bot8, seat 0 / 1 |
|---|---|---|---|
| Ship s23-s77 | +567 / +567 | +320 / +322 | +1,024 / +1,020 |
| s35 defender | +461 / +457 | +210 / +201 | +739 / +740 |
| s34a2 (EXP1) | **+823 / +817** | **+700 / +695** | +1,049 / +1,072 |
| s34b2 | **+846 / +841** | **+717 / +710** | +1,136 / +1,138 |

`eval/research/12.4/summary.py` reads "panel mean" as the mean over all v4 members, fixed before data. The control s35c's box panel made no progress (0 payloads in 649 s, the 10.7c box-panel hang). Run on the VM instead (context only): s35c scores mean **+404 / +407**, held-out +126 / +130, bot8 +753 / +752. So the continuation recipe drifts without EXP1 too, and the defender minus the control is mean +57 / +50, held-out +84 / +71, bot8 −14 / −12: EXP1 in a pool slot helps a little, on one seed.

**What it means.**
- The s30c continuation recipe (8-member grow/PFSP pool, delay 8) loses plain-panel strength, as s30c75 did before (held-out +116, bot8 +807). EXP1 in the pool did not change that.
- The s34 recipe (one frozen ship+search opponent, delay 14, 100M) did the opposite on both seeds:
  - against ship+search: 400/400 and 376/400 match wins;
  - against the plain ship: M about +637 and +478;
  - plain panel above the ship on every measure.
- **EXP1 without search against Thunder2021** (VM, the 11.4 harness, seed 1, 100 games; Thunder2021 is timing-free, so 11.4's ship rows compare): W **0.64** [0.54, 0.73], M **+47** [+3, +91]. The ship scores W 0.14 and M −343 without search, and W 0.68 and M +140 with it. The policy alone recovers +390 of search's +483 (the interim +111 at 21 games regressed).
- **Open confound:** delay 14 (the panel's and the bridge's delay) against delay 8 training. The delay-14 control s37 (12.4c) separates the two.
- **Henry's go (2026-10-30):** 12.4b, a ship-candidate screen of s34a2 with search, and 12.4c, the delay-14 control s37, both pre-registered in the ticket text before data.

### 12.4c s37: the searching opponent is not what made s34a2 strong; the delay-14 recipe is (reviewer, rented box, 2026-10-30)

**The arm.** s37-ctl-ship-d14-s95 is s34a2's recipe with `selfplay.frozen_search` removed: ship + 100M at delay 14, seed 95, every env against the frozen **plain** ship. One box, 2.8M SPS (100M in under a minute), collected, CPU/GPU agreement 1.0000, destroyed. The checkpoint at 99614720 is staged for the bridge (sha `e7e55322…`).

| Plain panel v4 (from run branches) | Mean, seat 0 / 1 | Held-out, seat 0 / 1 | bot8, seat 0 / 1 |
|---|---|---|---|
| Ship s23-s77 (delay 8) | +567 / +567 | +320 / +322 | +1,024 / +1,020 |
| s34a2 (delay 14, vs ship+search) | +823 / +817 | +700 / +695 | +1,049 / +1,072 |
| **s37 (delay 14, vs plain ship)** | **+924 / +919** | **+818 / +815** | **+1,202 / +1,201** |

**The reading, fixed before data.** "Within 100 of s34a2's in both seats" means the gain is the recipe; "no more than 100 above the ship's" means the searching opponent caused it; anything else is mixed. s37 is +101 / +102 **above** s34a2, so by the letter the reading is "mixed". It misses the first band by 1–2 HP, and on the wrong side for the searching-opponent story. The substance: **removing the searching opponent did not lower the plain panel; s37 is stronger than s34a2 on every column.** The plain-panel jump comes from the delay-14, one-frozen-ship recipe, not from facing search. This is one seed.

**What it suggests (a hypothesis, not a result).** The ship and every continuation since Stage 2 train at delay 8, the delay the training ladder (`f7-11-d8`) measures. The panel, the bridge and the competition play at delay 14. s32 is s37's recipe at delay 8 (seed 94 instead of 95): its panel is mean +558 / +558, held-out +323 / +323, bot8 +853 / +867, level with the ship. s37 at delay 14 is +924 / +919. So the one-frozen-ship recipe alone does nothing at delay 8, and at delay 14 it adds about +360. Training at the deployment delay may be worth more than any change since Stage 7. The seeds differ, and the seed SD on single runs has been about 200 HP on rung measures, so a seed-matched delay-8 arm and fresh seeds at delay 14 are what would establish it.

**Lockstep diagnostics** (the 12.4b box's spare cores, `eval/research/12.4c/run.sh`, seed 3, 200 per order, s37's side, round-majority W with Wilson 95%):

| s37 plain against | As P1: W, M | As P2: W, M |
|---|---|---|
| ship + search | 120/200 [0.53, 0.67], **+111** [+56, +167] | 107/200 [0.47, 0.60], **+74** [+27, +121] |
| plain ship | 199/200 [0.97, 1.00], **+776** | 198/200 [0.96, 1.00], **+750** |

s37 without search beats the plain ship in 397 of 400 matches and still edges ship+search on M in both seats. It was never trained against search. Search narrows a +760 gap to about +90.

### 12.4b: EXP1 + search beats the ship head to head and fails the outside-bot screen (reviewer, rented box, 2026-10-30)

`eval/research/12.4b/run.sh` and `summary.py` (fixed before data), one box, all 18 cells in one batch, seed 3, box destroyed. The candidate is s34a2 (EXP1) with the shipped search; s34b2 is reported.

**Screen 1, against ship+search with both searching (candidate's side): pass.**
- s34a2: 197/200 [0.957, 0.995], M +584, and 192/200 [0.923, 0.980], M +537.
- s34b2 (reported): 164/200, M +299, and 160/200, M +240.

**Screen 2, ERHEA_PI and Thunder2021 in this batch: FAIL.**

| 100 games, seed 3 | ERHEA_PI M | Thunder2021 M | Pooled |
|---|---|---|---|
| Ship + search | +61 ±49 | +136 ±36 | **+98** |
| s34a2 + search | +13 ±52 | +101 ±42 | **+57** |
| s34b2 + search | +106 ±50 | −216 ±47 | −55 |
| Ship plain | −16 ±53 | −278 ±42 | −147 |
| s34a2 plain | −20 ±57 | +51 ±53 | +16 |
| s34b2 plain | −27 ±45 | −449 ±39 | −238 |

- s34a2 + search minus the ship's search: ERHEA_PI −48, Thunder2021 −35, pooled **−42**. Neither opponent is below −50, but the pooled M is below the ship's, so the screen fails as registered.
- Plain, s34a2 is +162 pooled above the plain ship (+329 on Thunder2021, matching the VM's +47 against −343).

**Screen 3, retention: pass** (12.4's numbers, restated).

**Diagnostic: search barely helps EXP1.**
- s34a2 + search against s34a2 plain: 90/200, M −36 [−100, +27], and 84/200, M −81 [−148, −14]. On M, search makes it slightly worse against itself.
- Against the bots, search adds +33 (ERHEA_PI) and +50 (Thunder2021) to s34a2, against +77 and +414 for the ship.
- The search imagines the opponent as a copy of the searching policy. That model fits the ship's play against the bots; it does not seem to fit EXP1's.

**Verdict.** 12.4b fails at screen 2, so no replication or BlackMamba audit opens. The ship with search stays the deployed config: it is the best thing we have against the outside bots. EXP1 and s37 are much stronger policies, and plain they beat the plain ship by +160 (pooled bots) to +760 (head to head). Search does not yet convert that into a better deployed agent.

### 12.4d: training at the deployment delay replicates, +359 on the plain panel over three matched seeds (reviewer, rented boxes + VM, 2026-10-30)

`sweeps/s38a.json`–`s38c.json`: s37's recipe at delay 14 and at delay 8, on each of seeds 96–98, both delays on one box per seed (warm start from the ship, 100M, every env against the frozen plain ship). Three boxes, collected, CPU/GPU agreement 1.0000, destroyed. s38a's box panels hung (the 10.7c hang), so its two panels were rerun on the VM with `tools/panel.py` and are read from `eval/research/12.4d/vm-panels/`. The reader was checked against s35c's VM panel. Scored by `eval/research/12.4d/summary.py` (rule committed before data); output in `summary.txt`.

| Seed | Delay 14: mean (seat 0 / 1), held-out, bot8 | Delay 8: mean, held-out, bot8 | 14 minus 8: mean, held-out, bot8 |
|---|---|---|---|
| 96 | +915 / +910, +815, +1,127 | +523 / +528, +276, +857 | **+387**, +539, +270 |
| 97 | +889 / +871, +763, +1,106 | +540 / +536, +309, +862 | **+342**, +454, +244 |
| 98 | +911 / +905, +805, +1,088 | +561 / +559, +347, +838 | **+348**, +458, +250 |

Context (seeds differ): s37 (delay 14, seed 95) +922; s32 (delay 8, seed 94) +558; the ship +567.

**Rule:** all three differences positive and mean ≥ +100. All three are positive, with mean **+359**: **the delay effect replicates.** It is large and tight. The four delay-14 runs sit at +880 to +922, the four delay-8 runs at +523 to +561, and the ship's own +567 sits with the delay-8 group. Held-out improves by +450 to +540 and bot8 by +240 to +270.

**What it means.** Every training run since Stage 2 has trained at delay 8, while the panel, the bridge and the competition play at 14. On this recipe, matching the training delay to the deployment delay is worth about +360 on the plain panel. That is the largest single gain on the panel since obs v3, and it has three matched seeds behind it. The delay-8 choice was made on the ladder (`f7-11-d8`), which also runs at delay 8, so the mismatch was invisible to the measure that picked it.

**Still open:** whether search lifts a delay-14 policy against the outside bots (12.4e, running), and whether the full ship recipe (grow/PFSP, 300M) at delay 14 gives a ship candidate (Henry's choice).

### 12.4e: s37 + search passes all three ship screens (reviewer, rented box, 2026-10-31)

`eval/research/12.4e/run.sh` and `summary.py` (fixed before data; output `summary.txt`). One box, all 12 cells in one batch, seed 4. The first box (EPYC 7D12, load 60–72 on 64 threads) ran about 7× slower than the 12.4b box, so it was destroyed and the screen rerun from scratch on an EPYC 9554. The candidate is s37-ctl-ship-d14-s95@99614720 with the shipped search.

| Screen | Result | Bar | |
|---|---|---|---|
| 1. vs ship+search, both searching | 149/200 [0.680, 0.800], M +222; 152/200 [0.696, 0.814], M +255 | Wilson lower bound > 0.50, both orders | **pass** |
| 2. Bots, this batch | s37+search ERHEA_PI +147, Thunder2021 +98, pooled **+122**; ship+search +24, +134, pooled **+79** | pooled ≥ ship, neither < −50 (+123, −36) | **pass** |
| 3. Retention | +924 / +919, bot8 +1,202 / +1,201 against +567 / +1,024 | 12.4 screen 4 | **pass** |

**Search helps s37, where it did not help EXP1.**
- s37 + search against s37 plain: 118/200, M +73, and 132/200, M +101.
- Against the bots, search adds +153 (ERHEA_PI) and +478 (Thunder2021), close to what it adds for the ship (+31 and +499 in this batch).
- Plain, s37 is level with the plain ship on the bots: pooled −193 against −186, with Thunder2021 −380 against −365. Its plain-panel lead does not show against these two bots without search.
- EXP1 was trained against a searching opponent and plays a style the search's self-model does not fit. s37 was trained against the plain ship, and search lifts it as it lifts the ship.

**What it means.** The first config to pass a full ship screen since the ship itself: it beats ship+search about 75% of matches and is +44 pooled on the outside bots. Under 12.4e, a pass leads to replication and then the audit. 12.7 (the ship recipe at delay 14 on five seeds) is that replication at full scale, and its pick goes through the same screens next. The BlackMamba audit waits for 12.7, so the stage spends its one audit on the better-supported config.

### 12.7 rule 1: the ship recipe at delay 14 beats delay 8 on all five seeds, +367 on the plain panel (reviewer, rented boxes + VM, 2026-10-31)

`sweeps/s39a.json`–`s39e.json` (+ `s39b2.json`). This is the ship's own recipe (s23-gen2: from scratch, 300M, grow/PFSP over the gen-2 members plus bots 8 and 9) at delay 14 and at delay 8, on its five seeds, with both delays of a seed on one box. All boxes collected and destroyed.
- **Rerun:** s39b's delay-14 arm failed to collect, an infrastructure failure seen before any result. It was rerun as s39b2 with `--repeat`, which `tools/vast.py` now passes through.
- **Panels on the VM:** s39b2's box panel hung, so it was rerun on the VM (`eval/research/12.7/vm-panels/`).
- Scored by `eval/research/12.7/recipe.py` (rule fixed before the runs); output in `recipe.txt`.

| Seed | Delay 14: mean, held-out, bot8 | Delay 8: mean, held-out, bot8 | 14 minus 8: mean, held-out, bot8 |
|---|---|---|---|
| 73 | +948, +814, +1,252 | +543, +281, +955 | **+405**, +533, +297 |
| 75 | +891, +756, +1,170 | +543, +313, +817 | **+348**, +443, +353 |
| 76 | +896, +742, +1,244 | +591, +426, +578 | **+304**, +315, +666 |
| 77 | **+1,035**, +932, +1,245 | +634, +414, +901 | **+401**, +518, +344 |
| 78 | +954, +828, +1,244 | +577, +316, +1,080 | **+377**, +512, +164 |

The shipped agent (s23-gen2-d8-s77, trained in mid-October at an older pin) scores +567, held-out +321, bot8 +1,022.

**Rule 1: all five positive, mean +367. The recipe result replicates.** Together with 12.4d (three seeds, +359), eight of eight matched seed pairs across two recipes show training at the deployment delay worth +300 to +400 on the plain panel. Every delay-14 run scores higher than every delay-8 run.

**Rule 2, pick:** s39d-gen2-d14-s77@299892736 (sha `5b055b7b…`), two-seat panel mean +1,035, the highest panel mean recorded. It is the ship's own seed and recipe, changed only in training delay. Its selection check follows.

### 12.7 rule 3: the pick + search passes all three ship screens on fresh games (reviewer, rented box, 2026-10-31)

`eval/research/12.7/run.sh` (CAND=s39d-gen2-d14-s77) and `screen.py`, fixed before data (output `screen.txt`). One box (the 12.4e EPYC 9554), all 12 cells in one batch, seed 5, box destroyed.

| Screen | Result | Bar | |
|---|---|---|---|
| 1. vs ship+search, both searching | 154/200 [0.707, 0.823], M +161; 165/200 [0.766, 0.871], M +188 | Wilson lower bound > 0.50, both orders | **pass** |
| 2. Bots, this batch | pick+search ERHEA_PI +57, Thunder2021 **+454**, pooled **+256**; ship+search +55, +136, pooled +96 | pooled ≥ ship, neither < −50 (+3, +318) | **pass** |
| 3. Retention | +1,034 / +1,036, held-out +931 / +933, bot8 +1,245 | 12.4 screen 4 | **pass** |

**Search lifts the pick far more than it lifts the ship.**
- pick+search against pick plain: 192/200 and 191/200, M +375 / +377.
- Against the bots, search adds +263 (ERHEA_PI) and +589 (Thunder2021) to the pick. For the ship it adds +104 and +472.
- Plain, the pick is +22 pooled above the plain ship (Thunder2021 +201, ERHEA_PI −158).
- A policy trained at the delay the search assumes seems to be a better prior for it.

**Verdict: 12.7 passes all three rules.** s39d-gen2-d14-s77 with the shipped search is the stage's audit config. The BlackMamba audit follows.

### 12.7 BlackMamba audit: the pick + search loses every match, M −651, worse than the ship with search (reviewer, VM, 2026-10-31)

`eval/research/12.7/audit.sh` and `audit.py` (12.5's audit rule, committed before rule 3's result; output `audit.txt`). The stage's one audit, Henry's go. Settings: s39d-gen2-d14-s77@299892736 with the shipped search (3,4,16, honest 4, lead 1, T 2), 30 games, seed 1, sampled, the 9.4c harness (ours on cores 0–1, the JVM on 2–3), VM, one arm. The manifest confirms the search settings and delay 14. The wall time (17 min) is in line with the s30 audit (22 min).

**Result: M −651 [−764, −537], 0/30 positive-HP games, 0/30 round-majority wins [0.000, 0.114]. Rounds 12–78. By the rule, a loss is supported** (upper bound below 0.50).

| BlackMamba, 30 games | M | HP lost / game | HP dealt / game | Positive-HP games |
|---|---|---|---|---|
| **pick + search (this audit)** | **−651** | 1,163 | 513 | 0/30 |
| ship + search (9.4c) | −284 | 1,040 | 756 | 4/30 |
| ship plain (9.4c) | −616 | 1,162 | 545 | 0/30 |

**What it says.**
- **Against BlackMamba, the pick with search plays like the ship without search.** It takes the same damage (1,163 against 1,162) and deals slightly less. Search was worth +332 HP for the ship against BlackMamba; for the pick it is worth about nothing.
- **This is the opposite of every development opponent.** Against the ship, the outside bots and the panel, search lifts the pick more than it lifts the ship (+375 against itself plain; +263 and +589 on the bots).
- **The rule forbids further games and re-picks.** A different checkpoint cannot be tested against BlackMamba in this stage, and the cause can't be measured against it.
- **One hypothesis, testable without BlackMamba:** the delay-14 policy's play is more committal in neutral, and BlackMamba punishes that before search can choose differently. EXP1 and s32 are legal stand-ins that throw BlackMamba's punish pattern (DFB / DB_BB). Pick + search against them, beside ship + search, would show whether the development set can see this at all.

**Where that leaves the stage.**
- **The training-delay finding stands.** On every measure we are allowed to train and select on, it is the largest gain in the project: +367 on the panel over 5/5 seeds, the outside bots pooled +256 against +96, and ship+search beaten in 319/400 matches.
- **It does not transfer to BlackMamba.** That is exactly the gap the outside review warned about: our development opponents don't reproduce what BlackMamba does.
- **The ship is unchanged.** Whether to deploy the pick for broad strength is Henry's call. Against the stated target it is worse.

### 12.8: neither EXP1 nor s32 reproduces BlackMamba's verdict; the pick crushes both, and search hurts the pick against both (reviewer, rented box, 2026-10-31)

`eval/research/12.8/run.sh` (SLOTS=16, one box, then destroyed) and `summary.py` (rule fixed before data; output `summary.txt`). Lockstep, seed 6, 100 games per order, our side. The first 42 and 45 games of two cells were also played on the VM before the run moved to the box; all 87 are identical (`vm-check/`).

| Pooled M (match wins, P1 + P2) | vs EXP1 (s34a2) | vs s32 |
|---|---|---|
| pick + search | −142 (61/200) | +688 (200/200) |
| ship + search | −1,065 (0/200) | +368 (175/200) |
| pick plain | **+221** (132/200) | **+815** (200/200) |
| ship plain | −668 (8/200) | −315 (35/200) |
| **Search gain, pick** | **−363** | **−128** |
| Search gain, ship | −398 | +682 |
| **pick + S minus ship + S** | **+924** [+873, +974] | **+320** [+269, +371] |

**Rule: neither qualifies.** pick + search beats ship + search by +924 and +320, where BlackMamba showed −367.

**What it does show.**
- **The pick has fixed both punishers.** EXP1 beats the ship plain by +668 and the pick plain loses to the pick by −221; s32 the same, by +315 and −815. The pick is a different, stronger policy against the DFB / DB_BB pattern when it can see it in development.
- **Search hurts the pick against both punishers** (−363 and −128), while it helps the ship against s32 (+682). This is the one part of BlackMamba's verdict that shows up: against an opponent that punishes commitment, the search's self-model (which imagines the opponent as the searching policy) points the pick the wrong way. Against BlackMamba, the pick with search scored −651. Without search it was never measured, and the rule forbids measuring it now.
- **BlackMamba's edge is therefore not "the DFB / DB_BB pattern" alone.** Two opponents built around it no longer trouble the pick. What BlackMamba has that they don't is unknown from development data.

**Per the ticket: none qualifies, so the next ticket builds one.** The reviewer's proposal is in the ticket outcome.

### 12.9: EXP2 found, and it reproduces BlackMamba's verdict: pick + search −377 below ship + search (BlackMamba: −367) (reviewer, rented boxes, 2026-11-01/02)

**Training.** s40a2 (from the pick) and s40b2 (from EXP1): s34's recipe against the frozen 12.7 pick with the shipped search, delay 14, 100M, seed 99. Both collected and destroyed.
- The first runs (s40a/b) trained but failed to collect because `GITHUB_PAT` had expired (401). Henry renewed it, and it then needed Contents write (403 until fixed).
- `tools/sweep.py` now prints the redacted collect output on failure.

**Screen** (seed 1, 200 per order, exploiter's side, `screen.txt`): both qualify.

| | vs pick + search | vs pick plain | vs ship + search |
|---|---|---|---|
| s40a2 | 200/200, 199/200; M +752 / +727 | +75 / +78 | +490 / +564 |
| s40b2 | 200/200, 200/200; M +979 / +979 | +49 / +50 | +604 / +608 |

**Confirm** (s40b2, seed 2, new games, `confirm.txt`): 200/200 [0.981, 1.000], M +986, and 200/200 [0.981, 1.000], M +969. **EXP2 = s40b2-exp-picksearch-fromexp1-s99@99614720** (sha `f3b6ddcb…`).

**12.8's proxy rule on the same fresh games:**
- pick + search against EXP2: M −977.
- ship + search against EXP2: M −601 (186/200 and 183/200 wins for EXP2).
- Difference **−377 [−412, −342]**. **EXP2 qualifies as a BlackMamba proxy.** Against BlackMamba the same difference was −367 (−651 against −284).

**What it says.**
- **Search is the pick's weakness.** EXP2 beats the pick plain by only about +50, but the pick with search by about +980. The same pattern as EXP1 against the ship (+640 plain, +1,090 with search).
- **A development opponent now reproduces the BlackMamba gap almost exactly, without BlackMamba.** That makes it a gate any candidate can be checked against cheaply.
- **The likely common mechanism:** a deployed config whose search assumes the opponent plays like itself is exploitable by an opponent trained against exactly that assumption. BlackMamba was never trained against us, but its style may sit where our search's self-model is most wrong.

**Next (Henry chooses):**
- (a) Pick plain against EXP2 is already measured (+50 for EXP2); against BlackMamba it is unmeasured, and an audit needs a new stage.
- (b) Train a defender of pick + search with EXP2 in its pool, at delay 14, gated on EXP2. The 12.4 lesson: use a recipe that does not drift (the delay-14 recipe, not s30c).
- (c) Change the search's opponent model: for example, imagine opponents drawn from a population that includes EXP1/EXP2, not only the searching policy. Gated on EXP2 and the bots.


### 12.10a: the search's model of the opponent is the lever: an exact model of EXP2 recovers +731, EXP1's +452 (reviewer, rented box, 2026-11-02)

**Setup.** The pick (s39d-gen2-d14-s77@299892736) with the shipped search (3,4,16, honest 4, lead 1) against EXP2 (s40b2@99614720, plain). Lockstep, 200 per order, seed 3, one box (58869028, Threadripper 3970X), all cells in one batch. Three opponent models (11.2's flag): self (shipped), exact (EXP2's weights) and EXP1's weights. The three p2 cells were relaunched after a driver bug (0 games on the first launch; ticket launch note). `eval/research/12.10/summary.txt`.

| The search models EXP2 as | p1 (pick wins) | p2 (pick wins) | pooled M | − self |
|---|---|---|---|---|
| itself (shipped) | −976 (0/200) | −967 (0/200) | −972 | |
| EXP2, exact | −244 (38/200) | −238 (44/200) | −241 | **+731 [+702, +759]** |
| EXP1 | −527 (10/200) | −513 (8/200) | −520 | +452 [+425, +479] |

**Rule: PASS.** Exact − self is +731, far above the +300 bar. **12.10b opens.**

**Bot diagnostics** (pick + search, 100 games, seed 5, same box):

| | ERHEA_PI | Thunder2021 |
|---|---|---|
| Self model | +78 | +454 |
| EXP1 model | −137 | +113 |
| Difference | −215 | −342 |

Pooled, the EXP1 model is −278 [−323, −233].

**What it says.**
- **Most of EXP2's edge is the search mispredicting it.** Told exactly how EXP2 plays, the same search recovers three quarters of the loss, from −972 to −241. It still doesn't win: about a quarter of matches.
- **A model that is not the opponent transfers, but only to its kind.** EXP1's weights recover +452 against EXP2. But EXP1 is EXP2's parent (s40b2 was warm-started from s34a2), so this is partly kinship. Against the outside bots the same model costs −278: Thunder2021 falls from +454 to +113.
- **So no single fixed model works.** The self model loses to exploiters; an exploiter model loses to everyone else. That is the case for a population that keeps self in it (12.10b), and, if a fixed mixture can't hold the bots, for one that adapts to the opponent within the match.
- **11.3's +51 was the wrong-opponent answer.** Its opponents were ones search already beat by +400 to +670. Against an opponent that exploits the self model, the model is worth +731.

### 12.10c: a fixed mix of opponent models is a dial, not a fix: B recovers +246 against EXP2 but costs −134 on the bots, and no arm passes (reviewer, rented box, 2026-11-03)

**Setup.** The pick (s39d-gen2-d14-s77@299892736) with the shipped search (3,4,16, honest 4, lead 1), and 12.10b's population opponent model. EXP2 (s40b2@99614720) is never a member.
- **Arms.** Self: the shipped search, no flag. A: `self:1,EXP1:1`. B: `self:2,EXP1:1,s40a2:1`. With P = 4, the particle assignment is fixed: A puts two particles on each member, and B puts two on self and one on each exploiter.
- **Cells.** One box (58901997, EPYC 7B13), one batch, 16 cells:
  - against EXP2: lockstep, 200 per order, seed 4;
  - bots: input-synced, 100 each against ERHEA_PI and Thunder2021, seed 6;
  - head to head: each arm against the pick + search (self model), lockstep, 200 per order, seed 4.
- **Results.** `eval/research/12.10c/summary.txt`. The manifests confirm each cell's members and weights.

**Against EXP2** (pooled M, the pick's side; every arm still loses 400/400, apart from one A match):

| The search models EXP2 as | pooled M | − self |
|---|---|---|
| itself (shipped) | −976 | |
| A: self 1, EXP1 1 | −837 | +138 [+120, +157] |
| B: self 2, EXP1 1, s40a2 1 | −729 | **+246 [+226, +267]** |

Self reproduces 12.10a's −972 on a different box and seed.

**Bots** (the pick + search, M per game):

| | ERHEA_PI | Thunder2021 | pooled − self |
|---|---|---|---|
| Self | +282 | +453 | |
| A | +144 | +423 | −85 [−129, −40] |
| B | +112 | +356 | −134 [−179, −88] |

**Head to head against the pick + search:** A −35 [−52, −18]. B −14 [−31, +3].

**Rule: no arm passes.**
- **A** fails all three: EXP2 +138 is under the +150 bar, bots −85, head to head −35.
- **B** meets the EXP2 bar but fails the bots (−134 against a −50 limit) and the head to head (−14).
- **Next step under the pre-registered rule:** B meets the EXP2 bar, so the rule calls for online inference (scoped by the reviewer). It does not call for 12.11.

**One irregularity, which does not affect the verdict.** The two B head-to-head cells stopped at 196 and 192 games of 200.
- **Cause.** I edited `run.sh` (adding `ONLY`/`W`) while the first driver was still blocked in its final `wait`. When that wait returned at 04:59, bash went on reading the edited file from its old byte offset and launched the B head-to-head cells a second time. Their `tree` step deleted the working copy the live cells were running in. All four launches exited 1.
- **What is lost.** The rows on disk are intact, and the stop time was fixed by the driver, not by any result. eval_bridge refuses to extend a nonempty file, because the RNG position is not saved. The cells' own logs were overwritten by the second launch, so `ck/h2hB-p?.log.gz` shows only the second launch's "missing checkpoint" error.
- **Why it doesn't matter.** B already fails on the bots, which were all 100/100, so the missing 12 games cannot change the verdict.
- **Lesson.** Never edit a driver script while any copy of it is running. Copy it under a new name instead.

**What it says.**
- **A fixed mixture interpolates; it doesn't escape the trade.** Against EXP2, the gain per HP lost on the bots is about the same for every model tried:
  - EXP1 alone (12.10a): +452 for −278, about 1.6 to 1;
  - A: +138 for −85, about 1.6 to 1;
  - B: +246 for −134, about 1.8 to 1.
  A prior over opponents chooses where to sit on that line. It does not move the line. The diversified exploiter mix (B) is slightly better per HP than EXP1 alone, and better than A, despite giving the exploiters the same total share (half the particles).
- **The cost falls on ERHEA_PI.** It loses 138 (A) and 170 (B), while Thunder2021 loses only 30 and 97. ERHEA_PI is the bot that already punishes misreads, and the exploiter particles make the search expect attacks that never come.
- **Against itself the mix is roughly even.** Head to head, it is −35 and −14 against the self model, so imagining exploiters costs little against an opponent like us.
- **The gap to the ceiling is large.** An exact model gets −241 against EXP2. B gets −729, about a third of the way there.
- **What would beat the trade.** The search needs to put the exploiter particles on only when the opponent is an exploiter. That means inferring the opponent within the match, which is the rule's next step.

### 12.10e-diag: the online posterior points the right way but too weakly; EXP2 plays mostly like the self model, and line (c) closes (reviewer, VM, 2026-11-03)

**Setup.** The pick (s39d-gen2-d14-s77@299892736) with the shipped search and arm B's members (self:2, EXP1:1, s40a2:1), in 12.10d's posterior mode `log`.
- **Decisions are the fixed mix's.** Log mode only measures the posterior; it does not use it.
- **Cells.** 20 games each, seed 8:
  - against EXP2, lockstep;
  - against the pick + search, lockstep;
  - against ERHEA_PI and Thunder2021, input-synced.
- **Measure.** The exploiter mass is the EXP1 + s40a2 posterior weight after the match's last round.
- **Deviation, set before launch.** The arm is P1 in all lockstep games, because only the `--weights` side is recorded.
- **Results.** `eval/research/12.10e-diag/summary.txt`.

| Opponent | Exploiter mass, mean (se) | Max | Events per game |
|---|---|---|---|
| EXP2 | **0.172** (0.062) | 0.796 | 90 |
| Pick + search | 0.000 | 0.000 | 305 |
| ERHEA_PI | 0.008 (0.008) | 0.153 | 235 |
| Thunder2021 | 0.000 | 0.000 | 162 |

There were no skips in any cell.

**Rule: does not open.** EXP2's mass exceeds the others by +0.164 to +0.172, below the pre-registered +0.25. **Line (c) closes, and 12.11 (option b, a defender) is next.**

**What it says.**
- **The signal points the right way.** Against the bots and against ourselves, the posterior puts almost everything on self, so a posterior in use mode would hardly touch the bot results that the fixed mixes paid −85 to −134 for. Against EXP2 it gives the attackers 0.17 on average, and up to 0.80 in single matches.
- **It is too weak to buy much against EXP2.** Measured by what it actually starts, EXP2 looks more like our own agent than like EXP1 or s40a2, even though it was warm-started from EXP1. Its edge lies in where it moves, not in which moves it makes. Scoring which moves start cannot see that. The exact EXP2 model recovers +731 (12.10a) because it predicts what EXP2 does in each situation, not because it predicts EXP2's move choices on average.
- **The search hardly sees EXP2 act.** It logs only 90 action starts a game against EXP2, against 160–305 against the others. EXP2 finishes games fast, and much of its play is chained or not under control.
- **What would be needed instead.** The members are the limit, not the inference: none of them plays like EXP2 where it matters. A search could only gain here with a member that plays like EXP2. Holding out EXP2 rules that out, and without its weights so would BlackMamba. That is the case for the defender line: change the policy, not the opponent model.

### 12.11 and the Stage 13 audit: the defender's control passes, and against BlackMamba it is our best result yet, M −74 (ship + search −284); EXP2 did not predict it (reviewer, rented boxes and VM, 2026-11-03/04)

**Training.** Both arms continue the pick (s39d-gen2-d14-s77@299892736) for 100M on its own recipe: delay 14, grow pool, PFSP p 2, ent 0.0003, seed 101. One box (`sweeps/s41.json`), about 1M SPS, collected, CPU/GPU agreement 1.0000.
- **The pool.** The trainer takes 8 frozen opponents, in counts of 1, 2, 4 or 8. Both arms drop s39d's two s3-obsv3 members and add the pick.
- **The one difference.** Slot 8 is EXP2 in s41a and the old s3-obsv3-d8-s75 in s41c (the control). These are launch amendments, made before any run; see the ticket.

**Screen.** With the shipped search (3,4,16, honest 4, lead 1), against the pick + search rerun in the same batch (ref). One box (59012168, 2×EPYC 7713), all cells in one batch, `eval/research/12.11/summary.txt`.
- **A first box stopped at zero Vast credit before any result was read.** After the top-up its restart was refused, so the whole screen reran from zero with the same drivers and seeds.

| Screen | ref (pick + search) | s41a (pool + EXP2) | s41c (control) | Bar |
|---|---|---|---|---|
| 1. vs EXP2, pooled M (wins of 400) | −975 (0) | −845 (5) → **+130 [+101, +158]** | −805 (2) → **+170 [+147, +193]** | ≥ +150, LB > 0 |
| 2. ERHEA_PI / Thunder2021 | +152 / +449 | +306 / +553 → +129 | +294 / +532 → +113 | ≥ −50, each ≥ −100 |
| 3. Head to head vs ref, pooled M | | +58 [+41, +76] | +21 [+4, +39] | ≥ 0 |
| 4. Plain panel v4, mean / bot8 vs the pick | | −39 / −4 | −42 / −14 | ≥ −50 / ≥ −100 |

**Rule: s41a fails screen 1; s41c passes all four.** EXP2's own effect, s41a − s41c, is −40 [−74, −7] against EXP2, +16 on the bots and +37 head to head. **Training against EXP2 did not help against EXP2.** The gain is the continuation.

**12.12's development cell** (context only; 12.12 does not open): the pick plain against ship + search, lockstep, seed 12. **M +524 [+497, +551], 365/400.** Without search, the pick beats the shipped config head to head.

**Stage 13 audit** (the new stage's one BlackMamba measurement, pre-registered with a prediction before the games; `eval/research/12.11/audit.sh`, `audit.py`, output `audit.txt`). s41c-ctl-d14-s101@99614720 with the shipped search, 30 games, seed 1, the 12.7 harness on the VM. The manifest confirms the weights sha, the search settings and delay 14; the BlackMamba jar sha is the 12.7 audit's.

| BlackMamba, 30 games | M | HP lost / game | HP dealt / game | Positive-HP games | Round-majority wins | Rounds won–lost |
|---|---|---|---|---|---|---|
| **s41c + search (this audit)** | **−74 [−194, +47]** | 933 | 860 | **11/30** | **13/30 [0.274, 0.608]** | 38–52 |
| ship + search (9.4c) | −284 | 1,040 | 756 | 4/30 | 8/30 | |
| pick + search (12.7) | −651 | 1,163 | 513 | 0/30 | 0/30 | 12–78 |

**By the audit rule, the win rate is inconclusive** (the interval includes 0.50). On M it is +210 above the recorded ship + search, and +577 above the pick it was continued from.

**What it says.**
- **This is the closest we have come to BlackMamba.** s41c + search wins 13 of 30 matches and is ahead on HP in 11, against 8 and 4 for the shipped config. Its HP interval reaches +47.
- **EXP2 stopped tracking BlackMamba.** The proxy predicted about −490 (s41c + search is still −204 below ship + search against EXP2), and BlackMamba gave −74. The two agreed on the pick (−377 against −367); they disagree here by about 400. EXP2 is an exploiter of one frozen checkpoint, and what it punishes did not move much with 100M more training. What BlackMamba punished did.
- **BlackMamba is sensitive to the checkpoint, not only to the recipe.** The pick and s41c share the recipe, the delay and most of the pool, and differ by 100M steps. Against BlackMamba they differ by about 577 HP, against the panel by 40. One 30-game audit per stage can't separate a better policy from a lucky draw between checkpoints. Only another stage's audit of an independent seed can.
- **Training against an exploiter is not how this was won.** With EXP2 in the pool, the defender was worse against EXP2 than without it.

**Status.** s41c + search is better than the shipped ship + search on everything we have measured: BlackMamba −74 against −284; this batch's bots, which are above the pick + search (itself +160 over ship + search on the bots in 12.7); head to head above the pick + search, which beat ship + search 319/400 in 12.7. **It is a ship candidate, and the decision is Henry's.**

**Ship decision (Henry, 2026-11-04): s41c-ctl-d14-s101@99614720 with the shipped search is the new agent of record.** Next: 13.1, an independent-seed replication with a pre-fixed seed audited in Stage 14.

### 13.1 and the Stage 14 audit: the recipe does not replicate s41c's BlackMamba result; a fresh seed gets −428 (reviewer, rented box and VM, 2026-11-04)

**Training.** `sweeps/s42.json` ran s41c's overrides exactly on seeds 102–104, one box, all three collected, CPU/GPU agreement 1.0000. Plain panel v4 against the pick (seat 0 / seat 1):

| Arm | Mean | Held-out | bot8 |
|---|---|---|---|
| s41c (ship, seed 101) | −40 / −43 | −55 / −59 | −15 / −13 |
| **s42a (seed 102, audited)** | −15 / −16 | −20 / −22 | −3 / −1 |
| s42b (seed 103) | −38 / −40 | −55 / −57 | −1 / −4 |
| s42c (seed 104) | −58 / −60 | −83 / −84 | −12 / −12 |

On the panel, the four seeds of the recipe are alike, within about 45 of each other.

**Stage 14 audit.** s42a was fixed before training, and its panel is inside the fallback bound. s42a-cont-d14-s102@99614720 (sha fa2ccb55…) with the shipped search, 30 games, seed 1, the 12.7 harness, the same BlackMamba jar (`eval/research/13.1/audit.txt`).

| BlackMamba, 30 games | M | HP lost / game | HP dealt / game | Positive-HP | Round-majority wins | Rounds won–lost |
|---|---|---|---|---|---|---|
| **s42a + search (this audit)** | **−428 [−522, −335]** | 1,140 | 712 | 3/30 | 3/30 [0.035, 0.256] | 18–72 |
| s41c + search (ship, Stage 13) | −74 [−194, +47] | 933 | 860 | 11/30 | 13/30 | 38–52 |
| old ship + search (9.4c) | −284 | 1,040 | 756 | 4/30 | 8/30 | |
| pick + search (12.7) | −651 | 1,163 | 513 | 0/30 | 0/30 | 12–78 |

**Rule: checkpoint luck** (M ≤ −284). The recipe does not reliably give s41c's BlackMamba result.

**What it says.**
- **Against BlackMamba, checkpoints of one recipe spread over about 580 HP.** We have −651 (pick), −74 (s41c) and −428 (s42a); on the panel the same three sit within 40. Nothing we measure in development predicts where in that range a checkpoint falls, and EXP2 didn't either.
- **s41c itself is not shown to be lucky, only unrepeated.** Its −74 is one 30-game sample of a fixed policy, with an interval of [−194, +47]. Two things could each explain part of the gap to s42a's −428: s41c may be a genuinely good checkpoint, or its 30 games may have run high. Only more games of s41c can separate them. The audit rule allows one look per stage, so that needs a new stage and Henry's say.
- **For the post:** 100M steps of the same training, from the same start, can move an agent's result against one opponent by hundreds of HP while every other measure stays flat. A single look at the boss per stage protects against picking on luck, but it also means one good look can't be trusted on its own.

**Status.** The ship stays s41c + search (13.1 does not re-pick).

### 13.2 and the Stage 15 audit: the ship's result holds on 100 new games, M −114 (reviewer, rented box with Henry's BlackMamba exception, 2026-11-04)

**Setup.** The ship s41c-ctl-d14-s101@99614720 with the shipped search, 100 games, seed 2 (new games), pre-registered with its rule before any game. The 12.7 harness (ours on cores 0–1, the JVM on 2–3), `eval/research/13.2/audit.sh` and `audit.py`.
- **The VM run was stopped at 79/100** by Claude Code's memory reaper while the session was idle. Those games are unread and kept in `vm-reaped-unread/`; they are not the record.
- **Henry granted a one-off exception** to the no-BlackMamba-on-boxes rule. The audit ran on box 59065977, an EPYC 9474F, the same Zen 4 generation as the VM's EPYC 9354P. An old-Xeon offer was destroyed unused, because the search runs to a real-time budget.
- **Checks.** The manifest confirms the weights sha (c13cbd37…), the BlackMamba jar sha (99cbf45b…, the same as every audit), search 3,4,16 / honest 4 / lead 1, and delay 14.
- **Cleanup.** BlackMamba's files were deleted and the box destroyed after collection.

| BlackMamba | n | M [95%] | HP lost / dealt per game | Positive-HP | Round-majority wins | Rounds won–lost |
|---|---|---|---|---|---|---|
| **s41c + search, seed 2 (this audit)** | 100 | **−114 [−186, −41]** | 954 / 840 | 34/100 | **37/100 [0.282, 0.468]** | 125–175 |
| s41c + search, seed 1 (Stage 13) | 30 | −74 [−194, +47] | 933 / 860 | 11/30 | 13/30 | 38–52 |
| *Context: the two pooled* | 130 | −104 [−167, −42] | | 45/130 | 50/130 [0.305, 0.470] | |
| s42a + search (same recipe, Stage 14) | 30 | −428 | 1,140 / 712 | 3/30 | 3/30 | 18–72 |
| old ship + search (9.4c) | 30 | −284 | 1,040 / 756 | 4/30 | 8/30 | |

**Rule: the ship's result holds** (M ≥ −184). By the audit rule a loss on win rate is supported, since the upper bound is below 0.50. So BlackMamba still beats the ship, winning about 63% of matches.

**What it says.**
- **s41c is a genuinely good checkpoint against BlackMamba, not a lucky 30 games.** On 100 new games it repeats its first sample within noise (−114 against −74). It is about +170 above the old ship + search, with 37% match wins against 27%.
- **The checkpoint is good; the recipe is not reliably good.** s42a, the same recipe on a new seed, got −428 (13.1). Whatever s41c has against BlackMamba, its training doesn't reliably produce it, and our development measures don't see it.
- **Host caveat.** The old ship's −284 was measured on the VM and this audit on a box. The box is the same CPU generation, and BlackMamba is time-limited, so a slower host would weaken it, not us. The comparison is not same-batch.
- **For the post:** the closest we have come is losing about 63% of matches to BlackMamba by about 110 HP a game, with a checkpoint we can't yet reproduce on purpose.

### 14.0b matched block: no development measure ranks the audited checkpoints in BlackMamba's order, and seed-to-seed spread is about 100 HP (reviewer, rented box, 2026-11-05)

**Setup.** Frozen in ARCHITECTURE_IMPLEMENTATION 14.0b before any game:
- **Checkpoints:** the four audited checkpoints, s41c, old ship s23, s42a and the pick, plus s42b and s42c for variance. All play with the shipped search `3,4,16 / honest 4 / lead 1 / T 2`.
- **Opponents:** EXP1, EXP2, s40a2 and s32, plain, lockstep, 100 games per seat, seed 14. ERHEA_PI and Thunder2021, 100 games each, seed 15.
- **Batch:** one host and one batch, 60 cells on 2 physical cores each. Vast instance 59177780 (2×128-core AMD engineering sample, cgroup ≈246 CPUs, 0 throttled periods). It ran 1 h 20 min for about $2.40, and the box was destroyed afterwards. No BlackMamba files were uploaded.
- **Scoring:** `tools/research14_transfer.py --score` → `eval/research/14.0b/matched-report.md` and `matched-diagnostic.json`. All 60 cells exited 0 and every cell passed the scorer's contract, hash and seat checks. Logs are in `eval/research/14.0b/matched/`.

BlackMamba's order (the audits): s41c −114 [−186, −41] (n=100) > old ship −284 (n=30) > s42a −428 [−522, −335] (n=30) > pick −651 (n=30).

**M by checkpoint (mean summed-round HP margin, ±95%), and Kendall tau-b of the four audited checkpoints against BlackMamba's order:**

| Opponent | Seat | s41c | old ship | s42a | pick | s42b | s42c | tau (M) | tau (wins) | seed SD |
|---|---|---|---|---|---|---|---|---|---|---|
| EXP1 | 0 | −279±54 | −1072±28 | −219±36 | −164±59 | −186±41 | −429±40 | −0.67 | −0.33 | 108 |
| EXP1 | 1 | −276±46 | −1078±32 | −249±39 | −166±64 | −216±45 | −371±45 | −0.67 | −0.33 | 67 |
| EXP2 | 0 | −818±31 | −624±67 | −509±34 | −968±26 | −545±54 | −950±43 | 0.00 | +0.18 | 214 |
| EXP2 | 1 | −837±36 | −651±69 | −413±36 | −984±21 | −604±44 | −961±37 | 0.00 | +0.33 | 244 |
| s40a2 | 0 | −552±36 | −474±72 | −215±41 | −715±32 | −370±37 | −541±41 | 0.00 | +0.18 | 160 |
| s40a2 | 1 | −582±32 | −591±66 | −210±36 | −744±31 | −381±38 | −527±44 | +0.33 | −0.18 | 167 |
| s32 | 0 | +768±41 | +386±60 | +764±38 | +680±46 | +699±39 | +731±48 | +0.33 | −0.24 | 32 |
| s32 | 1 | +749±41 | +396±50 | +746±35 | +750±36 | +699±36 | +774±41 | −0.33 | −0.55 | 31 |
| ERHEA_PI | 0 | +384±37 | +60±52 | +424±49 | +211±50 | +108±65 | +8±47 | 0.00 | 0.00 | 205 |
| Thunder2021 | 0 | +532±28 | +150±35 | +572±26 | +451±29 | +410±35 | +532±39 | 0.00 | +0.18 | 70 |

"Seed SD" is the SD of M across s41c and s42a–c: four continuations of the pick on four training seeds, with the same recipe and budget (label `context_continuation`; not a paired-effect SD).

| Pooled M (mean of rows) | s41c | old ship | s42a | pick | s42b | s42c | seed SD | game-noise SE |
|---|---|---|---|---|---|---|---|---|
| All 10 rows | −91 | −350 | **+69** | −165 | −39 | −173 | 102 | 7 |
| Learned families (8) | −228 | −464 | **−38** | −289 | −113 | −284 | 111 | 7 |
| Exploiters EXP1/EXP2/s40a2 (6) | −557 | −748 | **−302** | −623 | −384 | −630 | 151 | 8 |
| Bots (2) | +458 | +105 | **+498** | +331 | +259 | +270 | 124 | 15 |

**What it says.**
- **No development measure transfers.** Across 10 opponent-seat rows and two metrics, the best tau is +0.33 (one discordant pair in six), and EXP1 gives −0.67. Four checkpoints can't validate a proxy, but this many reversals is evidence against one.
- **The decisive pair is s41c against s42a, and development gets it backwards.** BlackMamba puts s41c 314 HP above s42a. That gap is beyond noise: −114 [−186, −41] on 100 games against −428 [−522, −335] on 30. In development s42a is level or ahead on every row: +250–370 against EXP2 and s40a2, about level against EXP1, s32 and Thunder2021, and +40 against ERHEA_PI. Pooled, s42a is +160 above s41c. Whatever makes s41c better against BlackMamba, none of these opponents rewards it.
- **The exploiters measure distance from the policy they were trained against.** EXP1 and s32 were trained against the old ship, which scores worst on both, by 400–800 HP. EXP2 and s40a2 were trained against the pick, which scores worst on both. Neither is a general strength measure. This is the 12.10 lesson again, now on matched games.
- **Same recipe, different seed: about 100 HP of real spread.** The four continuations differ by an SD of 102 HP pooled, and by 31–244 HP on single rows. The game-level SE inside a cell is about 7 HP, so this is genuine checkpoint-to-checkpoint variation, not noise. It is consistent with BlackMamba's −114 against −428 for s41c and s42a.

**Seed-count decision (reviewer, signed 2026-11-05).**
- **Five training seeds per arm, not three.** At n=5 the Student-t factor is 2.78 (4.30 at n=3).
- **A 50 HP recipe effect cannot be resolved at any affordable seed count.** With a per-seed SD of about 100 HP, a candidate-minus-control difference over independent seeds has an SD of about 145 HP. At n=5 the 95% half-width is about ±180 HP; resolving ±50 HP would need about 60 seeds per arm. A shared starting checkpoint may correlate the arms and shrink this, but that is not measured yet. The first five-seed comparison will measure the paired SD, and the bar is re-set from that measurement before any promotion claim.
- **Promotion is per checkpoint, not per recipe.** A recipe claim at n=5 needs a pooled effect of at least about 180 HP until the paired SD is measured. A checkpoint can still be promoted on its own many-game measurement, as s41c was, but only as that checkpoint, never as evidence that its recipe works.
- This decision is the reviewer's text. `phase1.json` keeps `reviewer_signed: false` by its validator's design, because the builder never claims a signature.

**What it changes for line 14.** The transfer diagnostic gives no development proxy for BlackMamba, so 14.2b, 14.3c and later screens must not treat these families as one. The behavioural comparison of s41c against s42a and the pick (14.1a) is now the most direct lead, because it is the only planned measurement that looks at how s41c plays rather than how it scores against our opponents. Known defect: `matched-report.md` prints "tau tau_b" in place of the value. The values above come from `matched-diagnostic.json`; the runner fixes the rendering.

## Line 18 · Phase 1: the v2 recipe from scratch (18.2d, reviewer, 2026-11-24)

Nine runs of 500M steps from scratch on the 18.3c starter pool (25% live self-play, 50% own-snapshot PFSP, 25% C bots 154–159), three seeds each:
- **V2Ctrl:** cc cadence, obs v9, resmlp 512×4, privileged critic and aux head, with the legal isControl input.
- **V2Blind:** the same with isControl forced to 0.
- **V1Clean:** the legacy repeat-cadence MinGRU recipe on the same pool.

The V2 recipe needed `ent_coef` 0.02 and `replay_ratio` 1.0. At the pre-registered 0.0003 / 2.0 the policy's entropy collapsed by 50–75M steps. An isolation screen found that the cc cadence drives the collapse: MinGRU at cc collapsed too, while removing the critic or lowering the learning rate did not help (`ARCHITECTURE_IMPLEMENTATION.md`, 18.2d).

- **Simulator, plain, 400 games an arm.**
  - The v2 arms beat s41c plain by +364 to +819 HP and EXP1 by +312 to +827.
  - V1Clean loses to both: −108 to −567 against s41c, −233 to −1084 against EXP1. So the gain is the recipe, not the pool.
  - C bots 154–159 are beaten by about +1,150 to +1,350 by every arm and do not discriminate.
  - The searched-ship cells cannot be played against a cc arm.
- **isControl in the simulator:** paired Ctrl − Blind is −80 [−494, +335], not significant.
- **Real time, 100 games a cell, late share 0.0%.**
  - The best V2Ctrl, s57c, plays plain: Thunder2021 +694 (win 1.00), ERHEA_PI +770 (win 1.00). That is about +240 and +350 above ship + search (16.12: +453, +418).
  - The best V2Blind, s57f: Thunder2021 −321 (win 0.15), ERHEA_PI +348.
- **Verdict: GO, with s57c.** This is the first candidate since 2026-11-04 to pass the real-time bot cells, and it plays without search.
- **Open: isControl.** In the simulator it does not matter. In real time against Thunder2021 it separated the pair by about 1,000 HP, on one seed pair. Henry set it to 1 for Phase 2 on that real-time evidence. Not yet measured: BlackMamba, the 8-bot Tier B scorecard, and exploitability.

## Line 18 · Phase 2: four PSRO generations (18.4b, reviewer, 2026-11-26)

Sim only, plain, 200 games a seat; recipe as 18.4a with `use_live_control` 1, six BC clones, no warm start. Full tables in `ARCHITECTURE_IMPLEMENTATION.md` (18.4b reviewer run) and `eval/research/18.4/g<G>-*-score.json`.
- **Exploitability (3 probes vs main G−1, mean HP):** s57c +924 → Gen 1 **+527** → Gen 2 +870 → Gen 3 +688. Every generation's 4 exploiters qualified.
- **Head to head vs the Gen 1 main:** Gen 2 −275/−124, Gen 3 −233/−283, Gen 4 −160/−174 (both seeds each). 0 of 6 later seeds beat it.
- **Gen 1 main `s58g1m-main-s58150@1499873280`:** s57c +505, s41c plain +956, EXP1 +1008, C bots +1040..+1274, clones +1119..+1238; entropy 3.18, guard share 0.19.
- **Why:** the frozen pick is the mean margin over ~13 non-bot league members, mostly beaten by +1,000; a regression against the one strong member barely moves it. Mains train from scratch each generation.
- **8-bot real-time check (18.0a scorer, 2026-11-26): CONFIRMED.** 800/800 wins, 0.0 late; M +1002 (RHEA_PI) to +1130 (JayBot_GM); Thunder2021 +1035, ERHEA_PI +1062.
- **BlackMamba Audit #1 (2026-11-27, pre-registered c9bd13e0): BEATS BLACKMAMBA and AHEAD OF SHIP.** Input synced, n 400: M **+409 [+384, +434]**, 362 wins (0.905). Real time, n 400: M **+387 [+361, +413]**, 352 wins (0.880), 0.0 late. Against the ship's 16.7 numbers: +507 [+460, +554] and +565 [+506, +624]. Plain policy, no search. `eval/research/18.4/bm/score.json`.
- **Seat 2 (18.4e, 2026-11-27, fresh seeds): both pass.** 8-bot real time CONFIRMED, 800/800, 0.0 late, M +1013 (RHEA_PI) to +1116. BlackMamba: input synced M **+353 [+326, +379]**, 346/400 wins; real time **+354 [+330, +378]**, 349/400, 0.0 late; BEATS BLACKMAMBA and AHEAD OF SHIP in both. `eval/research/18.4/rt-p2/score.json`, `bm/score-p2.json`.

