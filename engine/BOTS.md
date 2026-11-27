# FICE bot ladder v4

version: 4

Version 4 (F7 Task 21, 2026-09-25) remeasures only `entropy_in_range`,
`mean_distance` and `time_cornered`, both seats, after those three counters
moved from sprite origin to the hit-box centre. `eval/baseline.json`'s `W`/`M`
and `W_by_seat`/`M_by_seat` were not re-measured and not edited. The win-rate
tables below stay the version 3 measurement.

A version bump in this file requires `eval/baseline.json`'s `bots_md` to move
with it (F7 Task 22). `tools/gate.py`'s self-test compares the two and names
both numbers when they differ. The next re-measurement has to update both, or
the gate will refuse every new ladder report.

Frozen like `OBS_SPEC.md`/`WIRE.md`: ids are committed, live in `engine/fice.h`'s
`FiceBotId`, and are never renumbered — add new rungs at the end only. Every
bot reads only the delayed `FiceFrame`, respects the action mask, and acts on
`action_repeat` boundaries, exactly like a policy (F4/F5 D2). Implementations
are in `engine/fice_bot.c`; `engine/tests/test_bots.c` asserts every bot
returns only legal indices and is a deterministic function of its threaded
`unsigned int *rng`, for all four characters, for 10,000 decisions each.

| id | name | one line |
| ---: | --- | --- |
| 0 | `FICE_BOT_IDLE` | never presses anything |
| 1 | `FICE_BOT_RANDOM` | uniform over the legal mask |
| 2 | `FICE_BOT_ATTACK` | closes distance, throws the cheapest legal attack |
| 3 | `FICE_BOT_BLOCK` | guards in the state it is in; never attacks |
| 4 | `FICE_BOT_SPACING` | holds a preferred range, pokes when the opponent enters |
| 5 | `FICE_BOT_FIREBALL` | projectile on cooldown, walks back otherwise |
| 6 | `FICE_BOT_PUNISH` | guards; strikes only when the opponent has no control |
| 7 | `FICE_BOT_ZONE` | holds `[FICE_RANGE_CLOSE, FICE_RANGE_FAR]`, strikes in range |
| 8 | `FICE_BOT_STRIKE` | rung 6, highest-damage legal strike instead of lowest-index |
| 9 | `FICE_BOT_ZONE_HARD` | rung 7, highest-damage legal strike instead of lowest-index |
| 10–57 | `FICE_BOT_PRESS_POKE_00`–`_47` | poke/confirm: opener → frozen follow-up |
| 58–73 | `FICE_BOT_PRESS_JUMP_00`–`_15` | jump-in, air attack, landing poke |
| 74–81 | `FICE_BOT_PRESS_WHIFF_00`–`_07` | hold range, whiff punish |
| 82–89 | `FICE_BOT_PRESS_THROW_00`–`_07` | guard/throw pressure |
| 90–137 | `FICE_BOT_PRESS_FPOKE_00`–`_47` | v2 poke/confirm on the projected present |
| 138–153 | `FICE_BOT_PRESS_FJUMP_00`–`_15` | v2 jump-in on the projected present |
| 154 | `FICE_BOT_CC_GUARD_PUNISH` | crouch-guards what is coming, strikes the opening, fireball at range |
| 155 | `FICE_BOT_CC_POKE_CONFIRM` | patient pokes, cancels into `STAND_F_D_DFB` when the poke connected |
| 156 | `FICE_BOT_CC_JUMPER` | jump-in from far, air attack, special on a confirmed landing |
| 157 | `FICE_BOT_CC_ZONER` | fireballs from mid range, backs off when pressed, anti-airs the jump |
| 158 | `FICE_BOT_CC_RUSHDOWN` | dash-in pressure, dash-back special, throws, wake-up pressure |
| 159 | `FICE_BOT_CC_SUPER_TRAP` | sweeps and pokes, the super on a wake-up or an opening at energy 150 |

Three named constants, defined once in `engine/fice.h`:

* `FICE_RANGE_CLOSE = 250` — roughly the reach of ZEN's `STAND_A`/`STAND_FA`
  attack hit area (Motion.csv's `attack.hitAreaRight` is 245-270 for those
  rows): at this centre distance a bot can throw a basic attack rather than
  needing to close in further.
* `FICE_RANGE_FAR = 350` (F6 Task 2) — the outer edge of the band rung 7
  holds, from the same row-reading: ZEN's `STAND_FB` (the longest-reaching
  grounded normal that is not a dedicated projectile) has
  `attack.hitAreaRight` 350.
* `FICE_CORNER_MARGIN = 100` — how near a stage edge (of `FICE_STAGE_W = 960`)
  counts as "cornered", for the `time_cornered` behavioural metric (F5 Task 3).

## Specifications

`dx` is the opponent's horizontal centre minus ours, signed; `|dx|` is the
distance. "Legal" means `mask[index]` is set.

**0 · `FICE_BOT_IDLE`** — always index 0 (`NEUTRAL`). The floor: a policy that
cannot beat this is broken, not weak.

**1 · `FICE_BOT_RANDOM`** — uniform over set mask entries, from the threaded
rng. The same distribution `RandomPolicy` uses in the bridge, deliberately, so
the two sides of F5 Task 5 share a reference.

**2 · `FICE_BOT_ATTACK`** — if `|dx| > FICE_RANGE_CLOSE`, walk toward the
opponent (`FORWARD_WALK`). Otherwise issue the lowest-index legal attack
(`THROW_A` whenever grounded, since nothing gates it on energy). Never guards,
never jumps.

**3 · `FICE_BOT_BLOCK`** — `AIR_GUARD` when airborne, `CROUCH_GUARD` when the
opponent's current attack is `LOW` (`attack_type == 3`), `STAND_GUARD`
otherwise; index 0 if none is legal. Never attacks.

**4 · `FICE_BOT_SPACING`** — walk forward when `|dx| > FICE_RANGE_CLOSE`,
back-step when the opponent is guarding, otherwise poke with the lowest-index
legal attack.

**5 · `FICE_BOT_FIREBALL`** — issue `STAND_D_DF_FA` whenever legal and no
projectile of ours is in flight; otherwise guard if `|dx| <= FICE_RANGE_CLOSE`,
else back away (`BACK_STEP`). Meant to be run with a projectile character
(`NEZ`); every other rung is character-agnostic.

**6 · `FICE_BOT_PUNISH`** (F6 Task 2) — `AIR_GUARD` when airborne. Otherwise,
if `|dx| <= FICE_RANGE_CLOSE` and the opponent has no `control` (the standard
fighting-game recovery window: it has committed to an action and cannot act
until it finishes), strike with `lowest_legal_strike` — the lowest-index
legal issuable action from `STAND_A` onward, i.e. `lowest_legal_attack` with
both throws excluded. Otherwise guard: `CROUCH_GUARD` if the opponent's
current attack is `LOW`, else `STAND_GUARD`.

**7 · `FICE_BOT_ZONE`** (F6 Task 2) — the spacing bot PHASE5.md's Appendix A
actually described, under its own id because rung 4 is frozen (F5 review
S4). `FORWARD_WALK` when `|dx| > FICE_RANGE_FAR`, `BACK_STEP` when
`|dx| < FICE_RANGE_CLOSE`. Inside that band: `lowest_legal_strike` if the
opponent has no `control`, `BACK_STEP` if the opponent is guarding,
`lowest_legal_strike` otherwise. Never throws.

**8 · `FICE_BOT_STRIKE`** (F7 Task 1) — rung 6's logic, `best_legal_strike` in
place of `lowest_legal_strike`: the highest-`attack_hit_damage` legal issuable
action (throws included), lowest index breaking ties.

**9 · `FICE_BOT_ZONE_HARD`** (F7 Task 1) — rung 7's logic, same substitution.

Every fallback is "index 0 if the intended action is not legal" — never a
second choice, matching `FICE_BOT_BLOCK`'s own stated rule.

## Pressure family (tal-pressure-v1)

Task 10.6a–c. Ids 10–89 are one frozen parameter combination each; the
manifests are the source of truth:

* `engine/pressure/tal-pressure-v1/train.json` — 60 combinations;
* `engine/pressure/tal-pressure-v1/validation.json` — 20 combinations
  (12 poke, 4 jump, 2 whiff, 2 throw), reserved by the lowest
  `sha256("tal-pressure-v1:" + style + ":" + canonical_json(params))`.

`tools/pressure.py` is the generator and reader; it refuses overlap, unknown
parameters and out-of-range values. The C table in `engine/fice_bot.c` is in
the same `combinations()` order. Pressure ids require a per-seat
`FiceBotState`; ids 0–9 ignore it and keep their old RNG consumption exactly.
The state is zeroed at round and episode reset and holds only the bot's own
recent issued actions and decision timers.

| style | parameters |
|---|---|
| poke | `opener` ∈ {STAND_B, CROUCH_A, CROUCH_B}, `follow` ∈ {STAND_F_D_DFB, STAND_D_DB_BB}, `range` ∈ {0.75, 1.0} × the opener's calibrated max contact, `p_wait` ∈ {0, .25}, `p_guard` ∈ {0, .5} |
| jump | `jump_range` = the calibrated take-off band (full, or central half) for the chosen `air`/`air_delay`, `air` ∈ {AIR_B, AIR_DB}, `air_delay` ∈ {1,2}, `p_back` ∈ {0,.3}; landing poke is CROUCH_A → STAND_F_D_DFB |
| whiff | `hold_range` ∈ {1.0, 1.25} × the punish's calibrated max contact, `margin` ∈ {8,14}, `punish` ∈ {STAND_FB, STAND_F_D_DFB}; punish only when centre distance ≤ that max |
| throw | `guard_decisions` ∈ {2,4}, `throw_window` ∈ {0.75,1.0} × THROW_A's calibrated max contact, `throw_prob` ∈ {.3,.6}; guard streak capped at 8 decisions |

The follow-up offset is not a manifest dimension. **Reviewer measurement
(2026-10-24, engine-level, opener keys at decision 0 and follow keys at
decision d):** `STAND_B` cancels into `STAND_F_D_DFB` at d = 4 or 5 and starts
blind after its own recovery from d = 6; `CROUCH_A` cancels at d = 3 and is
blind from d = 4; `CROUCH_B` never cancels (one-frame window). The runner's
first offsets (6/4/5) were each one decision late, so every follow-up was a
blind start. The code now uses 4 for `STAND_B` and none for `CROUCH_A`/`CROUCH_B`.
`CROUCH_A`'s 12-frame cancel is inside the 14-frame delay, so the delayed
view cannot separate a dropped opener from a live one; its measured blind
rate against BLOCK was far above 5%, and 10.6e makes it inert. A `STAND_B`
follow-up is skipped when the delayed view shows the opener was not pressed,
and a new attack is not issued while the bot's own last attack is still
running.

**The cancel is a contact confirm, not a hit confirm.** The engine sets
`hit_confirm` on a guarded hit as well, so a blocked opener still cancels.

**10.6e calibration.** `tools/pressure.py calibrate` runs
`engine/tests/pressure_calibrate.c` engine-direct and writes
`engine/pressure/calibration.json`. Every distance is measured as a hit-box
centre distance against a standing, non-guarding ZEN, in 5-pixel steps from
0 to 400. The calibrated grid is `tal-pressure-v2`; ids 10–89 keep their
numbers and the four cardinalities. v1's manifests remain on disk with
`status: superseded`.

`AIR_B`'s fast startup opens while the jump is still at its rising apex and
does not reach a standing body. The calibration records its measured
`effective_delay` (nominal 1/2 plus five decisions) with the band, and the C
jump timer uses that effective release. `CROUCH_B` remains inert: its
one-frame cancel window never accepts a follow-up macro. `CROUCH_A`'s
follow-up is inert too (`pressure_follow_delay` returns 0): its offset-3
cancel is inside the 14-frame delay, and the gated version still started
blind against BLOCK. Only the 16 `STAND_B` poke ids have a follow-up. The C table is the v2 calibrated table (`tools/pressure.py`
`combinations(2)` order).

Pressure bots read only `fice_delayed_view` and the mask; they never touch a
live opponent controller. `fice_bot_act_state` is the dispatch entry;
`fice_bot_act` returns `NEUTRAL` for a pressure id without state rather than
starting a blind action.

## Forecast family (tal-pressure-v3, task 10.7a)

Ids 90–153 are the v2 poke and jump combinations, unchanged in parameter and
order, reading the projected present frame for distance, attack and guard
decisions. `fice_project_present` is the single catch-up implementation;
`fice_obs_project` calls it, so the obs-v5 projection and the bot cannot
drift. The forecast uses only `fice_delayed_view`, the bot's own 30+delay
emitted-key ring, and a neutral opponent (all opponent catch-up keys are 0).
The ring is four keys per decision from `fice_action_keys(action,
front_in_view)` and is zeroed at round and episode reset.

Manifests are `engine/pressure/tal-pressure-v3/{train,validation}.json`
(48 train, 16 validation; 12/4 reservation, prefix `tal-pressure-v3:`).
Follow-up logic is the v2 rule (`STAND_B` only; `CROUCH_A`/`CROUCH_B` inert).
The audit runs every v3 id; a forecast opener must contact at least its v2
counterpart's RANDOM rate.

## Measured ordering (F7 Task 2) — all ten rungs, both seats

This is the third re-measurement of this table in two phases (F6
prfeedback.md M5 was the second), for the third reason, which is exactly the
lesson this file keeps re-learning: *re-measure after every change that
touches the bot RNG or the ladder's scoring, not just once at introduction.*
This pass folds in two F7 changes: `--seat {0,1}` (Task 0, so every number
below is measured from both physical sides, not left-seat only) and
`hp_diff_sum` (Task 2, the whole episode's margin, every round summed --
`hp_diff_final` keeps the old final-round-only number so it stays
comparable to every historical table above). `make eval --bots all --seat
{0,1}` (498 episodes/rung/seat, seeds 1/2/3, `ZEN` vs `ZEN`, `RandomPolicy`
as the policy under test); every number carries its 95% interval (D4).

**`attacks_landed_per_round` in this table is the opponent's count at seat 1.**
It was measured before F7 Task 20, while the counter was hardcoded to game
index 0: at seat 0 it is random's own count, at seat 1 it is the *bot's*.
Task 20 indexes that counter by the policy's seat. These cells were not
re-measured; the annotations say whose count each one is:

| bot | seat | win rate | loss rate | margin (episode) | margin (final round) | `attacks_landed_per_round` |
| --- | :-: | ---: | ---: | ---: | ---: | --- |
| 0 `IDLE` | 0 | 1.000 [0.992, 1.000] | 0.000 [0.000, 0.008] | +1250.4 [1242.3, 1258.5] | +417.7 [413.2, 422.1] | 15.5 (random's) |
| 0 `IDLE` | 1 | 1.000 [0.992, 1.000] | 0.000 [0.000, 0.008] | +1251.0 [1242.9, 1259.0] | +415.9 [411.0, 420.8] | 0.0 (`IDLE`'s) |
| 1 `RANDOM` (mirror) | 0 | 0.494 [0.450, 0.538] | 0.506 [0.462, 0.550] | -4.4 [-28.8, 20.1] | -6.7 [-21.1, 7.8] | 10.2 (random's) |
| 1 `RANDOM` (mirror) | 1 | 0.468 [0.424, 0.512] | 0.530 [0.486, 0.574] | -31.5 [-55.9, -7.0] | -8.2 [-22.2, 5.8] | 10.1 (`RANDOM`'s) |
| 2 `ATTACK` | 0 | 1.000 [0.992, 1.000] | 0.000 [0.000, 0.008] | +1051.0 [1044.3, 1057.7] | +347.9 [344.1, 351.8] | 14.6 (random's) |
| 2 `ATTACK` | 1 | 1.000 [0.992, 1.000] | 0.000 [0.000, 0.008] | +1042.1 [1035.3, 1049.0] | +346.6 [342.6, 350.6] | 12.0 (`ATTACK`'s) |
| 3 `BLOCK` | 0 | 1.000 [0.992, 1.000] | 0.000 [0.000, 0.008] | +794.3 [779.6, 808.9] | +268.0 [259.6, 276.4] | 10.2 (random's) |
| 3 `BLOCK` | 1 | 1.000 [0.992, 1.000] | 0.000 [0.000, 0.008] | +788.2 [772.2, 804.2] | +267.9 [258.8, 277.1] | 0.0 (`BLOCK`'s) |
| 4 `SPACING` | 0 | 1.000 [0.992, 1.000] | 0.000 [0.000, 0.008] | +1047.8 [1041.4, 1054.2] | +353.0 [349.3, 356.6] | 14.5 (random's) |
| 4 `SPACING` | 1 | 1.000 [0.992, 1.000] | 0.000 [0.000, 0.008] | +1041.3 [1034.6, 1047.9] | +349.5 [345.8, 353.1] | 11.5 (`SPACING`'s) |
| 5 `FIREBALL` | 0 | 0.986 [0.971, 0.993] | 0.012 [0.006, 0.026] | +553.7 [538.6, 568.8] | +194.1 [184.4, 203.7] | 7.1 (random's) |
| 5 `FIREBALL` | 1 | 0.976 [0.958, 0.986] | 0.022 [0.012, 0.039] | +531.7 [515.7, 547.7] | +178.5 [169.0, 187.9] | 0.0 (`FIREBALL`'s) |
| 5 `FIREBALL` vs `NEZ`, seat 0 (n=300) | 0 | 0.980 [0.957, 0.991] | 0.017 [0.007, 0.038] | -- | +148.2 [137.9, 158.9] | -- |
| 6 `PUNISH` | 0 | 0.994 [0.982, 0.998] | 0.006 [0.002, 0.018] | +679.5 [664.4, 694.5] | +226.4 [218.2, 234.5] | 11.5 (random's) |
| 6 `PUNISH` | 1 | 0.992 [0.980, 0.997] | 0.008 [0.003, 0.020] | +673.4 [658.8, 688.0] | +224.5 [216.3, 232.8] | 18.5 (`PUNISH`'s) |
| 7 `ZONE` | 0 | 1.000 [0.992, 1.000] | 0.000 [0.000, 0.008] | +1001.4 [988.3, 1014.6] | +337.7 [330.0, 345.5] | 11.9 (random's) |
| 7 `ZONE` | 1 | 1.000 [0.992, 1.000] | 0.000 [0.000, 0.008] | +968.0 [954.3, 981.8] | +323.0 [315.1, 330.9] | 0.2 (`ZONE`'s) |
| 8 `STRIKE` | 0 | 0.177 [0.146, 0.213] | 0.821 [0.785, 0.852] | -449.1 [-473.3, -424.9] | -153.5 [-167.7, -139.4] | 5.4 (random's) |
| 8 `STRIKE` | 1 | 0.221 [0.187, 0.259] | 0.775 [0.736, 0.810] | -432.6 [-456.0, -409.1] | -140.8 [-154.8, -126.8] | 6.4 (`STRIKE`'s) |
| 9 `ZONE_HARD` | 0 | 0.926 [0.899, 0.946] | 0.074 [0.054, 0.101] | +545.2 [526.7, 563.7] | +176.7 [166.1, 187.2] | 10.9 (random's) |
| 9 `ZONE_HARD` | 1 | 0.966 [0.946, 0.979] | 0.032 [0.020, 0.052] | +638.7 [620.7, 656.8] | +213.3 [202.5, 224.1] | 0.6 (`ZONE_HARD`'s) |

The rung 1 mirror is within 0.01 of 0.5 in both seats, on both the win rate
and (loosely, given its width) the margin -- `make eval-smoke`'s
`check_mirror`/`check_seat_symmetry` assert exactly this every run. Pooled
across both seats (996 episodes/rung) those rows are `eval/baseline.json`'s
`W(n)`/`M(n)`. Schema 2 also stores each seat, and `tools/gate.py` compares
a candidate to that seat's own block; the qualifying set is still computed
from the pooled margin. Rungs 5, 6, 8 and 9 join rung 1 as the rungs whose
margin has real room below the ladder's own ceiling (Appendix A' clause 2);
every other rung is saturated at or near it.

**Rungs 8 and 9 flip the sign of who is winning, relative to rungs 2-7's
identically-structured predecessors**, and it holds in both seats: rung 8
(`best_legal_strike`, `lowest_legal_strike` in rung 6) is the first rung on
this entire ladder that beats uniform random, 78-82% of the time depending
on seat. Rung 9 does not (93-97% random win rate) -- see its own writeup
below, unchanged by this re-measurement. `attacks_into_block`,
`entropy_in_range`, `fireballs_per_round` and `time_cornered` had the same
index-0 bias and are omitted from this table; they were never committed.
F7 Task 20 fixed the counters. This table was not rewritten. F7 Task 21
remeasured the three positional counters (version 4, below);
`attacks_into_block` and `fireballs_per_round` still are not in a table.

Random beats every fixed-strategy rung except the mirror match in both
seats. Two reasons, both behavioural rather than implementation bugs
(re-verified by running each bot as the policy against `FICE_BOT_IDLE`
directly, where every bot's own attacks land exactly as designed):

* **`FICE_BOT_BLOCK` cannot win on the clock.** A blocked hit still applies
  `guard_damage` (`fice_engine.c`'s `hit_attack`/`is_guard`) — guarding chips
  HP down over time. A bot that never attacks back has no way to answer that
  chip damage, so *any* opponent that lands attacks at all, including a
  uniform-random one, wins the HP race by round timeout. "Wins on the clock"
  was the intended reading; it does not hold once guard chip is accounted for.
* **`FICE_BOT_ATTACK`/`FICE_BOT_SPACING`'s "lowest-index legal attack" is
  always `THROW_A`.** It is legal from frame 1 (nothing but the super gates on
  energy) and is a single, entirely predictable, whiff-prone move at
  `FICE_RANGE_CLOSE`'s distance. A policy trying dozens of different attacks
  simply out-trades a bot that only ever throws.
* **`FICE_BOT_FIREBALL` can retreat itself out of its own range.** "Otherwise
  back away" fires whenever a projectile is already in flight, including
  while far away — against a stationary opponent this walks the bot toward
  its own corner call after call, and the projectile's active window can run
  out before it crosses the resulting distance. It still beats a fully idle
  opponent (see above) but not one that closes back in.

None of this is a reason to change the specifications above — they are
frozen, and re-litigating them defeats the point of a ladder whose rungs mean
the same thing across every future run. It is a reason to read rungs 2-4 as
"no measurable improvement over the floor against an opponent that attacks
at all" rather than "harder than random", and rung 5 as the only
fixed-strategy rung that lands a real, if still losing, dent. Rung 1 (mirror)
is the useful ~50/50 reference point — and, per F5 review M1, is also this
harness's own regression test: its true value is known a priori, so
`make eval-smoke` asserts it every run. A future bot revision that fixes
these (e.g. a smarter attack choice, or not retreating into whiff range)
would need a new id per this file's own freezing rule, not a silent edit to
an existing one.

**Rung 4 (`FICE_BOT_SPACING`) does not actually hold a range** (F5 review
S4). The specification above is `FICE_BOT_ATTACK` plus "back-step if the
opponent is guarding" — there is no lower distance bound that makes it back
off when the opponent gets *too close*, which is the behaviour "spacing"
implies and what PHASE5.md's Appendix A originally asked for ("back-step
when closer"). This file was written to describe the code as implemented
rather than the original intent, which is most of why rungs 2 and 4 measure
identically above: they are, in every case that matters, the same bot.
Fixing this needs a new id (D5); it has not been done, so treat rung 4 as a
near-duplicate of rung 2 until it is.

**Rungs 5, 7 and 9 test sprite origin against hit-box reach** (F7 Task 24,
Finding 6). `fice_bot_fireball`, `fice_bot_zone` and `fice_bot_zone_hard`
set `dx = other->x - me->x` and compare `|dx|` with `FICE_RANGE_CLOSE` (250);
the two zone bots also compare it with `FICE_RANGE_FAR` (350). Those
constants are hit-box reach (`engine/fice.h`: `STAND_A`/`STAND_FA` around
245–270, `STAND_FB` at 350). `x` is the sprite origin. For ZEN the centre
separation is `dx + 120` when the two face each other, `dx - 120` when they
face away, and `dx` when they face the same way, so the band is off by up to
±120px in the units `mean_distance` uses, and the sign follows the facing
pair. Rung 7 does not hold `[FICE_RANGE_CLOSE, FICE_RANGE_FAR]` as a centre
distance. This is not a defect to fix. The rungs are frozen (D5); changing
one needs a new id, as rung 4 already shows. Version stays 4.

## Measured ordering, rungs 6-7 (F6 Task 2)

Per this file's own D5 lesson, no ordering was predicted before measuring.
`make eval --bots 6,7 --policy random` (498 episodes/rung, seeds 1/2/3, `ZEN`
vs `ZEN`):

| bot | random's win rate | random's loss rate | random's mean HP lead |
| --- | ---: | ---: | ---: |
| 6 `PUNISH` | 0.994 [0.982, 0.998] | 0.006 [0.002, 0.018] | +226.4 [218.2, 234.5] |
| 7 `ZONE` | 1.000 [0.992, 1.000] | 0.000 [0.000, 0.008] | +337.7 [330.0, 345.5] |

(Re-verified bit-for-bit as part of the M5 re-measurement above: these two
rows were already measured post-`mix32`, and score0's M2 change from
"last round's HP" to "round wins with an HP tie-break" cannot move a
number here either -- every rung on this whole page is a rout the policy
under test wins or loses in all three rounds, so round wins and the final
round's own HP sign always agree.)

Random beats both, same as every rung except the mirror. Consistent with
this file's existing `THROW_A` diagnosis for rungs 2/4: `lowest_legal_strike`
deliberately excludes both throws (that is the entire point of the id), but
random's uniform draw over all 42 legal indices still includes `THROW_A`
roughly as often as anything else, and `THROW_A` is unguardable. Rung 6
spends most of its time guarding (it only strikes in the opponent's narrow
no-`control` window) and rung 7 spends real time backing off (any tick
inside `FICE_RANGE_CLOSE` or facing a guarding opponent), so both are
guarding or retreating through a large fraction of random's throws with no
way to answer them — the same mechanism that sinks `FICE_BOT_BLOCK`, just
partial instead of total. Neither number says the punish/zone *logic* is
broken: BOTS.md's job is to report what a fixed, mask-legal, deterministic
strategy actually measures at, not to guess what "should" beat noise.

## Measured ordering, rungs 8-9 (F7 Task 1)

This is the headline finding of PHASE7.md: every rung above throws its
*cheapest* legal move (`STAND_A`, 5 damage on ZEN), because `fice_issuable`'s
frozen order is weakest-first and `lowest_legal_strike`/`lowest_legal_attack`
take the first legal one. `best_legal_strike` (Appendix B) picks the
highest-damage legal one instead. Per this file's own D5 lesson, no ordering
was predicted before measuring. `make eval --bots 8,9 --policy random --seat
{0,1}` (498 episodes/rung/seat, seeds 1/2/3, `ZEN` vs `ZEN`; `win`/`loss`/`hp`
below are the *policy's* (random's) own numbers, seat-corrected per F7 Task 0
— `attacks_landed_per_round` is the pre-Task-20 index-0 count, annotated
with whose it actually is, and was not re-measured when Task 20 fixed it):

| bot | seat | random's win rate | random's loss rate | random's mean HP lead | `attacks_landed_per_round` |
| --- | :-: | ---: | ---: | ---: | --- |
| 8 `STRIKE` | 0 | 0.177 [0.146, 0.213] | 0.821 [0.785, 0.852] | -153.5 [-167.7, -139.4] | 5.4 (random's) |
| 8 `STRIKE` | 1 | 0.221 [0.187, 0.259] | 0.775 [0.736, 0.810] | -140.8 [-154.8, -126.8] | 6.4 (`STRIKE`'s) |
| 9 `ZONE_HARD` | 0 | 0.926 [0.899, 0.946] | 0.074 [0.054, 0.101] | +176.7 [166.1, 187.2] | 10.9 (random's) |
| 9 `ZONE_HARD` | 1 | 0.966 [0.946, 0.979] | 0.032 [0.020, 0.052] | +213.3 [202.5, 224.1] | 0.6 (`ZONE_HARD`'s) |

**Rung 8 is the first rung on this entire ladder that beats uniform random —
by a wide margin, in both seats.** `FICE_BOT_STRIKE` is rung 6's exact
punish-window logic; the only change is which move it throws once it decides
to strike. That one substitution turns a rung random beat 99.4% of the time
into one that beats random 78-82% of the time. This is exactly the mechanism
the document's own headline measurement (top of `PHASE7.md`) predicted:
random wins on *volume* of unpredictable damage sources, not on quality, and
a bot that always reaches for a real hit converts its (rarer) punish windows
into far more HP than a bot that always reaches for `STAND_A`.

**Rung 9 does not beat random, despite the same substitution, and this was
worth measuring rather than assuming.** `attacks_landed_per_round` at seat 1
(where the count is `ZONE_HARD`'s own, not random's) is 0.6 — it almost never
lands anything, down from rung 7's already-modest showing. `best_legal_strike`
ranks purely by `attack_hit_damage`, with no regard for `attack.StartUp`,
`attack.Active` or reach, and ZEN's own `Motion.csv` shows why that is a
problem specifically for rung 9's fast, narrow punish window (`!other->control`
inside `[FICE_RANGE_CLOSE, FICE_RANGE_FAR]`, the same window rung 8 converts
well): `STAND_A` has `attack.StartUp = 4`, `attack.hitAreaRight = 245`;
`STAND_F_D_DFB` (40 damage) has `attack.StartUp = 10`,
`attack.hitAreaRight = 260`; `STAND_D_DF_FC` (120 damage, the super) has
`attack.StartUp = 15` and `attack.hitAreaRight = 50` — a near-point-blank,
slow-travelling hit, not a poke. Reaching for either of the two biggest
numbers over `STAND_A` more than doubles the startup and, for the super,
collapses the reach to a fifth of `STAND_A`'s — inside a recovery window that
does not last long enough to land a slow, short move reliably. Per Appendix
B's own anticipated concern, this is the measured result, not a bug to patch
with a startup heuristic: it stays `FICE_BOT_ZONE_HARD`, exactly as specified,
and the finding is that "highest damage" and "usable" are different
questions. Rung 8's punish window (rung 6's, unchanged) apparently tolerates
the substitution where rung 9's (constrained to the same
`[FICE_RANGE_CLOSE, FICE_RANGE_FAR]` band a fast opponent can step out of)
does not — a real, measured difference between the two ids, not noise.

## Positional metrics (F7 Task 21) — version 4

`time_cornered`, `mean_distance` and `entropy_in_range` were counting sprite
origin. For ZEN the right-wall test on that origin cannot fire, and the
left-wall band is wider when the fighter faces left, so a seat-1 reading was
partly the facing. Task 21 measures the hit-box centre instead. This is the
fourth re-measurement of this file and the first that leaves
`eval/baseline.json` alone: those counters feed no reward and no score, and
`check_seat_telemetry` still hashes the pre-change `W`/`M` digits.

`make eval --bots all --seat {0,1}` (498 episodes/rung/seat, seeds 1/2/3,
`ZEN` vs `ZEN`, `RandomPolicy`), 2026-09-25. Every number is the policy's,
from the corrected counters.

| bot | seat | `entropy_in_range` | `mean_distance` | `time_cornered` |
| --- | :-: | ---: | ---: | ---: |
| 0 `IDLE` | 0 | 3.636 [3.633, 3.638] | 237.1 [233.6, 240.6] | 0.268 [0.263, 0.273] |
| 0 `IDLE` | 1 | 3.634 [3.632, 3.637] | 237.8 [234.2, 241.4] | 0.272 [0.267, 0.277] |
| 1 `RANDOM` | 0 | 3.621 [3.619, 3.624] | 256.3 [253.3, 259.2] | 0.270 [0.264, 0.276] |
| 1 `RANDOM` | 1 | 3.627 [3.624, 3.629] | 255.9 [252.8, 259.0] | 0.278 [0.271, 0.284] |
| 2 `ATTACK` | 0 | 3.678 [3.676, 3.680] | 178.7 [177.6, 179.9] | 0.249 [0.243, 0.254] |
| 2 `ATTACK` | 1 | 3.680 [3.678, 3.682] | 178.4 [177.2, 179.6] | 0.247 [0.242, 0.253] |
| 3 `BLOCK` | 0 | 3.628 [3.625, 3.631] | 319.3 [314.8, 323.9] | 0.329 [0.323, 0.334] |
| 3 `BLOCK` | 1 | 3.621 [3.618, 3.623] | 197.7 [193.5, 201.9] | 0.459 [0.452, 0.466] |
| 4 `SPACING` | 0 | 3.678 [3.676, 3.680] | 179.7 [178.5, 180.8] | 0.245 [0.240, 0.251] |
| 4 `SPACING` | 1 | 3.679 [3.677, 3.680] | 177.6 [176.4, 178.7] | 0.249 [0.243, 0.254] |
| 5 `FIREBALL` | 0 | 3.633 [3.630, 3.636] | 388.7 [384.6, 392.8] | 0.241 [0.235, 0.246] |
| 5 `FIREBALL` | 1 | 3.626 [3.623, 3.629] | 349.4 [344.2, 354.5] | 0.276 [0.269, 0.283] |
| 6 `PUNISH` | 0 | 3.633 [3.630, 3.635] | 304.7 [300.5, 308.9] | 0.284 [0.279, 0.290] |
| 6 `PUNISH` | 1 | 3.633 [3.631, 3.636] | 295.9 [291.6, 300.1] | 0.296 [0.290, 0.302] |
| 7 `ZONE` | 0 | 3.643 [3.640, 3.645] | 232.1 [229.7, 234.5] | 0.328 [0.322, 0.334] |
| 7 `ZONE` | 1 | 3.631 [3.629, 3.633] | 177.3 [174.6, 179.9] | 0.419 [0.413, 0.426] |
| 8 `STRIKE` | 0 | 3.588 [3.584, 3.592] | 388.2 [383.9, 392.5] | 0.228 [0.222, 0.233] |
| 8 `STRIKE` | 1 | 3.592 [3.588, 3.596] | 388.6 [384.2, 393.0] | 0.227 [0.221, 0.232] |
| 9 `ZONE_HARD` | 0 | 3.649 [3.647, 3.651] | 256.0 [253.3, 258.6] | 0.320 [0.315, 0.326] |
| 9 `ZONE_HARD` | 1 | 3.636 [3.634, 3.639] | 206.3 [203.1, 209.6] | 0.389 [0.383, 0.396] |

On the mirror (rung 1) the two seats now agree: `time_cornered` 0.270 against
0.278, `mean_distance` 256.3 against 255.9. The facing split in the old
counter is gone. Rungs 3 and 7 still differ by seat in this table (0.329
against 0.459, and 0.328 against 0.419). Those figures are Task 21's
measurement of the hit-box centre.

## Task 18.3a · the cc bots, ids 154 to 159

Six tactical bots written for the CommandCenter (cc) cadence. Ids 0 to 153 are untouched: `engine/tests/test_bots.c` pins a hash
of what every one of them chooses (ZEN against ZEN, 1,500 decisions each) taken before these were added. BOTS.md's `version` stays
4: no rung of the measured ladder (0 to 9) changed, so `eval/baseline.json`'s `bots_md` does not move.

What they share:

* They read the delayed view and their own `FiceBotState`, nothing else, and return only legal issuable indices. The optional
  `fice_obs_project` forecast of the pressure family is not used.
* Every timer is a frame number of the delayed view (`view->frame`), never a decision count. A cc seat decides every 1 to 3 frames
  and a repeat seat every 4, and the same bot plays the same at both. A stateless `fice_bot_act` on these ids returns NEUTRAL, as for
  the pressure ids; `fice_bot_act_state` is the entry point.
* Distances are |dx| of the view's `x`. `CC_THROW` 195, `CC_POKE` 230, `CC_NEAR` 270, `CC_SWEEP` 300, `CC_MID` 380, `CC_FAR` 520
  (Motion.csv's ZEN rows: the normals reach about 245 to 265, `THROW_A` 210, `STAND_F_D_DFB` 260, the sweep and the dash-back special
  320). The pressure family's R94 to R109 are not these units.
* Common core (`cc_reactive`, run first by 155 to 159; 154 has its own): an attack on its way (a live attack object, or the
  opponent's motion before its active frames end) inside `CC_NEAR` is answered with `CROUCH_GUARD`; an opening (the opponent has no
  control) or a confirmed hit of our own inside `CC_SWEEP` is answered with the highest-damage legal attack (rung 8's choice, the
  super included once the bar allows it); a gap over `CC_NEAR` is answered with the fireball when none of ours is in flight (40-frame
  cooldown). The rest of each bot is its neutral game.
* The follow-up: after `STAND_B` the bot cancels into `STAND_F_D_DFB` 16 to 24 frames later if the hit confirmed (the 4-decision
  measurement of reviewer 10.6, in frames). `CROUCH_A` has no timed follow-up: its cancel sits inside the 14-frame view delay.

Neutral games: **154** guards (crouch inside `CC_NEAR`, stand outside), probes with the best strike one decision in eight, switches
to `STAND_GUARD` against a jump; **155** waits in a guard, walks or dashes in only past `CC_FAR`, and pokes (`CROUCH_A`,
`STAND_B`, `CROUCH_B`, `THROW_A`) one decision in six inside `CC_POKE`; **156** jumps (`FOR_JUMP`) past `CC_FAR`, throws one air attack
(`AIR_DB` or `AIR_B`) per jump inside `CC_SWEEP`, converts a confirmed landing into `STAND_F_D_DFB`, pokes one decision in six;
**157** backs off inside 200, throws the fireball from 200 to `CC_FAR`, answers a jump with `STAND_F_D_DFB`, retreats inside 260;
**158** dashes in past 320, then mixes `STAND_D_DB_BB`, `CROUCH_A`, `THROW_A`, `STAND_B`, `CROUCH_B` on half its decisions, and on an
opponent's wake-up takes the best strike two decisions in three; **159** answers a wake-up or an opening at `CC_MID` with
`STAND_D_DF_FC` when the bar has 150, otherwise `CROUCH_FB` sweeps from 230 to `CC_NEAR`, and pokes or guards inside.

Measured (`test_bots`, ZEN against ZEN, seat 0, seeds 100 to 119, sum over a game's rounds of own hp minus the random bot's, mean of
20 games): 154 +525, 155 +494, 156 +538, 157 +570, 158 +492, 159 +443. Over 100 games each is above +429. For scale, rung 8 is about
+540 in the same harness. 154 loses 8% of what an idle fighter loses to a scripted `STAND_B`/`CROUCH_B` spam at point-blank
(the test bar is 30%).

