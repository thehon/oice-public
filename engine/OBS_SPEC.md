# FICE observation specification v9

version: 9

Version 9 (Task 18.2a) is a separate 752-float row: entries 0–263 are observation v3 and the delay-complete block
follows at 264–751 (see the last section). v2 to v8 are unchanged.

Version 8 (Task 16.10a) is a separate 280-float row: entries 0–263 are observation v3 and a 16-float
opponent-reading block follows at 264–279 (see the last section). It has no key or macro history and no
legality tail.

Version 7 (Task 16.1c) is a separate 572-float row: entries 0–515 are observation v4 and the
56-float hold block of v6 follows at 516–571, with no projected-present tail (see the last
section). The rest of this document describes the 784-float vector of v6 and the prefixes it
holds. This document freezes the 784-float observation vector. Entries 0–727 are
observation v5, unchanged; version 6 (Task 16.1b) appends entries 728–783,
see the last section. A v5 checkpoint (obs_spec 5, obs_size 728) still loads and
reads its prefix. Everything below this paragraph describes the 728-float v5
prefix.

This document freezes the 728-float observation vector. Entries 0–515 are
observation v4, unchanged: 0–209 are the v2 layout, 210–263 are the v3
append, and 264–515 are the v4 append. Version 5 appends entries 516–727.
A checkpoint is only valid for the spec version it was trained on. A v4
checkpoint (obs_spec 4, obs_size 516), a v3 checkpoint (obs_spec 3,
obs_size 264) and a v2 checkpoint (obs_spec 2, obs_size 210) still load,
and each reads its prefix of this vector. The trainer's row width is
`env.obs_spec` at run time (Task 8.6b): 3 writes 264 floats and 4 writes
516. Buffers are sized for 728. Absent, the row is 3. Spec 5 is the
engine vector; the trainer does not write it until that row is wired.
`FICE_OBS_SPEC_VERSION` / `fice_obs_spec_version()` (`engine/fice.h`,
`engine/fice_obs.c`) is the code's own copy of this line, added in F6 so
`fice_policy_load`'s mandatory sidecar check (D7) has something to compare
against besides this document.

The bridge record consumed by the production decoder is [WIRE.md](WIRE.md).

**F7 Task 5: `FICE_DELAY` (14, the engine-faithful default and
`fice_delayed_view`'s own fixed lookback) and `FICE_DELAY_MAX` (20, the
delay-ring's capacity) are now separate constants in `engine/fice.h`.**
`FICE_DELAY` used to do both jobs, so a configured `delay` above 14 silently
wrapped into ring slots the ring at that smaller capacity had never actually
retained (`env_measure.c` used to clamp it back down to 14 without saying
so) instead of either working or failing loudly -- needed for the delay
ablation's 20-frame point (`PHASE6.md` Task 8 / `PHASE7.md` Task 11). This
changes nothing about entries 0–209: it is purely how many past frames the
*engine* retains before a policy ever sees one. Version 3 appends entries
210–263; the delay constants are still not part of the vector.

## Sources

Game entries are built exclusively from the delayed `FiceFrame` (or its
field-for-field `FiceProtoView` equivalent). During an empty delayed frame,
entries 0–212 are zero except entry 209, `global.empty`, which is one.
Entries 213–263 are the controller context, which is not in the frame: they
describe the agent's most recently emitted input and are written even when
the frame is empty. A caller that passes no context (the thin wrappers)
leaves them zero.

The sampler's action mask is still a separate tensor, calculated from this
same delayed frame so the bridge can reproduce the training-time interface.
Version 4 also copies that state legality into entries 474–515. Empty delayed
frames use the documented grounded, zero-energy mask from
`fice_action_mask_empty`. GAS and the decision-frame restriction are not
copied into the vector.

HP and energy normalization use fixed constants, `400` and `300`, independent
of `FiceConfig.max_hp`. Changing either scale requires a specification version
bump and invalidates checkpoints trained against the prior version.

All x coordinates are hitbox-centre relative to the ego fighter, then
multiplied by ego `front` (`+1` when true, `-1` when false). Thus forward is
positive x for either seat. Y is relative to ego centre. Position scales are
960 and 640; speed scales are 30; all values are clamped to `[-10, 10]`.

## Layout

Each fighter block has 88 entries. `fighter[0]` is ego and `fighter[1]` is the
opponent. The fighter `front` entry is its forward direction expressed in ego
coordinates: ego is therefore `+1`; an opponent facing ego is `-1`.

| Entries within fighter block | Count | Fields |
| --- | ---: | --- |
| 0–1 | 2 | hp / 400; energy / 300 |
| 2–3 | 2 | hitbox centre x, y relative to ego |
| 4–7 | 4 | hitbox left, right, top, bottom relative to ego |
| 8–9 | 2 | speed x, y |
| 10–13 | 4 | state one-hot: stand, crouch, air, down |
| 14–69 | 56 | engine action one-hot in `FiceAction` enum order |
| 70 | 1 | remaining action frames / 60 |
| 71 | 1 | forward direction (`+1` or `-1`) |
| 72–74 | 3 | control, hit-confirm, hit-count / 8 |
| 75 | 1 | attack active |
| 76–79 | 4 | attack hitbox left, right, top, bottom relative to ego |
| 80–84 | 5 | attack type one-hot: none, high, middle, low, throw |
| 85–86 | 2 | attack current frame / 60; attack active frames / 60 |
| 87 | 1 | attack hit damage / 50 |

Entries 0–87 are the ego fighter; 88–175 are the opponent with the same
layout. Entries 176–205 hold three projectile slots for ego then three for the
opponent, five entries per slot: active, centre x, centre y, speed x, speed y.
Entries 206–209 are global: opponent centre dx, opponent centre dy, remaining
round clock `(round_frames - frame) / 3600`, and the empty flag.

`FiceProtoView` contains only the fields represented above. Its attack and
projectile hit areas are world-space current hitboxes, matching pyftg's
delayed `CharacterData` fields. The controller context is a separate
argument (`FiceCtrl`). It is not a field of the proto view or of the
version-1 wire record.

## Version 3 append (entries 210–263)

| Entries | Count | Definition |
| --- | ---: | --- |
| 210 | 1 | distance from ego centre to the wall in its facing direction, divided by 960 |
| 211 | 1 | distance from ego centre to the wall behind it, divided by 960 |
| 212 | 1 | distance from ego hitbox bottom to the stage floor, `(640 - bottom) / 640` |
| 213 | 1 | controller context valid: 0 before the first emitted input of a round, otherwise 1 |
| 214 | 1 | phase of the last emitted key in its macro, divided by `max(action_repeat - 1, 1)` |
| 215–256 | 42 | one-hot last issued macro in `fice_issuable` order; all zero when context is invalid |
| 257–263 | 7 | last emitted key bits in A, B, C, U, D, L, R order |

Facing right, entry 210 is `(960 - ego_center_x) / 960` and entry 211 is
`ego_center_x / 960`. Facing left, those two swap. All three distances go
through the same clamp as every other entry.

The context passed into an observation is the most recently **emitted**
game input. On a decision frame the observation still contains the preceding
context. The newly sampled macro first appears in the observation produced
after its first key is emitted. That keeps the action being chosen out of
the vector that chooses it. A round reset clears the context.

## Version 4 append (entries 264–515)

The tail is the agent's own pending inputs, plus the legality of the
delayed fighter. It is not in the wire record. With delay 8 and action
repeat 4, twelve keys is three macros. The history is right-aligned: the
newest key is entries 341–347 and the newest macro is entries 432–473.
Slots that have not been emitted this round are zero. A real neutral key
is also seven zeros; padding is not one-hot of macro 0, so an all-zero
macro block means "not yet issued".

The legality mask is `fice_action_mask` of the delayed fighter, or
`fice_action_mask_empty` when that frame is empty. It does not include
the GAS curriculum or the decision-frame mask. Those stay on the separate
action-mask tensor. A frame observation reads the character's super cost
from the loaded motion. A proto or wire observation takes that cost as an
argument. The thin wrappers, which do not know the character, pass 150
(ZEN, GARNET and NEZ).

| Entries | Count | Definition |
| --- | ---: | --- |
| 264–347 | 84 | last 12 emitted key bytes, each as the seven bits in entries 257–263, oldest first |
| 348–473 | 126 | last 3 issued macros, each a 42-wide one-hot in `fice_issuable` order, oldest first |
| 474–515 | 42 | legality mask, 1 if that issuable index is legal |

## Version 5 append (entries 516–727)

The tail is a projection of the delayed frame, not a second observation
of the live game. `fice_obs_project` starts from that frame (`at`) and
steps a scratch game `delay` times.

Own keys are the `delay` keys the caller passes in `own_keys`, oldest
first. `own_hist` is that seat's command history at `at`, length at most
`FICE_INPUT_LIMIT`. Opponent keys are neutral on every catch-up step,
and `opp_hist` is NULL, so the other column is key 0: a command the
opponent had already started at `at` is dropped. The opponent's
in-progress action still plays out, because the state machine continues
it. There is no belief sample. The projection reads only `at`, that
history, and `own_keys`.

`delay / 16` is a floating division, so delay 8 is 0.5 and delay 14 is
0.875. Valid is 1 only when `at` is present and non-empty and every
catch-up step returns `FICE_RUNNING`. A NULL `at`, an empty `at`, or a
round end inside the catch-up sets valid to 0 and zeros entries
516–725. The delay entry is still written.

`fice_obs_from_proto_pending`, `fice_obs_from_wire_pending` and
`fice_obs_from_frame_pending` write entries 0–515 and leave 516–727
zero. They have no game and no keys, so they cannot project.

| Entries | Count | Definition |
| --- | ---: | --- |
| 516–725 | 210 | v2 block (what entries 0–209 are) of the projected frame, self seat first |
| 726 | 1 | valid: 1 when the catch-up ran, otherwise 0 and entries 516–725 are zero |
| 727 | 1 | catch-up length, `delay / 16` |

## Version 6 append (entries 728–783)

Task 16.1b. Observation v6 is v5 plus 56 floats for the four hold actions
(indices 42–45 of the 46-wide action head). `fice_obs_from_*_pending` still write 0–515;
the projection fills 516–727; `fice_obs_fill_v6` (engine) fills 728–783 and is
called by the env and the bridge. A policy that was trained on an earlier spec reads
its prefix, so v3, v4 and v5 checkpoints are unaffected.

| Entries | Count | Definition |
| --- | ---: | --- |
| 728–763 | 36 | the command table's compressed lever list `c[0..3]`: four 9-way one-hots (lever 1–9, newest entry first); lever 5 means the entry is absent |
| 764–767 | 4 | the age in frames of each entry, over 30 (0 for an absent entry) |
| 768–779 | 12 | the macro history's one-hot extended to the four holds: three slots (oldest first) of four bits |
| 780–783 | 4 | the holds' legality in the delayed state: hold back in both states, the other three on the ground |

The lever list is computed from the agent's own applied keys over the last 30
frames (`FICE_INPUT_LIMIT`), with the same compression `fice_command_table`
applies (neutral frames are skipped, so a lever that matches a command's pattern within
30 frames can fire it), using the delayed view's facing. The holds' legality bits show
the state's legality, not a seat's mask: a net without the holds ignores them.

## Version 7 (572 floats: v4 plus the hold block)

Task 16.1c (Henry's choice, 2026-11-15). v6 carries the projected-present tail (516–727), which
search cannot read. v7 keeps v4 (entries 0–515, the same values as v3's 0–263, the pending keys and
macros, and the legality mask) and appends the same 56-float block as v6 at **516–571**:

| Entries | Count | Definition |
| --- | ---: | --- |
| 516–551 | 36 | the lever list `c[0..3]`: four 9-way one-hots, newest first; lever 5 is absent |
| 552–555 | 4 | the age of each entry, over 30 |
| 556–567 | 12 | the macro history's one-hot extended to the four holds, three slots |
| 568–571 | 4 | the holds' legality in the delayed state |

`fice_obs_fill_v7` (engine) writes it; the env, the bridge (`fice_obs_fill_v7_wire`) and the search's
shadow all build it from the agent's own applied keys and its macro history. v2, v3 and v4 policies read a
prefix of a v7 row, so a v7 row serves a v3, v4 or v7 policy; a v5 or v6 policy needs the other layout
(the two rows share no row, and a game between them is refused). A v3 or v4 checkpoint becomes v7 by
`tools/pad_obs.py` (zero columns for the new inputs); v5 and v6 do not (their 516–727 are the projection).
The belief's blind row for the opponent has no history: an empty lever list and no macro history.

## Version 8 (280 floats: v3 plus the opponent-reading block)

Task 16.10a (Henry's go, 2026-11-18). v8 keeps v3 (entries 0–263, unchanged) and appends **16 floats at
264–279** that say how our own committed attacks have gone this game. It is not v4 plus anything: there is no
key history, macro history or legality tail, so a v8 row serves a v2 or v3 policy by prefix, and a v4–v7 policy
cannot read it (a game between them is refused). `tools/pad_obs.py` pads v2 and v3 checkpoints to v8 with zero
columns; v4–v7 do not pad to it.

| Entries | Count | Definition |
| --- | ---: | --- |
| 264–268 | 5 | STAND_D_DB_BB: `min(n, 8) / 8`, then the shares interrupted, landed, blocked, whiffed |
| 269–273 | 5 | STAND_F_D_DFB, the same five |
| 274–278 | 5 | the pokes CROUCH_A and STAND_B (one class), the same five |
| 279 | 1 | a start of ours is in flight on the delayed frame |

The block is running state (`FiceRead`, one per seat), updated **once per delayed frame, in order, from that
frame and nothing fresher**: our action, the opponent's action and the opponent's HP.
- A *start* is the first frame our action is in the class (CROUCH_A to STAND_B stays one start).
- The outcome is decided on the first frame our action is no longer in the class, first match:
  1. **interrupted**: that frame's action is STAND_RECOV, CROUCH_RECOV, AIR_RECOV or THROW_SUFFER;
  2. **blocked**: since the start the opponent entered a GUARD_RECOV;
  3. **landed**: the opponent's HP is lower than at the start;
  4. **whiffed**: otherwise.
- A start in flight when the round ends (an empty delayed frame, or a lower frame number) is blocked or landed if
  those flags are set, and dropped otherwise. A skipped frame number (real time only) drops the start in flight and
  adds to the tracker's `gaps` count.
- Per class, `n` counts the starts and each share is a running mean over them: the newest start has weight
  `max(1 / n, 0.2)` (an exact mean for the first four, then a window of about five). The four shares sum to 1 once
  `n > 0`; before any start everything is 0.
- Game-scoped: reset at the start of a game (the env's episode reset, the bridge's `initialize`, a new search
  object or `fice_search_set_episode`), never at a round boundary.

Everyone builds it from the same function: the trainer env and `env_eval` (per observation, from the delayed view),
the bridge (`fice_read_update_wire` per received frame, `fice_read_fill` at the decision), and the search shadow
(per `fice_search_observe`, both seats). Rollout particles are copies of the shadow `Env`, so they start with the
shadow's state and update it from simulated frames with the env's own code. The opponent model and the belief are
nets of the same spec as the live net; each reads its own seat's block (the belief's row has no pending inputs, as
in v7). `read_block_off` (env ini key, trainer) writes zeros for the block and nothing else changes.

## Version 9 (752 floats: v3 plus the delay-complete block)

Task 18.2a. Entries 0–263 are exactly v3. Everything after is the agent's own recent past, the delayed scene a little
further back, and two flags. It fits the 784-float buffer, so nothing is reallocated. A v2 or v3 policy reads a prefix
of the row. Versions 4–8 are not prefixes of it. Search on v9 is refused (18.5b).

| Entries | Count | Definition |
| --- | ---: | --- |
| 0–263 | 264 | the v3 block, unchanged (delayed frame, walls and floor, the controller block of the last emitted key) |
| 264–403 | 140 | the last **20** keys the seat sent, 7 bits each (A, B, C, U, D, L, R), oldest first, right-aligned, zero before the round's first key |
| 404–613 | 210 | the last **5** macros the seat issued, one-hot over the 42 issuable actions (`fice_issuable` order), oldest first, right-aligned, an all-zero slot where none was issued |
| 614–653 | 40 | the command table's compressed lever list over the last 30 keys: four 9-way one-hots and four ages over 30 (the v6 and v7 code, `fice_obs_fill_block`) |
| 654–749 | 96 | three **delayed snapshots**, 32 floats each, of the delayed frames numbered `t-4`, `t-8`, `t-12` (t is the current delayed frame), oldest first; a snapshot that is absent (the frame was empty, or is before the round) is all zero |
| 750 | 1 | live control: 1 if the sidecar/ini `use_live_control` is on and the live fighter's `control` is true, else 0. **Always 0 when `use_live_control` is 0.** |
| 751 | 1 | `max(0, cc_len - cc_pos) / 3`: the keys still queued for this seat. 0 on every decision frame, 2/3 on the second frame of a 3-key motion, 1/3 on the third. 0 for a repeat seat |

**Snapshot (32 floats), from the seat's side, mirrored by its facing:** ego (13): `hp/400`, `energy/300`, forward wall
`/960`, backward wall `/960`, `(640 - bottom)/640`, `speed_x/30` (mirrored), `speed_y/30`, state 4-hot, `control`,
`hit_confirm`; opponent (17): `rel_cx/960` and `rel_cy/640` (the v2 definitions), `speed_x/30` (mirrored),
`speed_y/30`, `hp/400`, `energy/300`, state 4-hot, `control`, `remaining_frame/60`, `has_attack`, attack type 4-hot
(1 high, 2 mid, 3 low, 4 throw; zero without an attack); global (2): `|dx|/960` and `valid` (1 on every stored snapshot).

**Timing and scope.** The snapshots come from a per-seat, round-scoped tracker (`FiceSnap`, a 13-frame ring keyed by
the delayed frame number). Each observation feeds it the delayed view first (an empty view is skipped; a number seen
again overwrites its slot), then reads the three older frames by number, so a frame the agent never saw reads as absent
and no caller has to count calls. Reset it at every round start: the env at `fice_env_reset_round_control`, the bridge
in `_reset_controller`. The keys are the keys **emitted** (the env's `keys9`, the bridge's `_proj_keys`), dropped with the
controller, so the last call of a round still sees its whole history; the lever list reads the same keys. The macro list
is the macros issued, five deep, also dropped with the controller. Entry 750 is the one value read from the live state
(`game.s`, the isControl Java hands `get_information`; it is not delayed, `AIInterface.java:50-56`). Nothing else in
the row reads the live state or any ring frame newer than the delay.

Everyone builds it from `fice_obs_fill_v9`: the trainer env and `env_eval` (`fice_env_fill_v9`, from the delayed view's
proto) and the bridge (`fice_obs_fill_v9_wire`, from the wire record). `tools/test_obs_v9.py` checks the rows are
bit-identical on every frame of a 3-round cc match, with `use_live_control` on and off, and rebuilds the key, macro,
queue and snapshot blocks from the step log independently.

### Privileged state and the auxiliary target (training only, never part of an actor row)

`fice_obs_priv(g, seat, out[213])` writes the exact **undelayed** v2 block of `g->s` (210 floats) plus the forward wall,
backward wall and floor (3 floats): the live frame at observation time, before the next action is applied. The trainer
points `Env.priv_obs[seat]` at a buffer to receive it after every step (NULL is off).

`fice_obs_aux_target(g, seat, out[32])`, from the same live state, seat's side: opponent `rel_cx/960`, `rel_cy/640`,
`speed_x/30` (mirrored), `speed_y/30` (4); opponent state 4-hot (4); `remaining_frame/60` (1); `has_attack` (1); attack
type 5-hot (5, zero without an attack); opponent action class 8-hot (8: 0 idle or move, 1 guard, 2 poke, 3 jump
attack, 4 STAND_D_DB_BB, 5 STAND_F_D_DFB, 6 fireball or super, 7 recovery or down; the table is `aux_action_class` in
`fice_obs.c`); ego forward wall `/960` (1); ego `control`, `hit_confirm` (2); ego state 4-hot (4); `(ego hp - opp hp)/400`
(1); `valid` (1). All values are clamped to [-10, 10].
