# FICE wire format v1

`FICE_WIRE_VERSION` is 1. This document freezes the padding-free record passed
from the Python bridge to `libfice.so`. All integer fields are signed 32-bit
little-endian values and every flag is one byte containing exactly `0` or `1`.
A record is 439 bytes. The decoder rejects every other length and malformed
flag, state, or action value without asserting.

| Offset | Bytes | Layout |
| ---: | ---: | --- |
| 0 | 1 | `empty_flag` |
| 1 | 4 | `current_frame_number` |
| 5 | 4 | `round_frames` |
| 9 | 215 | fighter 0 |
| 224 | 215 | fighter 1 |

Each fighter is `<12i 4B 10i (B 10i) (B 10i) (B 10i)>`:

1. `hp`, `energy`, `left`, `right`, `top`, `bottom`, `speed_x`, `speed_y`,
   `remaining_frame`, `hit_count`, `state`, `action`
2. `front`, `control`, `hit_confirm`, `has_attack`
3. attack: `hit_area.left`, `.right`, `.top`, `.bottom`, `speed_x`,
   `speed_y`, `active`, `current_frame`, `hit_damage`, `attack_type`
4. Three projectile slots, each `present` followed by the same attack block.

The two fighter blocks are still present and must be zero-filled when
`empty_flag` is one. An absent attack uses pyftg's `current_frame = -1`; its
other fields may be zero. `has_attack` and projectile `present` mean the
pyftg `empty_flag` is false, rather than that a hitbox happens to be nonzero.

`fice_obs_from_wire` delegates to `fice_obs_from_proto` with an invalid
controller context, so entries 213–263 are zero. `fice_obs_from_wire_ctrl`
takes that context as a `FiceCtrl` beside the record; the record itself is
unchanged. Mask callers use this same decoder. `fice_mask_from_wire_cost` requires the character's super cost
because character identity is intentionally not in wire v1; callers get that
cost from `fice_super_cost`, which reads it from the character's own
Motion.csv row rather than a second, hand-kept table. Empty records use
`fice_action_mask_empty`: no-op and every ground action except the super are
legal. `tools/obs_golden.py` exercises this production path through
`engine/build/obs_dump`.
