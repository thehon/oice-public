#!/usr/bin/env python3
"""Shared helpers for interpreting engine/build/obs_dump's output.

Used by both obs_golden.py (F2 fixtures vs. the wire decoder) and
bridge_golden.py (a fresh live bridge match vs. the wire decoder).
"""


def field_name(i):
    if i < 176:
        seat, i = divmod(i, 88)
        names = ("hp", "energy", "centre.x", "centre.y", "hitbox.left", "hitbox.right", "hitbox.top", "hitbox.bottom", "speed.x", "speed.y")
        if i < 10: return f"fighter[{seat}].{names[i]}"
        if i < 14: return f"fighter[{seat}].state[{i - 10}]"
        if i < 70: return f"fighter[{seat}].action[{i - 14}]"
        names = ("remaining_frame", "front", "control", "hit_confirm", "hit_count", "attack.active", "attack.left", "attack.right", "attack.top", "attack.bottom", "attack.type[0]", "attack.type[1]", "attack.type[2]", "attack.type[3]", "attack.type[4]", "attack.current_frame", "attack.active_frames", "attack.hit_damage")
        return f"fighter[{seat}].{names[i - 70]}"
    if i < 206:
        slot, field = divmod(i - 176, 5)
        return f"projectile[{slot // 3}][{slot % 3}].{('active', 'x', 'y', 'speed_x', 'speed_y')[field]}"
    if i < 210:
        return ("global.opponent_dx", "global.opponent_dy", "global.round_remaining", "global.empty")[i - 206]
    if i == 210: return "ego.forward_wall"
    if i == 211: return "ego.back_wall"
    if i == 212: return "ego.floor"
    if i == 213: return "ctrl.valid"
    if i == 214: return "ctrl.phase"
    if i < 257: return f"ctrl.macro[{i - 215}]"
    if i < 264: return f"ctrl.key.{'ABCUDLR'[i - 257]}"
    if i < 348:
        slot, bit = divmod(i - 264, 7)
        return f"hist.key[{slot}].{'ABCUDLR'[bit]}"
    if i < 474:
        slot, macro = divmod(i - 348, 42)
        return f"hist.macro[{slot}][{macro}]"
    if i < 516: return f"legal[{i - 474}]"
    if i < 726: return "proj." + field_name(i - 516)
    if i == 726: return "proj.valid"
    if i == 727: return "proj.delay"
    return f"obs[{i}]"


def pending_vector(keys, macros):
    """Entries 264-473. Right-aligned. A missing macro is all zeros, not neutral."""
    out = [0.0] * (84 + 126)
    keys = list(keys)[-12:]
    macros = list(macros)[-3:]
    key_base = (12 - len(keys)) * 7
    for i, key in enumerate(keys):
        for bit_index, bit in enumerate((1, 2, 4, 8, 16, 32, 64)):
            out[key_base + i * 7 + bit_index] = 1.0 if key & bit else 0.0
    macro_base = 84 + (3 - len(macros)) * 42
    for i, action in enumerate(macros):
        if 0 <= action < 42:
            out[macro_base + i * 42 + action] = 1.0
    return out


def controller_vector(valid, action, key, phase, action_repeat):
    """Entries 213-263. The same arithmetic as put_ctrl in fice_obs.c."""
    out = [0.0] * 51
    if not valid:
        return out
    out[0] = 1.0
    denom = action_repeat - 1
    if denom < 1:
        denom = 1
    out[1] = phase / denom
    if 0 <= action < 42:
        out[2 + action] = 1.0
    for bit_index, bit in enumerate((1, 2, 4, 8, 16, 32, 64)):
        out[44 + bit_index] = 1.0 if key & bit else 0.0
    return out


def parse_dump(output, width=None):
    answer = {}
    for line in output.splitlines():
        columns = line.split()
        n = len(columns) - 2
        if width is None:
            if n not in (264, 516, 728):
                raise RuntimeError("invalid obs_dump output")
        elif n != width:
            raise RuntimeError(f"invalid obs_dump output: {n} floats, expected {width}")
        answer[(int(columns[0]), int(columns[1]))] = tuple(float.fromhex(v) for v in columns[2:])
    return answer
