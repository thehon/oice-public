"""Task 16.7. Per-frame outcomes of our guard decisions, and the 16.0a detector's HP by the opponent's move.

Reads the Java replay JSON of one game (the same `rounds` frames tools/guard_metrics.py reads) and the agent's
decision log (bridge/agent.py --decision-log). Descriptive only; it has no rule.

Events on our fighter (seat 0 is P1) use guard_metrics' definitions:
  blocked : we enter *_GUARD_RECOV, or remaining_frames jumps up while we are in it.
  thrown  : we enter THROW_SUFFER (every HP drop while in it counts to the throw).
  hit     : HP drops while not in *_GUARD_RECOV and not THROW_SUFFER. Split by the attack's type: 1 high (overhead),
            2 middle, 3 low.
  proj_*  : the same events when an opponent projectile explains them.
A decision at frame index i0 = fn + FRAME_LAG is judged on frames i0+1 .. i0+WINDOW of its round (the index into
`rounds[r]`, which is the Java frame number; key_check confirms the alignment on every run).
Outcome of a decision, first match wins: thrown, blocked, hit_low, hit_mid, hit_overhead, proj_blocked, proj_hit
(the first such event in the window); whiff_punished (an opponent attack reached its first active frame in the
window, nothing reached us, and the opponent lost HP in the window); whiff_unpunished (the same without the
opponent losing HP); nothing.
"""

import math
from collections import Counter

from tools import guard_metrics as gm

WINDOW = 30
# A decision row's `fn` is the frame number of the delayed frame the agent saw; our key for that decision is in the
# Java log from frame fn + FRAME_LAG on. Measured on the 16.7 smoke: 89 of 89 guard holds at 16 (the 14-frame
# delay plus 2), 82 at 17, 68 at 14. The agent's own tick is not the frame number in real time, because it
# skips frames it is too late for.
FRAME_LAG = 16
TYPE_NAMES = {1: "hit_overhead", 2: "hit_mid", 3: "hit_low"}
SIDES = gm.SIDES
OUTCOMES = ("blocked", "thrown", "hit_low", "hit_mid", "hit_overhead", "proj_blocked", "proj_hit",
            "whiff_punished", "whiff_unpunished", "nothing")
CLASSES = ("poke", "jump_normal", "special", "super", "throw", "projectile", "other")


def move_class(action):
    """The opponent's move by name: poke (ground normals), jump_normal, special (_D_ motions), super (FC),
    throw."""
    if action in ("THROW_A", "THROW_B", "THROW_HIT", "THROW_SUFFER"):
        return "throw"
    if action.endswith("_FC"):
        return "super"
    if "_D_" in action:
        return "special"
    if action.startswith("AIR_"):
        return "jump_normal"
    if action.startswith(("STAND_", "CROUCH_")):
        return "poke"
    return "other"


def round_events(frames, seat, motions):
    """(events, ledger) for one round. An event is {i, kind, lost, attacker, atype}. The ledger maps a frame
    index to (HP we lost, the move class charged), for every drop, including throw frames and chip."""
    me_side, opp_side = SIDES[seat], SIDES[1 - seat]
    events, ledger = [], {}
    for i in range(1, len(frames)):
        me, opp = frames[i][me_side], frames[i][opp_side]
        pme, popp = frames[i - 1][me_side], frames[i - 1][opp_side]
        lost = pme["hp"] - me["hp"]
        if me["action"] == "THROW_SUFFER":
            if pme["action"] != "THROW_SUFFER":
                attacker = popp["action"] if popp["action"] in ("THROW_A", "THROW_B") else opp["action"]
                events.append({"i": i, "kind": "thrown", "lost": max(lost, 0), "attacker": attacker, "atype": 4})
                ledger[i] = (max(lost, 0), "throw")
            elif lost > 0:
                ledger[i] = (lost, "throw")
            continue
        in_recov = me["action"].endswith("GUARD_RECOV")
        block = in_recov and (pme["action"] != me["action"] or me["remaining_frames"] > pme["remaining_frames"])
        hit = lost > 0 and not in_recov
        if not (block or hit):
            continue
        own_attack = gm.in_visible_window(opp, motions) or gm.in_active_window(popp, motions)
        projectile = (not own_attack) and (gm._projectile_on(opp, me) or gm._projectile_on(popp, pme))
        attacker = popp["action"] if gm.is_attacking_motion(motions.get(popp["action"])) else opp["action"]
        motion = motions.get(attacker) or {}
        atype = motion.get("attack_type", 0)
        if projectile:
            events.append({"i": i, "kind": "proj_blocked" if block else "proj_hit", "lost": max(lost, 0),
                           "attacker": "projectile", "atype": 0})
            if lost > 0:
                ledger[i] = (lost, "projectile")
            continue
        kind = "blocked" if block else TYPE_NAMES.get(atype, "hit_mid")
        events.append({"i": i, "kind": kind, "lost": max(lost, 0), "attacker": attacker, "atype": atype})
        if lost > 0:
            ledger[i] = (lost, move_class(attacker))
    return events, ledger


def opponent_attack_starts(frames, seat, motions):
    """Frame indices where an opponent attack reaches its first active frame, with the attack's name."""
    opp_side = SIDES[1 - seat]
    return [(i, f[opp_side]["action"]) for i, f in enumerate(frames)
            if gm.first_active_frame(f[opp_side], motions)]


def decision_outcome(frames, i0, events, starts, seat, window=WINDOW):
    """Outcome and HP of one decision at frame index i0 of `frames` (events and starts from the same round)."""
    me_side, opp_side = SIDES[seat], SIDES[1 - seat]
    hi = min(i0 + window, len(frames) - 1)
    inside = [e for e in events if i0 < e["i"] <= hi]
    taken = dealt = 0
    for i in range(i0 + 1, hi + 1):
        taken += max(frames[i - 1][me_side]["hp"] - frames[i][me_side]["hp"], 0)
        dealt += max(frames[i - 1][opp_side]["hp"] - frames[i][opp_side]["hp"], 0)
    attack = next(((i, name) for i, name in starts if i0 < i <= hi), None)
    if inside:
        outcome = inside[0]["kind"]
    elif attack is not None:
        outcome = "whiff_punished" if dealt > 0 else "whiff_unpunished"
    else:
        outcome = "nothing"
    now_me, now_opp = frames[i0][me_side], frames[i0][opp_side]
    return {"outcome": outcome, "hp_taken": taken, "hp_dealt": dealt,
            "opp_next_attack": attack[1] if attack else None,
            "distance": abs(now_me["x"] - now_opp["x"]),
            "me_action": now_me["action"], "me_state": now_me["state"],
            "opp_action": now_opp["action"], "opp_state": now_opp["state"]}


def frame_index(row):
    return row["fn"] + FRAME_LAG


def opponent_airborne(frames, i0, seat):
    return frames[i0][SIDES[1 - seat]]["state"] == "AIR"


def offered_by_rule(row, frames, seat):
    """G's rule: the guard hold is DOWN_BACK, or BACK while the opponent is airborne, whichever is legal first."""
    air = opponent_airborne(frames, min(frame_index(row), len(frames) - 1), seat)
    first, second = ("legal_back", "legal_down_back") if air else ("legal_down_back", "legal_back")
    return bool(row[first] or row[second])


def key_check(rows, rounds_by_index, seat=0):
    """For every decision whose action is a guard hold (42 or 43): do the next four logged frames show the key
    held? Returns {checked, held, share}. A mismatch means tick and frame index are not aligned."""
    side = SIDES[seat]
    checked = held = 0
    for row in rows:
        if row["action"] not in (42, 43):
            continue
        frames = rounds_by_index.get((row["game"], row["round"]))
        if frames is None or frame_index(row) + 5 >= len(frames):
            continue
        checked += 1
        window = [frames[frame_index(row) + j][side] for j in range(0, 4)]
        keys = ("key_left", "key_right") if row["action"] == 42 else ("key_down",)
        if sum(1 for f in window if any(f[k] for k in keys)) >= 3:  # three of the four held frames
            held += 1
    return {"checked": checked, "held": held, "share": held / checked if checked else None}


def wilson(k, n, z=1.96):
    if not n:
        return [None, None]
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [c - h, c + h]


def hp_by_class(rounds, seat, motions):
    """HP we lost, by the opponent's move class, summed over rounds; plus hits taken from jump normals."""
    hp = Counter()
    jump_ins = 0
    for frames in rounds:
        events, ledger = round_events(frames, seat, motions)
        for lost, cls in ledger.values():
            hp[cls] += lost
        jump_ins += sum(1 for e in events if e["atype"] in (1, 2, 3) and e["kind"].startswith("hit")
                        and move_class(e["attacker"]) == "jump_normal")
    return hp, jump_ins


def hp_by_move(rounds, seat, motions):
    """HP we lost, by the opponent's move name (the top-10 table)."""
    out = Counter()
    for frames in rounds:
        events, ledger = round_events(frames, seat, motions)
        by_frame = {e["i"]: e["attacker"] for e in events}
        for i, (lost, _cls) in ledger.items():
            out[by_frame.get(i, "throw_followup" if frames[i][SIDES[seat]]["action"] == "THROW_SUFFER"
                             else "unattributed")] += lost
    return out


def damage_per_game(rounds, seat):
    """(dealt, taken): HP the opponent lost and HP we lost, summed over the rounds of a game."""
    me_side, opp_side = SIDES[seat], SIDES[1 - seat]
    dealt = taken = 0
    for frames in rounds:
        for i in range(1, len(frames)):
            dealt += max(frames[i - 1][opp_side]["hp"] - frames[i][opp_side]["hp"], 0)
            taken += max(frames[i - 1][me_side]["hp"] - frames[i][me_side]["hp"], 0)
    return dealt, taken
