"""Task 16.10a acceptance 4. The opponent-reading block (obs v8, entries 264-279) computed from Java replay logs.

Two independent computations of the same thing for seat 0 (P1, our agent):
  hand_count(rounds)  a straight scan of the frames in Python: each start of STAND_D_DB_BB, STAND_F_D_DFB or a poke
                      (CROUCH_A / STAND_B), the frame where our action leaves the class, and the outcome there
                      (interrupted, blocked, landed, whiffed, in that order of precedence). No C, no weights.
  c_block(rounds)     the engine's tracker (fice_read_update_raw through libfice) fed the same frames as the delayed
                      stream the agent sees: `delay` empty frames at the start of each round, then the round's frames
                      shifted by `delay`. Returns the 16-float block after every delayed frame.
The test compares the end-of-game counts and shares, and checks that the block at delayed index t holds exactly the
starts whose deciding frame is at least `delay` frames old.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ACTIONS = None
CLASS_OF = {"STAND_D_DB_BB": 0, "STAND_F_D_DFB": 1, "CROUCH_A": 2, "STAND_B": 2}
HIT_STUN = ("STAND_RECOV", "CROUCH_RECOV", "AIR_RECOV", "THROW_SUFFER")
OUTCOMES = ("interrupted", "landed", "blocked", "whiffed")


def action_ids():
    """FiceAction name -> enum value, read from engine/fice.h."""
    global ACTIONS
    if ACTIONS is None:
        text = (ROOT / "engine/fice.h").read_text(encoding="utf-8")
        body = text[text.index("typedef enum {\n    FICE_A_NEUTRAL"):]
        body = body[:body.index("} FiceAction;")]
        names = re.findall(r"FICE_A_([A-Z0-9_]+)", body)
        ACTIONS = {name: i for i, name in enumerate(names)}
    return ACTIONS


def hand_count(rounds, seat=0):
    """List of (round, deciding_index, class, outcome, at_round_end), in order. `deciding_index` is the frame index of the first
    frame our action is no longer in the class; a start still open at the round's end is blocked or landed when
    those were seen and dropped otherwise (deciding_index is then the last frame, and the tracker only sees the
    round end at the next round's first empty frame, so such a start counts from there)."""
    me, opp = ("P1", "P2") if seat == 0 else ("P2", "P1")
    resolved = []
    for r, frames in enumerate(rounds):
        pending = None
        guard_prev = None
        for i, frame in enumerate(frames):
            mine, theirs = frame[me]["action"], frame[opp]["action"]
            if pending is not None:
                if theirs.endswith("GUARD_RECOV") and guard_prev is not None and not guard_prev.endswith("GUARD_RECOV"):
                    pending["guard"] = True
                if frame[opp]["hp"] < pending["hp"]:
                    pending["drop"] = True
                if CLASS_OF.get(mine) != pending["cls"]:
                    outcome = ("interrupted" if mine in HIT_STUN else "blocked" if pending["guard"]
                               else "landed" if pending["drop"] else "whiffed")
                    resolved.append((r, i, pending["cls"], outcome, False))
                    pending = None
            if pending is None and mine in CLASS_OF:
                pending = {"cls": CLASS_OF[mine], "hp": frame[opp]["hp"], "guard": False, "drop": False}
            guard_prev = theirs
        if pending is not None and (pending["guard"] or pending["drop"]):
            resolved.append((r, len(frames) - 1, pending["cls"], "blocked" if pending["guard"] else "landed", True))
    return resolved


def shares(resolved, upto=None):
    """The block's 15 numbers (3 classes x [n/8, 4 shares]) from a list of resolved starts, by the stated rule."""
    n = [0, 0, 0]
    share = [[0.0] * 4 for _ in range(3)]
    for item in resolved if upto is None else resolved[:upto]:
        cls, outcome = item[2], item[3]
        n[cls] += 1
        weight = max(1.0 / n[cls], 0.2)
        for k, name in enumerate(OUTCOMES):
            share[cls][k] += weight * ((1.0 if name == outcome else 0.0) - share[cls][k])
    out = []
    for cls in range(3):
        out.append(min(n[cls], 8) / 8.0)
        out.extend(share[cls])
    return out


def c_block(engine, rounds, delay=14, seat=0):
    """The engine tracker's block after every delayed frame: [(round, delayed_index, block16)]."""
    ids = action_ids()
    me, opp = ("P1", "P2") if seat == 0 else ("P2", "P1")
    state = engine.read_new()
    out = []
    for r, frames in enumerate(rounds):
        stream = [None] * delay + list(frames)
        for t, frame in enumerate(stream):
            if frame is None:
                engine.read_update_raw(state, True, -1, 0, 0, 0)
            else:
                engine.read_update_raw(state, False, -1, ids[frame[me]["action"]], ids[frame[opp]["action"]],
                                       frame[opp]["hp"])
            out.append((r, t, engine.read_fill(state)))
    return out
