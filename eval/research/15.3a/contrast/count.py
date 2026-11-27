#!/usr/bin/env python3
"""15.3a.1b (reviewer). Count the ship's STAND_D_DB_BB in one simulator trace, ship side only.

Same definitions as eval/research/16.10/score.py `_dbbb` (16.10c mechanism), generalised to either seat:
a start is a frame whose action is the move when the previous frame's was not; interrupted means the frame
after the move's run (capped at 60 frames) is a *_RECOV other than GUARD_RECOV; dealt is the opponent's HP
lost in the 60 frames after the start.
usage: count.py TRACE SEAT OPPONENT SEED ROUNDS_LINE  -> one JSON row on stdout
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools"))
import guard_metrics as gm  # noqa: E402

MOVE = "STAND_D_DB_BB"


def count(path, seat):
    me, op = ("P1", "P2") if seat == 0 else ("P2", "P1")
    rounds, kind, detail = gm.confirm_rounds(gm.load_json_auto(path))
    if kind != "logged":
        raise SystemExit(f"count: {path} control {kind}: {detail}")
    starts = stuffed = dealt = frames = 0
    for fl in [r for r in rounds if r]:
        frames += len(fl)
        for i in range(1, len(fl)):
            if fl[i][me]["action"] == MOVE and fl[i - 1][me]["action"] != MOVE:
                starts += 1
                hi = min(i + 60, len(fl) - 1)
                k = i
                while k < hi and fl[k][me]["action"] == MOVE:
                    k += 1
                a = fl[k][me]["action"]
                stuffed += a.endswith("_RECOV") and not a.endswith("GUARD_RECOV")
                dealt += sum(max(fl[t - 1][op]["hp"] - fl[t][op]["hp"], 0) for t in range(i + 1, hi + 1))
    return {"starts": starts, "interrupted": stuffed, "dealt60": dealt, "frames": frames}


if __name__ == "__main__":
    trace, seat, opp, seed, rounds_line = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
    nums = [int(x) for x in rounds_line.split()[1:]]
    me = 0 if seat == 0 else 1
    hp_diff = sum(nums[i + me] - nums[i + 1 - me] for i in range(0, len(nums), 3))
    print(json.dumps({"opponent": opp, "seat": seat, "seed": seed, "hp_diff": hp_diff, **count(trace, seat)}))
