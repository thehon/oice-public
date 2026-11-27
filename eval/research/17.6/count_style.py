#!/usr/bin/env python3
"""17.6a. One qualification game, one JSON row. The counted agent (the style, a sibling, or the ship for the reference) played the
plain ship in the simulator; the trace is the game's replay log.

row = {agent, seat, seed, margin, starts: {action: n}, ship: {starts, interrupted, dealt60, frames}}
  seat    the counted agent's seat (the ship has the other seat; 15.3a's count.py is called with the SHIP's seat)
  margin  agent HP minus ship HP summed over the game's rounds (the ROUNDS line)
  starts  the agent's action starts: a frame whose action differs from the previous frame's, every action
  ship    STAND_D_DB_BB on the ship's side, by 15.3a.1b's count.py (the same definitions as 16.10c's mechanism cell)

usage: count_style.py TRACE AGENT_SEAT AGENT SEED ROUNDS_LINE
"""
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
_spec = importlib.util.spec_from_file_location("count153a", ROOT / "eval/research/15.3a/contrast/count.py")
count153a = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(count153a)
import guard_metrics as gm  # noqa: E402


def action_starts(rounds, seat):
    me = "P1" if seat == 0 else "P2"
    starts = Counter()
    for frames in [r for r in rounds if r]:
        for i in range(1, len(frames)):
            if frames[i][me]["action"] != frames[i - 1][me]["action"]:
                starts[frames[i][me]["action"]] += 1
    return dict(starts)


def margin_of(rounds_line, seat):
    nums = [int(x) for x in rounds_line.split()[1:]]
    return sum(nums[i + seat] - nums[i + 1 - seat] for i in range(0, len(nums), 3))


def row(trace, seat, agent, seed, rounds_line):
    rounds, kind, detail = gm.confirm_rounds(gm.load_json_auto(trace))
    if kind != "logged":
        raise SystemExit(f"count_style: {trace} control {kind}: {detail}")
    return {"agent": agent, "seat": seat, "seed": seed, "margin": margin_of(rounds_line, seat),
            "starts": action_starts(rounds, seat), "ship": count153a.count(trace, 1 - seat)}


if __name__ == "__main__":
    trace, seat, agent, seed, line = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
    print(json.dumps(row(trace, seat, agent, seed, line)))
