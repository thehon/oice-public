#!/usr/bin/env python3
"""Reviewer, Task 10.7b. Share of a player's damage dealt by opener -> follow
strings in env_eval traces. An opener is a start of STAND_B, CROUCH_A,
CROUCH_B or any AIR_* attack; a string is an opener followed within 40 frames
by a start of STAND_F_D_DFB or STAND_D_DB_BB. Damage inside a string is every
HP drop of the other player from the opener's start to 40 frames after the
follow's start. Usage: strings.py <owner P1|P2> <trace.json>..."""
import json
import sys

OPENERS = {"STAND_B", "CROUCH_A", "CROUCH_B"}
FOLLOWS = {"STAND_F_D_DFB", "STAND_D_DB_BB"}


def is_opener(action):
    return action in OPENERS or (action.startswith("AIR_") and action not in ("AIR", "AIR_GUARD", "AIR_RECOV", "AIR_GUARD_RECOV"))


def main():
    owner, paths = sys.argv[1], sys.argv[2:]
    other = "P2" if owner == "P1" else "P1"
    total = in_string = strings = follows = 0
    for path in paths:
        for frames in json.load(open(path))["rounds"]:
            drops = [0] * len(frames)
            for i in range(1, len(frames)):
                drops[i] = max(0, frames[i - 1][other]["hp"] - frames[i][other]["hp"])
            total += sum(drops)
            prev, last_opener, counted = None, None, set()
            for i, frame in enumerate(frames):
                action = frame[owner]["action"]
                if action != prev and is_opener(action):
                    last_opener = i
                if action != prev and action in FOLLOWS:
                    follows += 1
                    if last_opener is not None and i - last_opener <= 40:
                        strings += 1
                        for j in range(last_opener, min(len(frames), i + 41)):
                            counted.add(j)
                prev = action
            in_string += sum(drops[j] for j in counted)
    print(json.dumps({"hp_dealt": total, "hp_in_strings": in_string,
                      "string_share": in_string / total if total else None,
                      "strings": strings, "follow_starts": follows}))


if __name__ == "__main__":
    main()
