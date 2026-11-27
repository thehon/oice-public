#!/usr/bin/env python3
"""Task 8.10d. Java's applied-key log matches the round-start rule.

Frame 0 of a match has no input. The key returned on call t is the key
applied at frame t+1. The last call of a round has no frame left in that
round. fixtures/smoke is the recorded game this is checked against.
"""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORDER = (("key_a", "A"), ("key_b", "B"), ("key_c", "C"),
         ("key_up", "U"), ("key_down", "D"), ("key_left", "L"),
         ("key_right", "R"))
LETTERS = "ABCUDLR"


def applied(frame, player):
    value = frame[player]
    return "".join(letter for name, letter in ORDER if value.get(name, False)) or "-"


def returned(text):
    text = text or ""
    return "".join(letter for letter in LETTERS if letter in text) or "-"


def main():
    with gzip.open(ROOT / "fixtures/smoke/java_log.json.gz", "rt", encoding="utf-8") as stream:
        java = json.load(stream)
    rounds = java["rounds"]
    assert len(rounds) == 1
    frames = rounds[0]
    assert frames[0]["current_frame"] == 0
    assert applied(frames[0], "P1") == "-" and applied(frames[0], "P2") == "-"
    for name in ("P1", "P2"):
        path = ROOT / f"fixtures/smoke/agent_{name}.jsonl.gz"
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            calls = [json.loads(line) for line in stream if '"nd_frame"' in line]
        assert len(calls) == len(frames)
        matched = 0
        for call in calls[:-1]:
            frame_no = call["nd_frame"] + 1
            assert applied(frames[frame_no], name) == returned(call["key"])
            matched += 1
        last = calls[-1]
        assert last["nd_frame"] == frames[-1]["current_frame"]
        assert last["nd_frame"] + 1 == len(frames)
        print(f"{name}: frame 0 empty, {matched} keys on nd_frame+1, last call has no frame")


if __name__ == "__main__":
    main()
