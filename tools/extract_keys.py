#!/usr/bin/env python3
"""Extract the keys applied at each Java log frame."""
import gzip
import json
import sys

ORDER = (("key_a", "A"), ("key_b", "B"), ("key_c", "C"),
         ("key_up", "U"), ("key_down", "D"), ("key_left", "L"),
         ("key_right", "R"))

def load(path):
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)

def keys(frame, player):
    value = frame[player]
    return "".join(letter for name, letter in ORDER if value.get(name, False)) or "-"

def main(argv):
    if len(argv) != 2:
        raise SystemExit(f"usage: {argv[0]} JAVA_LOG(.json|.json.gz)")
    data = load(argv[1])
    for round_id, frames in enumerate(data.get("rounds", [])):
        for frame in frames:
            print(round_id, frame["current_frame"], keys(frame, "P1"), keys(frame, "P2"))

if __name__ == "__main__":
    main(sys.argv)
