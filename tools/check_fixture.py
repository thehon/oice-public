#!/usr/bin/env python3
"""Check fixture continuity and report delay, key timing, and state comparisons."""
import gzip
import json
from pathlib import Path
import sys

FIELDS = {
    "key_a": "A", "key_b": "B", "key_c": "C", "key_up": "U",
    "key_down": "D", "key_left": "L", "key_right": "R",
}

def open_text(path):
    if path.exists(): return path.open()
    return gzip.open(path.with_suffix(path.suffix + ".gz"), "rt")

def load_json(path):
    with open_text(path) as f: return json.load(f)

def load_jsonl(path):
    with open_text(path) as f: return [json.loads(line) for line in f if line.strip()]

def main():
    if len(sys.argv) != 2:
        print(f"Usage: {Path(sys.argv[0]).name} RUN_DIR", file=sys.stderr); return 2
    root = Path(sys.argv[1])
    meta = load_json(root / "meta.json")
    java = load_json(root / "java_log.json")
    if not isinstance(java, dict) or not isinstance(java.get("rounds"), list):
        raise ValueError("expected Java log object with a 'rounds' list")
    rounds = java["rounds"]
    print("Java log top-level keys:", ", ".join(java))
    frame_map, count_bad = {}, False
    for rn, round_frames in enumerate(rounds, 1):
        if not isinstance(round_frames, list):
            print(f"FAIL round {rn}: frames value is not a list"); count_bad = True; continue
        frame_numbers = [fr.get("current_frame") for fr in round_frames]
        if frame_numbers != list(range(len(round_frames))):
            print(f"FAIL round {rn}: Java frames are not contiguous from 0"); count_bad = True
        for fr in round_frames: frame_map[(rn, fr["current_frame"])] = fr
    if len(rounds) != int(meta["rounds"]):
        print(f"FAIL: Java log has {len(rounds)} rounds, requested {meta['rounds']}"); count_bad = True
    for rn, round_frames in enumerate(rounds, 1):
        if len(round_frames) < int(meta["frames"]):
            last = round_frames[-1] if round_frames else {}
            if not any(last.get(p, {}).get("hp", 1) <= 0 for p in ("P1", "P2")):
                print(f"FAIL round {rn}: {len(round_frames)} frames and no KO at final frame")
                count_bad = True
    print("Java frame counts by round:", [len(r) for r in rounds])

    records = {}
    trimmed_records = {"P1": 0, "P2": 0}
    must_fail = count_bad
    for player, index in (("P1", 0), ("P2", 1)):
        recs = [r for r in load_jsonl(root / f"agent_{player}.jsonl") if "call" in r]
        records[player] = recs
        previous = None
        for r in recs:
            if r.get("non_delayed") is None:
                trimmed_records[player] += 1
            if previous and r["nd_round"] == previous["nd_round"] and r["nd_frame"] != previous["nd_frame"] + 1:
                print(f"FAIL {player}: first frame gap after call {previous['call']}: {previous['nd_frame']} -> {r['nd_frame']}")
                must_fail = True; break
            previous = r

    for round_number, round_frames in enumerate(rounds, 1):
        java_numbers = {fr.get("current_frame") for fr in round_frames}
        for player, recs in records.items():
            expected_numbers = {r["nd_frame"] for r in recs if r["nd_round"] == round_number}
            if not expected_numbers or java_numbers != expected_numbers:
                missing = sorted(expected_numbers - java_numbers)
                extra = sorted(java_numbers - expected_numbers)
                print(f"FAIL {player} round {round_number}: Java/agent frame sets differ; missing={missing[:5]}, extra={extra[:5]}")
                must_fail = True

    offsets, empty_counts = set(), {}
    for player, recs in records.items():
        for r in recs:
            d = r.get("delayed")
            if d is None: continue
            if d.get("empty_flag"):
                empty_counts[(player, r["nd_round"])] = empty_counts.get((player, r["nd_round"]), 0) + 1
            elif d.get("current_frame_number") is not None:
                offsets.add(r["nd_frame"] - d["current_frame_number"])
    print("Delay offsets:", sorted(offsets))
    print("Empty delayed calls by player/round:", {f"{p}/R{r}": n for (p, r), n in sorted(empty_counts.items())})
    expected_rounds = {(p, rn) for p in records for rn in range(1, len(rounds) + 1)}
    if offsets != {14}:
        print("FAIL: expected delay offsets {14}"); must_fail = True
    if any(empty_counts.get(key, 0) != 14 for key in expected_rounds):
        print("FAIL: expected exactly 14 empty delayed calls per player per round"); must_fail = True

    timing = {p: {k: 0 for k in (0, 1, 2)} for p in records}
    timing_round = {p: {rn: {k: 0 for k in (0, 1, 2)} for rn in range(1, len(rounds) + 1)} for p in records}
    for player, recs in records.items():
        for r in recs:
            returned = {letter for letter in FIELDS.values() if letter in r.get("key", "")}
            for k in timing[player]:
                jf = frame_map.get((r["nd_round"], r["nd_frame"] + k))
                if jf is None or player not in jf: continue
                actual = {letter for field, letter in FIELDS.items() if jf[player].get(field) is True}
                if returned == actual:
                    timing[player][k] += 1
                    timing_round[player][r["nd_round"]][k] += 1
    print("Key timing matches by player (k=Java frame - nd_frame):", timing)
    for player, recs in records.items():
        for rn in range(1, len(rounds) + 1):
            calls = [r for r in recs if r["nd_round"] == rn]
            available = max(0, len(calls) - 1)
            if timing_round[player][rn][1] != available:
                print(f"FAIL {player}/R{rn}: k=1 matches {timing_round[player][rn][1]}, expected {available}")
                must_fail = True

    # pyftg x/y are hitbox centres. The Java log's x/y are sprite top-left;
    # compare centres to the Java hit-area edges instead.
    mismatch = {p: {f: 0 for f in ("hp", "energy", "x", "y", "action", "state")} for p in records}
    compared = {p: 0 for p in records}
    for player, recs in records.items():
        idx = 0 if player == "P1" else 1
        for r in recs:
            jf = frame_map.get((r["nd_round"], r["nd_frame"]))
            nd = r.get("non_delayed")
            if jf is None or nd is None or player not in jf: continue
            chars = nd.get("character_data") or []
            if len(chars) <= idx: continue
            c, j = chars[idx], jf[player]
            checks = {
                "hp": (c.get("hp"), j.get("hp")),
                "energy": (c.get("energy"), j.get("energy")),
                "x": (c.get("x"), (j.get("left", 0) + j.get("right", 0)) // 2),
                "y": (c.get("y"), (j.get("top", 0) + j.get("bottom", 0)) // 2),
                "action": (c.get("action"), j.get("action_id")),
                "state": (c.get("state"), j.get("state_id")),
            }
            compared[player] += 1
            for field, (observed, expected) in checks.items():
                if observed != expected: mismatch[player][field] += 1
    print("State mismatches (pyftg versus Java):", mismatch, "compared:", compared)
    for player, recs in records.items():
        if trimmed_records[player]:
            print(f"SKIP state comparison (trimmed records): {player} {trimmed_records[player]} calls")
        elif compared[player] != len(recs):
            print(f"FAIL {player}: compared {compared[player]} of {len(recs)} call records")
            must_fail = True
    if any(n for fields in mismatch.values() for n in fields.values()):
        print("FAIL: state mismatches detected"); must_fail = True
    hp_min = {p: min((f[p]["hp"] for f in (fr for rr in rounds for fr in rr)), default=None) for p in ("P1", "P2")}
    print("Minimum Java HP by player:", hp_min)
    if must_fail: return 1
    return 0

if __name__ == "__main__": sys.exit(main())
