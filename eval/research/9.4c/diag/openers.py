#!/usr/bin/env python3
"""Reviewer diagnosis, 9.4c: what opens each damage sequence.

A sequence starts at the first HP drop after we were last hit more than 40
frames before. The opener is the attacker's action on that frame; "ours"
is our action on the frame before it. Follow-up damage is every later hit
in the same sequence.
"""
import json, statistics as st
from collections import Counter, defaultdict
from replay_diag import files

def openers(paths, side):
    me, them = ("P1", "P2") if side == "taken" else ("P2", "P1")
    ops, ours, seq_by_op = Counter(), Counter(), defaultdict(list)
    opener_dmg = follow_dmg = 0
    gaps = []
    for p in paths:
        d = json.load(open(p))
        for r in (r for r in d["rounds"] if r):
            prev, last, cur, cur_op = r[0], -999, 0, None
            for f in r[1:]:
                lost = prev[me]["hp"] - f[me]["hp"]
                if lost > 0:
                    if f["current_frame"] - last > 40:
                        if cur_op: seq_by_op[cur_op].append(cur)
                        if last > 0: gaps.append(f["current_frame"] - last)
                        cur_op = f[them]["action"]; cur = 0
                        ops[cur_op] += 1
                        ours[prev[me]["action"]] += 1
                        opener_dmg += lost
                    else:
                        follow_dmg += lost
                    cur += lost; last = f["current_frame"]
                prev = f
            if cur_op: seq_by_op[cur_op].append(cur)
    n = sum(ops.values())
    print(f"  sequences {n}; opener hit damage {opener_dmg}, follow-up damage {follow_dmg} ({100*follow_dmg/(opener_dmg+follow_dmg):.0f}% of all)")
    print(f"  frames between sequences: median {st.median(gaps):.0f}")
    print("  opener move: " + ", ".join(f"{k} {v} (mean seq {st.mean(seq_by_op[k]):.0f} HP)" for k, v in ops.most_common(8)))
    print("  victim was doing: " + ", ".join(f"{k} {v}" for k, v in ours.most_common(10)))

for name, a, b in [("BlackMamba", "2026.10.18-09.07.19", "2026.10.18-09.17.17"),
                   ("ReiwaThunder", "2026.10.18-06.24.39", "2026.10.18-06.32.01")]:
    paths = files(name, a, b)
    print(f"## {name}")
    print(" damage we take:"); openers(paths, "taken")
    print(" damage we deal:"); openers(paths, "dealt")
