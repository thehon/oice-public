#!/usr/bin/env python3
"""Reviewer diagnosis, 9.4c: does a side's STAND_F_D_DFB ever whiff, and
what was the victim doing when it started? A start "lands" when the
victim loses HP within 40 frames while the attacker is still in it."""
import json
from collections import Counter
from replay_diag import files
for name, a, b in [("BlackMamba", "2026.10.18-09.07.19", "2026.10.18-09.17.17"),
                   ("ReiwaThunder", "2026.10.18-06.24.39", "2026.10.18-06.32.01")]:
    for atk, vic, who in [("P2", "P1", "opp"), ("P1", "P2", "ours")]:
        starts = landed = 0; vic_state = Counter()
        for p in files(name, a, b):
            d = json.load(open(p))
            for r in (r for r in d["rounds"] if r):
                for i in range(1, len(r)):
                    if r[i][atk]["action"] == "STAND_F_D_DFB" and r[i-1][atk]["action"] != "STAND_F_D_DFB":
                        starts += 1
                        vic_state[r[i][vic]["action"] if "RECOV" in r[i][vic]["action"] else "not in hitstun"] += 1
                        hp0 = r[i][vic]["hp"]
                        for j in range(i + 1, min(i + 40, len(r))):
                            if r[j][atk]["action"] != "STAND_F_D_DFB": break
                            if r[j][vic]["hp"] < hp0: landed += 1; break
        print(f"{name} {who} DFB: starts {starts}, landed {landed} ({100*landed/max(starts,1):.0f}%), victim at start: {dict(vic_state.most_common(4))}")
