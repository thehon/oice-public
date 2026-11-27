#!/usr/bin/env python3
"""11.4 review: the HP we lose while ERHEA_PI is in DOWN with no live projectile
(diag.py credits it to "DOWN"). What hits us, what we were doing, and what the
opponent did before it went down."""
import sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diag

w = diag.windows()
for arm in ("nosearch", "search"):
    a, b = w[arm, "ERHEA_PI"]
    dmg, ours, before, opp_hp_drop = Counter(), Counter(), Counter(), Counter()
    n = tot = kills = 0
    for p in diag.files("ERHEA_PI", a, b):
        for r in (r for r in diag.load(p)["rounds"] if r):
            for i in range(1, len(r)):
                f, pr = r[i], r[i - 1]
                lost = pr["P1"]["hp"] - f["P1"]["hp"]
                if lost <= 0 or f["P2"]["action"] != "DOWN" or f["P2"]["projectiles"]:
                    continue
                n += 1; tot += lost; dmg[lost] += 1; kills += f["P1"]["hp"] <= 0
                ours[f["P1"]["action"]] += 1
                opp_hp_drop[pr["P2"]["hp"] - f["P2"]["hp"]] += 1
                j = i
                while j > 0 and r[j]["P2"]["action"] in ("DOWN", "CHANGE_DOWN"):
                    j -= 1
                before[r[j]["P2"]["action"]] += 1
    print(f"{arm}: hits {n}, HP {tot}, round-ending {kills}; damage {dmg.most_common(5)}")
    print(f"  our action {ours.most_common(6)}")
    print(f"  opponent's HP drop on the same frame {opp_hp_drop.most_common(5)}")
    print(f"  opponent before going down {before.most_common(6)}")
