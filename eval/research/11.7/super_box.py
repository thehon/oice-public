#!/usr/bin/env python3
"""11.7 review: 11.4's wake-up super count (ERHEA_PI STAND_D_DF_FC starts, and how many hit us
for 100+) per box cell, over every ERHEA_PI replay in that cell's own tree. argv: cell dirs."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11.4"))
import diag
for d in sys.argv[1:]:
    files = sorted(Path(d).glob("third_party/FightingICE7.1/log/replay/HPMode_PufferAgent_ERHEA_PI_*.json*"))
    starts = hit = wake = wake_hit = 0
    for p in files:
        for r in (r for r in diag.load(p)["rounds"] if r):
            for i in range(1, len(r)):
                if r[i]["P2"]["action"] == "STAND_D_DF_FC" and r[i-1]["P2"]["action"] != "STAND_D_DF_FC":
                    starts += 1; rise = r[i]["P1"]["action"] == "RISE"; wake += rise
                    if any(r[j-1]["P1"]["hp"] - r[j]["P1"]["hp"] >= 100 for j in range(i + 1, min(i + 120, len(r)))):
                        hit += 1; wake_hit += rise
    print(f"{Path(d).name}: {len(files)} replays, DF_FC starts {starts}, hit us {hit}; on our wake-up {wake}, hit {wake_hit}")
