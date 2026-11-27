#!/usr/bin/env python3
"""18.4b item 4 scorer: eval/research/16.7/score.py unchanged, with this run's cell names, the pre-registered 0.5% real-time
late cap, and the frozen verdicts (ARCHITECTURE_IMPLEMENTATION.md, "Pre-registration, 18.4b item 4").
18.4e: --seat 2 scores the p2 run (cells A-sync-<seed>-p2, A-rt-<seed>-p2, replay metrics read from our p2 side); the verdicts
and bars are the same, and --seat 1 (the default) is the Audit #1 scoring unchanged.
usage: .venv/bin/python eval/research/18.4/bm/score_bm.py OUT [--seat {1,2}] > score.json"""
import importlib.util, json, math, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
spec = importlib.util.spec_from_file_location("s167", ROOT / "eval/research/16.7/score.py")
s = importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
s.LATE_CAP = 0.005
args = [a for a in sys.argv[1:] if a != "--seat" and not a.lstrip("-").isdigit()]
seat = int(sys.argv[sys.argv.index("--seat") + 1]) if "--seat" in sys.argv else 1
if seat not in (1, 2) or len(args) != 1:
    sys.exit("usage: score_bm.py OUT [--seat {1,2}]")
sfx = "" if seat == 1 else "-p2"
s.SEAT = seat - 1
sync, rt = ((18400, 19400, 20400, 21400), (22400, 23400, 24400, 25400)) if seat == 1 else \
    ((26400, 27400, 28400, 29400), (30400, 31400, 32400, 33400))   # 18.4e reviewer: the ticket's fresh seat-2 seeds
s.GROUPS = {"A input-synced": [f"A-sync-{x}{sfx}" for x in sync], "A real time": [f"A-rt-{x}{sfx}" for x in rt]}
SHIP = {"A input-synced": (-98.7, -138.5, -58.9), "A real time": (-177.7, -230.7, -124.7)}   # 16.7 ship, frozen
res = s.score(args[0], None)
res["seat"] = seat
v = {}
for g, (m0, lo0, hi0) in SHIP.items():
    b = res["groups"].get(g, {})
    m, (lo, hi) = b["M"], b["M_ci"]
    se, se0 = (hi - lo) / (2 * 1.96), (hi0 - lo0) / (2 * 1.96)
    d, sd = m - m0, math.hypot(se, se0)   # Welch, normal approximation (n 400 and 200/400)
    v[g] = {"M": m, "M_ci": [lo, hi], "win_rate": b["win_rate"], "late_share": b.get("late_share"),
            "invalid_cells": b["invalid_cells"], "beats_bm": lo > 0 and b["win_rate"] > 0.5,
            "minus_ship": d, "minus_ship_ci": [d - 1.96 * sd, d + 1.96 * sd], "ahead_of_ship": d - 1.96 * sd > 0}
res["partial"] = [x for x in res["partial"] if not x.startswith("B-")]   # 16.7 Part B is not in this audit
res["verdicts"] = {"BEATS BLACKMAMBA": all(x["beats_bm"] for x in v.values()),
                   "AHEAD OF SHIP": all(x["ahead_of_ship"] for x in v.values())}
res["verdict_inputs"] = v
print(json.dumps(res, indent=2))
