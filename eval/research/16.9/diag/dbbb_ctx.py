"""Opponent action (14 frames before, what our delayed observation shows) when we start STAND_D_DB_BB, and the stuffed rate per context."""
import sys
from collections import Counter
sys.path.insert(0, ".")
from tools import dfb_context as dc, guard_metrics as gm
n, bad = Counter(), Counter()
for p in dc.expand(sys.argv[2:]):
    rounds, kind, _ = gm.confirm_rounds(gm.load_json_auto(p))
    if kind == "unavailable": continue
    for fl in [r for r in rounds if r]:
        for i in range(15, len(fl)):
            if fl[i]["P1"]["action"] == "STAND_D_DB_BB" and fl[i-1]["P1"]["action"] != "STAND_D_DB_BB":
                seen = fl[i - 14]["P2"]["action"]
                key = seen if seen in ("CROUCH", "STAND", "CROUCH_A", "STAND_B", "STAND_D_DB_BB", "STAND_F_D_DFB", "STAND_GUARD", "CROUCH_GUARD", "FORWARD_WALK", "BACK_STEP", "DASH", "RISE") else ("RECOV" if seen.endswith("RECOV") else "other")
                n[key] += 1
                k = i
                while k < min(i + 60, len(fl) - 1) and fl[k]["P1"]["action"] == "STAND_D_DB_BB": k += 1
                if fl[k]["P1"]["action"] in ("STAND_RECOV", "CROUCH_RECOV"): bad[key] += 1
t = sum(n.values())
print(sys.argv[1], t, "DB_BB starts; opponent action as we saw it (share, stuffed rate):")
print("  " + ", ".join(f"{k} {v/t:.0%} ({bad[k]/v:.0%})" for k, v in n.most_common(9)))
