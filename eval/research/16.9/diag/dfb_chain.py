"""For each landed DFB: opponent's action just before (the starter), and our action before we entered *_RECOV."""
import sys
from collections import Counter
sys.path.insert(0, ".")
from tools import dfb_context as dc, guard_metrics as gm
motions = gm.load_motions(); en = dc.dfb_energy()
starter, ours, ctrl, gap = Counter(), Counter(), Counter(), Counter()
for p in dc.expand(sys.argv[2:]):
    rounds, kind, _ = gm.confirm_rounds(gm.load_json_auto(p))
    if kind == "unavailable": continue
    for fl in [r for r in rounds if r]:
        for h in dc.analyse_rounds([fl], motions, en)[3]:
            j = h["start"]
            k = j - 1
            while k > 0 and fl[k]["P2"]["action"] == fl[j-1]["P2"]["action"]: k -= 1
            starter[fl[j-1]["P2"]["action"]] += 1
            m = j
            while m > 0 and fl[m]["P1"]["action"].endswith("_RECOV"): m -= 1
            ours[fl[m]["P1"]["action"]] += 1
            gap[min((j - m) // 5 * 5, 40)] += 1
            ctrl[bool(fl[j]["P1"].get("_extra", {}).get("control"))] += 1
n = sum(starter.values())
print(sys.argv[1], n)
print("  opponent action before DFB:", ", ".join(f"{k} {v/n:.0%}" for k, v in starter.most_common(6)))
print("  our action before the RECOV:", ", ".join(f"{k} {v/n:.0%}" for k, v in ours.most_common(8)))
print("  frames in RECOV at DFB start (5-bins):", dict(sorted(gap.items())))
print("  we had control at DFB start:", dict(ctrl))
