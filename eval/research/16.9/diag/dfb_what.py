"""What is our fighter doing when a landed DFB starts, and 8/16 frames before? Uses dfb_context's analysis."""
import sys, json
from collections import Counter
sys.path.insert(0, ".")
from tools import dfb_context as dc, guard_metrics as gm
motions = gm.load_motions(); en = dc.dfb_energy()
at, b8, b16, hp_at = Counter(), Counter(), Counter(), Counter()
games = 0
for p in dc.expand(sys.argv[2:]):
    rounds, kind, _ = gm.confirm_rounds(gm.load_json_auto(p))
    if kind == "unavailable": continue
    rounds = [r for r in rounds if r]; games += 1
    for fl in rounds:
        _f, _o, _s, hits = dc.analyse_rounds([fl], motions, en)
        for h in hits:
            j = h["start"]
            a = fl[j]["P1"]["action"]; at[a] += 1; hp_at[a] += h["hp"]
            b8[fl[max(j-8,0)]["P1"]["action"]] += 1; b16[fl[max(j-16,0)]["P1"]["action"]] += 1
n = sum(at.values()); tot = sum(hp_at.values())
print(sys.argv[1], games, "games", n, "hits")
for name, c in (("at start", at), ("8 before", b8), ("16 before", b16)):
    print(" ", name, ", ".join(f"{k} {v/n:.0%}" for k, v in c.most_common(6)))
