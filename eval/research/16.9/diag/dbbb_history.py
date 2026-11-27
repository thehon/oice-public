"""Does the in-game history of our STAND_D_DB_BB outcomes predict the next one? For each start after the k-th in a
game, the stuffed share of our previous k starts (k = 5) against whether this one is stuffed. Pooled over the given
cell directories (label=dir pairs)."""
import sys
from collections import Counter
sys.path.insert(0, ".")
from tools import dfb_context as dc, guard_metrics as gm
K = 5
n, bad = Counter(), Counter()
by_opp = {}
for arg in sys.argv[1:]:
    label, d = arg.split("=", 1)
    first_k = Counter()
    for p in dc.expand([d]):
        rounds, kind, _ = gm.confirm_rounds(gm.load_json_auto(p))
        if kind == "unavailable": continue
        hist = []
        for fl in [r for r in rounds if r]:
            for i in range(1, len(fl)):
                if fl[i]["P1"]["action"] == "STAND_D_DB_BB" and fl[i-1]["P1"]["action"] != "STAND_D_DB_BB":
                    k = i
                    while k < min(i + 60, len(fl) - 1) and fl[k]["P1"]["action"] == "STAND_D_DB_BB": k += 1
                    stuffed = fl[k]["P1"]["action"] in ("STAND_RECOV", "CROUCH_RECOV")
                    if len(hist) >= K:
                        b = sum(hist[-K:])
                        n[b] += 1; bad[b] += stuffed
                        first_k[(label, b)] += 1
                    hist.append(int(stuffed))
    by_opp[label] = {b: first_k[(label, b)] for b in range(K + 1)}
print(f"stuffed in previous {K} -> share of next stuffed (n)")
for b in range(K + 1):
    if n[b]: print(f"  {b}: {bad[b]/n[b]:.0%} ({n[b]})")
print("starts by bucket and opponent:", by_opp)
