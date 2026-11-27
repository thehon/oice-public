#!/usr/bin/env python3
"""12.9, as fixed in ARCHITECTURE_IMPLEMENTATION 12.9 (12.3's rule with the 12.7 pick + search as the
target; written before any run). Rows are from P1 (--weights); a p2 cell is flipped to the exploiter's
side. Round-majority match wins, draws non-wins, Wilson 95%; M normal 95%.
Screen (seed 1): an arm qualifies if both orders' lower bounds exceed 0.50; at most one by pooled M
(tie: arm id). Found: that pick's confirm (seed 2) has both lower bounds above 0.50 -> EXP2.
Partial: no arm passes but one has seed-1 M >= -150 in both orders."""
import json, math, statistics as st, sys
from pathlib import Path
CK = Path(__file__).resolve().parent / "ck"
ARMS = ("s40a2-exp-picksearch-frompick-s99", "s40b2-exp-picksearch-fromexp1-s99")


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def side(name):
    rows = [json.loads(l) for l in open(CK / name / "checkpoint.jsonl")]
    flip = name.endswith("p2")
    m = [(-r["hp_diff_sum"] if flip else r["hp_diff_sum"]) for r in rows]
    k = sum(r["match_outcome"] == ("loss" if flip else "win") for r in rows)
    lo, hi = wilson(k, len(rows))
    return dict(n=len(rows), k=k, lo=lo, hi=hi, m=st.mean(m), se=st.stdev(m) / math.sqrt(len(m)))


def show(tag, r):
    return f"{tag}: {r['k']}/{r['n']} [{r['lo']:.3f}, {r['hi']:.3f}] M {r['m']:+.0f} ±{1.96*r['se']:.0f}"


if len(sys.argv) > 1 and sys.argv[1] == "confirm":
    a = sys.argv[2]; r = {o: side(f"confirm-{a}-{o}") for o in ("p1", "p2")}
    for o, v in r.items(): print(show(f"confirm {a} {o}", v))
    found = all(v["lo"] > 0.5 for v in r.values())
    print("FOUND: EXP2 = " + a if found else "confirm fails")
    if found:  # 12.8's rule on the same seed-2 games, from our side (the negated exploiter margins)
        s = {o: side(f"confirm-{a}-ship-{o}") for o in ("p1", "p2")}
        for o, v in s.items(): print(show(f"confirm {a} vs ship+search {o}", v))
        pick_m = -(r["p1"]["m"] + r["p2"]["m"]) / 2; ship_m = -(s["p1"]["m"] + s["p2"]["m"]) / 2
        d = pick_m - ship_m
        se = math.hypot(r["p1"]["se"], r["p2"]["se"], s["p1"]["se"], s["p2"]["se"]) / 2
        print(f"proxy check: pick+S {pick_m:+.0f}, ship+S {ship_m:+.0f}, difference {d:+.0f} "
              f"[{d - 1.96*se:+.0f}, {d + 1.96*se:+.0f}] -> "
              + ("QUALIFIES as a BlackMamba proxy" if d <= -100 and d + 1.96 * se < 0 else "does not qualify"))
    sys.exit()
qual, partial = {}, []
for a in ARMS:
    r = {o: side(f"{a}-{o}") for o in ("p1", "p2")}
    for o, v in r.items(): print(show(f"screen {a} {o} vs pick+search", v))
    for diag in ("pickplain", "ship"):
        for o in ("p1", "p2"):
            print("  " + show(f"diag {a} vs {'pick plain' if diag == 'pickplain' else 'ship+search'} {o}", side(f"{a}-{diag}-{o}")))
    pooled = (r["p1"]["m"] + r["p2"]["m"]) / 2
    if all(v["lo"] > 0.5 for v in r.values()): qual[a] = pooled
    elif all(v["m"] >= -150 for v in r.values()): partial.append(a)
if qual:
    pick = sorted(qual, key=lambda a: (-qual[a], a))[0]
    print(f"screen: qualifies {sorted(qual)}; pick for confirm {pick} (pooled M {qual[pick]:+.0f})")
else:
    print("screen: no arm qualifies" + (f"; partial: {partial} -> report to Henry" if partial else "; line closes at this recipe"))
