#!/usr/bin/env python3
"""12.8, as fixed in ARCHITECTURE_IMPLEMENTATION 12.8 (written before data). Lockstep rows are from P1
(--weights); a p2 cell is flipped to our side (pick or ship). Per opponent X and arm, M is the pooled
mean of the two orders' per-game margins, with a normal 95% interval.
Qualifies as a BlackMamba proxy: (pick+S minus ship+S) pooled M <= -100 with its 95% upper bound < 0.
Reported: every cell's match wins (round-majority, Wilson) and M, and search's gain (S minus plain) for
the pick and for the ship. Against BlackMamba: pick+S -651, ship+S -284, ship plain -616."""
import json, math, statistics as st
from pathlib import Path
CK = Path(__file__).resolve().parent / "ck"


def side(name):
    rows = [json.loads(l) for l in open(CK / name / "checkpoint.jsonl")]
    flip = name.endswith("p2")
    m = [(-r["hp_diff_sum"] if flip else r["hp_diff_sum"]) for r in rows]
    w = sum((r["match_outcome"] == ("loss" if flip else "win")) for r in rows)
    return m, w


def pooled(arm, opp):
    a, wa = side(f"{arm}-{opp}-p1"); b, wb = side(f"{arm}-{opp}-p2")
    ma, mb = st.mean(a), st.mean(b)
    se = math.hypot(st.stdev(a) / math.sqrt(len(a)), st.stdev(b) / math.sqrt(len(b))) / 2
    return (ma + mb) / 2, se, ma, mb, wa, wb, len(a), len(b)


for opp in ("exp1", "s32"):
    print(f"== vs {opp} (plain), seed 6, 100 per order, our side")
    r = {}
    for arm in ("pick-S", "ship-S", "pick-plain", "ship-plain"):
        m, se, ma, mb, wa, wb, na, nb = r[arm] = pooled(arm, opp)
        print(f"  {arm}: as P1 {ma:+.0f} ({wa}/{na} wins), as P2 {mb:+.0f} ({wb}/{nb}), pooled M {m:+.0f} ±{1.96*se:.0f}")
    d = r["pick-S"][0] - r["ship-S"][0]; dse = math.hypot(r["pick-S"][1], r["ship-S"][1])
    print(f"  search gain: pick {r['pick-S'][0]-r['pick-plain'][0]:+.0f}, ship {r['ship-S'][0]-r['ship-plain'][0]:+.0f}")
    q = d <= -100 and d + 1.96 * dse < 0
    print(f"  pick+S minus ship+S: {d:+.0f} [{d-1.96*dse:+.0f}, {d+1.96*dse:+.0f}] -> "
          + ("QUALIFIES as a BlackMamba proxy" if q else "does not qualify"))
