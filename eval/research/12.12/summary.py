#!/usr/bin/env python3
"""12.12 development cell: the pick plain against ship + search, lockstep, 200 per order, seed 12, the
pick's side (P1 in p1, P2 in p2). Reported as the price of dropping search, not gated (ticket 12.12)."""
import json, math, statistics as st
from pathlib import Path
CK = Path(__file__).resolve().parent / "ck"


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


o = []
for order, sign in (("p1", 1), ("p2", -1)):
    rows = [json.loads(l) for l in open(CK / f"plain-{order}" / "checkpoint.jsonl")]
    x = [sign * r["hp_diff_sum"] for r in rows]; n = len(x)
    w = sum(r["match_outcome"] == ("win" if sign > 0 else "loss") for r in rows)
    m, s = st.mean(x), st.stdev(x) / n ** 0.5; lo, hi = wilson(w, n); o.append((m, s))
    print(f"pick plain vs ship+search {order}: M {m:+.0f} [{m - 1.96 * s:+.0f}, {m + 1.96 * s:+.0f}] n{n}, "
          f"wins {w}/{n} [{lo:.3f}, {hi:.3f}]")
pm = (o[0][0] + o[1][0]) / 2; ps = math.hypot(o[0][1], o[1][1]) / 2
print(f"pooled: M {pm:+.0f} [{pm - 1.96 * ps:+.0f}, {pm + 1.96 * ps:+.0f}]")
