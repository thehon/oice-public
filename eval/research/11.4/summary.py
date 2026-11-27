#!/usr/bin/env python3
"""11.4 review: per-cell M (normal 95%), W (round-majority perf, Wilson 95%), games ahead,
search minus no search per opponent, and the games 1-30 check against 9.4d's rows."""
import json, math, statistics as st
from pathlib import Path
CK = Path("eval/research/11.4/ck")
OLD = {("nosearch", "Thunder2021"): "eval/research/9.4d/search/nosearch/Thunder2021.jsonl",
       ("nosearch", "ERHEA_PI"): "eval/research/9.4d/sample/ERHEA_PI.jsonl",
       ("search", "Thunder2021"): "eval/research/9.4d/search/search/Thunder2021.jsonl",
       ("search", "ERHEA_PI"): "eval/research/9.4d/search/search/ERHEA_PI.jsonl"}
rows = lambda p: [json.loads(l) for l in open(p)]
def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d
m = {}
print("| opponent | arm | n | W [95%] | ahead | M [95%] | SD | games 1-30 vs 9.4d |")
print("|---|---|---:|---|---:|---|---:|---|")
for opp in ("Thunder2021", "ERHEA_PI"):
    for arm in ("nosearch", "search"):
        p = CK / arm / f"{opp}.jsonl"
        if not p.exists():
            continue
        r = rows(p); x = [g["hp_diff_sum"] for g in r]; n = len(x)
        w = sum(g["perf"] for g in r); lo, hi = wilson(w, n)
        se = st.stdev(x) / n ** 0.5
        old = [g["hp_diff_sum"] for g in rows(OLD[arm, opp])]
        same = sum(a == b for a, b in zip(x, old))
        m[arm, opp] = (st.mean(x), se ** 2, n)
        print(f"| {opp} | {arm} | {n} | {w/n:.2f} [{lo:.2f}, {hi:.2f}] | {sum(v > 0 for v in x)} | "
              f"{st.mean(x):+.0f} [{st.mean(x)-1.96*se:+.0f}, {st.mean(x)+1.96*se:+.0f}] | {st.stdev(x):.0f} | "
              f"{same}/{min(len(x), len(old))} identical; mean {st.mean(x[:30]):+.0f} vs {st.mean(old):+.0f} |")
for opp in ("Thunder2021", "ERHEA_PI"):
    if ("search", opp) in m and ("nosearch", opp) in m:
        (a, va, _), (b, vb, _) = m["search", opp], m["nosearch", opp]
        print(f"{opp}: search - no search {a-b:+.0f} [{a-b-1.96*math.sqrt(va+vb):+.0f}, {a-b+1.96*math.sqrt(va+vb):+.0f}]")
