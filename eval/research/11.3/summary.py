#!/usr/bin/env python3
"""11.3 summary from the ship's side: per opponent and order, self vs exact
opponent model, M (normal 95%) and round-majority match wins; pooled
exact-minus-self difference with a normal 95% interval."""
import json, math, statistics as st
from pathlib import Path
ROOT = Path(__file__).resolve().parent / "ck"
OPPS = ["s8-mix50-d8-s77", "s6-exp-s75-s93", "s7-league-d8-s78"]
def load(cell):
    rows = [json.loads(l) for l in open(ROOT / cell / "checkpoint.jsonl")]
    flip = cell.endswith("p2")
    m = [-r["hp_diff_sum"] if flip else r["hp_diff_sum"] for r in rows]
    w = [r["match_outcome"] == ("loss" if flip else "win") for r in rows]
    return m, w
pooled = {"self": [], "exact": []}
for o in OPPS:
    for side in ("p1", "p2"):
        (ms, ws), (me, we) = load(f"{o}-self-{side}"), load(f"{o}-exact-{side}")
        pooled["self"] += ms; pooled["exact"] += me
        d = st.mean(me) - st.mean(ms)
        se = math.sqrt(st.variance(me) / len(me) + st.variance(ms) / len(ms))
        print(f"{o} {side}: self M {st.mean(ms):+.0f} wins {sum(ws)}/{len(ws)} | "
              f"exact M {st.mean(me):+.0f} wins {sum(we)}/{len(we)} | diff {d:+.0f} ± {1.96*se:.0f}")
a, b = pooled["exact"], pooled["self"]
d = st.mean(a) - st.mean(b); se = math.sqrt(st.variance(a) / len(a) + st.variance(b) / len(b))
print(f"pooled: self {st.mean(b):+.0f}, exact {st.mean(a):+.0f}, diff {d:+.1f} [{d-1.96*se:+.1f}, {d+1.96*se:+.1f}], n {len(b)}/{len(a)}")
