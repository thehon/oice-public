#!/usr/bin/env python3
"""12.10a: the pick + shipped search against EXP2 under three opponent models (self, exact = EXP2,
exp1 = EXP1), lockstep, 200 per order, seed 3, all in one batch. Rows are from P1's side: EXP2 is P1
in the p1 cells, so the pick's M there is -M. Pooled M is the mean of the two orders. M is the mean
per-game HP difference summed over rounds (normal 95%); wins are round-majority (Wilson 95%).
Rule (ticket 12.10a, written before any data): exact - self pooled >= +300 with the lower bound > 0
-> 12.10b opens; < +100 or the interval includes 0 -> line (c) closes and 12.11 is next; otherwise
report to Henry."""
import json, math, statistics as st
from pathlib import Path
CK = Path(__file__).resolve().parent / "ck"
sys_rows = lambda p: [json.loads(l) for l in open(p)]


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def side(path, sign):  # the pick's per-game HP diffs and round-majority wins (draws non-wins)
    g = sys_rows(path)
    return [sign * x["hp_diff_sum"] for x in g], sum(x["match_outcome"] == ("win" if sign > 0 else "loss") for x in g), len(g)


def ms(x):
    return st.mean(x), st.stdev(x) / len(x) ** 0.5


ci = lambda m, s: f"{m:+.0f} [{m - 1.96 * s:+.0f}, {m + 1.96 * s:+.0f}]"
cells = {}
print("## The pick + search against EXP2, by the search's opponent model (the pick's side)")
for m in ("self", "exact", "exp1"):
    o = {}
    for order, sign in (("p1", -1), ("p2", 1)):
        x, w, n = side(CK / f"{m}-{order}" / "checkpoint.jsonl", sign)
        lo, hi = wilson(w, n); o[order] = ms(x)
        print(f"{m} {order}: M {ci(*o[order])} n{n}, pick wins {w}/{n} [{lo:.3f}, {hi:.3f}]")
    pm = (o["p1"][0] + o["p2"][0]) / 2; ps = math.hypot(o["p1"][1], o["p2"][1]) / 2
    cells[m] = o
    print(f"{m} pooled: M {ci(pm, ps)}")
print("\n## Differences from self (pooled over orders)")
verdict = None
for m in ("exact", "exp1"):
    d = sum(cells[m][k][0] - cells["self"][k][0] for k in ("p1", "p2")) / 2
    s = math.hypot(*(math.hypot(cells[m][k][1], cells["self"][k][1]) for k in ("p1", "p2"))) / 2
    per = ", ".join(f"{k} {cells[m][k][0] - cells['self'][k][0]:+.0f}" for k in ("p1", "p2"))
    print(f"{m} - self: {ci(d, s)} ({per})")
    if m == "exact":
        verdict = ("PASS: 12.10b opens" if d >= 300 and d - 1.96 * s > 0 else
                   "FAIL: line (c) closes, 12.11 next" if d < 100 or d - 1.96 * s <= 0 else
                   "BETWEEN: report to Henry")
print(f"rule (exact - self): {verdict}")
print("\n## Bot diagnostics: the pick + search, EXP1 model minus self model (100 games, seed 5, same box)")
ds = []
for opp in ("ERHEA_PI", "Thunder2021"):
    (a, sa), (b, sb) = ms(side(CK / "bexp1" / f"{opp}.jsonl", 1)[0]), ms(side(CK / "bself" / f"{opp}.jsonl", 1)[0])
    ds.append((a - b, math.hypot(sa, sb)))
    print(f"{opp}: self {ci(b, sb)}, exp1 {ci(a, sa)}, diff {ci(a - b, math.hypot(sa, sb))}")
print(f"pooled diff: {ci(sum(d for d, _ in ds) / 2, math.hypot(*(s for _, s in ds)) / 2)}")
