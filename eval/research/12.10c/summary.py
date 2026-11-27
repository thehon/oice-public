#!/usr/bin/env python3
"""12.10c: the 12.10b population opponent model (A = self:1,EXP1:1; B = self:2,EXP1:1,s40a2:1) against
self (the shipped search), one box, one batch. Rows are from P1's side, so the pick's M in a cell where
the pick is P2 is +M and where it is P1 against EXP2 is -M. Pooled M is the mean of the two orders. M is
the mean per-game HP difference summed over rounds (normal 95%); wins are round-majority (Wilson 95%).
Rule (ticket 12.10, pre-registered 2026-11-02, before 12.10b existed). An arm passes if all hold:
  against EXP2 (seed 4, 200 per order) arm - self >= +150 pooled with the lower bound > 0;
  against the bots (ERHEA_PI, Thunder2021, 100 each, seed 6) arm - self >= -50 pooled;
  head to head against the pick + search (seed 4, 200 per order) pooled M >= 0.
Pick at most one by EXP2 M (tie: A). None passes but one meets the EXP2 bar -> online inference.
Neither meets the EXP2 bar -> line (c) closes, 12.11 next."""
import json, math, statistics as st
from pathlib import Path
CK = Path(__file__).resolve().parent / "ck"
ARMS = ("A", "B")


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def side(path, sign):  # the pick's per-game HP diffs and round-majority wins (draws non-wins)
    g = [json.loads(l) for l in open(path)]
    return [sign * x["hp_diff_sum"] for x in g], sum(x["match_outcome"] == ("win" if sign > 0 else "loss") for x in g), len(g)


def ms(x):
    return st.mean(x), st.stdev(x) / len(x) ** 0.5


ci = lambda m, s: f"{m:+.0f} [{m - 1.96 * s:+.0f}, {m + 1.96 * s:+.0f}]"


def orders(prefix, signs):
    o = {}
    for order, sign in zip(("p1", "p2"), signs):
        x, w, n = side(CK / f"{prefix}-{order}" / "checkpoint.jsonl", sign)
        lo, hi = wilson(w, n); o[order] = ms(x)
        print(f"{prefix} {order}: M {ci(*o[order])} n{n}, wins {w}/{n} [{lo:.3f}, {hi:.3f}]")
    pm = (o["p1"][0] + o["p2"][0]) / 2; ps = math.hypot(o["p1"][1], o["p2"][1]) / 2
    print(f"{prefix} pooled: M {ci(pm, ps)}")
    return o, (pm, ps)


def diff(a, b):  # pooled over the two cells of each, independent normal
    d = sum(a[k][0] - b[k][0] for k in a) / len(a)
    s = math.hypot(*(math.hypot(a[k][1], b[k][1]) for k in a)) / len(a)
    return d, s


print("## Against EXP2 (the pick's side)")
exp2 = {m: orders(m, (-1, 1))[0] for m in ("self",) + ARMS}
print("\n## Bots (the pick's side)")
bots = {}
for m in ("self",) + ARMS:
    bots[m] = {}
    for opp in ("ERHEA_PI", "Thunder2021"):
        x, w, n = side(CK / f"b{m}" / f"{opp}.jsonl", 1)
        bots[m][opp] = ms(x)
        lo, hi = wilson(w, n)
        print(f"b{m} {opp}: M {ci(*bots[m][opp])} n{n}, wins {w}/{n} [{lo:.3f}, {hi:.3f}]")
print("\n## Head to head against the pick + search (the arm's side: P1 in p1, P2 in p2)")
h2h = {m: orders(f"h2h{m}", (1, -1))[1] for m in ARMS}
print("\n## Rule")
passed, exp2_bar = {}, []
for m in ARMS:
    de, se = diff(exp2[m], exp2["self"]); db, sb = diff(bots[m], bots["self"]); hm, hs = h2h[m]
    ok_e = de >= 150 and de - 1.96 * se > 0; ok_b = db >= -50; ok_h = hm >= 0
    print(f"{m}: EXP2 {ci(de, se)} {'ok' if ok_e else 'FAIL'}; bots {ci(db, sb)} {'ok' if ok_b else 'FAIL'}; "
          f"head to head {ci(hm, hs)} {'ok' if ok_h else 'FAIL'}")
    if ok_e: exp2_bar.append(m)
    if ok_e and ok_b and ok_h: passed[m] = sum(exp2[m][k][0] for k in ("p1", "p2")) / 2
if passed:
    pick = sorted(passed, key=lambda m: (-passed[m], m))[0]
    print(f"PASS: {pick} (EXP2 M {passed[pick]:+.0f}) earns a BlackMamba audit in a new stage, with Henry's go")
elif exp2_bar:
    print(f"NONE PASSES; {exp2_bar} meet the EXP2 bar -> online inference (scoped by the reviewer)")
else:
    print("NONE MEETS THE EXP2 BAR: line (c) closes, 12.11 (option b) next")
