#!/usr/bin/env python3
"""12.11: the defender s41a (pick continued 100M, pool + EXP2) and its matched control s41c, each with
the shipped search, against the pick + search rerun in the same batch (ref). Rule (ARCHITECTURE_IMPLEMENTATION
12.11, pre-registered 2026-11-03 before any run). A candidate passes if all hold:
  1. against EXP2 (lockstep, 200 per order, seed 10) candidate - ref >= +150 pooled, lower bound > 0;
  2. bots (ERHEA_PI, Thunder2021, 100 each, seed 11) candidate - ref >= -50 pooled, neither below -100;
  3. head to head against the pick + search (seed 10, 200 per order) pooled M >= 0;
  4. plain panel v4 (run branches): mean no more than 50 below the pick's, bot8 no more than 100 below,
     in each seat.
Pick at most one by screen-1 M (tie: s41a). s41a - s41c is reported on screens 1-3.
M is the mean per-game HP difference summed over rounds (normal 95%); wins are round-majority (Wilson 95%)."""
import json, math, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent
CK = HERE / "ck"
S127 = HERE.parent / "12.7" / "recipe.py"
g = {"__file__": str(S127)}  # 12.7's panel reader (run branch, or vm-panels/ for a hung box panel)
exec(compile(S127.read_text().split("\ndiffs, d14 = [], {}")[0], str(S127), "exec"), g)
CANDS = ("s41a", "s41c")
RUN = {"s41a": "s41a-def-exp2-d14-s101", "s41c": "s41c-ctl-d14-s101", "ref": "s39d-gen2-d14-s77"}


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def side(path, sign):  # the named side's per-game HP diffs and round-majority wins (draws non-wins)
    rows = [json.loads(l) for l in open(path)]
    return [sign * x["hp_diff_sum"] for x in rows], sum(x["match_outcome"] == ("win" if sign > 0 else "loss") for x in rows), len(rows)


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


def diff(a, b, keys=None):  # mean over cells of a - b, independent normal
    keys = keys or list(a)
    d = sum(a[k][0] - b[k][0] for k in keys) / len(keys)
    s = math.hypot(*(math.hypot(a[k][1], b[k][1]) for k in keys)) / len(keys)
    return d, s


print("## Against EXP2 (the searching side: P2 in p1, P1 in p2)")
exp2 = {m: orders(m, (-1, 1))[0] for m in ("ref",) + CANDS}
print("\n## Bots (the searching side)")
bots = {}
for m in ("ref",) + CANDS:
    bots[m] = {}
    for opp in ("ERHEA_PI", "Thunder2021"):
        x, w, n = side(CK / f"b{m}" / f"{opp}.jsonl", 1)
        bots[m][opp] = ms(x); lo, hi = wilson(w, n)
        print(f"b{m} {opp}: M {ci(*bots[m][opp])} n{n}, wins {w}/{n} [{lo:.3f}, {hi:.3f}]")
print("\n## Head to head against the pick + search (the candidate: P1 in p1, P2 in p2)")
h2h = {m: orders(f"h2h{m}", (1, -1)) for m in CANDS}
print("\n## Plain panel v4 (two seats)")
pan = {m: g["panel"](RUN[m]) for m in ("ref",) + CANDS}
for m in ("ref",) + CANDS:
    print(f"{RUN[m]}: " + "; ".join(f"seat{s} mean {pan[m][s]['mean']:+.0f} held {pan[m][s]['held']:+.0f} "
                                    f"bot8 {pan[m][s]['bot8']:+.0f}" for s in (0, 1)))
print("\n## Rule")
passed = {}
for m in CANDS:
    de, se = diff(exp2[m], exp2["ref"]); db, sb = diff(bots[m], bots["ref"]); hm, hs = h2h[m][1]
    per = {o: bots[m][o][0] - bots["ref"][o][0] for o in ("ERHEA_PI", "Thunder2021")}
    pd = {s: (pan[m][s]["mean"] - pan["ref"][s]["mean"], pan[m][s]["bot8"] - pan["ref"][s]["bot8"]) for s in (0, 1)}
    ok1 = de >= 150 and de - 1.96 * se > 0
    ok2 = db >= -50 and min(per.values()) >= -100
    ok3 = hm >= 0
    ok4 = all(a >= -50 and b >= -100 for a, b in pd.values())
    print(f"{m}: 1 EXP2 {ci(de, se)} {'ok' if ok1 else 'FAIL'}; "
          f"2 bots {ci(db, sb)} (ERHEA_PI {per['ERHEA_PI']:+.0f}, Thunder2021 {per['Thunder2021']:+.0f}) {'ok' if ok2 else 'FAIL'}; "
          f"3 head to head {ci(hm, hs)} {'ok' if ok3 else 'FAIL'}; "
          f"4 panel " + ", ".join(f"seat{s} mean {a:+.0f} bot8 {b:+.0f}" for s, (a, b) in pd.items())
          + f" {'ok' if ok4 else 'FAIL'}")
    if ok1 and ok2 and ok3 and ok4:
        passed[m] = de
print("\n## s41a - s41c (EXP2's effect beyond continuation)")
da, sa = diff(exp2["s41a"], exp2["s41c"]); print(f"1 EXP2 {ci(da, sa)}")
da, sa = diff(bots["s41a"], bots["s41c"]); print(f"2 bots {ci(da, sa)}")
print(f"3 head to head {ci(h2h['s41a'][1][0] - h2h['s41c'][1][0], math.hypot(h2h['s41a'][1][1], h2h['s41c'][1][1]))}")
if passed:
    pick = sorted(passed, key=lambda m: (-passed[m], m))[0]
    note = " (the control: the gain is the continuation, not EXP2)" if pick == "s41c" and "s41a" not in passed else ""
    print(f"PASS: {pick}{note} -> a BlackMamba audit in a new stage, with Henry's go")
else:
    print("NONE PASSES: line (b) closes; 12.12 (option a: the pick plain as a ship candidate) next")
