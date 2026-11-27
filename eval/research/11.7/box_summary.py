#!/usr/bin/env python3
"""11.5 steps 2-3 and 11.7 step 3, from the rented box (box.sh). Every arm is compared with the
ship's own search cells on the same box at the same seed. M is the mean per-game HP difference
summed over rounds (normal 95%); pooled is the mean of the two opponents' differences.
Head-to-head: the candidate as P1 (p1) and as P2 (p2); its pooled M is (p1 - p2) / 2."""
import json, math, statistics as st, sys
from pathlib import Path
BOX = Path(__file__).resolve().parent / "box"
VM = Path(__file__).resolve().parent / "ck"
OPPS = ("ERHEA_PI", "Thunder2021")
rows = lambda p: [json.loads(l) for l in open(p)]


def stat(p):
    x = [g["hp_diff_sum"] for g in rows(p)]
    return st.mean(x), st.stdev(x) / len(x) ** 0.5, len(x)


def ci(m, se):
    return f"{m:+.0f} [{m - 1.96 * se:+.0f}, {m + 1.96 * se:+.0f}]"


def cell(name, opp):
    return BOX / f"{name}-{opp}" / "ck" / name / f"{opp}.jsonl"


def versus(arm, seed):
    out, diffs = [], []
    for opp in OPPS:
        (m, se, n), (b, bs, bn) = stat(cell(f"{arm}-s{seed}", opp)), stat(cell(f"base-s{seed}", opp))
        d, ds = m - b, math.hypot(se, bs); diffs.append((d, ds))
        out.append(f"{opp} M {ci(m, se)} n{n} vs base {b:+.0f} n{bn}: {ci(d, ds)}")
    pd = sum(d for d, _ in diffs) / 2; ps = math.hypot(*(s for _, s in diffs)) / 2
    return out, pd, ps, diffs


print("## Baseline (ship search 3,4,16) on the box")
for seed in (1, 2):
    for opp in OPPS:
        m, se, n = stat(cell(f"base-s{seed}", opp))
        print(f"seed {seed} {opp}: M {ci(m, se)} n{n}")
print("\n## 11.5 step 2 (seed 1), each candidate minus the box baseline")
pick = {}
for arm in ("H24", "N6", "K4"):
    out, pd, ps, _ = versus(arm, 1); pick[arm] = pd
    print(f"{arm}: " + "; ".join(out) + f"; pooled {ci(pd, ps)}")
best = max(pick, key=pick.get)
print(f"best by seed-1 pooled M: {best}")
print("\n## Step 3 confirms (seed 2): rule pooled >= +50 with CI excluding 0, neither opponent < -50")
for arm in (best, "Q1") + tuple(a for a in ("H24", "N6", "K4") if a != best):
    out, pd, ps, diffs = versus(arm, 2)
    ok = pd >= 50 and pd - 1.96 * ps > 0 and min(d for d, _ in diffs) >= -50
    tag = "" if arm in (best, "Q1") else " (not the pick; reported only)"
    print(f"{arm}{tag}: " + "; ".join(out) + f"; pooled {ci(pd, ps)} -> {'PASS' if ok else 'fail'} on bot rule")
print("\n## Head-to-head guard (pooled M >= 0)")
for arm in ("Q1", "Q2", "H24", "N6", "K4"):
    base = VM if arm == "Q1" else BOX
    p = [base / f"{arm}-p{k}" / "checkpoint.jsonl" if arm == "Q1"
         else BOX / f"{arm}-p{k}" / "ck" / f"{arm}-p{k}" / "checkpoint.jsonl" for k in (1, 2)]
    (m1, s1, n1), (m2, s2, n2) = stat(p[0]), stat(p[1])
    pm, ps = (m1 - m2) / 2, math.hypot(s1, s2) / 2
    print(f"{arm}: as P1 {m1:+.0f} n{n1}, as P2 {-m2:+.0f} n{n2}, pooled {ci(pm, ps)}"
          f"{' (VM)' if arm == 'Q1' else ''}")
