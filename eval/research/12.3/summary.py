#!/usr/bin/env python3
"""12.3 rule, from the exploiter's side. Order p1: the exploiter is P1. Order p2: it is P2,
so the row (written from P1, the ship+search) is flipped. Match wins are round-majority
(`match_outcome`), draws are non-wins, Wilson 95%. M is summed-HP margin, normal 95%.
Screen: an arm qualifies if its match-win lower bound > 0.50 in both orders; at most one arm,
by pooled M (tie: arm id). Partial: no arm qualifies, but an arm's M >= -150 in both orders."""
import json, math, statistics as st, sys
from pathlib import Path
CK = Path(__file__).resolve().parent / "ck"


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def cell(name):
    rows = [json.loads(l) for l in open(CK / name / "checkpoint.jsonl")]
    flip = name.endswith("p2")
    win = {"win": "loss", "loss": "win", "draw": "draw"} if flip else {"win": "win", "loss": "loss", "draw": "draw"}
    out = [win[r["match_outcome"]] for r in rows]
    m = [(-r["hp_diff_sum"] if flip else r["hp_diff_sum"]) for r in rows]
    n = len(rows); k = out.count("win"); lo, hi = wilson(k, n)
    mu = st.mean(m); se = st.stdev(m) / math.sqrt(n)
    return dict(n=n, wins=k, draws=out.count("draw"), lo=lo, hi=hi, M=mu, Mlo=mu - 1.96 * se, Mhi=mu + 1.96 * se)


def show(tag):
    res = {}
    for o in ("p1", "p2"):
        p = CK / f"{tag}-{o}" / "checkpoint.jsonl"
        if not p.is_file():
            return None
        c = cell(f"{tag}-{o}"); res[o] = c
        print(f"  {tag}-{o}: n={c['n']} match wins {c['wins']} ({c['wins']/c['n']:.3f}) [{c['lo']:.3f}, {c['hi']:.3f}] "
              f"draws {c['draws']}  M {c['M']:+.0f} [{c['Mlo']:+.0f}, {c['Mhi']:+.0f}]")
    return res


mode = sys.argv[1] if len(sys.argv) > 1 else "screen"
if mode == "screen":
    qual, part = [], []
    for arm in ("s34a2", "s34b2"):
        print(f"{arm} vs ship+search (seed 1)")
        r = show(f"screen-{arm}")
        if r is None:
            print("  missing"); continue
        pooled = (r["p1"]["M"] + r["p2"]["M"]) / 2
        print(f"  pooled M {pooled:+.0f}")
        if r["p1"]["lo"] > 0.5 and r["p2"]["lo"] > 0.5:
            qual.append((pooled, arm))
        elif r["p1"]["M"] >= -150 and r["p2"]["M"] >= -150:
            part.append(arm)
    if qual:
        pick = sorted(qual, key=lambda x: (-x[0], x[1]))[0][1]
        print(f"SCREEN: qualifies {[a for _, a in qual]}; pick for confirm: {pick}")
    elif part:
        print(f"SCREEN: no arm qualifies; partial {part} -> report to Henry")
    else:
        print("SCREEN: no arm qualifies, no partial -> line A closes at this recipe")
elif mode == "confirm":
    arm = sys.argv[2]
    print(f"{arm} vs ship+search (seed 2, new games)")
    r = show(f"confirm-{arm}")
    if r is not None:
        ok = r["p1"]["lo"] > 0.5 and r["p2"]["lo"] > 0.5
        print("FOUND: freeze as EXP1" if ok else "CONFIRM FAILS: report failure; no runner-up on this set")
elif mode == "diag":
    for arm in ("s34a2", "s34b2"):
        for t in ("plain", "s32"):
            print(f"{arm} vs {'plain ship' if t == 'plain' else 's32'} (diagnostic)")
            show(f"{t}-{arm}")
