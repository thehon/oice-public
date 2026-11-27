#!/usr/bin/env python3
"""12.4b ship-candidate screen, as fixed in ARCHITECTURE_IMPLEMENTATION 12.4b (written before any
12.4b data). The candidate is s34a2 (EXP1) with the shipped search; s34b2 gets the same numbers,
reported, not gated. Lockstep rows are written from P1 (--weights); a cell ending in p2 is flipped
to the candidate's side. Match wins are round-majority (`match_outcome`), draws non-wins, Wilson
95%; M is the summed-HP margin, normal 95%.
 1. vs ship+search: the candidate's match-win lower bound > 0.50 in both orders.
 2. ERHEA_PI and Thunder2021, this batch: the candidate's pooled M (mean over the two) >= the
    ship's pooled M, and neither opponent's candidate-minus-ship difference below -50.
 3. Plain panel v4 retention (12.4 screen 4's bars, from the run branch; already observed in
    12.4 before this rule was written, restated here so the verdict is complete)."""
import json, math, statistics as st, sys
from pathlib import Path
S124 = Path(__file__).resolve().parents[1] / "12.4" / "summary.py"
CK = Path(__file__).resolve().parent / "ck"
RUNS = {"ship": "s23-gen2-d8-s77", "a2": "s34a2-exp-shipsearch-s95", "b2": "s34b2-exp-shipsearch-s32-s95"}
OPPS = ("ERHEA_PI", "Thunder2021")


def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def h2h(name):
    rows = [json.loads(l) for l in open(CK / name / "checkpoint.jsonl")]
    flip = name.endswith("p2")
    out = [({"win": "loss", "loss": "win"}.get(r["match_outcome"], r["match_outcome"]) if flip
            else r["match_outcome"]) for r in rows]
    m = [(-r["hp_diff_sum"] if flip else r["hp_diff_sum"]) for r in rows]
    n = len(rows); k = out.count("win"); lo, hi = wilson(k, n)
    return n, k, lo, hi, st.mean(m), st.stdev(m) / math.sqrt(n)


def bot_m(who, opp):
    x = [json.loads(l)["hp_diff_sum"] for l in open(CK / who / f"{opp}.jsonl")]
    return st.mean(x), st.stdev(x) / math.sqrt(len(x)), len(x)


def show(tag, r):
    for o, (n, k, lo, hi, mu, se) in r.items():
        print(f"  {tag}-{o}: match wins {k}/{n} [{lo:.3f}, {hi:.3f}]  M {mu:+.0f} [{mu-1.96*se:+.0f}, {mu+1.96*se:+.0f}]")


ok = {}
print("Screen 1: vs ship+search, both searching (candidate's side), seed 3")
for who in ("a2", "b2"):
    r = {o: h2h(f"{who}-ship-{o}") for o in ("p1", "p2")}
    show(who, r)
    if who == "a2": ok[1] = all(v[2] > 0.5 for v in r.values())
print("Diagnostic: s34a2+search vs s34a2 plain (searcher's side)")
show("a2-self", {o: h2h(f"a2-self-{o}") for o in ("p1", "p2")})
print("Screen 2: outside development opponents, this batch, seed 3")
bots = {who: {opp: bot_m(who, opp) for opp in OPPS}
        for who in ("ship", "a2", "b2", "ship-plain", "a2-plain", "b2-plain")}
for who, v in bots.items():
    print(f"  {who}: " + "; ".join(f"{o} M {m:+.0f} ±{1.96*s:.0f} n{n}" for o, (m, s, n) in v.items())
          + f"; pooled {st.mean(x[0] for x in v.values()):+.0f}")
for who in ("a2", "b2", "a2-plain", "b2-plain"):
    base = "ship-plain" if who.endswith("plain") else "ship"
    diffs = {o: bots[who][o][0] - bots[base][o][0] for o in OPPS}
    pooled = st.mean(diffs.values())
    print(f"  {who} minus {base}: " + ", ".join(f"{o} {d:+.0f}" for o, d in diffs.items()) + f"; pooled {pooled:+.0f}")
    if who == "a2": ok[2] = pooled >= 0 and min(diffs.values()) >= -50
print("Screen 3: plain panel v4 retention (12.4 screen 4's bars, from the run branches)")
g = {"__file__": str(S124)}  # 12.4's panel reader, unchanged (its definitions only)
exec(compile(S124.read_text().split("\nok = {}")[0], str(S124), "exec"), g)
pan = {who: g["panel"](run) for who, run in RUNS.items()}
for who, p in pan.items():
    print(f"  {who}: " + "; ".join(f"seat {s} mean {v['mean']:+.0f} held-out {v['held']:+.0f} bot8 {v['bot8']:+.0f}"
                                   for s, v in p.items()))
ok[3] = all(pan["a2"][s]["mean"] >= pan["ship"][s]["mean"] - 50 and pan["a2"][s]["bot8"] >= pan["ship"][s]["bot8"] - 100
            for s in (0, 1))
print("SCREENS: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in sorted(ok.items()))
      + (" -> replication (12.5b), then the boss audit with Henry's go" if all(ok.values()) else " -> report to Henry"))
