#!/usr/bin/env python3
"""12.4 screens, as fixed in ARCHITECTURE_IMPLEMENTATION 12.4 (written before any 12.4 data).
Lockstep rows are written from P1 (--weights); a cell ending in p2 is flipped to the searcher's
side. Match wins are round-majority (`match_outcome`), draws non-wins, Wilson 95%; M is the
summed-HP margin, normal 95%.
 1. vs EXP1: the defender's match-win lower bound > 0.50 in both orders.
 2. vs ship+search: pooled M = (M_p1 + M_p2) / 2 >= 0.
 3. ERHEA_PI and Thunder2021, this batch: the defender's pooled M (mean over the two) >= the
    ship's pooled M, and neither opponent's defender-minus-ship difference below -50.
 4. Plain panel v4 from the run branches. "Panel mean" is read literally as the mean over all
    v4 members, per seat (fixed here before data): no more than 50 below the original ship's,
    and bot8 no more than 100 below the ship's, in each seat. The held-out mean and the
    differences from the fresh matched control s35c are reported beside it.
The control s35c gets the same numbers, reported, not gated."""
import json, math, statistics as st, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
CK = Path(__file__).resolve().parent / "ck"
RUNS = {"def": "s35-def-exp1-d8-s75", "ctl": "s35c-ctl-d8-s75", "ship": "s23-gen2-d8-s77"}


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
    mu = st.mean(m); se = st.stdev(m) / math.sqrt(n)
    return n, k, lo, hi, mu, se


def bot_m(who, opp):
    x = [json.loads(l)["hp_diff_sum"] for l in open(CK / who / f"{opp}.jsonl")]
    return st.mean(x), st.stdev(x) / math.sqrt(len(x)), len(x)


def panel(run):
    members = json.loads((ROOT / "eval/panel/v4.json").read_text())
    held = set(members["sets"]["held_out"])
    ids = [m["id"] for m in members["members"]]
    out = {}
    for seat in (0, 1):
        vals, hv, b8 = [], [], None
        for mid in ids:
            ref = f"origin/run/{run}:eval/panel-reports/v4/{run}/{mid}-seat{seat}.json"
            d = json.loads(subprocess.check_output(["git", "show", ref], cwd=ROOT))
            v = float(d["results"]["hp_differential"]["mean"])
            vals.append(v)
            if mid in held: hv.append(v)
            if mid == "bot8": b8 = v
        out[seat] = dict(mean=st.mean(vals), held=st.mean(hv), bot8=b8)
    return out


ok = {}
print("Screen 1: vs EXP1 (searcher's side)")
for who in ("def", "ctl"):
    r = {o: h2h(f"{who}-exp1-{o}") for o in ("p1", "p2")}
    for o, (n, k, lo, hi, mu, se) in r.items():
        print(f"  {who}-{o}: match wins {k}/{n} [{lo:.3f}, {hi:.3f}]  M {mu:+.0f} [{mu-1.96*se:+.0f}, {mu+1.96*se:+.0f}]")
    if who == "def": ok[1] = all(v[2] > 0.5 for v in r.values())
print("Screen 2: vs ship+search (searcher's side)")
for who in ("def", "ctl"):
    r = {o: h2h(f"{who}-ship-{o}") for o in ("p1", "p2")}
    for o, (n, k, lo, hi, mu, se) in r.items():
        print(f"  {who}-{o}: match wins {k}/{n} [{lo:.3f}, {hi:.3f}]  M {mu:+.0f} [{mu-1.96*se:+.0f}, {mu+1.96*se:+.0f}]")
    pooled = (r["p1"][4] + r["p2"][4]) / 2
    pse = math.hypot(r["p1"][5], r["p2"][5]) / 2
    print(f"  {who} pooled M {pooled:+.0f} [{pooled-1.96*pse:+.0f}, {pooled+1.96*pse:+.0f}]")
    if who == "def": ok[2] = pooled >= 0
print("Screen 3: outside development opponents, this batch (all with search)")
bots = {who: {opp: bot_m(who, opp) for opp in ("ERHEA_PI", "Thunder2021")} for who in ("ship", "def", "ctl")}
for who in ("ship", "def", "ctl"):
    print("  " + who + ": " + "; ".join(f"{o} M {m:+.0f} ±{1.96*s:.0f} n{n}" for o, (m, s, n) in bots[who].items())
          + f"; pooled {st.mean(v[0] for v in bots[who].values()):+.0f}")
for who in ("def", "ctl"):
    diffs = {o: bots[who][o][0] - bots["ship"][o][0] for o in ("ERHEA_PI", "Thunder2021")}
    pooled = st.mean(diffs.values())
    print(f"  {who} minus ship: " + ", ".join(f"{o} {d:+.0f}" for o, d in diffs.items()) + f"; pooled {pooled:+.0f}")
    if who == "def": ok[3] = pooled >= 0 and min(diffs.values()) >= -50
print("Screen 4: plain panel v4 from the run branches (per seat)")
pan = {who: panel(run) for who, run in RUNS.items()}
for who in ("ship", "def", "ctl"):
    print("  " + who + ": " + "; ".join(f"seat {s} mean {v['mean']:+.0f} held-out {v['held']:+.0f} bot8 {v['bot8']:+.0f}"
                                     for s, v in pan[who].items()))
ok[4] = all(pan["def"][s]["mean"] >= pan["ship"][s]["mean"] - 50 and pan["def"][s]["bot8"] >= pan["ship"][s]["bot8"] - 100
            for s in (0, 1))
for s in (0, 1):
    print(f"  def minus ctl, seat {s}: mean {pan['def'][s]['mean']-pan['ctl'][s]['mean']:+.0f}, "
          f"held-out {pan['def'][s]['held']-pan['ctl'][s]['held']:+.0f}, bot8 {pan['def'][s]['bot8']-pan['ctl'][s]['bot8']:+.0f}")
print("SCREENS: " + ", ".join(f"{k} {'pass' if v else 'FAIL'}" for k, v in sorted(ok.items()))
      + (" -> 12.5" if all(ok.values()) else " -> report to Henry"))
