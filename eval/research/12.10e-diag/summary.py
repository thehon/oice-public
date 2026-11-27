#!/usr/bin/env python3
"""12.10e-diag: mean end-of-match exploiter mass (EXP1 + s40a2 posterior weight after the last round)
per opponent, arm B's members in log mode. Rule (ticket 12.10d, pre-registered 2026-11-03): the 12.10e
screen opens only if the mass against EXP2 is at least 0.25 above the mass against each of the pick +
search, ERHEA_PI and Thunder2021. Otherwise line (c) closes and 12.11 is next."""
import json, statistics as st
from pathlib import Path
CK = Path(__file__).resolve().parent / "ck"
FILES = {"exp2": "exp2/checkpoint.jsonl", "pick": "pick/checkpoint.jsonl",
         "ERHEA_PI": "ERHEA_PI/ERHEA_PI.jsonl", "Thunder2021": "Thunder2021/Thunder2021.jsonl"}
mass = {}
for k, f in FILES.items():
    g = [json.loads(l) for l in open(CK / f)]
    m = [sum(x["round_results"][-1]["search_opponent_posterior_w"][1:]) for x in g]
    ev = [sum(r["search_opponent_posterior_events"] for r in x["round_results"]) for x in g]
    sk = [sum(r["search_opponent_posterior_skip"] for r in x["round_results"]) for x in g]
    mass[k] = st.mean(m)
    se = st.stdev(m) / len(m) ** 0.5
    print(f"{k}: n{len(g)} exploiter mass {mass[k]:.3f} (se {se:.3f}; min {min(m):.3f} max {max(m):.3f}); "
          f"events/game {st.mean(ev):.0f}, skips/game {st.mean(sk):.1f}; M {st.mean(x['hp_diff_sum'] for x in g):+.0f}")
gaps = {k: mass["exp2"] - mass[k] for k in ("pick", "ERHEA_PI", "Thunder2021")}
print("EXP2 minus: " + ", ".join(f"{k} {v:+.3f}" for k, v in gaps.items()))
if all(v >= 0.25 for v in gaps.values()):
    print("OPENS: the 12.10e screen (B-use), with Henry's rental go")
else:
    print("DOES NOT OPEN: the observed-action signal does not separate EXP2; line (c) closes, 12.11 next")
