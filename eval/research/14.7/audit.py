#!/usr/bin/env python3
"""14.7 BlackMamba audit scorer (reviewer), frozen before any game. Rule in ARCHITECTURE_IMPLEMENTATION 14.7.
Primary: X - S on M (hp_diff_sum per game), Welch 95% interval, unpaired (same seed does not pair a clocked bot).
  BETTER        lower bound > 0
  WORSE         upper bound < 0
  INCONCLUSIVE  otherwise
Reported for each arm: M with 95% interval, positive-HP games, round-majority wins with Wilson 95%
(draws are non-wins; a demonstrated win-rate advantage over BlackMamba needs the lower bound above 0.50).
Context only: S against the 13.2 ship result (-114, seed 2, other host)."""
import json, math, statistics as st, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent


def load(arm):
    rows = [json.loads(l) for l in open(HERE / "bm" / arm / "BlackMamba.jsonl") if l.strip()]
    if len(rows) != 100:
        sys.exit(f"{arm}: {len(rows)} games, the contract is 100")
    return rows


def arm_stats(rows, label):
    n = len(rows); x = [r["hp_diff_sum"] for r in rows]
    m = st.mean(x); se = st.stdev(x) / math.sqrt(n)
    k = sum(r["match_outcome"] == "win" for r in rows); pos = sum(v > 0 for v in x)
    z = 1.96; p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    out = {"n": n, "M": m, "M_ci": [m - z * se, m + z * se], "positive_hp": pos, "wins": k,
           "wins_wilson": [(c - h) / d, (c + h) / d]}
    print(f"{label}: M {m:+.0f} [{m - z * se:+.0f}, {m + z * se:+.0f}], positive-HP {pos}/{n}, "
          f"round-majority wins {k}/{n} [{out['wins_wilson'][0]:.3f}, {out['wins_wilson'][1]:.3f}]")
    return out, x


s, xs = arm_stats(load("S"), "S ship (T 2)")
x, xx = arm_stats(load("X"), "X extend 4,32 (T 4)")
d = x["M"] - s["M"]
se = math.sqrt(st.variance(xs) / len(xs) + st.variance(xx) / len(xx))
lo, hi = d - 1.96 * se, d + 1.96 * se
verdict = "BETTER" if lo > 0 else ("WORSE" if hi < 0 else "INCONCLUSIVE")
for a, name in ((s, "S"), (x, "X")):
    w = a["wins_wilson"]
    a["win_rate"] = ("demonstrated advantage" if w[0] > 0.5 else
                     "loss supported" if w[1] < 0.5 else "inconclusive")
out = {"S": s, "X": x, "X-S": [d, lo, hi], "verdict": verdict,
       "context": "13.2 ship+search (seed 2, other host): M -114 [-186, -41], 37/100 wins"}
print(f"X - S: {d:+.0f} [{lo:+.0f}, {hi:+.0f}]  -> {verdict}")
print(f"win rate: S {s['win_rate']}, X {x['win_rate']}")
json.dump(out, open(HERE / "score.json", "w"), indent=2)
