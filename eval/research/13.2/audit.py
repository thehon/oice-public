#!/usr/bin/env python3
"""Stage 15 BlackMamba audit (13.2): the ship s41c + search, 100 games, seed 2. 12.5's audit rule, then
13.2's: holds if M >= -184 (+100 over the old ship + search -284); mostly luck if M <= -284; else
inconclusive. The 130-game pool with Stage 13's 30 games (seed 1) is context only."""
import json, math, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent


def score(rows, label):
    n = len(rows); x = [r["hp_diff_sum"] for r in rows]
    m = st.mean(x); se = st.stdev(x) / math.sqrt(n)
    k = sum(r["match_outcome"] == "win" for r in rows); pos = sum(v > 0 for v in x)
    z = 1.96; p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); lo, hi = (c - h) / d, (c + h) / d
    print(f"{label} n {n}: M {m:+.0f} [{m - 1.96 * se:+.0f}, {m + 1.96 * se:+.0f}], positive-HP games {pos}/{n}, "
          f"round-majority wins {k}/{n} [{lo:.3f}, {hi:.3f}]")
    return m, lo, hi


new = [json.loads(l) for l in open(HERE / "bm/search/BlackMamba.jsonl")]
m, lo, hi = score(new, "seed 2 (the audit)")
print("demonstrated win-rate advantage" if lo > 0.5 else
      ("loss supported (upper bound below 0.50)" if hi < 0.5 else "inconclusive on win rate"))
print("13.2: " + ("THE SHIP'S RESULT HOLDS (M >= -184)" if m >= -184 else
                  ("THE -74 WAS MOSTLY LUCK (M <= -284)" if m <= -284 else "INCONCLUSIVE (-284 < M < -184)")))
old = [json.loads(l) for l in open(HERE.parent / "12.11/bm/search/BlackMamba.jsonl")]
score(old + new, "context: seeds 1+2 pooled")
print("old ship+search (9.4c): M -284, 4/30, 8/30; s42a+search (Stage 14) -428, 3/30, 3/30")
