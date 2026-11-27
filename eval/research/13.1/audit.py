#!/usr/bin/env python3
"""Stage 14 BlackMamba audit (13.1): s42a-cont-d14-s102 + search, seed fixed before training. 12.5's audit
rule (M normal 95%, positive-HP games, round-majority wins with Wilson 95%), then 13.1's rule:
replicates if M >= -184 (+100 over the old ship + search -284); checkpoint luck if M <= -284; else
inconclusive. Context: s41c + search (the ship) -74, 11/30, 13/30."""
import json, math, statistics as st
from pathlib import Path
rows = [json.loads(l) for l in open(Path(__file__).resolve().parent / "bm/search/BlackMamba.jsonl")]
n = len(rows); x = [r["hp_diff_sum"] for r in rows]
m = st.mean(x); se = st.stdev(x) / math.sqrt(n)
k = sum(r["match_outcome"] == "win" for r in rows); pos = sum(v > 0 for v in x)
z = 1.96; p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); lo, hi = (c - h) / d, (c + h) / d
print(f"n {n}: M {m:+.0f} [{m - 1.96 * se:+.0f}, {m + 1.96 * se:+.0f}], positive-HP games {pos}/{n}, "
      f"round-majority wins {k}/{n} [{lo:.3f}, {hi:.3f}]")
print("demonstrated win-rate advantage" if lo > 0.5 else
      ("loss supported (upper bound below 0.50)" if hi < 0.5 else "inconclusive on win rate"))
print("13.1: " + ("THE RECIPE REPLICATES (M >= -184)" if m >= -184 else
                  ("CHECKPOINT LUCK (M <= -284)" if m <= -284 else "INCONCLUSIVE (-284 < M < -184)")))
print("s41c+search (ship, Stage 13): M -74, positive-HP 11/30, round-majority wins 13/30; old ship+search -284, 4/30, 8/30")
