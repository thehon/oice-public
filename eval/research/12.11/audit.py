#!/usr/bin/env python3
"""13 (new stage) BlackMamba audit of s41c + search (12.11 pass), scored by 12.5's audit rule (fixed before data). M (summed-HP margin, normal
95%), positive-HP games, round-majority match wins (draws non-wins, Wilson 95%). A demonstrated
win-rate advantage needs the Wilson lower bound above 0.50; otherwise inconclusive or a loss as the
data support. The recorded ship+search audit: M -284, 4/30 positive-HP games, 8/30 match wins; pick+search (12.7) -651, 0/30, 0/30."""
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
print("ship+search (recorded): M -284, positive-HP 4/30, round-majority wins 8/30")
print("pick+search (12.7 audit): M -651, positive-HP 0/30, round-majority wins 0/30")
