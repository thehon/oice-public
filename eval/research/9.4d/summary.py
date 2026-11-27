#!/usr/bin/env python3
"""9.4d review: per-entry summary of 30-game rows (M with a normal 95%, games ahead, HP lost)."""
import json, statistics as st, sys
from pathlib import Path
for path in sorted(Path(sys.argv[1] if len(sys.argv) > 1 else "eval/research/9.4d/sample").glob("*.jsonl")):
    rows = [json.loads(l) for l in open(path)]
    m = [r["hp_diff_sum"] for r in rows]
    se = st.stdev(m) / len(m) ** 0.5 if len(m) > 1 else float("nan")
    print(f"| {path.stem} | {len(rows)} | {sum(1 for x in m if x > 0)} | {st.mean(m):+.0f} ± {1.96*se:.0f} | {min(m):+.0f} | "
          f"{st.mean(r['hp_lost'] for r in rows):.0f} | {st.mean(r['episode_length'] for r in rows):.0f} |")
