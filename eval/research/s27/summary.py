"""Reviewer: s27 tournament table (pick, last, EMA mean M within each arm's tournament)."""
import glob, json, os

for f in sorted(glob.glob(os.path.join(os.path.dirname(__file__), "tournament", "*.tournament.json"))):
    d = json.load(open(f))
    m = d["mean_m"]
    live = [c for c in d["candidates"] if not c["ema"]]
    last = max(live, key=lambda c: c["step"])["name"]
    ema = [c["name"] for c in d["candidates"] if c["ema"]][0]
    p = d["pick"]
    print(f"{os.path.basename(f).split('.')[0]:20s} pick {p['step']/1e6:5.1f}M {p['mean_m']:+7.1f}  "
          f"last {m[last]:+7.1f}  ema {m[ema]:+7.1f}  episodes {d['episodes']}")
