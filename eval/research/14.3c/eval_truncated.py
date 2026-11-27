"""14.3c searched cells under the blind stopping rule (ticket, fixed 10:20 UTC 2026-11-10).

The searched cells stopped at 14:00 UTC. Each searched cell is scored on its first
N games (checkpoint.jsonl rows are appended in game order), N = the smallest
completed count across the 48 searched cells. Plain cells keep all 100 games.
Otherwise the frozen eval_summary.py scoring. Writes summary.json.
"""
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eval_summary as es  # noqa: E402

base = HERE / "eval"
ck = base / "ck"
counts = {p.parent.name: len([x for x in p.read_text().splitlines() if x.strip()])
          for p in ck.glob("s-*/checkpoint.jsonl")}
assert len(counts) == 48, len(counts)
N = min(counts.values())
orig = es.margins
es.margins = lambda path, idx: (orig(path, idx)[:N] if path.parent.name.startswith("s-")
                                else orig(path, idx))
out = {"rule": "searched cells: first N games each, N = min completed at the 14:00 UTC stop; plain: all 100",
       "searched_n": N, "searched_counts": dict(sorted(counts.items())),
       "cells": {}, "arms": {}, "contrasts": {}, "seed_sd": es.SEED_SD}
for mode, label in es.MODES.items():
    out["cells"][label] = {a: {f: es.cell(ck, f"{mode}-{a}-{f}") for f in es.FAMS} for a in es.ARMS}
    want = N if mode == "s" else 100
    assert all(c[s][-1] == want for a in es.ARMS for c in out["cells"][label][a].values()
               for s in ("seat0", "seat1")), label
    vals = {a: [out["cells"][label][a][f]["pooled"] for f in es.FAMS] for a in es.ARMS}
    out["arms"][label] = {a: round(statistics.mean(vals[a]), 1) for a in es.ARMS}
    out["contrasts"][label] = {
        "primary_targeted_minus_ordinary": es.contrast(vals["s44b"], vals["s44a"]),
        "secondary_targeted_minus_broad": es.contrast(vals["s44b"], vals["s44c"]),
        "broad_minus_ordinary": es.contrast(vals["s44c"], vals["s44a"]),
    }
    print(f"== {label} ({want} games per seat order)")
    print(f"{'':6s}" + "".join(f"{f:>8s}" for f in es.FAMS) + "    mean")
    for a in es.ARMS:
        print(f"{a:6s}" + "".join(f"{v:8.1f}" for v in vals[a]) + f"  {out['arms'][label][a]:6.1f}")
    for key, c in out["contrasts"][label].items():
        print(f"  {key}: {c['mean']:+.1f} [{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}] "
              f"{c['families_positive']}/8 positive {c['per_family']}")
(base / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
