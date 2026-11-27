"""Plain half of the frozen 14.3c summary; searched cells are not read."""
import json, statistics, sys
from pathlib import Path
sys.path.insert(0, "/root/oice"); sys.path.insert(0, "/root/oice/eval/research/14.3c")
import eval_summary as es
ck = Path("/root/oice/eval/research/14.3c/eval/ck")
cells = {a: {f: es.cell(ck, f"pl-{a}-{f}") for f in es.FAMS} for a in es.ARMS}
assert all(c[s][-1] == 100 for a in cells for c in cells[a].values() for s in ("seat0", "seat1"))
vals = {a: [cells[a][f]["pooled"] for f in es.FAMS] for a in es.ARMS}
out = {"cells": cells, "arms": {a: round(statistics.mean(vals[a]), 1) for a in es.ARMS},
       "contrasts": {"primary_targeted_minus_ordinary": es.contrast(vals["s44b"], vals["s44a"]),
                     "secondary_targeted_minus_broad": es.contrast(vals["s44b"], vals["s44c"]),
                     "broad_minus_ordinary": es.contrast(vals["s44c"], vals["s44a"])}}
print(f"{'':6s}" + "".join(f"{f:>8s}" for f in es.FAMS) + "    mean")
for a in es.ARMS:
    print(f"{a:6s}" + "".join(f"{v:8.1f}" for v in vals[a]) + f"  {out['arms'][a]:6.1f}")
for k, c in out["contrasts"].items():
    print(f"  {k}: {c['mean']:+.1f} [{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}] {c['families_positive']}/8 positive  {c['per_family']}")
Path("/root/plain_summary.json").write_text(json.dumps(out, indent=2) + "\n")
