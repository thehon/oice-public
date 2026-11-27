#!/usr/bin/env python3
"""16.11d step 2 scorer (reviewer). Frozen rule: for each of EXP1, s43 (8 attackers pooled) and ship self-play,
the soup minus the ship (Welch, 95%) must have a lower bound of at least -50 HP. Any failure: STOP.
A missing or short cell: PARTIAL (never a pass)."""
import importlib.util
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("s1610", HERE.parent / "16.10" / "score.py")
s = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s)
FAM = ["s43a", "s43b", "s43c", "s43d", "s43e", "s43f", "s43g", "s43h"]
ITEMS = {"EXP1": ([("E1", None)], 100), "s43": ([("A", f) for f in FAM], 25), "self-play": ([("SP", None)], 50)}


def names(prefix, fam, arm):
    return [f"{prefix}-{arm}-{fam + '-' if fam else ''}p{k}" for k in (1, 2)]


def main(root=HERE / "sim"):
    out, partial, ok = {"items": {}}, [], True
    for item, (parts, n) in ITEMS.items():
        vals = {}
        for arm in ("K", "S"):
            v = []
            for prefix, fam in parts:
                got = s.cells(root, names(prefix, fam, arm), n, partial)
                v.extend(got or [])
            vals[arm] = v
        if not vals["K"] or not vals["S"]:
            ok = False
            continue
        d = s.welch(vals["K"], vals["S"])
        out["items"][item] = {"soup": statistics.fmean(vals["K"]), "ship": statistics.fmean(vals["S"]),
                              "games": [len(vals["K"]), len(vals["S"])], "soup-ship": d, "pass": d[1] >= -50}
    out["partial"] = partial
    if partial or len(out["items"]) < 3:
        out["verdict"] = "PARTIAL"
    else:
        out["verdict"] = "PASS" if all(i["pass"] for i in out["items"].values()) else "STOP"
    (root.parent / "sim_score.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "sim")
