"""14.3c canary evaluation summary (reviewer). Reads eval/ck, as frozen in the ticket.

M is hp_diff_sum from the s44 arm's side, re-scored from round_results with
self_index 0 in order p1 and 1 in order p2 (the 14.0b phase 2 scoring). Each
family's M is the mean of the two seat means. An arm's score is the
equal-weight mean over the 8 s43 families, plain and searched separately.
Primary: s44b - s44a. Secondary: s44b - s44c. Each with a paired
family-level 95% interval (8 families, t at 7 df).

usage: .venv/bin/python eval/research/14.3c/eval_summary.py [eval_dir]
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.bridge_scoring import score_rounds  # noqa: E402
from tools.eval_bridge import mean_interval  # noqa: E402

ARMS = ["s44a", "s44b", "s44c"]
FAMS = ["s43a", "s43b", "s43c", "s43d", "s43e", "s43f", "s43g", "s43h"]
MODES = {"s": "searched", "pl": "plain"}
T7 = 2.364624
SEED_SD = 228


def margins(path, self_index):
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return [score_rounds(r["round_results"], expected_rounds=3, self_index=self_index)["hp_diff_sum"]
            for r in rows]


def cell(base, name):
    p1 = margins(base / f"{name}-p1" / "checkpoint.jsonl", 0)
    p2 = margins(base / f"{name}-p2" / "checkpoint.jsonl", 1)
    s0, s1 = mean_interval(p1), mean_interval(p2)
    return {"seat0": [round(v, 1) for v in s0] + [len(p1)],
            "seat1": [round(v, 1) for v in s1] + [len(p2)],
            "pooled": round((s0[0] + s1[0]) / 2, 1)}


def contrast(a, b):
    diffs = [x - y for x, y in zip(a, b)]
    mean = statistics.mean(diffs)
    half = T7 * statistics.stdev(diffs) / len(diffs) ** 0.5
    return {"mean": round(mean, 1), "ci95": [round(mean - half, 1), round(mean + half, 1)],
            "families_positive": sum(d > 0 for d in diffs), "per_family": [round(d, 1) for d in diffs]}


def main():
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "eval/research/14.3c/eval"
    ck = base / "ck"
    out = {"cells": {}, "arms": {}, "contrasts": {}, "seed_sd": SEED_SD}
    for mode, label in MODES.items():
        out["cells"][label] = {a: {f: cell(ck, f"{mode}-{a}-{f}") for f in FAMS} for a in ARMS}
        vals = {a: [out["cells"][label][a][f]["pooled"] for f in FAMS] for a in ARMS}
        out["arms"][label] = {a: round(statistics.mean(vals[a]), 1) for a in ARMS}
        out["contrasts"][label] = {
            "primary_targeted_minus_ordinary": contrast(vals["s44b"], vals["s44a"]),
            "secondary_targeted_minus_broad": contrast(vals["s44b"], vals["s44c"]),
            "broad_minus_ordinary": contrast(vals["s44c"], vals["s44a"]),
        }
        print(f"== {label}")
        print(f"{'':6s}" + "".join(f"{f:>8s}" for f in FAMS) + "    mean")
        for a in ARMS:
            print(f"{a:6s}" + "".join(f"{v:8.1f}" for v in vals[a]) + f"  {out['arms'][label][a]:6.1f}")
        for key, c in out["contrasts"][label].items():
            print(f"  {key}: {c['mean']:+.1f} [{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}] "
                  f"{c['families_positive']}/8 families positive")
    (base / "summary.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
