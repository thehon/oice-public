"""14.0b phase 2 summary (reviewer). Reads phase2/ck and, for the recheck, matched/ck.

Every number is M from the named checkpoint's side: hp_diff_sum re-scored from
round_results, with self_index 0 in order p1 and 1 in order p2. Bot cells are
our P1 against the bot. The seat-separate mean, its 95% interval and n are kept.

usage: .venv/bin/python eval/research/14.0b/phase2_summary.py
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.bridge_scoring import score_rounds  # noqa: E402
from tools.eval_bridge import mean_interval  # noqa: E402

P2 = ROOT / "eval/research/14.0b/phase2/ck"
P1 = ROOT / "eval/research/14.0b/matched/ck"
CKS = ["s41c", "old_ship", "s42a", "pick", "s42b", "s42c"]
FAMS = ["s43a", "s43b", "s43c", "s43d", "s43e", "s43f", "s43g", "s43h"]
OLD = ["EXP1", "EXP2", "s40a2", "s32"]


def margins(path, self_index):
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return [score_rounds(r["round_results"], expected_rounds=3,
                         self_index=r["self_index"] if self_index is None else self_index)["hp_diff_sum"]
            for r in rows]


def cell(base, name):
    p1 = margins(base / f"{name}-p1" / "checkpoint.jsonl", 0)
    p2 = margins(base / f"{name}-p2" / "checkpoint.jsonl", 1)
    s0, s1 = mean_interval(p1), mean_interval(p2)
    return {"seat0": [round(v, 1) for v in s0] + [len(p1)], "seat1": [round(v, 1) for v in s1] + [len(p2)],
            "pooled": round((s0[0] + s1[0]) / 2, 1)}


def main():
    out = {"phase2": {}, "recheck": {}}
    for ck in CKS:
        out["phase2"][ck] = {fam: cell(P2, f"p2-{ck}-{fam}") for fam in FAMS}
    for ck in ("s41c", "s42a"):
        for fam in OLD:
            new, old = cell(P2, f"re-{ck}-{fam}"), cell(P1, f"{ck}-{fam}")
            out["recheck"][f"{ck}-{fam}"] = {"phase1": old, "fixed": new,
                                             "delta_pooled": round(new["pooled"] - old["pooled"], 1)}
    for opp in ("ERHEA_PI", "Thunder2021"):
        new = margins(P2 / f"re-bs41c-{opp}" / f"{opp}.jsonl", None)
        old = margins(P1 / "bs41c" / f"{opp}.jsonl", None)
        out["recheck"][f"s41c-{opp}"] = {"phase1": [round(v, 1) for v in mean_interval(old)] + [len(old)],
                                        "fixed": [round(v, 1) for v in mean_interval(new)] + [len(new)],
                                        "delta": round(statistics.mean(new) - statistics.mean(old), 1)}
    print(f"{'':10s}" + "".join(f"{f:>9s}" for f in FAMS) + "     mean")
    for ck in CKS:
        vals = [out["phase2"][ck][f]["pooled"] for f in FAMS]
        print(f"{ck:10s}" + "".join(f"{v:9.1f}" for v in vals) + f"  {statistics.mean(vals):7.1f}")
    print("recheck (pooled M, phase 1 -> fixed engine):")
    for k, v in out["recheck"].items():
        if "delta_pooled" in v:
            print(f"  {k:16s} {v['phase1']['pooled']:8.1f} -> {v['fixed']['pooled']:8.1f}  delta {v['delta_pooled']:+.1f}")
        else:
            print(f"  {k:16s} {v['phase1'][0]:8.1f} -> {v['fixed'][0]:8.1f}  delta {v['delta']:+.1f}")
    (ROOT / "eval/research/14.0b/phase2-summary.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
