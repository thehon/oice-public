"""14.5b defender evaluation summary (reviewer). Reads eval/ck, as frozen in the ticket.

M is hp_diff_sum from the s45 arm's side, re-scored from round_results with
self_index 0 in order p1 and 1 in order p2 (the 14.3c scoring). A family's M is
the mean of the two seat means; an arm's score is the equal-weight mean over the
8 s43 families, searched and plain separately.

Primary: defender - control on searched M, over the 5 seed pairs (131..135),
mean with a t interval at 4 df. Secondary: the same on plain M. Context: per-family
paired means. Lead (frozen): searched lower bound > 0 and plain mean >= -50.

usage: .venv/bin/python eval/research/14.5b/eval_summary.py [eval_dir]
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.bridge_scoring import score_rounds  # noqa: E402
from tools.eval_bridge import mean_interval  # noqa: E402

PAIRS = [("s45a", "s45f", 131), ("s45b", "s45g", 132), ("s45c", "s45h", 133),
         ("s45d", "s45i", 134), ("s45e", "s45j", 135)]
ARMS = [c for c, _, _ in PAIRS] + [d for _, d, _ in PAIRS]
FAMS = ["s43a", "s43b", "s43c", "s43d", "s43e", "s43f", "s43g", "s43h"]
MODES = {"s": "searched", "pl": "plain"}
T4 = 2.776445
GAMES = 100


def margins(path, self_index):
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return [score_rounds(r["round_results"], expected_rounds=3, self_index=self_index)["hp_diff_sum"]
            for r in rows]


def cell(base, name):
    p1 = margins(base / f"{name}-p1" / "checkpoint.jsonl", 0)
    p2 = margins(base / f"{name}-p2" / "checkpoint.jsonl", 1)
    if len(p1) != GAMES or len(p2) != GAMES:
        raise SystemExit(f"{name}: {len(p1)}/{len(p2)} games, not {GAMES}")
    s0, s1 = mean_interval(p1), mean_interval(p2)
    return {"seat0": [round(v, 1) for v in s0] + [len(p1)],
            "seat1": [round(v, 1) for v in s1] + [len(p2)],
            "pooled": (s0[0] + s1[0]) / 2}


def interval(diffs):
    mean = statistics.mean(diffs)
    half = T4 * statistics.stdev(diffs) / len(diffs) ** 0.5
    return {"mean": round(mean, 1), "ci95": [round(mean - half, 1), round(mean + half, 1)],
            "pairs_positive": sum(d > 0 for d in diffs), "per_seed": [round(d, 1) for d in diffs]}


def main():
    base = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "eval/research/14.5b/eval"
    ck = base / "ck"
    out = {"cells": {}, "arms": {}, "contrasts": {}, "family_paired": {}}
    for mode, label in MODES.items():
        cells = {a: {f: cell(ck, f"{mode}-{a}-{f}") for f in FAMS} for a in ARMS}
        out["cells"][label] = {a: {f: dict(c, pooled=round(c["pooled"], 1)) for f, c in v.items()}
                               for a, v in cells.items()}
        score = {a: statistics.mean(cells[a][f]["pooled"] for f in FAMS) for a in ARMS}
        out["arms"][label] = {a: round(score[a], 1) for a in ARMS}
        out["contrasts"][label] = interval([score[d] - score[c] for c, d, _ in PAIRS])
        out["family_paired"][label] = {
            f: round(statistics.mean(cells[d][f]["pooled"] - cells[c][f]["pooled"] for c, d, _ in PAIRS), 1)
            for f in FAMS}
        print(f"== {label}")
        print(f"{'seed':6s}{'control':>10s}{'defender':>10s}{'diff':>9s}")
        for c, d, seed in PAIRS:
            print(f"{seed:<6d}{score[c]:10.1f}{score[d]:10.1f}{score[d] - score[c]:+9.1f}")
        k = out["contrasts"][label]
        print(f"  defender - control: {k['mean']:+.1f} [{k['ci95'][0]:+.1f}, {k['ci95'][1]:+.1f}] "
              f"{k['pairs_positive']}/5 pairs positive")
        print("  per family: " + " ".join(f"{f} {v:+.1f}" for f, v in out["family_paired"][label].items()))
    s, p = out["contrasts"]["searched"], out["contrasts"]["plain"]
    out["lead"] = bool(s["ci95"][0] > 0 and p["mean"] >= -50)
    print(f"lead (searched lower bound > 0 and plain mean >= -50): {out['lead']}")
    (base / "summary.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
