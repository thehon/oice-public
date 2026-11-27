#!/usr/bin/env python3
"""16.3 repeatability scorer. Reads run.sh's cells.

Attacker margin = mean hp_diff_sum of the attacker over its two seat cells (equal games per seat),
so an attacker's margin is the mean of 2N games. Reported: each attacker's margin with a 95%
interval over its games; the mean of each set of three; the SD of attacker margins within each set
(n-1) and pooled over both sets; the SD of the two set means; and the difference of set means.
The reviewer sets the attacker count per candidate from the pooled SD: SE of a k-attacker mean is
SD / sqrt(k).

usage: .venv/bin/python eval/research/16.3/score.py [CELLS_DIR]
"""
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SETS = {"set1": ["s47a", "s47b", "s47c"], "set2": ["s47d", "s47e", "s47f"]}


def games(cell: Path) -> list:
    path = cell / "checkpoint.jsonl"
    if not path.is_file():
        raise SystemExit(f"score: {cell} has no checkpoint.jsonl")
    return [json.loads(line)["hp_diff_sum"] for line in path.read_text().splitlines() if line.strip()]


def interval(values: list) -> tuple:
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else float("nan")
    return mean, mean - 1.96 * se, mean + 1.96 * se


def main(argv: list) -> int:
    base = Path(argv[1]) if len(argv) > 1 else ROOT / "eval/research/16.3/cells"
    record = {"attackers": {}, "sets": {}}
    for name, shorts in SETS.items():
        margins = []
        for short in shorts:
            p1, p2 = games(base / "ck" / f"{short}-p1"), games(base / "ck" / f"{short}-p2")
            if len(p1) != len(p2):
                raise SystemExit(f"score: {short} has {len(p1)} and {len(p2)} games per seat")
            mean, low, high = interval(p1 + p2)
            record["attackers"][short] = {"set": name, "n": len(p1) * 2, "M": round(mean, 1),
                                          "low": round(low, 1), "high": round(high, 1),
                                          "seat1": round(statistics.fmean(p1), 1),
                                          "seat2": round(statistics.fmean(p2), 1)}
            margins.append(mean)
        record["sets"][name] = {"mean": round(statistics.fmean(margins), 1),
                                "sd": round(statistics.stdev(margins), 1), "margins": [round(m, 1) for m in margins]}
    set_means = [record["sets"][n]["mean"] for n in SETS]
    pooled = math.sqrt(sum(record["sets"][n]["sd"] ** 2 for n in SETS) / len(SETS))
    record["pooled_attacker_sd"] = round(pooled, 1)
    record["sd_of_set_means"] = round(statistics.stdev(set_means), 1)
    record["set_mean_difference"] = round(set_means[0] - set_means[1], 1)
    out = base / "repeatability.json"
    out.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
