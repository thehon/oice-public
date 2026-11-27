"""14.5b attacker qualification scorer (reviewer). Reads qualify.sh's cells.

Seat 0 is order p1 (the attacker is P1). Seat 1 is order p2: the target is P1,
so each row is rescored for the attacker with self_index 1. A mixture target's
two 50-game sub-cells per order are pooled. Its members are equally weighted,
so this is the family-weight sample. A family qualifies when pooled M > 0 and
the lower bound of the 95% interval is above 0 in both seats.

usage: .venv/bin/python eval/research/14.5b/score.py [QUAL_DIR]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.eval_bridge import mean_interval  # noqa: E402
from tools.research14_population import cell_from_games  # noqa: E402

COMPONENTS = {
    "ship_plain": ["ship"], "ship_searched": ["shipS"],
    "checkpoint_mixture": ["ship", "pick"], "configuration_mixture": ["ship", "shipS"],
}
ARMS = ["s43a-atk-ship_plain-L1-s111", "s43b-atk-ship_plain-L2-s112",
        "s43c-atk-ship_searched-L1-s113", "s43d-atk-ship_searched-L2-s114",
        "s43e-atk-checkpoint_mixture-L1-s115", "s43f-atk-checkpoint_mixture-L2-s116",
        "s43g-atk-configuration_mixture-L1-s117", "s43h-atk-configuration_mixture-L2-s118"]


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    qual = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "eval/research/14.5b/qual"
    out = []
    for arm in ARMS:
        short, family = arm.split("-")[0], arm.split("-")[2]
        seats = {0: [], 1: []}
        for comp in COMPONENTS[family]:
            for order, seat in (("p1", 0), ("p2", 1)):
                for row in rows(qual / "ck" / f"{short}-{comp}-{order}" / "checkpoint.jsonl"):
                    row = dict(row, self_index=seat, seat=seat)
                    seats[seat].append(row)
        cells = [cell_from_games(arm, family, seats[s], expected_rounds=3) for s in (0, 1)]
        record = {"arm": arm, "target": family}
        for cell in cells:
            mean, low, high = mean_interval(cell["margins"])
            record[f"seat{cell['seat']}"] = {"n": cell["n"], "M": round(mean, 1),
                                             "low": round(low, 1), "high": round(high, 1)}
        pooled = cells[0]["margins"] + cells[1]["margins"]
        record["pooled_M"] = round(sum(pooled) / len(pooled), 1)
        record["n"] = len(pooled)
        record["qualifies"] = (record["pooled_M"] > 0
                               and record["seat0"]["low"] > 0 and record["seat1"]["low"] > 0)
        out.append(record)
        print(f"{arm:42s} pooled {record['pooled_M']:+8.1f}  "
              f"s0 {record['seat0']['M']:+8.1f} [{record['seat0']['low']:+.1f}]  "
              f"s1 {record['seat1']['M']:+8.1f} [{record['seat1']['low']:+.1f}]  "
              f"{'QUALIFIES' if record['qualifies'] else 'no'}")
    (qual / "qualification.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
