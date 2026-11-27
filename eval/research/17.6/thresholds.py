#!/usr/bin/env python3
"""17.6a. Proposed qualification thresholds, from existing simulator captures only (no new games, no BlackMamba logs).

The 15.3a.6 captures (eval/research/15.3a/run/captures/sim-<opp>-seat<s>-seed<n>) are the searched ship against a PLAIN opponent,
one round. The opponent seat's action starts (a frame whose action differs from the previous frame's) give the plain
distribution of s42a, s42b, s42c and, from `sim-self`, of the plain ship, all measured against the same searched ship. The
qualification games (qualify.sh) are plain against plain, so these are a stand-in for the noise floor, not the same condition.

Reports: pairwise total-variation distance among {ship, s42a, s42b, s42c}; the noise floor of one agent against itself (the
games split into two halves by seed, 200 random splits, mean and 95th percentile); the opponent's margin per game against the ship
(opponent HP minus ship HP at the end of the round, the same quantity qualify.py gates on, one round not three).
    thresholds.py [--out DIR]
"""
import argparse
import gzip
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CAP = ROOT / "eval/research/15.3a/run/captures"
AGENTS = {"ship (sim-self)": "self", "s42a": "s42a", "s42b": "s42b", "s42c": "s42c"}


def tv(p, q):
    return 0.5 * sum(abs(p.get(a, 0.0) - q.get(a, 0.0)) for a in set(p) | set(q))


def norm(counter):
    t = sum(counter.values())
    return {a: n / t for a, n in counter.items()}


def games(opp):
    """[(Counter of the opponent's action starts, opponent margin)] one per capture."""
    out = []
    for d in sorted(CAP.glob(f"sim-{opp}-seat*-seed*")):
        meta = json.loads((d / "capture.json").read_text())
        ship_seat = meta["seat"]
        me = "P2" if ship_seat == 0 else "P1"      # the plain opponent's seat
        sh = "P1" if ship_seat == 0 else "P2"
        rounds = [r for r in json.loads(gzip.open(d / "sim_trace.json.gz").read())["rounds"] if r]
        starts = Counter()
        for frames in rounds:
            for i in range(1, len(frames)):
                if frames[i][me]["action"] != frames[i - 1][me]["action"]:
                    starts[frames[i][me]["action"]] += 1
        last = rounds[0][-1]
        out.append((starts, last[me]["hp"] - last[sh]["hp"]))
    return out


def halves(gs, rng, n=200):
    values = []
    for _ in range(n):
        idx = list(range(len(gs)))
        rng.shuffle(idx)
        a, b = Counter(), Counter()
        for k, i in enumerate(idx):
            (a if k < len(idx) // 2 else b).update(gs[i][0])
        values.append(tv(norm(a), norm(b)))
    values.sort()
    return statistics.fmean(values), values[int(0.95 * len(values))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(HERE))
    args = parser.parse_args(argv)
    data = {name: games(opp) for name, opp in AGENTS.items()}
    if any(not v for v in data.values()):
        print("missing captures: " + ", ".join(k for k, v in data.items() if not v), file=sys.stderr)
        return 1
    dist = {n: norm(sum((g[0] for g in gs), Counter())) for n, gs in data.items()}
    names = list(data)
    rng = random.Random(176)
    out = {"games": {n: len(g) for n, g in data.items()},
           "starts_per_game": {n: statistics.fmean(sum(g[0].values()) for g in gs) for n, gs in data.items()},
           "pairwise_tv": {f"{a} vs {b}": tv(dist[a], dist[b]) for i, a in enumerate(names) for b in names[i + 1:]},
           "split_half_tv": {n: dict(zip(("mean", "p95"), halves(gs, rng))) for n, gs in data.items()},
           "margin_vs_ship_one_round": {n: {"mean": statistics.fmean(g[1] for g in gs),
                                            "sd": statistics.stdev(g[1] for g in gs)} for n, gs in data.items()}}
    sib = [v for k, v in out["pairwise_tv"].items() if "ship" not in k]
    ship = [v for k, v in out["pairwise_tv"].items() if "ship" in k]
    floor = max(h["p95"] for h in out["split_half_tv"].values())
    out["summary"] = {"sibling_pairwise_max": max(sib), "sibling_pairwise_min": min(sib), "sibling_to_ship_max": max(ship),
                      "sibling_to_ship_min": min(ship), "noise_floor_p95": floor}
    Path(args.out).mkdir(parents=True, exist_ok=True)
    (Path(args.out) / "thresholds.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
