#!/usr/bin/env python3
"""16.5 scorer. It applies the DRAFT rule in ARCHITECTURE_IMPLEMENTATION.md (16.5) to run.sh's cells and adds
nothing. G is CONFIRMED only if all four hold; a missing cell, a short cell or a missing report gives PARTIAL
and no verdict.

  1. simulator, s43: pooled M over the 16 cells (8 families x 2 seats, equal weight), searched, 200 games per cell.
     G - S >= +100 with the Welch lower bound > 0 (game-level, normal 95%).
  2. Java real time, p1, 100 games: G - S >= -50 against Thunder2021 and against ERHEA_PI.
  3. G's share of frames over 16.67 ms <= 1% in each of those two cells.
  4. head to head, G against S both searched, both orders, 200 games each: G's M >= -50 (mean of the two orders).
Reported, not gating: C - S (CRN alone), guard share per opponent (simulator detector and bridge counters), the
guard's mean rollout gap to the best other candidate, block rate and in-reaction HP per arm.

usage: .venv/bin/python eval/research/16.5/score.py SIM_DIR RT_DIR H2H_DIR
"""
import ast
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.bridge_scoring import score_rounds  # noqa: E402

FAM = "s43a s43b s43c s43d s43e s43f s43g s43h".split()
SIM_GAMES, BOT_GAMES, H2H_GAMES = 200, 100, 200
GAIN, BOT_FLOOR, LATE_CAP, H2H_FLOOR = 100.0, -50.0, 0.01, -50.0
BOTS = ("Thunder2021", "ERHEA_PI")


def sim_arm(ck, arm, partial):
    means, flat, hold, dec, blocked, hit_free, react, traced = [], [], 0, 0, 0, 0, 0, 0
    for fam in FAM:
        for seat in ("p1", "p2"):
            cell = ck / f"{arm}-{fam}-{seat}"
            path = cell / "checkpoint.jsonl"
            if not path.is_file():
                partial.append(f"{cell.name}: no games")
                return None
            values = [json.loads(x)["hp_diff_sum"] for x in path.read_text().splitlines() if x.strip()]
            if len(values) != SIM_GAMES:
                partial.append(f"{cell.name}: {len(values)} of {SIM_GAMES} games")
            means.append(statistics.fmean(values))
            flat.extend(values)
            det = cell / "detector.json"
            if det.is_file():
                d = json.loads(det.read_text())
                hold += d["hold_decisions"]
                dec += d["decisions"]
                blocked += d["counts"].get("blocked", 0)
                hit_free += d["counts"].get("hit_free", 0)
                react += d["counts"].get("hp_hit_in_reaction", 0)
                traced += d["episodes"]
            else:
                partial.append(f"{cell.name}: no detector.json")
    return {"M": statistics.fmean(means), "games": flat,
            "guard_share": hold / dec if dec else None,
            "block_rate": blocked / (blocked + hit_free) if blocked + hit_free else None,
            "in_reaction_hp_per_game": react / traced if traced else None}


def welch(a, b):
    diff = statistics.fmean(a) - statistics.fmean(b)
    se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
    return [diff, diff - 1.96 * se, diff + 1.96 * se]


def jar(path, self_index):
    if not path.is_file():
        return None
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return [score_rounds(r["round_results"], expected_rounds=3, self_index=self_index)["hp_diff_sum"] for r in rows]


def guard_line(log: Path, seat: int):
    if not log.is_file():
        return None
    for line in log.read_text().splitlines():
        hit = re.match(rf"BRIDGE GUARD seat{seat} guard \d crn \d (\{{.*\}})", line.strip())
        if hit:
            d = ast.literal_eval(hit.group(1))
            return {**d, "guard_share": d["chosen"] / d["decisions"] if d["decisions"] else None,
                    "mean_gap": d["gap_sum"] / d["gap_n"] if d["gap_n"] else None}
    return None


def score(sim, rt, h2h):
    partial, out = [], {"items": {}}
    arms = {a: sim_arm(Path(sim) / "ck", a, partial) for a in ("S", "C", "G")}
    if arms["S"] and arms["G"]:
        d = welch(arms["G"]["games"], arms["S"]["games"])
        out["items"]["1 simulator s43"] = {"S": arms["S"]["M"], "G": arms["G"]["M"], "G-S": d,
                                           "pass": d[0] >= GAIN and d[1] > 0}
    if arms["S"] and arms["C"]:
        out["C-S (diagnostic)"] = welch(arms["C"]["games"], arms["S"]["games"])
    out["reported_sim"] = {a: {k: v for k, v in r.items() if k != "games"} for a, r in arms.items() if r}
    bots, late, ok2, ok3 = {}, {}, True, True
    for bot in BOTS:
        row = {}
        for arm in ("S", "G"):
            values = jar(Path(rt) / "ck" / f"{arm}-{bot}" / f"{bot}.jsonl", 0)
            if values is None:
                partial.append(f"{arm}-{bot}: no results")
                continue
            if len(values) != BOT_GAMES:
                partial.append(f"{arm}-{bot}: {len(values)} of {BOT_GAMES} games")
            row[arm] = {"M": statistics.fmean(values), "n": len(values), "values": values}
            rep = Path(rt) / "reports" / f"{arm}-{bot}.json"
            if rep.is_file():
                lat = json.loads(rep.read_text())["latency"]
                row[arm]["late_share"] = lat["over_16_67_ms"] / lat["n"]
                row[arm]["p99_ms"] = lat["p99_ms"]
            else:
                partial.append(f"{arm}-{bot}: no latency report")
        if "S" in row and "G" in row:
            row["G-S"] = welch(row["G"]["values"], row["S"]["values"])
            ok2 = ok2 and row["G-S"][0] >= BOT_FLOOR
        else:
            ok2 = False
        if "G" in row and "late_share" in row["G"]:
            ok3 = ok3 and row["G"]["late_share"] <= LATE_CAP
        else:
            ok3 = False
        row["guard_counters"] = guard_line(Path(rt) / "ck" / f"G-{bot}.log", 0)
        for arm in ("S", "G"):
            if arm in row:
                del row[arm]["values"]
        bots[bot] = row
    out["items"]["2 bot retention"] = {"bots": bots, "pass": ok2}
    out["items"]["3 late frames"] = {"G": {b: bots[b].get("G", {}).get("late_share") for b in BOTS}, "pass": ok3}
    p1 = jar(Path(h2h) / "ck" / "H2H-p1" / "checkpoint.jsonl", 0)
    p2 = jar(Path(h2h) / "ck" / "H2H-p2" / "checkpoint.jsonl", 1)
    if p1 is None or p2 is None:
        partial.append("head to head: a cell is missing")
    else:
        for name, v in (("H2H-p1", p1), ("H2H-p2", p2)):
            if len(v) != H2H_GAMES:
                partial.append(f"{name}: {len(v)} of {H2H_GAMES} games")
        m = (statistics.fmean(p1) + statistics.fmean(p2)) / 2
        out["items"]["4 head to head"] = {"G_M": m, "orders": [statistics.fmean(p1), statistics.fmean(p2)],
                                          "pass": m >= H2H_FLOOR}
    out["partial"] = partial
    if partial or len(out["items"]) != 4:
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
    elif all(v["pass"] for v in out["items"].values()):
        out["verdict"] = "G CONFIRMED (eligible for a 16.4-shaped BlackMamba audit on Henry's go; opens 16.6)"
    else:
        out["verdict"] = "NOT CONFIRMED: " + "; ".join(k for k, v in out["items"].items() if not v["pass"])
    return out


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    result = score(*sys.argv[1:])
    print(json.dumps(result, indent=2))
    print(result["verdict"])
