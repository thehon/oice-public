#!/usr/bin/env python3
"""16.9 scorer. Applies the FROZEN rule in ARCHITECTURE_IMPLEMENTATION.md (16.9) and nothing else.

  1. simulator against EXP1 (s34a2 plain), both seats, 200 games per cell, seed 169: F - S >= +100 pooled with the
     Welch lower bound > 0.
  2. simulator against the 8 s43 attackers, both seats, 200 per cell, seed 168: F - S >= -50 pooled.
  3. Java real time, p1, 100 games, Thunder2021 and ERHEA_PI: F - S >= -50 per bot, and F's share of frames over
     16.67 ms <= 1%.
  4. head to head, F against S, both orders, 200 each: F's M >= -50 (mean of the two orders).
CONFIRMED if 1-4 all hold (then Henry decides about shipping); NOT CONFIRMED otherwise; PARTIAL on a missing or
short cell. Reported, not gating: how often the DFB was forced (checked and fired), and, with a bm directory, the
BlackMamba cells (M, wins, late share and the DFB-HP table for each arm; report only, never a selection metric).

usage: .venv/bin/python eval/research/16.9/score.py SIM1 SIM2 RT H2H [BM]
"""
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
FAM = "s43a s43b s43c s43d s43e s43f s43g s43h".split()
BOTS = ("Thunder2021", "ERHEA_PI")
GAIN, FLOOR, LATE_CAP = 100.0, -50.0, 0.01


def welch(a, b):
    diff = statistics.fmean(a) - statistics.fmean(b)
    se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
    return [diff, diff - 1.96 * se, diff + 1.96 * se]


def sim_arm(root, names, partial, games=200):
    values, fired, checked = [], 0, 0
    for name in names:
        cell = Path(root) / "ck" / name
        path = cell / "checkpoint.jsonl"
        if not path.is_file():
            partial.append(f"{name}: no games")
            return None
        vals = [json.loads(x)["hp_diff_sum"] for x in path.read_text().splitlines() if x.strip()]
        if len(vals) != games:
            partial.append(f"{name}: {len(vals)} of {games} games")
        values.extend(vals)
        header = cell / "header.json"
        if header.is_file():
            dfb = json.loads(header.read_text()).get("search_dfb")
            if dfb:
                fired += dfb["fired"]
                checked += dfb["checked"]
    return {"values": values, "M": statistics.fmean(values), "dfb_fired": fired, "dfb_checked": checked}


def jar(path, self_index):
    from tools.bridge_scoring import score_rounds
    if not path.is_file():
        return None
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return [score_rounds(r["round_results"], expected_rounds=3, self_index=self_index)["hp_diff_sum"] for r in rows]


def late(root, name):
    path = Path(root) / "reports" / f"{name}.json"
    if not path.is_file():
        return None
    lat = json.loads(path.read_text())["latency"]
    return lat["over_16_67_ms"] / lat["n"] if lat["n"] else None


def score(sim1, sim2, rt, h2h, bm=None):
    partial, out = [], {"items": {}}
    s = sim_arm(sim1, [f"E1-S-p{k}" for k in (1, 2)], partial)
    f = sim_arm(sim1, [f"E1-F-p{k}" for k in (1, 2)], partial)
    if s and f:
        d = welch(f["values"], s["values"])
        out["items"]["1 simulator EXP1"] = {"S": s["M"], "F": f["M"], "F-S": d, "pass": d[0] >= GAIN and d[1] > 0,
                                            "dfb": {"checked": f["dfb_checked"], "fired": f["dfb_fired"]}}
    names = [f"{fam}-p{k}" for fam in FAM for k in (1, 2)]
    s = sim_arm(sim2, [f"A-S-{n}" for n in names], partial)
    f = sim_arm(sim2, [f"A-F-{n}" for n in names], partial)
    if s and f:
        d = welch(f["values"], s["values"])
        out["items"]["2 simulator s43"] = {"S": s["M"], "F": f["M"], "F-S": d, "pass": d[0] >= FLOOR,
                                           "dfb": {"checked": f["dfb_checked"], "fired": f["dfb_fired"]}}
    bots, ok3 = {}, True
    for bot in BOTS:
        row = {}
        for arm in ("S", "F"):
            name = f"R-{arm}-{bot}"
            values = jar(Path(rt) / "ck" / name / f"{bot}.jsonl", 0)
            if values is None:
                partial.append(f"{name}: no results")
                continue
            if len(values) != 100:
                partial.append(f"{name}: {len(values)} of 100 games")
            row[arm] = {"M": statistics.fmean(values), "values": values, "late_share": late(rt, name)}
            if row[arm]["late_share"] is None:
                partial.append(f"{name}: no latency report")
        if "S" in row and "F" in row:
            row["F-S"] = welch(row["F"]["values"], row["S"]["values"])
            ok3 = ok3 and row["F-S"][0] >= FLOOR and row["F"]["late_share"] is not None \
                and row["F"]["late_share"] <= LATE_CAP
        else:
            ok3 = False
        for arm in ("S", "F"):
            if arm in row:
                del row[arm]["values"]
        bots[bot] = row
    out["items"]["3 Java real time"] = {"bots": bots, "pass": ok3}
    p1 = _h2h(h2h, "H-F-p1", 0)
    p2 = _h2h(h2h, "H-F-p2", 1)
    if p1 is None or p2 is None:
        partial.append("head to head: a cell is missing")
    else:
        for name, v in (("H-F-p1", p1), ("H-F-p2", p2)):
            if len(v) != 200:
                partial.append(f"{name}: {len(v)} of 200 games")
        m = (statistics.fmean(p1) + statistics.fmean(p2)) / 2
        out["items"]["4 head to head"] = {"F_M": m, "orders": [statistics.fmean(p1), statistics.fmean(p2)],
                                          "pass": m >= FLOOR}
    if bm:
        out["bm_report_only"] = bm_report(bm, partial)
    out["partial"] = partial
    if partial or len(out["items"]) != 4:
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
    elif all(v["pass"] for v in out["items"].values()):
        out["verdict"] = "F CONFIRMED (Henry decides about shipping)"
    else:
        out["verdict"] = "NOT CONFIRMED: " + "; ".join(k for k, v in out["items"].items() if not v["pass"])
    return out


def _h2h(root, name, self_index):
    path = Path(root) / "ck" / name / "checkpoint.jsonl"
    return jar(path, self_index)


def bm_report(root, partial):
    from tools import dfb_context as dc
    from tools import guard_metrics as gm
    out = {}
    motions = gm.load_motions()
    for arm in ("S", "F"):
        for mode in ("sync", "rt"):
            name = f"B-{arm}-{mode}"
            vals = jar(Path(root) / "ck" / name / "BlackMamba.jsonl", 0)
            if vals is None:
                partial.append(f"{name}: no results")
                continue
            row = {"games": len(vals), "M": statistics.fmean(vals), "hp_positive": sum(1 for v in vals if v > 0),
                   "late_share": late(root, name)}
            logs = sorted((Path(root) / "logs" / name).glob("game-*.json.gz"))
            if logs:
                t = dc.tables(logs, motions, dc.dfb_energy())
                row["dfb"] = {k: t[k] for k in ("games", "dfb_hits", "dfb_starts", "dfb_hp_total", "wake_up_hits")}
                row["dfb_hp_per_game"] = t["dfb_hp_total"] / t["games"] if t["games"] else None
            out[name] = row
    return out


if __name__ == "__main__":
    if len(sys.argv) not in (5, 6):
        print(__doc__)
        sys.exit(2)
    result = score(*sys.argv[1:])
    print(json.dumps(result, indent=2))
    print(result["verdict"])
