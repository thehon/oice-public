#!/usr/bin/env python3
"""16.0b scorer (runner prepares, reviewer measures), written before any game.

  score.py sim DIR        simulator cells (PHASE=sim output): per mode (plain, search)
                          the arm score = mean over the 16 s43 seat-cells of the cell mean
                          M (hp_diff_sum from the arm's seat), and each arm's contrast
                          against G0 with SE = sqrt(sum_cells(var_X/n + var_G0/n)) / 16,
                          normal 95%. Mismatch log summary per arm.
  score.py bridge DIR     jar cells (PHASE=bridge output): per arm and bot, M from the
                          round results (self index 0, p1), contrast against G0, mismatch.
  score.py scripted DIR   the scripted checks table.
  score.py readout SIM BRIDGE
                          the pre-registered readout:
        LEAD  some arm has pooled searched s43 delta vs G0 >= +100 HP with 95% lower bound
              > 0, and neither bot delta (Thunder2021, ERHEA_PI) < -50.
        NO LEAD otherwise. 16.1 proceeds either way. Nothing is promoted and there are
        no BlackMamba games. A LEAD overstates the gain against an opponent that adapts
        (the s43 attackers never needed throws). On a NO LEAD, read the mismatch rate
        first: a high rate means the wrapper was breaking the policy's own moves.

A run with fewer than the 8 families, 100 games per cell, or a missing guard log is
reported PARTIAL and gets no verdict.
"""
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools import guard_mismatch  # noqa: E402
from tools.bridge_scoring import score_rounds  # noqa: E402

FAM = "s43a s43b s43c s43d s43e s43f s43g s43h".split()
ARMS = ["G0", "G1M0", "G1M40", "G2M0", "G2M40"]
BOTS = ["Thunder2021", "ERHEA_PI"]
GAMES = 100
LEAD_GAIN = 100.0
BOT_FLOOR = -50.0


def sim_margins(cell):
    """hp_diff_sum per game, from the arm's seat (eval_cell already seat-corrects it)."""
    rows = [json.loads(line) for line in (cell / "checkpoint.jsonl").read_text().splitlines() if line.strip()]
    return [row["hp_diff_sum"] for row in rows]


def bridge_margins(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    return [score_rounds(r["round_results"], expected_rounds=3, self_index=0)["hp_diff_sum"] for r in rows]


def stat(values):
    return statistics.fmean(values), (statistics.variance(values) if len(values) > 1 else 0.0), len(values)


def interval(diff, se):
    return [diff, diff - 1.96 * se, diff + 1.96 * se]


def sim_cells(base, mode):
    ck = Path(base) / "ck"
    present = {}
    for arm in ARMS:
        for fam in FAM:
            for seat in ("p1", "p2"):
                cell = ck / f"{arm}-{mode}-{fam}-{seat}"
                if (cell / "checkpoint.jsonl").is_file():
                    present[(arm, fam, seat)] = cell
    return present


def sim(base):
    out = {"partial": [], "modes": {}}
    for mode in ("plain", "search"):
        cells = sim_cells(base, mode)
        if not cells:
            continue
        fams = sorted({f for (_a, f, _s) in cells})
        expected = len(ARMS) * len(FAM) * 2
        if len(cells) != expected:
            out["partial"].append(f"{mode}: {len(cells)} of {expected} cells")
        keys = [(f, s) for f in fams for s in ("p1", "p2")]
        block = {"arms": {}, "mismatch": {}}
        by_arm = {}
        short = []
        for arm in ARMS:
            stats = []
            for f, s in keys:
                cell = cells.get((arm, f, s))
                if cell is None:
                    stats = None
                    break
                values = sim_margins(cell)
                if len(values) != GAMES:
                    short.append(f"{arm}-{mode}-{f}-{s}")
                stats.append(stat(values))
            by_arm[arm] = stats
        if short:
            out["partial"].append(f"{mode}: {len(short)} cells do not have {GAMES} games")
        g0 = by_arm.get("G0")
        for arm in ARMS:
            stats = by_arm[arm]
            if stats is None:
                continue
            k = len(stats)
            entry = {"score": sum(m for m, _, _ in stats) / k, "cells": k}
            if arm != "G0" and g0 is not None:
                diff = entry["score"] - sum(m for m, _, _ in g0) / k
                se = math.sqrt(sum(v / n for _, v, n in stats) + sum(v / n for _, v, n in g0)) / k
                entry["delta_vs_G0"] = interval(diff, se)
                entry["per_family"] = {
                    f: statistics.fmean(
                        stats[i][0] - g0[i][0] for i, (ff, _s) in enumerate(keys) if ff == f)
                    for f in fams}
            block["arms"][arm] = entry
            logs = [cells[(arm, f, s)] / "guard.jsonl" for f, s in keys if (arm, f, s) in cells]
            if logs and all(p.is_file() for p in logs):
                merged = guard_mismatch.merge(guard_mismatch.mismatch(guard_mismatch.read_log(p)) for p in logs)
                block["mismatch"][arm] = guard_mismatch.rates(merged)
            else:
                out["partial"].append(f"{arm}-{mode}: a mismatch log is missing")
        out["modes"][mode] = block
    return out


def bridge(base):
    ck = Path(base) / "ck"
    out = {"partial": [], "bots": {}}
    for bot in BOTS:
        g0 = None
        block = {}
        for arm in ARMS:
            path = ck / f"{arm}-{bot}-p1" / f"{bot}.jsonl"
            if not path.is_file():
                out["partial"].append(f"{arm}-{bot}-p1: no results")
                continue
            values = bridge_margins(path)
            if len(values) != GAMES:
                out["partial"].append(f"{arm}-{bot}-p1: {len(values)} games")
            m, v, n = stat(values)
            entry = {"mean": m, "n": n}
            if arm == "G0":
                g0 = (m, v, n)
            elif g0 is not None:
                se = math.sqrt(v / n + g0[1] / g0[2])
                entry["delta_vs_G0"] = interval(m - g0[0], se)
            log = Path(base) / "guard" / f"{arm}-{bot}-p1.jsonl"
            if log.is_file():
                entry["mismatch"] = guard_mismatch.rates(guard_mismatch.mismatch(guard_mismatch.read_log(log)))
            else:
                out["partial"].append(f"{arm}-{bot}-p1: no mismatch log")
            block[arm] = entry
        out["bots"][bot] = block
    return out


def scripted(base):
    data = json.loads((Path(base) / "scripted.json").read_text())
    table = {}
    for row in data["rows"]:
        key = (row["scenario"], row["move"], row["defender"])
        value = row.get("hp_lost", row.get("hp_lost_total", row.get("hp_lost_mean")))
        extra = {k: v for k, v in row.items() if k in ("hit", "combos", "gaps_cancelled", "worst", "overrides")}
        table.setdefault("|".join(key), {})[row["arm"]] = {"value": value, **extra}
    return table


def readout(sim_base, bridge_base):
    s, b = sim(sim_base), bridge(bridge_base)
    out = {"partial": s["partial"] + b["partial"], "arms": {}}
    search = s["modes"].get("search", {}).get("arms", {})
    for arm in ARMS[1:]:
        delta = search.get(arm, {}).get("delta_vs_G0")
        bots = {bot: b["bots"].get(bot, {}).get(arm, {}).get("delta_vs_G0") for bot in BOTS}
        ok = (delta is not None and delta[0] >= LEAD_GAIN and delta[1] > 0
              and all(v is not None and v[0] >= BOT_FLOOR for v in bots.values()))
        out["arms"][arm] = {"searched_s43_delta": delta,
                            "bot_delta": {k: (v[0] if v else None) for k, v in bots.items()},
                            "lead": bool(ok)}
    leads = [a for a, v in out["arms"].items() if v["lead"]]
    if out["partial"]:
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(out["partial"][:5]) + ")"
    elif leads:
        out["verdict"] = "LEAD: " + ", ".join(leads)
    else:
        out["verdict"] = "NO LEAD (check the mismatch rate first)"
    return out


def main(argv):
    if len(argv) < 3:
        print(__doc__)
        return 2
    cmd = argv[1]
    if cmd == "sim":
        result = sim(argv[2])
    elif cmd == "bridge":
        result = bridge(argv[2])
    elif cmd == "scripted":
        result = scripted(argv[2])
    elif cmd == "readout" and len(argv) == 4:
        result = readout(argv[2], argv[3])
    else:
        print(__doc__)
        return 2
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
