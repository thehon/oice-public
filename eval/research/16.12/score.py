#!/usr/bin/env python3
"""16.12 scorer. Applies the FROZEN rule in ARCHITECTURE_IMPLEMENTATION.md (16.12) and nothing else.

Stage 1 (simulator, searched, final checkpoints). D arms are the 16.10b control arms with EXP1 and s42a in the mix.
  cells   D arms: EXP1 plain 200 games per seat seed 1610; the 8 s43 attackers 100 per seat per family seed 1611
          (eval/research/16.12/run.sh STAGE=1 PART=sim). The ship's and the C arms' cells are 16.10b's stage 1 cells.
  guard   every arm and the ship against s42b and s42c as plain opponents, 20 games a seat each, seeds 160000 + 1000 g
          (eval/research/16.12/guard.sh): STAND_D_DB_BB starts per game and HP per start.
  eligible  pooled s43 M within -50 of the ship's AND starts per game against s42b and s42c pooled at least 0.8 x the
            ship's.
  candidate the eligible D arm with the highest EXP1 M; a tie goes to the lower seed. No eligible arm: NO LEAD.
  reported, not gating: D - C paired over the five seeds on EXP1 M, s43 M and starts per game.
A missing or short cell of a D arm or of the ship is PARTIAL. A missing C cell only blanks the reported D - C line.

Stage 2 (candidate against the ship), CONFIRMED only if all five hold: 1. EXP1 simulator, candidate - ship >= +100 with
the Welch lower bound > 0 (seed 1612, both in one directory). 2. s43 pooled >= -50 (stage 1's cells). 3. the 16.11 short
Thunder2021 screen's score.json says ADVANCE (a fixture result does not count). 4. Java real time against Thunder2021 and
ERHEA_PI, 100 games each: candidate - ship >= -50 each and the candidate's late share <= 1%. 5. head to head, input-synced,
both orders: candidate M >= -50 (mean of the orders). Anything else complete is NOT CONFIRMED; a missing item is PARTIAL.

usage:
  score.py stage1 --d D_STAGE1_DIR --c C_STAGE1_DIR --guard GUARD_DIR
  score.py stage2 --cand ARM --d D_STAGE1_DIR --c C_STAGE1_DIR --sim DIR --rt DIR --h2h DIR --screen SCORE_JSON
"""
import argparse
import importlib.util
import json
import re
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
_spec = importlib.util.spec_from_file_location("score1610", ROOT / "eval/research/16.10/score.py")
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

SHIP = base.SHIP
FAM = base.FAM
D_ARMS = [f"s52{c}-D-d14-s{181 + i}" for i, c in enumerate("abcde")]
C_ARMS = [f"s49{c}-C-d14-s{181 + i}" for i, c in enumerate("abcde")]
GUARD_OPPS = ("s42b", "s42c")
GUARD_GAMES = 40  # per opponent: 20 per seat
KEEP_FRACTION = 0.8
FLOOR, GAIN = base.FLOOR, base.GAIN


def guard(root, arm, partial, note=True):
    """Starts per game pooled over s42b and s42c, plus each opponent's starts per game, HP per start, stuffed share."""
    out = {"per_opponent": {}}
    rows_all = []
    for opp in GUARD_OPPS:
        folder = Path(root) / "rows" / arm
        rows = [json.loads(p.read_text()) for p in sorted(folder.glob(f"{opp}-p*-*.json"))] if folder.is_dir() else []
        if len(rows) != GUARD_GAMES:
            if note:
                partial.append(f"guard {arm} vs {opp}: {len(rows)} of {GUARD_GAMES} games")
            if not rows:
                return None
        starts = sum(r["starts"] for r in rows)
        out["per_opponent"][opp] = {
            "games": len(rows), "starts_per_game": statistics.fmean(r["starts"] for r in rows),
            "hp_per_start": (sum(r["dealt60"] for r in rows) / starts) if starts else None,
            "interrupted_share": (sum(r["interrupted"] for r in rows) / starts) if starts else None}
        rows_all += rows
    if len(rows_all) != GUARD_GAMES * len(GUARD_OPPS):
        return None
    out["starts_per_game"] = statistics.fmean(r["starts"] for r in rows_all)
    return out


def seed_of(arm_id):
    return int(re.search(r"-s(\d+)$", arm_id).group(1))


def stage1(d_dir, c_dir, guard_dir):
    partial, reported_missing = [], []
    ship = base.arm_measures(c_dir, SHIP, partial)
    ship_guard = guard(guard_dir, SHIP, partial)
    arms, notes = {}, {}
    for arm in D_ARMS:
        local = []
        got = base.arm_measures(d_dir, arm, local)
        g = guard(guard_dir, arm, local)
        partial += local
        if got and g:
            arms[arm] = {"exp1_M": got["exp1_M"], "s43_M": got["s43_M"], "starts_per_game": g["starts_per_game"],
                         "guard": g["per_opponent"]}
    out = {"arms": arms, "ship": None, "partial": partial}
    if ship and ship_guard:
        out["ship"] = {"exp1_M": ship["exp1_M"], "s43_M": ship["s43_M"],
                       "starts_per_game": ship_guard["starts_per_game"], "guard": ship_guard["per_opponent"]}
    # reported: C arms and the paired D - C lines
    c_arms = {}
    for arm in C_ARMS:
        local = []
        got = base.arm_measures(c_dir, arm, local)
        g = guard(guard_dir, arm, local)
        if got and g:
            c_arms[arm] = {"exp1_M": got["exp1_M"], "s43_M": got["s43_M"], "starts_per_game": g["starts_per_game"]}
        else:
            reported_missing += local or [f"{arm}: no cells"]
    out["c_arms"] = c_arms
    pairs = [(c, d) for c, d in zip(C_ARMS, D_ARMS) if c in c_arms and d in arms]
    if pairs:
        out["D_minus_C"] = {
            key: base.paired([arms[d][key] - c_arms[c][key] for c, d in pairs])
            for key in ("exp1_M", "s43_M", "starts_per_game")}
        out["D_minus_C_pairs"] = [{"C": c, "D": d, **{k: arms[d][k] - c_arms[c][k]
                                                       for k in ("exp1_M", "s43_M", "starts_per_game")}}
                                  for c, d in pairs]
    out["reported_missing"] = reported_missing
    if partial or out["ship"] is None or len(arms) != len(D_ARMS):
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
        return out
    eligible = [a for a, v in arms.items()
                if v["s43_M"] >= out["ship"]["s43_M"] + FLOOR
                and v["starts_per_game"] >= KEEP_FRACTION * out["ship"]["starts_per_game"]]
    out["eligible"] = eligible
    out["keeps_the_move"] = {a: v["starts_per_game"] / out["ship"]["starts_per_game"] if out["ship"]["starts_per_game"]
                             else None for a, v in arms.items()}
    if not eligible:
        out["verdict"] = "NO LEAD: no D arm is within -50 on s43 and keeps 0.8 of the ship's STAND_D_DB_BB starts"
    else:
        best = sorted(eligible, key=lambda a: (-arms[a]["exp1_M"], seed_of(a)))[0]
        out["candidate"] = best
        out["verdict"] = f"LEAD: candidate {best}"
    return out


def stage2(cand, d_dir, c_dir, sim, rt, h2h, screen):
    partial, items = [], {}
    c1 = base.arm_measures(d_dir, cand, partial)
    sh = base.arm_measures(c_dir, SHIP, partial)
    a = base.cells(sim, [f"E1-{cand}-p{k}" for k in (1, 2)], 200, partial)
    b = base.cells(sim, [f"E1-{SHIP}-p{k}" for k in (1, 2)], 200, partial)
    if a and b:
        d = base.welch(a, b)
        items["1 simulator EXP1"] = {"candidate": statistics.fmean(a), "ship": statistics.fmean(b), "cand-ship": d,
                                     "pass": d[0] >= GAIN and d[1] > 0}
    if c1 and sh:
        d = base.welch(c1["s43"], sh["s43"])
        items["2 simulator s43"] = {"candidate": c1["s43_M"], "ship": sh["s43_M"], "cand-ship": d,
                                    "pass": d[0] >= FLOOR}
    if screen and Path(screen).is_file():
        result = json.loads(Path(screen).read_text())
        items["3 short Thunder2021 screen"] = {
            "status": result.get("status"), "fixture": result.get("fixture"),
            "pass": result.get("status") == "ADVANCE" and result.get("fixture") is False}
    else:
        partial.append("the 16.11 short screen's score.json is missing")
    bots, ok4 = {}, True
    for bot in ("Thunder2021", "ERHEA_PI"):
        row = {}
        for arm in ("K", "S"):
            name = f"R-{arm}-{bot}"
            values = base.jar(Path(rt) / "ck" / name / f"{bot}.jsonl", 0)
            if values is None:
                partial.append(f"{name}: no results")
                continue
            if len(values) != 100:
                partial.append(f"{name}: {len(values)} of 100 games")
            row[arm] = {"M": statistics.fmean(values), "values": values, "late_share": base.late(rt, name)}
            if row[arm]["late_share"] is None:
                partial.append(f"{name}: no latency report")
        if "K" in row and "S" in row:
            row["cand-ship"] = base.welch(row["K"]["values"], row["S"]["values"])
            ok4 = ok4 and row["cand-ship"][0] >= FLOOR and row["K"]["late_share"] is not None \
                and row["K"]["late_share"] <= base.LATE_CAP
        else:
            ok4 = False
        for arm in ("K", "S"):
            if arm in row:
                del row[arm]["values"]
        bots[bot] = row
    items["4 Java real time"] = {"bots": bots, "pass": ok4}
    p1 = base.jar(Path(h2h) / "ck" / "H-K-p1" / "checkpoint.jsonl", 0)
    p2 = base.jar(Path(h2h) / "ck" / "H-K-p2" / "checkpoint.jsonl", 1)
    if p1 is None or p2 is None:
        partial.append("head to head: a cell is missing")
    else:
        for name, v in (("H-K-p1", p1), ("H-K-p2", p2)):
            if len(v) != 200:
                partial.append(f"{name}: {len(v)} of 200 games")
        m = (statistics.fmean(p1) + statistics.fmean(p2)) / 2
        items["5 head to head"] = {"candidate_M": m, "orders": [statistics.fmean(p1), statistics.fmean(p2)],
                                   "pass": m >= FLOOR}
    out = {"candidate": cand, "items": items, "partial": partial}
    if partial or len(items) != 5:
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
    elif all(v["pass"] for v in items.values()):
        out["verdict"] = f"{cand} CONFIRMED (Henry decides about the BlackMamba audit)"
    else:
        out["verdict"] = "NOT CONFIRMED: " + "; ".join(k for k, v in items.items() if not v["pass"])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    one = sub.add_parser("stage1")
    two = sub.add_parser("stage2")
    for p in (one, two):
        p.add_argument("--d", required=True)
        p.add_argument("--c", required=True)
    one.add_argument("--guard", required=True)
    two.add_argument("--cand", required=True)
    two.add_argument("--sim", required=True)
    two.add_argument("--rt", required=True)
    two.add_argument("--h2h", required=True)
    two.add_argument("--screen", required=True)
    args = parser.parse_args(argv)
    result = stage1(args.d, args.c, args.guard) if args.stage == "stage1" else \
        stage2(args.cand, args.d, args.c, args.sim, args.rt, args.h2h, args.screen)
    print(json.dumps(result, indent=2))
    print(result["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
