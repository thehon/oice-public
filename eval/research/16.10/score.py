#!/usr/bin/env python3
"""16.10b scorer. Applies the FROZEN rule in ARCHITECTURE_IMPLEMENTATION.md (16.10b) and nothing else.

Stage 1 (simulator, searched, final checkpoints; EXP1 plain 200 games per seat seed 1610; the 8 s43 attackers 100 per
seat per family seed 1611): the primary is the paired contrast B - C on searched EXP1 M, the mean over the five seed
pairs with a paired-t 95% interval. LEAD needs a mean >= +100 with the lower bound > 0 and B - C on pooled s43 M >= -50;
otherwise NO LEAD and the line stops. The candidate is the B arm with the highest searched EXP1 M among the B arms whose
pooled s43 M is within -50 of the ship's (a tie goes to the lower seed). Reported, not gating: C - ship on every
measure. A C arm named in c_voided.txt (tools/check_zero_block.py failed on its final checkpoint) is not scored and
makes the stage PARTIAL; a missing or short cell is PARTIAL too.

Stage 2 (candidate against the ship): 1. EXP1 simulator searched, both seats, 200 per seat seed 1612: candidate - ship >=
+100 with the Welch lower bound > 0. 2. s43 simulator searched: candidate - ship >= -50 pooled (stage 1's cells). 3. Java
real time p1 100 games, Thunder2021 seed 13165 and ERHEA_PI seed 14165: candidate - ship >= -50 per bot and the
candidate's late share <= 1%. 4. head to head, both orders, 200 each, seed 1613: candidate M >= -50 (mean of the orders).
CONFIRMED if 1-4 hold; NOT CONFIRMED otherwise; PARTIAL on a missing or short cell. Reported, not gating: the
candidate's interrupted-STAND_D_DB_BB rate and DFB HP per game against EXP1 (mech), and its STAND_D_DB_BB starts per
game and HP dealt in the 60 frames after them against Thunder2021 (rt logs), beside the ship's numbers.

usage:
  score.py stage1 STAGE1_DIR
  score.py stage2 STAGE1_DIR --cand ARM --sim DIR --rt DIR --h2h DIR [--mech DIR]
"""
import argparse
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
SHIP = "s41c-ctl-d14-s101"
FAM = "s43a s43b s43c s43d s43e s43f s43g s43h".split()
CTRL = "s49a s49b s49c s49d s49e".split()
BLOCK = "s49f s49g s49h s49i s49j".split()
GAIN, FLOOR, LATE_CAP, LEAD_GAIN = 100.0, -50.0, 0.01, 100.0
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
SHIP_16_9 = {"interrupted_share": 0.38, "dfb_hp_per_game": 437, "thunder_dbbb_starts_per_game": 34.8,
             "thunder_hp_dealt_60f": 796}


def welch(a, b):
    diff = statistics.fmean(a) - statistics.fmean(b)
    se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
    return [diff, diff - 1.96 * se, diff + 1.96 * se]


def paired(deltas):
    n = len(deltas)
    mean = statistics.fmean(deltas)
    if n < 2:
        return [mean, None, None]
    half = T975.get(n - 1, 1.96) * statistics.stdev(deltas) / math.sqrt(n)
    return [mean, mean - half, mean + half]


def seed_of(arm_id):
    return int(re.search(r"-s(\d+)$", arm_id).group(1))


def games(path):
    if not path.is_file():
        return None
    return [json.loads(x)["hp_diff_sum"] for x in path.read_text().splitlines() if x.strip()]


def cells(root, names, expect, partial):
    values = []
    for name in names:
        got = games(Path(root) / "ck" / name / "checkpoint.jsonl")
        if got is None:
            partial.append(f"{name}: no games")
            return None
        if len(got) != expect:
            partial.append(f"{name}: {len(got)} of {expect} games")
        values.extend(got)
    return values


def arm_measures(root, arm, partial):
    exp1 = cells(root, [f"E1-{arm}-p{k}" for k in (1, 2)], 200, partial)
    s43 = cells(root, [f"A-{arm}-{fam}-p{k}" for fam in FAM for k in (1, 2)], 100, partial)
    if exp1 is None or s43 is None:
        return None
    return {"exp1": exp1, "s43": s43, "exp1_M": statistics.fmean(exp1), "s43_M": statistics.fmean(s43)}


def full_id(letter_prefix, ids):
    for item in ids:
        if item.startswith(letter_prefix + "-"):
            return item
    return None


def discover(root):
    ids = sorted({m.group(1) for p in (Path(root) / "ck").glob("E1-*-p1") if (m := re.match(r"E1-(.+)-p1$", p.name))})
    return [i for i in ids if i != SHIP]


def stage1(root):
    partial, voided = [], []
    vpath = Path(root) / "c_voided.txt"
    if vpath.is_file():
        voided = [x.strip() for x in vpath.read_text().splitlines() if x.strip()]
    ids = discover(root)
    arms = {}
    for arm in ids:
        if arm in voided:
            partial.append(f"{arm}: voided (check_zero_block failed on its final checkpoint); not scored")
            continue
        got = arm_measures(root, arm, partial)
        if got:
            arms[arm] = got
    ship = arm_measures(root, SHIP, partial)
    by_prefix = {a.split("-")[0]: a for a in ids}
    out = {"arms": {a: {"exp1_M": v["exp1_M"], "s43_M": v["s43_M"]} for a, v in arms.items()},
           "ship": {"exp1_M": ship["exp1_M"], "s43_M": ship["s43_M"]} if ship else None,
           "c_voided": voided}
    pairs = []
    for c, b in zip(CTRL, BLOCK):
        ca, ba = by_prefix.get(c), by_prefix.get(b)
        if ca in arms and ba in arms:
            pairs.append((ca, ba))
        else:
            partial.append(f"pair {c}/{b}: an arm is missing or voided")
    if len(pairs) != 5:
        partial.append(f"{len(pairs)} of 5 pairs")
    if pairs:
        d1 = [arms[b]["exp1_M"] - arms[c]["exp1_M"] for c, b in pairs]
        d2 = [arms[b]["s43_M"] - arms[c]["s43_M"] for c, b in pairs]
        out["pairs"] = [{"C": c, "B": b, "exp1_B-C": x, "s43_B-C": y} for (c, b), x, y in zip(pairs, d1, d2)]
        out["exp1_B-C"] = paired(d1)
        out["s43_B-C_mean"] = statistics.fmean(d2)
        lead = (out["exp1_B-C"][1] is not None and out["exp1_B-C"][0] >= LEAD_GAIN and out["exp1_B-C"][1] > 0
                and out["s43_B-C_mean"] >= FLOOR)
        out["lead"] = lead
    if ship:
        out["C_minus_ship"] = {a: {"exp1": v["exp1_M"] - ship["exp1_M"], "s43": v["s43_M"] - ship["s43_M"]}
                               for a, v in arms.items() if "-C-" in a}
    if partial:
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
    elif not out["lead"]:
        out["verdict"] = "NO LEAD: the block does not help; the line stops"
    else:
        ok = [a for a in arms if "-B-" in a and arms[a]["s43_M"] >= ship["s43_M"] + FLOOR]
        if not ok:
            out["verdict"] = "LEAD, but no B arm is within -50 of the ship on pooled s43 M: no candidate"
        else:
            best = sorted(ok, key=lambda a: (-arms[a]["exp1_M"], seed_of(a)))[0]
            out["candidate"] = best
            out["verdict"] = f"LEAD: candidate {best}"
    out["partial"] = partial
    return out


def late(root, name):
    path = Path(root) / "reports" / f"{name}.json"
    if not path.is_file():
        return None
    lat = json.loads(path.read_text())["latency"]
    return lat["over_16_67_ms"] / lat["n"] if lat["n"] else None


def jar(path, self_index):
    from tools.bridge_scoring import score_rounds
    if not path.is_file():
        return None
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return [score_rounds(r["round_results"], expected_rounds=3, self_index=self_index)["hp_diff_sum"] for r in rows]


def mechanism(mech, rt, partial):
    """Reported only. Needs the kept Java logs; skipped quietly where they are absent."""
    from tools import dfb_context as dc
    from tools import guard_metrics as gm
    out = {"ship_16_9": SHIP_16_9}
    motions = gm.load_motions()
    if mech:
        logs = sorted((Path(mech) / "logs" / "M-K-exp1").glob("game-*.json.gz"))
        if logs:
            t = dc.tables(logs, motions, dc.dfb_energy())
            starts, stuffed = _dbbb(logs, "interrupted")
            out["candidate_vs_exp1"] = {
                "games": t["games"], "dfb_hp_per_game": t["dfb_hp_total"] / t["games"] if t["games"] else None,
                "dbbb_starts": starts, "dbbb_interrupted_share": stuffed / starts if starts else None}
    logs = sorted((Path(rt) / "logs" / "R-K-Thunder2021").glob("game-*.json.gz"))
    if logs:
        starts, dealt = _dbbb(logs, "dealt")
        n = len(logs)
        out["candidate_vs_thunder"] = {"games": n, "dbbb_starts_per_game": starts / n, "hp_dealt_60f_per_game": dealt / n}
    return out


def _dbbb(logs, what):
    from tools import guard_metrics as gm
    move = "STAND_D_DB_BB"
    starts = acc = 0
    for path in logs:
        rounds, kind, _ = gm.confirm_rounds(gm.load_json_auto(path))
        if kind == "unavailable":
            continue
        for fl in [r for r in rounds if r]:
            for i in range(1, len(fl)):
                if fl[i]["P1"]["action"] == move and fl[i - 1]["P1"]["action"] != move:
                    starts += 1
                    hi = min(i + 60, len(fl) - 1)
                    k = i
                    while k < hi and fl[k]["P1"]["action"] == move:
                        k += 1
                    if what == "interrupted":
                        a = fl[k]["P1"]["action"]
                        acc += a.endswith("_RECOV") and not a.endswith("GUARD_RECOV")
                    else:
                        acc += sum(max(fl[t - 1]["P2"]["hp"] - fl[t]["P2"]["hp"], 0) for t in range(i + 1, hi + 1))
    return starts, acc


def stage2(s1_dir, cand, sim, rt, h2h, mech=None):
    partial, out = [], {"candidate": cand, "items": {}}
    s1_partial = []
    c1 = arm_measures(s1_dir, cand, s1_partial)
    sh1 = arm_measures(s1_dir, SHIP, s1_partial)
    partial += s1_partial
    a = cells(sim, [f"E1-{cand}-p{k}" for k in (1, 2)], 200, partial)
    b = cells(sim, [f"E1-{SHIP}-p{k}" for k in (1, 2)], 200, partial)
    if a and b:
        d = welch(a, b)
        out["items"]["1 simulator EXP1"] = {"candidate": statistics.fmean(a), "ship": statistics.fmean(b),
                                            "cand-ship": d, "pass": d[0] >= GAIN and d[1] > 0}
    if c1 and sh1:
        d = welch(c1["s43"], sh1["s43"])
        out["items"]["2 simulator s43"] = {"candidate": c1["s43_M"], "ship": sh1["s43_M"], "cand-ship": d,
                                           "pass": d[0] >= FLOOR}
    bots, ok3 = {}, True
    for bot in ("Thunder2021", "ERHEA_PI"):
        row = {}
        for arm in ("K", "S"):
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
        if "K" in row and "S" in row:
            row["cand-ship"] = welch(row["K"]["values"], row["S"]["values"])
            ok3 = ok3 and row["cand-ship"][0] >= FLOOR and row["K"]["late_share"] is not None \
                and row["K"]["late_share"] <= LATE_CAP
        else:
            ok3 = False
        for arm in ("K", "S"):
            if arm in row:
                del row[arm]["values"]
        bots[bot] = row
    out["items"]["3 Java real time"] = {"bots": bots, "pass": ok3}
    p1 = jar(Path(h2h) / "ck" / "H-K-p1" / "checkpoint.jsonl", 0)
    p2 = jar(Path(h2h) / "ck" / "H-K-p2" / "checkpoint.jsonl", 1)
    if p1 is None or p2 is None:
        partial.append("head to head: a cell is missing")
    else:
        for name, v in (("H-K-p1", p1), ("H-K-p2", p2)):
            if len(v) != 200:
                partial.append(f"{name}: {len(v)} of 200 games")
        m = (statistics.fmean(p1) + statistics.fmean(p2)) / 2
        out["items"]["4 head to head"] = {"candidate_M": m, "orders": [statistics.fmean(p1), statistics.fmean(p2)],
                                          "pass": m >= FLOOR}
    out["mechanism_report_only"] = mechanism(mech, rt, partial)
    out["partial"] = partial
    if partial or len(out["items"]) != 4:
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
    elif all(v["pass"] for v in out["items"].values()):
        out["verdict"] = f"{cand} CONFIRMED (Henry decides about the BlackMamba audit)"
    else:
        out["verdict"] = "NOT CONFIRMED: " + "; ".join(k for k, v in out["items"].items() if not v["pass"])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    one = sub.add_parser("stage1")
    one.add_argument("dir")
    two = sub.add_parser("stage2")
    two.add_argument("dir")
    two.add_argument("--cand", required=True)
    two.add_argument("--sim", required=True)
    two.add_argument("--rt", required=True)
    two.add_argument("--h2h", required=True)
    two.add_argument("--mech")
    args = parser.parse_args(argv)
    result = stage1(args.dir) if args.stage == "stage1" else stage2(args.dir, args.cand, args.sim, args.rt, args.h2h,
                                                                    args.mech)
    print(json.dumps(result, indent=2))
    print(result["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
