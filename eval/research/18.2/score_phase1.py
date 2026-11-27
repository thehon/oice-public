#!/usr/bin/env python3
"""18.2d Phase 1 scorer. Applies the FROZEN rule in ARCHITECTURE_IMPLEMENTATION.md (18.2d-prep) and nothing else. Every arm is played
PLAIN: no search for any s57 arm. The only searched player is the ship, in the X cells.

Cells (eval/research/18.2/run_phase1.sh, final checkpoints):
  sim   H-<arm>-p<k>   the arm against s41c plain, 200 a seat, seed 1801; the arm's M is the mean hp_diff_sum
        X-<arm>-p<k>   s41c SEARCHED (3,4,16) against the arm, 200 a seat, seed 1802; the arm's M is MINUS the mean
        E1-<arm>-p<k>  the arm against EXP1 plain, 200 a seat, seed 1803
  bots  <arm> p<k>     tools/eval.py reports against the C bots 154..159, 100 games a bot a seat, seed 1804; M is hp_differential.mean
  rt    R-<arm>-<bot>  the Java bridge, p1, 100 games, plain, no input sync: Thunder2021 seed 13165, ERHEA_PI seed 14165

  GO     the better of the best V2Ctrl and the best V2Blind (the two arms played in real time) beats s41c plain by at least +200 hp
         (H cells) AND has M >= +150 against Thunder2021 AND against ERHEA_PI in real time, each with a late share of at most 0.5%.
  NO GO  any complete result that fails one of those.
  PARTIAL a missing or short cell: no verdict.
Phase 2's use_live_control is chosen from the paired V2Ctrl - V2Blind margin on the H cells over the three seeds (a paired-t 95%
interval): 1 if the mean is above 0, 0 otherwise, with `significant` set when the interval excludes 0. Reported, never gating: every
arm's X, E1 and bot margins, V1Clean beside the v2 arms, and each real-time arm's late share.

usage: score_phase1.py --sim DIR --bots DIR [--rt DIR]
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


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


base = _load("score1610_182", "eval/research/16.10/score.py")

SEEDS = (2001, 2002, 2003)
CTRL = [f"s57{c}-V2Ctrl-s{s}" for c, s in zip("abc", SEEDS)]
BLIND = [f"s57{c}-V2Blind-s{s}" for c, s in zip("def", SEEDS)]
CLEAN = [f"s57{c}-V1Clean-s{s}" for c, s in zip("ghi", SEEDS)]
ARMS = CTRL + BLIND + CLEAN
BOT_IDS = (154, 155, 156, 157, 158, 159)
GAIN, RT_FLOOR, LATE_CAP = 200.0, 150.0, 0.005
RT_BOTS = ("Thunder2021", "ERHEA_PI")
BOT_REPORT = re.compile(r"-phase1-(?P<arm>.+)-p(?P<k>[12])-bot(?P<bot>\d+)\.json$")


def sim_cell(sim, name, expect, partial):
    got = base.games(Path(sim) / "ck" / name / "checkpoint.jsonl")
    if got is None:
        partial.append(f"{name}: no games")
        return None
    if len(got) != expect:
        partial.append(f"{name}: {len(got)} of {expect} games")
    return got


# 18.2d (reviewer, Henry agreed 2026-11-24): env_eval refuses --search when either seat plays at the cc cadence (the search follows
# the 4-frame clock), so the X cells of the six v2 arms cannot run. X never gates; for a v2 arm it is recorded as not runnable (None)
# and its missing cells do not make the verdict PARTIAL. V1Clean's X cells still run and are still required.
X_NOT_RUNNABLE = frozenset(CTRL + BLIND)


def arm_sim(sim, arm, partial):
    """H, X and E1 margins for one arm, both seats pooled; X is negated (s41c is the player there)."""
    out = {}
    if arm in X_NOT_RUNNABLE:
        out["h2h_searched"] = None
    for key, prefix, sign in (("h2h_plain", "H", 1.0), ("h2h_searched", "X", -1.0), ("exp1", "E1", 1.0)):
        if key in out:
            continue
        values = []
        for k in (1, 2):
            cell = sim_cell(sim, f"{prefix}-{arm}-p{k}", 200, partial)
            if cell is None:
                break
            values += cell
        else:
            out[key] = sign * statistics.fmean(values)
    return out if len(out) == 3 else None


def arm_bots(bots, arm, partial):
    """Per C bot, the mean of the two seats' hp_differential.mean; None when a report is missing."""
    found = {}
    for path in sorted((Path(bots) / "reports").glob("*.json")):
        m = BOT_REPORT.search(path.name)
        if m and m.group("arm") == arm:
            report = json.loads(path.read_text())
            found[(int(m.group("bot")), int(m.group("k")))] = report["results"]["hp_differential"]
    out = {}
    for bot in BOT_IDS:
        rows = [found.get((bot, k)) for k in (1, 2)]
        if any(r is None for r in rows):
            partial.append(f"{arm}: no report against bot {bot}")
            return None
        out[bot] = statistics.fmean(r["mean"] for r in rows)
    return out


def rt_arm(rt, arm, partial):
    out = {}
    for bot in RT_BOTS:
        name = f"R-{arm}-{bot}"
        values = base.jar(Path(rt) / "ck" / name / f"{bot}.jsonl", 0)
        if values is None:
            partial.append(f"{name}: no results")
            return None
        if len(values) != 100:
            partial.append(f"{name}: {len(values)} of 100 games")
        late = base.late(rt, name)
        if late is None:
            partial.append(f"{name}: no latency report")
        out[bot] = {"M": statistics.fmean(values), "late_share": late}
    return out


def h2h_cells(sim, arm):
    """The arm's plain head-to-head margin against s41c: both seats' 200 games pooled. None unless both cells are complete."""
    values = []
    for k in (1, 2):
        got = base.games(Path(sim) / "ck" / f"H-{arm}-p{k}" / "checkpoint.jsonl")
        if got is None or len(got) != 200:
            return None
        values += got
    return statistics.fmean(values)


def best_of(family, h2h):
    """The family's arm with the highest plain h2h margin; a tie goes to the lower seed. None when no arm has complete cells."""
    have = [a for a in family if a in h2h]
    return sorted(have, key=lambda a: (-h2h[a], base.seed_of(a)))[0] if have else None


def score(sim, bots, rt=None):
    partial = []
    arms = {}
    h2h = {a: m for a in ARMS if (m := h2h_cells(sim, a)) is not None}
    for arm in ARMS:
        measures = arm_sim(sim, arm, partial)
        margins = arm_bots(bots, arm, partial)
        if measures and margins:
            arms[arm] = {**measures, "bots": margins, "bots_mean": statistics.fmean(margins.values())}
    out = {"arms": arms, "partial": partial}
    pairs = [(c, b) for c, b in zip(CTRL, BLIND) if c in arms and b in arms]
    if pairs:
        delta = [arms[c]["h2h_plain"] - arms[b]["h2h_plain"] for c, b in pairs]
        stats = base.paired(delta)
        out["ctrl_minus_blind"] = {"pairs": [{"seed": base.seed_of(c), "Ctrl": c, "Blind": b,
                                              "h2h_plain": d} for (c, b), d in zip(pairs, delta)],
                                   "h2h_plain": stats}
        for key in ("exp1", "bots_mean"):
            out["ctrl_minus_blind"][key] = base.paired([arms[c][key] - arms[b][key] for c, b in pairs])
        out["ctrl_minus_blind"]["h2h_searched"] = "not runnable (env_eval refuses search against a cc seat)"
        out["use_live_control"] = 1 if stats[0] > 0 else 0
        out["use_live_control_significant"] = bool(stats[1] is not None and (stats[1] > 0 or stats[2] < 0))
    # Pre-registered (18.2d-prep.1): in each family, the arm with the highest plain head-to-head margin against s41c (the H cells,
    # both seats pooled); a tie goes to the lower seed. It reads the H cells alone, so the sim cells name the two real-time arms
    # before the bot or real-time cells exist.
    out["h2h_plain_by_arm"] = h2h
    out["best_ctrl"] = best_of(CTRL, h2h)
    out["best_blind"] = best_of(BLIND, h2h)
    v2 = [a for a in CTRL + BLIND if a in h2h]
    if v2:
        out["best_v2"] = best_of(CTRL + BLIND, h2h)
    if rt is not None and out.get("best_ctrl") and out.get("best_blind"):
        out["rt"] = {}
        for arm in (out["best_ctrl"], out["best_blind"]):
            got = rt_arm(rt, arm, partial)
            if got:
                out["rt"][arm] = got
    if partial or len(arms) != len(ARMS):
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
        return out
    if rt is None or len(out.get("rt", {})) != 2:
        out["verdict"] = "PARTIAL: no verdict (the real-time cells for the best V2Ctrl and the best V2Blind are missing)"
        return out
    # The GO arm is the better of the two real-time arms by the simulator head to head.
    go_arm = sorted(out["rt"], key=lambda a: (-arms[a]["h2h_plain"], base.seed_of(a)))[0]
    rows = out["rt"][go_arm]
    gates = {
        "1 plain h2h vs s41c >= +200": {"arm": go_arm, "value": arms[go_arm]["h2h_plain"],
                                         "pass": arms[go_arm]["h2h_plain"] >= GAIN},
        "2 real time M >= +150 vs both": {"M": {b: rows[b]["M"] for b in RT_BOTS},
                                           "pass": all(rows[b]["M"] >= RT_FLOOR for b in RT_BOTS)},
        "3 late share <= 0.5%": {"late_share": {b: rows[b]["late_share"] for b in RT_BOTS},
                                  "pass": all(rows[b]["late_share"] is not None and rows[b]["late_share"] <= LATE_CAP
                                              for b in RT_BOTS)},
    }
    out["gates"] = gates
    out["go_arm"] = go_arm
    if all(g["pass"] for g in gates.values()):
        out["verdict"] = (f"GO: {go_arm}; use_live_control {out['use_live_control']}"
                          f"{'' if out['use_live_control_significant'] else ' (not significant)'} for Phase 2")
    else:
        out["verdict"] = "NO GO: " + "; ".join(k for k, g in gates.items() if not g["pass"])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sim", required=True)
    parser.add_argument("--bots", required=True)
    parser.add_argument("--rt")
    args = parser.parse_args(argv)
    result = score(args.sim, args.bots, args.rt)
    print(json.dumps(result, indent=2))
    print(result["verdict"])
    # The two arms to play in real time, by the pre-registered rule; run_phase1.sh PART=rt reads them from this score (SCORE_JSON).
    if result.get("best_ctrl") and result.get("best_blind"):
        print(f"CTRL_BEST={result['best_ctrl']}")
        print(f"BLIND_BEST={result['best_blind']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
