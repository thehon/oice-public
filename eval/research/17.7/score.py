#!/usr/bin/env python3
"""17.7b scorer. Applies the FROZEN 16.12 stage 1 and stage 2 rules (ARCHITECTURE_IMPLEMENTATION.md, 17.7b) to the A arms.

A arms: s56{a..e}-A-d14-s{181..185} (the 16.12 D recipe with a constant retention anchor), paired by seed with the D arms
s52{a..e}-D-d14-s{181..185}. Cells (eval/research/17.7/run.sh, final checkpoints, searched, 16.12's seeds): EXP1 200 per seat seed
1610; the 8 s43 attackers 100 per seat per family seed 1611; the guard rail against s42b and s42c, 20 games a seat each, seeds
160000 + 1000 g. The D arms' and the ship's rows are 16.12's and are read, not rerun.
Stage 1:
  eligible   pooled s43 M within -50 of the ship's AND STAND_D_DB_BB starts per game (s42b + s42c pooled) at least 0.8 x the ship's
  candidate  the eligible A arm with the highest EXP1 M; a tie goes to the lower seed. No eligible arm: NO LEAD.
  reported, not gating: A - D paired over the five seeds on EXP1 M, s43 M and starts per game; each A arm's last anchor_kl
  (--consoles DIR holding <arm id>/console, the sweep's console log).
  A missing or short cell of an A arm or of the ship is PARTIAL. A missing D cell only blanks the reported A - D line.
Stage 2 is 16.12's, unchanged, for the candidate against the ship (16.12/score.py stage2). Reported beside it: the candidate's real-time
margins against s52a's (Thunder2021 -220, ERHEA_PI -107, 16.12), the direct read on whether the anchor retains.

usage:
  score.py stage1 --a A_STAGE1 --d D_STAGE1 --c C_STAGE1 --guard-a A_GUARD --guard-d D_GUARD [--consoles DIR]
  score.py stage2 --cand ARM --a A_STAGE1 --c C_STAGE1 --sim DIR --rt DIR --h2h DIR --screen SCORE_JSON
(C_STAGE1 is the 16.10b stage 1 directory holding the ship's cells; D_GUARD holds the D arms' and the ship's guard rows.)
"""
import argparse
import importlib.util
import json
import re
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


base = _load("score1610_177", "eval/research/16.10/score.py")
g12 = _load("score1612_177", "eval/research/16.12/score.py")
smoke = _load("check_smoke177b", "eval/research/17.7/check_smoke.py")

A_ARMS = [f"s56{c}-A-d14-s{181 + i}" for i, c in enumerate("abcde")]
D_ARMS = g12.D_ARMS
KEEP = g12.KEEP_FRACTION
FLOOR = g12.FLOOR
S52A_RT = {"Thunder2021": -220.0, "ERHEA_PI": -107.0}
KEYS = ("exp1_M", "s43_M", "starts_per_game")


def last_anchor_kl(consoles, arm):
    path = Path(consoles) / arm / "console"
    if not path.is_file():
        return None
    rows = smoke.lines_of(path.read_text(encoding="utf-8", errors="replace"))
    rows = [r for r in rows if r[3] > 0]
    return rows[-1][1] if rows else None


def stage1(a_dir, d_dir, c_dir, guard_a, guard_d, consoles=None):
    partial = []
    ship = base.arm_measures(c_dir, g12.SHIP, partial)
    ship_guard = g12.guard(guard_d, g12.SHIP, partial)
    arms = {}
    for arm in A_ARMS:
        local = []
        got = base.arm_measures(a_dir, arm, local)
        g = g12.guard(guard_a, arm, local)
        partial += local
        if got and g:
            arms[arm] = {"exp1_M": got["exp1_M"], "s43_M": got["s43_M"], "starts_per_game": g["starts_per_game"],
                         "guard": g["per_opponent"]}
            if consoles:
                arms[arm]["last_anchor_kl"] = last_anchor_kl(consoles, arm)
    out = {"arms": arms, "ship": None, "partial": partial}
    if ship and ship_guard:
        out["ship"] = {"exp1_M": ship["exp1_M"], "s43_M": ship["s43_M"],
                       "starts_per_game": ship_guard["starts_per_game"], "guard": ship_guard["per_opponent"]}
    d_arms, missing = {}, []
    for arm in D_ARMS:
        local = []
        got = base.arm_measures(d_dir, arm, local)
        g = g12.guard(guard_d, arm, local)
        if got and g:
            d_arms[arm] = {k: v for k, v in {"exp1_M": got["exp1_M"], "s43_M": got["s43_M"],
                                             "starts_per_game": g["starts_per_game"]}.items()}
        else:
            missing += local or [f"{arm}: no cells"]
    out["d_arms"], out["reported_missing"] = d_arms, missing
    pairs = [(a, d) for a, d in zip(A_ARMS, D_ARMS) if a in arms and d in d_arms]
    if pairs:
        out["A_minus_D"] = {key: base.paired([arms[a][key] - d_arms[d][key] for a, d in pairs]) for key in KEYS}
        out["A_minus_D_pairs"] = [{"A": a, "D": d, **{k: arms[a][k] - d_arms[d][k] for k in KEYS}} for a, d in pairs]
    if partial or out["ship"] is None or len(arms) != len(A_ARMS):
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
        return out
    eligible = [a for a, v in arms.items()
                if v["s43_M"] >= out["ship"]["s43_M"] + FLOOR
                and v["starts_per_game"] >= KEEP * out["ship"]["starts_per_game"]]
    out["eligible"] = eligible
    out["keeps_the_move"] = {a: (v["starts_per_game"] / out["ship"]["starts_per_game"]) if out["ship"]["starts_per_game"]
                             else None for a, v in arms.items()}
    if not eligible:
        out["verdict"] = "NO LEAD: no A arm is within -50 on s43 and keeps 0.8 of the ship's STAND_D_DB_BB starts"
    else:
        best = sorted(eligible, key=lambda a: (-arms[a]["exp1_M"], g12.seed_of(a)))[0]
        out["candidate"] = best
        out["verdict"] = f"LEAD: candidate {best}"
    return out


def stage2(cand, a_dir, c_dir, sim, rt, h2h, screen):
    out = g12.stage2(cand, a_dir, c_dir, sim, rt, h2h, screen)
    bots = out.get("items", {}).get("4 Java real time", {}).get("bots", {})
    ref = {}
    for bot, s52a in S52A_RT.items():
        diff = bots.get(bot, {}).get("cand-ship")
        ref[bot] = {"candidate_minus_ship": diff[0] if diff else None, "s52a_minus_ship": s52a,
                    "gain_over_s52a": (diff[0] - s52a) if diff else None}
    out["reported_vs_s52a"] = ref
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    one, two = sub.add_parser("stage1"), sub.add_parser("stage2")
    for p in (one, two):
        p.add_argument("--a", required=True)
        p.add_argument("--c", required=True)
    one.add_argument("--d", required=True)
    one.add_argument("--guard-a", required=True)
    one.add_argument("--guard-d", required=True)
    one.add_argument("--consoles")
    two.add_argument("--cand", required=True)
    two.add_argument("--sim", required=True)
    two.add_argument("--rt", required=True)
    two.add_argument("--h2h", required=True)
    two.add_argument("--screen", required=True)
    args = parser.parse_args(argv)
    if args.stage == "stage1":
        result = stage1(args.a, args.d, args.c, args.guard_a, args.guard_d, args.consoles)
    else:
        result = stage2(args.cand, args.a, args.c, args.sim, args.rt, args.h2h, args.screen)
    print(json.dumps(result, indent=2))
    print(result["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
