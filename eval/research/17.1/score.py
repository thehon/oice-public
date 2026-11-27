#!/usr/bin/env python3
"""17.1b scorer. Applies the FROZEN stage 1 rule in ARCHITECTURE_IMPLEMENTATION.md (17.1b) and nothing else.

Arms: K s54{a..e}-K-d14-s130{1..5} (flag off) and L s54{f..j}-L-d14-s130{1..5} (learner_rows_only 1), paired by seed.
Cells (eval/research/17.1/run.sh, final checkpoints, searched): EXP1 200 per seat seed 1710; the 8 s43 attackers 100 per seat per
family seed 1711; the guard rail against s42b and s42c, 20 games a seat each (guard.sh, seeds 171200 + 1000 g).
  LEAD    all three hold:
          1. pooled s43 M, L - K paired over the five seeds, paired-t 95% lower bound > 0
          2. EXP1 M, L - K mean over the five pairs >= -50
          3. STAND_D_DB_BB starts per game against s42b and s42c pooled, mean over L arms >= 0.8 x mean over K arms
  NO LEAD any complete result that fails one. A missing or short cell of any of the ten arms is PARTIAL: no verdict.
Reported, never gating: the per-seed pairs; EXP1 paired interval; each arm's value loss and a variance-normalised value loss
from its train_curve.jsonl (--curves DIR holding <arm id>/train_curve.jsonl), last 20% of steps. The trainer logs no explained
variance: 1 - EV is about value_loss / ret_std^2, so that ratio is reported as `value_over_ret_var`, a proxy and nothing more.
The ship's cells are not used.

usage: score.py --cells STAGE1_DIR --guard GUARD_DIR [--curves DIR]
"""
import argparse
import importlib.util
import json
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


base = _load("score1610_171", "eval/research/16.10/score.py")
g12 = _load("score1612_171", "eval/research/16.12/score.py")

SEEDS = (1301, 1302, 1303, 1304, 1305)
K_ARMS = [f"s54{c}-K-d14-s{s}" for c, s in zip("abcde", SEEDS)]
L_ARMS = [f"s54{c}-L-d14-s{s}" for c, s in zip("fghij", SEEDS)]
EXP1_FLOOR = -50.0
KEEP = 0.8


def curve_stats(path):
    """Mean value loss, mean ret_std and the ratio value/ret_std^2 over the last 20% of steps of a train_curve.jsonl."""
    path = Path(path)
    if not path.is_file():
        return None
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if "value" in r and "ret_std" in r]
    if not rows:
        return None
    last = rows[-1]["step"] * 0.8
    tail = [r for r in rows if r["step"] >= last] or rows[-1:]
    v = statistics.fmean(r["value"] for r in tail)
    s = statistics.fmean(r["ret_std"] for r in tail)
    return {"value": v, "ret_std": s, "value_over_ret_var": (v / (s * s)) if s else None, "rows": len(tail)}


def score(cells, guard_dir, curves=None):
    partial, arms = [], {}
    for arm in K_ARMS + L_ARMS:
        local = []
        got = base.arm_measures(cells, arm, local)
        g = g12.guard(guard_dir, arm, local)
        partial += local
        if got and g:
            arms[arm] = {"exp1_M": got["exp1_M"], "s43_M": got["s43_M"], "starts_per_game": g["starts_per_game"],
                         "guard": g["per_opponent"]}
    out = {"arms": arms, "partial": partial}
    pairs = [(k, l) for k, l in zip(K_ARMS, L_ARMS) if k in arms and l in arms]
    out["pairs"] = [{"seed": base.seed_of(k), "K": k, "L": l, **{key: arms[l][key] - arms[k][key]
                                                                  for key in ("exp1_M", "s43_M", "starts_per_game")}}
                    for k, l in pairs]
    if pairs:
        out["L_minus_K"] = {key: base.paired([arms[l][key] - arms[k][key] for k, l in pairs])
                            for key in ("exp1_M", "s43_M", "starts_per_game")}
    if curves:
        out["curves"] = {a: curve_stats(Path(curves) / a / "train_curve.jsonl") for a in K_ARMS + L_ARMS}
        out["curves_mean"] = {}
        for kind, group in (("K", K_ARMS), ("L", L_ARMS)):
            got = [out["curves"][a] for a in group if out["curves"][a]]
            if got:
                out["curves_mean"][kind] = {key: statistics.fmean(c[key] for c in got if c[key] is not None)
                                            for key in ("value", "ret_std", "value_over_ret_var")}
    if partial or len(pairs) != len(K_ARMS):
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
        return out
    s43 = out["L_minus_K"]["s43_M"]
    k_starts = statistics.fmean(arms[k]["starts_per_game"] for k in K_ARMS)
    l_starts = statistics.fmean(arms[l]["starts_per_game"] for l in L_ARMS)
    gates = {
        "1 s43 L-K paired lower bound > 0": {"value": s43, "pass": s43[1] is not None and s43[1] > 0},
        "2 EXP1 L-K >= -50": {"value": out["L_minus_K"]["exp1_M"], "pass": out["L_minus_K"]["exp1_M"][0] >= EXP1_FLOOR},
        "3 starts vs s42b+s42c >= 0.8 K": {"K": k_starts, "L": l_starts, "ratio": (l_starts / k_starts) if k_starts else None,
                                           "pass": k_starts > 0 and l_starts >= KEEP * k_starts}}
    out["gates"] = gates
    if all(v["pass"] for v in gates.values()):
        out["verdict"] = "LEAD: learner_rows_only (the reviewer scopes the 300M from-scratch test of the s39 recipe)"
    else:
        out["verdict"] = "NO LEAD: " + "; ".join(k for k, v in gates.items() if not v["pass"]) + \
            " (record it, close 17.1, the flag stays off)"
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cells", required=True)
    parser.add_argument("--guard", required=True)
    parser.add_argument("--curves")
    args = parser.parse_args(argv)
    result = score(args.cells, args.guard, args.curves)
    print(json.dumps(result, indent=2))
    print(result["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
