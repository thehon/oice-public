#!/usr/bin/env python3
"""14.4a scorer (reviewer), written before any screen game.

calib DIR   rollout frames per decision for B, A and C12..C20; the frozen rule:
            N = the smallest C N whose frames/decision >= B's.
screen DIR  the frozen statistic. Arm score = mean over the 16 s43 seat-cells
            of cell mean M (hp_diff_sum from the arm's seat). Contrast SE =
            sqrt(sum_cells(var_X/n + var_Y/n)) / 16, normal 95%.
            Lead: B-A lower > 0, B-C mean >= 0, each bot (mean of its 2 seats)
            B-A >= -50. The head-to-head guard is deferred to the jar (ticket).
"""
import json
import math
import statistics
import sys
from pathlib import Path

FAM = "s43a s43b s43c s43d s43e s43f s43g s43h".split()
SEATS = ("p1", "p2")


def games(d):
    return [json.loads(l)["hp_diff_sum"] for l in open(d / "checkpoint.jsonl")]


def header(d):
    return json.load(open(d / "header.json"))


def work(d):
    w = header(d)["work"]
    return w["frames"] / w["decisions"], w


def calib(base):
    ck = base / "ck"
    b, _ = work(ck / "B")
    a, _ = work(ck / "A")
    print(f"B frames/decision {b:.1f}   A {a:.1f}   ratio {b / a:.2f}")
    pick = None
    for n in range(12, 21):
        c, _ = work(ck / f"C{n}")
        ok = c >= b
        print(f"C{n} {c:.1f} {'>= B' if ok else '<  B'}")
        if ok and pick is None:
            pick = n
    print(f"FROZEN_N {pick if pick is not None else 'none (C20 largest feasible; report shortfall)'}")


def cellstat(d):
    g = games(d)
    return statistics.fmean(g), statistics.variance(g), len(g)


def contrast(ck, x, y, cells):
    dx = [cellstat(ck / f"{x}-{c}") for c in cells]
    dy = [cellstat(ck / f"{y}-{c}") for c in cells]
    k = len(cells)
    diff = sum(m for m, _, _ in dx) / k - sum(m for m, _, _ in dy) / k
    se = math.sqrt(sum(v / n for _, v, n in dx) + sum(v / n for _, v, n in dy)) / k
    return diff, diff - 1.96 * se, diff + 1.96 * se


def screen(base):
    ck = base / "ck"
    cells = [f"{f}-{s}" for f in FAM for s in SEATS]
    out = {}
    for arm in "ABC":
        out[f"score_{arm}"] = statistics.fmean(cellstat(ck / f"{arm}-{c}")[0] for c in cells)
    for x, y in (("B", "A"), ("B", "C"), ("C", "A")):
        out[f"{x}-{y}"] = contrast(ck, x, y, cells)
    out["per_family_B-A"] = {f: contrast(ck, "B", "A", [f"{f}-{s}" for s in SEATS])[0] for f in FAM}
    out["bots_B-A"] = {b: contrast(ck, "B", "A", [f"{b}-{s}" for s in SEATS]) for b in ("bot8", "bot9")}
    rep = {}
    for arm in "ABC":
        names = [f"{arm}-{c}" for c in cells] + ([f"{arm}-bot{b}-{s}" for b in (8, 9) for s in SEATS]
                                                 if arm != "C" else [])
        fr = dec = ext = end = fb = 0
        waits, wmax, wall = [], [], []
        for nm in names:
            h = header(ck / nm)
            w = h["work"]
            fr += w["frames"]; dec += w["decisions"]; ext += w["extended"]
            end += w["endpoint_sum"]; fb += w["fallbacks"]
            if h["lead"]:
                waits.append(h["lead"]["wait_mean"]); wmax.append(h["lead"]["wait_max"])
            wall.append(h["wall_s"])
        kn = 3 * int(header(ck / names[0])["search"]["n"])
        rep[arm] = {"frames_per_decision": fr / dec, "mean_endpoint": end / dec,
                    "extended_share": ext / (dec * kn), "fallbacks_per_decision": fb / dec,
                    "lead_wait_mean_ms": statistics.fmean(waits) if waits else None,
                    "lead_wait_max_ms": max(wmax) if wmax else None,
                    "cell_wall_h_max": max(wall) / 3600}
    out["report"] = rep
    ba, bc = out["B-A"], out["B-C"]
    rule = {"1 B-A lower > 0": ba[1] > 0, "2 B-C mean >= 0": bc[0] >= 0,
            "4 bot8 B-A >= -50": out["bots_B-A"]["bot8"][0] >= -50,
            "4 bot9 B-A >= -50": out["bots_B-A"]["bot9"][0] >= -50}
    out["rule"] = rule
    out["verdict"] = "LEAD (jar confirmation next)" if all(rule.values()) else "NOT A LEAD"
    json.dump(out, open(base / "score.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    {"calib": calib, "screen": screen}[sys.argv[1]](Path(sys.argv[2]))
