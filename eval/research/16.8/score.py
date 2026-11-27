#!/usr/bin/env python3
"""16.8 scorer. m1 and m3 are descriptive; m2 applies the FROZEN development rule and nothing else.

usage: .venv/bin/python eval/research/16.8/score.py m1 DIR
       .venv/bin/python eval/research/16.8/score.py m2 RT_DIR SIM_DIR
       .venv/bin/python eval/research/16.8/score.py m3 DIR

m1: per cell (BlackMamba and Thunder2021, placement a and b), from the timing logs: late share (report and
    rows), where late decisions spend their time against on-time ones (the C buckets and the Python overhead),
    in which states, the decision-gap and tick-fn spread, and the non-search overhead's 99.9th percentile with
    the D the ticket's formula gives: D = floor(16.67 - p99.9 overhead - 1) ms. The reviewer records D.
m2: ADOPT T if 1, 2 and 3 all hold; otherwise the ship stays.
    1. quiet Thunder2021 and ERHEA_PI: T - S >= -50 per bot, and T's late share <= 0.3%.
    2. loaded, same opponents: T's late share <= 1% and below S's in both cells. T - S reported.
    3. simulator, the 8 s43 attackers, both seats, 200 games, seed 168: T - S >= -50 pooled. Decisions cut reported.
m3: S and T against BlackMamba, real time, two seeds: M, late share, T - S. Not a selection metric.
A missing cell or a short cell gives PARTIAL and no verdict.
"""
import gzip
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
LATE_MS = 16.67
BOTS = ("Thunder2021", "ERHEA_PI")
FAMS = "s43a s43b s43c s43d s43e s43f s43g s43h".split()
FLOOR, QUIET_LATE, LOADED_LATE = -50.0, 0.003, 0.01
STATES = {0: "STAND", 1: "CROUCH", 2: "AIR", 3: "DOWN"}
BUCKETS = ("live", "belief", "rebuild", "rollout_wall", "forward", "self", "opp", "step", "bind")


def welch(a, b):
    diff = statistics.fmean(a) - statistics.fmean(b)
    se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
    return [diff, diff - 1.96 * se, diff + 1.96 * se]


def results(path):
    if not path.is_file():
        return None
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def margins(rows):
    return [r["hp_diff_sum"] for r in rows]


def report(dirpath, cell):
    path = Path(dirpath) / "reports" / f"{cell}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def late_share(rep):
    lat = rep["latency"]
    return lat["over_16_67_ms"] / lat["n"] if lat["n"] else None


def timing_rows(dirpath, cell):
    path = Path(dirpath) / "timing" / f"{cell}.jsonl.gz"
    if not path.is_file():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(x) for x in handle if x.strip()]


def percentile(values, q):
    if not values:
        return None
    values = sorted(values)
    k = min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))
    return values[k]


def overhead_ms(row):
    """Frame in to the search call, plus the search's return to the action out. With the lead, the search
    starts on an earlier frame: that frame's pre-search time counts, not this frame's."""
    begin = row.get("begin")
    pre = begin["pre_ns"] if begin else row["pre_ns"]
    return (pre + row["post_ns"]) / 1e6


def bucket_means(rows):
    out = {}
    for name in BUCKETS:
        values = [r["buckets"][name] for r in rows]
        out[name] = statistics.fmean(values) if values else None
    for name, key in (("pre", "pre_ns"), ("decide", "decide_ns"), ("post", "post_ns")):
        values = [r[key] / 1e6 for r in rows]
        out[name] = statistics.fmean(values) if values else None
    begins = [r["begin"]["call_ns"] / 1e6 for r in rows if r.get("begin")]
    out["begin_call"] = statistics.fmean(begins) if begins else None
    return out


def m1_cell(dirpath, cell):
    rep, rows = report(dirpath, cell), timing_rows(dirpath, cell)
    res = results(Path(dirpath) / "ck" / cell / f"{cell.split('-')[1]}.jsonl")
    if rep is None or rows is None or res is None:
        return None
    late = [r for r in rows if r["late"]]
    ok = [r for r in rows if not r["late"]]
    late_mean, ok_mean = bucket_means(late), bucket_means(ok)
    excess = {k: (late_mean[k] - ok_mean[k]) for k in late_mean
              if late_mean[k] is not None and ok_mean[k] is not None}
    states = Counter((STATES.get(r["state"]["me"], "?"), STATES.get(r["state"]["opp"], "?")) for r in late)
    all_states = Counter((STATES.get(r["state"]["me"], "?"), STATES.get(r["state"]["opp"], "?")) for r in rows)
    gaps = Counter()
    by_round = {}
    for r in rows:
        by_round.setdefault((r["game"], r["round"]), []).append(r["tick"])
    for ticks in by_round.values():
        ticks.sort()
        gaps.update(b - a for a, b in zip(ticks, ticks[1:]))
    lag = Counter(r["tick"] - r["fn"] for r in rows)
    over = [overhead_ms(r) for r in rows]
    p999 = percentile(over, 0.999)
    return {
        "games": len(res), "M": statistics.fmean(margins(res)),
        "late_share_report": late_share(rep), "decisions_logged": len(rows), "late_decisions": len(late),
        "late_share_decisions": len(late) / len(rows) if rows else None,
        "late_mean_ms": late_mean, "on_time_mean_ms": ok_mean, "excess_ms": excess,
        "largest_excess": max(excess, key=excess.get) if excess else None,
        "late_by_state": {f"{a}/{b}": {"late": n, "late_share_of_late": n / len(late),
                                       "share_of_all": all_states[(a, b)] / len(rows)}
                          for (a, b), n in states.most_common(8)} if late else {},
        "late_distance_mean": statistics.fmean([r["state"]["distance"] for r in late if r["state"]["distance"] is not None]) if late else None,
        "late_with_projectiles": sum(1 for r in late if r["state"]["projectiles"]) / len(late) if late else None,
        "decision_gaps": dict(sorted(gaps.items())),
        "gap_not_4_share": 1 - gaps[4] / sum(gaps.values()) if gaps else None,
        "tick_minus_fn": dict(sorted(lag.items())),
        "overhead_ms": {"p50": percentile(over, 0.5), "p99": percentile(over, 0.99), "p99_9": p999},
        "D_from_this_cell": math.floor(LATE_MS - p999 - 1.0) if p999 is not None else None,
        "rows_late_vs_report": {"rows_late": len(late), "report_over_16_67": rep["latency"]["over_16_67_ms"],
                                "report_p99_ms": rep["latency"]["p99_ms"]},
    }


def m1(dirpath):
    partial, cells = [], {}
    for bot in ("BlackMamba", "Thunder2021"):
        for place in ("a", "b"):
            name = f"M1-{bot}-{place}"
            got = m1_cell(dirpath, name)
            if got is None:
                partial.append(f"{name}: missing")
            else:
                cells[name] = got
    pooled = []
    for name in cells:
        rows = timing_rows(dirpath, name) or []
        pooled += [overhead_ms(r) for r in rows]
    p999 = percentile(pooled, 0.999)
    return {"cells": cells, "pooled_overhead_p99_9_ms": p999,
            "D_from_pooled": math.floor(LATE_MS - p999 - 1.0) if p999 is not None else None,
            "placement_effect": {bot: {"a": cells.get(f"M1-{bot}-a", {}).get("late_share_report"),
                                       "b": cells.get(f"M1-{bot}-b", {}).get("late_share_report")}
                                 for bot in ("BlackMamba", "Thunder2021")},
            "partial": partial}


def m2(rt, sim):
    partial, out = [], {"items": {}}
    rows = {}
    for mode in ("quiet", "loaded"):
        for bot in BOTS:
            for arm in ("S", "T"):
                name = f"M2-{mode}-{arm}-{bot}"
                res = results(Path(rt) / "ck" / name / f"{bot}.jsonl")
                rep = report(rt, name)
                if res is None or rep is None:
                    partial.append(f"{name}: missing")
                    continue
                if len(res) != 100:
                    partial.append(f"{name}: {len(res)} of 100 games")
                rows[(mode, bot, arm)] = {"M": statistics.fmean(margins(res)), "values": margins(res),
                                          "late_share": late_share(rep), "p99_ms": rep["latency"]["p99_ms"]}
    ok1 = ok2 = True
    item1, item2 = {}, {}
    for bot in BOTS:
        s, t = rows.get(("quiet", bot, "S")), rows.get(("quiet", bot, "T"))
        if not s or not t:
            ok1 = False
            continue
        d = welch(t["values"], s["values"])
        item1[bot] = {"S_M": s["M"], "T_M": t["M"], "T-S": d, "S_late": s["late_share"], "T_late": t["late_share"]}
        ok1 = ok1 and d[0] >= FLOOR and t["late_share"] <= QUIET_LATE
        s, t = rows.get(("loaded", bot, "S")), rows.get(("loaded", bot, "T"))
        if not s or not t:
            ok2 = False
            continue
        item2[bot] = {"S_late": s["late_share"], "T_late": t["late_share"], "T-S": welch(t["values"], s["values"]),
                      "S_M": s["M"], "T_M": t["M"]}
        ok2 = ok2 and t["late_share"] <= LOADED_LATE and t["late_share"] < s["late_share"]
    out["items"]["1 quiet bots"] = {"bots": item1, "pass": ok1 and len(item1) == 2}
    out["items"]["2 loaded bots"] = {"bots": item2, "pass": ok2 and len(item2) == 2}
    sim_vals = {"S": [], "T": []}
    cut = Counter()
    for arm in ("S", "T"):
        for fam in FAMS:
            for seat in ("p1", "p2"):
                cell = Path(sim) / "ck" / f"M2sim-{arm}-{fam}-{seat}"
                path = cell / "checkpoint.jsonl"
                if not path.is_file():
                    partial.append(f"{cell.name}: no games")
                    continue
                vals = [json.loads(x)["hp_diff_sum"] for x in path.read_text().splitlines() if x.strip()]
                if len(vals) != 200:
                    partial.append(f"{cell.name}: {len(vals)} of 200 games")
                sim_vals[arm].extend(vals)
                header = json.loads((cell / "header.json").read_text()) if (cell / "header.json").is_file() else {}
                if arm == "T" and header.get("search_deadline"):
                    for k in ("decisions", "cut", "none", "rounds"):
                        cut[k] += header["search_deadline"][k]
    if sim_vals["S"] and sim_vals["T"]:
        d = welch(sim_vals["T"], sim_vals["S"])
        out["items"]["3 simulator"] = {"S": statistics.fmean(sim_vals["S"]), "T": statistics.fmean(sim_vals["T"]),
                                       "T-S": d, "pass": d[0] >= FLOOR, "T_decisions_cut": dict(cut),
                                       "cut_share": cut["cut"] / cut["decisions"] if cut["decisions"] else None}
    out["partial"] = partial
    if partial or len(out["items"]) != 3:
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
    elif all(v["pass"] for v in out["items"].values()):
        out["verdict"] = "ADOPT T"
    else:
        out["verdict"] = "SHIP STAYS: " + "; ".join(k for k, v in out["items"].items() if not v["pass"])
    return out


def m3(dirpath):
    partial, arms = [], {"S": [], "T": []}
    lat = {"S": [], "T": []}
    for arm in ("S", "T"):
        for seed in (7171, 8171):
            name = f"M3-{arm}-{seed}"
            res = results(Path(dirpath) / "ck" / name / "BlackMamba.jsonl")
            rep = report(dirpath, name)
            if res is None or rep is None:
                partial.append(f"{name}: missing")
                continue
            arms[arm].extend(res)
            lat[arm].append(late_share(rep))
    out = {"partial": partial}
    for arm in ("S", "T"):
        rows = arms[arm]
        if rows:
            wins = sum(1 for r in rows if r["match_outcome"] == "win")
            out[arm] = {"games": len(rows), "M": statistics.fmean(margins(rows)), "wins": wins,
                        "hp_positive": sum(1 for r in rows if r["hp_diff_sum"] > 0),
                        "late_share_per_cell": lat[arm]}
    if arms["S"] and arms["T"]:
        out["T-S"] = welch(margins(arms["T"]), margins(arms["S"]))
        out["note"] = "16.7: ship real time -178 against input-synced -99, a 79 HP penalty. Not a selection metric."
    return out


def main(argv):
    if len(argv) < 3 or argv[1] not in ("m1", "m2", "m3"):
        print(__doc__)
        return 2
    if argv[1] == "m1":
        result = m1(argv[2])
    elif argv[1] == "m2":
        if len(argv) != 4:
            print(__doc__)
            return 2
        result = m2(argv[2], argv[3])
    else:
        result = m3(argv[2])
    print(json.dumps(result, indent=2))
    if "verdict" in result:
        print(result["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
