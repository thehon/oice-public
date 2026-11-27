#!/usr/bin/env python3
"""14.4c jar scorer (reviewer), written before any jar game.

latency DIR  per cell: search wall per decision, LEAD wait mean/max, LEAD
             fallback rate (fallbacks / collects), frames per decision.
confirm DIR  the frozen rule:
  1. B - A on the s43 contrast (mean over 16 seat-cells of cell mean M, SE =
     sqrt(sum(var_B/n + var_A/n))/16, normal 95%): lower bound > 0.
  2. head-to-head, B's side, mean of the two seat means: >= -25.
  3. each jar bot (Thunder2021, ERHEA_PI; p1 only): B - A >= -50.
  4. B's LEAD fallback rate over its s43 cells <= A's + 0.02.
M is hp_diff_sum re-scored from round_results, self index 0 in p1, 1 in p2.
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
LINE = re.compile(r"^BRIDGE SEARCH seat(\d) work (\{.*\}) lead (\{.*\})$")


def margins(path, self_index):
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return [score_rounds(r["round_results"], expected_rounds=3, self_index=self_index)["hp_diff_sum"]
            for r in rows]


def cell(ck, name, file="checkpoint.jsonl"):
    m = margins(ck / name / file, 1 if name.endswith("-p2") else 0)
    return statistics.fmean(m), statistics.variance(m), len(m)


def search_stats(ck, name, seat):
    for line in (ck / f"{name}.log").read_text().splitlines():
        hit = LINE.match(line.strip())
        if hit and int(hit.group(1)) == seat:
            return ast.literal_eval(hit.group(2)), ast.literal_eval(hit.group(3))
    raise SystemExit(f"{name}: no BRIDGE SEARCH seat{seat} line")


def latency(base):
    ck = base / "ck"
    out = {}
    for T in (1, 2, 4):
        for arm in "AB":
            name = f"{arm}-T{T}"
            w, l = search_stats(ck, name, 0)
            out[name] = {"wall_ms_per_decision": w["wall_ms"] / max(w["decisions"], 1),
                         "frames_per_decision": w["frames"] / max(w["decisions"], 1),
                         "lead_wait_mean_ms": l["wait_ms_sum"] / max(l["waits"], 1),
                         "lead_wait_max_ms": l["wait_ms_max"],
                         "lead_fallback_rate": l["fallbacks"] / max(l["collects"], 1),
                         "games": len(margins(ck / name / "checkpoint.jsonl", 0))}
    json.dump(out, open(base / "latency.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


def confirm(base):
    ck = base / "ck"
    cells = [f"{f}-{s}" for f in FAM for s in ("p1", "p2")]
    b = [cell(ck, f"B-{c}") for c in cells]
    a = [cell(ck, f"A-{c}") for c in cells]
    k = len(cells)
    diff = sum(x[0] for x in b) / k - sum(x[0] for x in a) / k
    se = math.sqrt(sum(v / n for _, v, n in b) + sum(v / n for _, v, n in a)) / k
    out = {"score_B": sum(x[0] for x in b) / k, "score_A": sum(x[0] for x in a) / k,
           "B-A": [diff, diff - 1.96 * se, diff + 1.96 * se],
           "per_family_B-A": {f: statistics.fmean(cell(ck, f"B-{f}-{s}")[0] - cell(ck, f"A-{f}-{s}")[0]
                                                  for s in ("p1", "p2")) for f in FAM}}
    h1 = margins(ck / "H2H-p1" / "checkpoint.jsonl", 0)
    h2 = margins(ck / "H2H-p2" / "checkpoint.jsonl", 1)
    out["h2h_B"] = (statistics.fmean(h1) + statistics.fmean(h2)) / 2
    out["bots_B-A"] = {}
    for bot in ("Thunder2021", "ERHEA_PI"):
        bb = cell(ck, f"B-{bot}-p1", f"{bot}.jsonl")
        aa = cell(ck, f"A-{bot}-p1", f"{bot}.jsonl")
        out["bots_B-A"][bot] = {"B": bb[0], "A": aa[0], "diff": bb[0] - aa[0], "n": [bb[2], aa[2]]}
    rate = {}
    for arm in "AB":
        fb = col = 0
        waits = []
        for c in cells:
            _, l = search_stats(ck, f"{arm}-{c}", 1 if c.endswith("-p2") else 0)
            fb += l["fallbacks"]; col += l["collects"]
            waits.append(l["wait_ms_sum"] / max(l["waits"], 1))
        rate[arm] = {"lead_fallback_rate": fb / max(col, 1), "lead_wait_mean_ms": statistics.fmean(waits)}
    out["lead"] = rate
    out["games"] = {"s43": [x[2] for x in b + a], "h2h": [len(h1), len(h2)]}
    rule = {"1 B-A lower > 0": out["B-A"][1] > 0,
            "2 h2h B >= -25": out["h2h_B"] >= -25,
            "3 Thunder2021 B-A >= -50": out["bots_B-A"]["Thunder2021"]["diff"] >= -50,
            "3 ERHEA_PI B-A >= -50": out["bots_B-A"]["ERHEA_PI"]["diff"] >= -50,
            "4 B fallback <= A + 0.02": rate["B"]["lead_fallback_rate"] <= rate["A"]["lead_fallback_rate"] + 0.02}
    if NO_LEAD_RULE:  # 14.4d gate 2: condition 4 is gate 1, passed before any gate 2 game
        del rule["4 B fallback <= A + 0.02"]
        rule["4 gate 1 passed (14.4d)"] = True
    out["rule"] = rule
    out["verdict"] = "CONFIRMED" if all(rule.values()) else "NOT CONFIRMED"
    json.dump(out, open(base / "score.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


NO_LEAD_RULE = "--gate1-passed" in sys.argv

if __name__ == "__main__":
    {"latency": latency, "confirm": confirm}[sys.argv[1]](Path(sys.argv[2]))
