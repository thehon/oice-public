#!/usr/bin/env python3
"""14.4d gate 1 scorer (reviewer), written before any gate game.

Per cell: share of frames whose processing() exceeds 16.67 ms
(latency.over_16_67_ms / latency.n from the bridge report), with LEAD wait
and frames per decision from the BRIDGE SEARCH line (reported, no bar).
Fits: B share <= max(1.0 %, A's share at the same T).
Choice: the largest cap that fits at T = 2; else the largest at T = 4
(deployment would then need 4 search threads: Henry's call); else none,
and the line closes.
"""
import ast
import json
import re
import sys
from pathlib import Path

LINE = re.compile(r"^BRIDGE SEARCH seat0 work (\{.*\}) lead (\{.*\})$")
CAPS = (64, 48, 32)


def cell(base, name):
    rep = json.load(open(base / "reports" / f"{name}.json"))
    lat = rep["latency"]
    out = {"over": lat["over_16_67_ms"], "n": lat["n"], "share": lat["over_16_67_ms"] / lat["n"],
           "p99_ms": lat["p99_ms"], "max_ms": lat["max_ms"], "games": len(rep["results"])
           if isinstance(rep["results"], list) else rep["results"]}
    for line in (base / "ck" / f"{name}.log").read_text().splitlines():
        hit = LINE.match(line.strip())
        if hit:
            w, l = ast.literal_eval(hit.group(1)), ast.literal_eval(hit.group(2))
            out["frames_per_decision"] = w["frames"] / max(w["decisions"], 1)
            out["lead_wait_mean_ms"] = l["wait_ms_sum"] / max(l["waits"], 1)
            out["lead_wait_max_ms"] = l["wait_ms_max"]
    return out


def main(base):
    out, fits = {}, {}
    for T in (2, 4):
        a = cell(base, f"A-T{T}")
        out[f"A-T{T}"] = a
        bar = max(0.01, a["share"])
        for cap in CAPS:
            b = cell(base, f"B{cap}-T{T}")
            b["bar"] = bar
            b["fits"] = b["share"] <= bar
            out[f"B{cap}-T{T}"] = b
            fits[(cap, T)] = b["fits"]
    choice = None
    for T in (2, 4):
        ok = [c for c in CAPS if fits[(c, T)]]
        if ok:
            choice = {"cap": max(ok), "T": T}
            break
    out["choice"] = choice
    out["verdict"] = ("FITS: cap %d at T = %d" % (choice["cap"], choice["T"]) if choice else
                      "NOTHING FITS: line closes") + (
        " (deployment would need 4 search threads: Henry's call before gate 2)"
        if choice and choice["T"] == 4 else "")
    json.dump(out, open(base / "score.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
