#!/usr/bin/env python3
"""12.7 the ship recipe at delay 14, as fixed in ARCHITECTURE_IMPLEMENTATION 12.7 (written before the
runs). Per seed: plain panel v4 mean (all v4 members, averaged over the two seats) of the delay-14 arm
minus the delay-8 arm. The recipe result replicates if at least 4 of the 5 differences are positive and
their mean is >= +100. Pick: the delay-14 arm with the highest two-seat panel mean (tie: smaller seed).
Held-out and bot8 reported. The ship (s23-gen2-d8-s77) is context."""
import statistics as st
from pathlib import Path
S124 = Path(__file__).resolve().parents[1] / "12.4" / "summary.py"
g = {"__file__": str(S124)}  # 12.4's panel reader, unchanged (its definitions only)
exec(compile(S124.read_text().split("\nok = {}")[0], str(S124), "exec"), g)
PAIRS = {73: "s39a", 75: "s39b", 76: "s39c", 77: "s39d", 78: "s39e"}
# A panel that hangs on its box (the 10.7c hang) is rerun on the VM with tools/panel.py and read from
# vm-panels/<run>/ instead of the run branch (data source only).
VM = Path(__file__).resolve().parent / "vm-panels"


def panel(run):
    if not (VM / run).is_dir():
        return g["panel"](run)
    import json
    members = json.loads((S124.parents[3] / "eval/panel/v4.json").read_text())
    held = set(members["sets"]["held_out"]); out = {}
    for seat in (0, 1):
        vals = {m["id"]: float(json.loads((VM / run / f"{m['id']}-seat{seat}.json").read_text())
                               ["results"]["hp_differential"]["mean"]) for m in members["members"]}
        out[seat] = dict(mean=st.mean(vals.values()), held=st.mean(v for k, v in vals.items() if k in held),
                         bot8=vals["bot8"])
    return out


def two_seat(run):
    p = panel(run)
    return {k: (p[0][k] + p[1][k]) / 2 for k in ("mean", "held", "bot8")}, p


diffs, d14 = [], {}
for seed, sw in PAIRS.items():
    # s39b's delay-14 arm failed to collect (infrastructure) and was rerun as s39b2 (12.7 note).
    (a, pa), (b, pb) = two_seat(f"{sw}{'2' if sw == 's39b' else ''}-gen2-d14-s{seed}"), two_seat(f"{sw}-gen2-d8-s{seed}")
    d14[seed] = a["mean"]
    d = {k: a[k] - b[k] for k in a}; diffs.append(d["mean"])
    print(f"seed {seed}: d14 mean {pa[0]['mean']:+.0f}/{pa[1]['mean']:+.0f} held {a['held']:+.0f} bot8 {a['bot8']:+.0f} | "
          f"d8 mean {pb[0]['mean']:+.0f}/{pb[1]['mean']:+.0f} held {b['held']:+.0f} bot8 {b['bot8']:+.0f} | "
          f"d14-d8 mean {d['mean']:+.0f} held {d['held']:+.0f} bot8 {d['bot8']:+.0f}")
for ctx in ("s23-gen2-d8-s77", "s37-ctl-ship-d14-s95"):
    c, _ = two_seat(ctx)
    print(f"context {ctx}: mean {c['mean']:+.0f} held {c['held']:+.0f} bot8 {c['bot8']:+.0f}")
pos = sum(x > 0 for x in diffs)
ok = pos >= 4 and st.mean(diffs) >= 100
print(f"mean difference {st.mean(diffs):+.0f}, positive {pos}/5 -> " + ("REPLICATES" if ok else "does not replicate"))
pick = max(sorted(d14), key=lambda k: d14[k])
print(f"pick: {PAIRS[pick]}{'2' if PAIRS[pick] == 's39b' else ''}-gen2-d14-s{pick} (two-seat panel mean {d14[pick]:+.0f})")
