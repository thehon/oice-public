#!/usr/bin/env python3
"""Reviewer diagnosis, 11.4: where the HP goes against ERHEA_PI and Thunder2021,
with and without search. The 9.4c replay method (eval/research/9.4c/diag/),
reading .json or .json.gz replays, with cell windows taken from driver.log.

P1 is ours (PufferAgent). A hit is a frame where a side's HP drops, credited to
the attacker's action on that frame (or "projectile"). A sequence is hits less
than 40 frames apart; its opener is the first hit.
"""
from __future__ import annotations
import gzip, json, re, statistics as st, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
REPLAY = ROOT / "third_party/FightingICE7.1/log/replay"
DRIVER = Path(__file__).resolve().parent / "driver.log"
ATTACK_PREFIX = ("STAND_A", "STAND_B", "CROUCH_A", "CROUCH_B", "AIR_", "THROW", "STAND_F", "STAND_D",
                 "CROUCH_F", "BACK_STEP")


def load(p):
    with (gzip.open(p, "rt") if p.suffix == ".gz" else open(p)) as f:
        return json.load(f)


def windows():
    """{(arm, opp): (start, end)} from driver.log's '== arm opp start|end stamp' lines."""
    w = {}
    for line in DRIVER.read_text().splitlines():
        m = re.match(r"== (\S+) (\S+) (start|end) (\S+)", line)
        if m:
            w.setdefault((m[1], m[2]), [None, None])[m[3] == "end"] = m[4]
    return {k: tuple(v) for k, v in w.items() if None not in v}


def files(opp, start, end):
    out = []
    for p in sorted(REPLAY.glob(f"HPMode_PufferAgent_{opp}_*.json*")):
        stamp = p.name.split(".json")[0].rsplit("_", 1)[1]
        if start <= stamp < end:  # stamps mark game start; the next cell can start in the same second
            out.append(p)
    return out


def analyse(paths):
    s = defaultdict(Counter)
    rounds, ct, cd = [], [], []
    guard = frames = 0
    seq = {"taken": [Counter(), Counter(), defaultdict(list), [0, 0]],
           "dealt": [Counter(), Counter(), defaultdict(list), [0, 0]]}
    for p in paths:
        for r in (r for r in load(p)["rounds"] if r):
            prev = r[0]
            run = {"taken": 0, "dealt": 0}
            last = {"taken": -999, "dealt": -999}
            op = {"taken": None, "dealt": None}
            for f in r[1:]:
                frames += 1
                a, b = f["P1"], f["P2"]
                guard += "GUARD" in a["action"]
                if a["action"] != prev["P1"]["action"]:
                    s["our_starts"][a["action"]] += 1
                if b["action"] != prev["P2"]["action"]:
                    s["opp_starts"][b["action"]] += 1
                for side, me, them, lost in (("taken", a, b, prev["P1"]["hp"] - a["hp"]),
                                             ("dealt", b, a, prev["P2"]["hp"] - b["hp"])):
                    if lost <= 0:
                        continue
                    src = them["action"] if them["action"].startswith(ATTACK_PREFIX) or them["projectiles"] == [] \
                        else "projectile"
                    s[side + "_by"][src] += lost
                    ops, victim, by_op, dmg = seq[side]
                    if side == "taken":
                        s["our_state_when_hit"][prev["P1"]["action"]] += lost
                        dist = abs((a["left"] + a["right"]) / 2 - (b["left"] + b["right"]) / 2)
                        s["dist_when_hit"][int(dist // 50) * 50] += lost
                    if f["current_frame"] - last[side] > 40:
                        if run[side]:
                            (ct if side == "taken" else cd).append(run[side])
                            by_op[op[side]].append(run[side])
                        run[side] = 0
                        op[side] = them["action"]
                        ops[op[side]] += 1
                        victim[(prev["P1"] if side == "taken" else prev["P2"])["action"]] += 1
                        dmg[0] += lost
                    else:
                        dmg[1] += lost
                    run[side] += lost
                    last[side] = f["current_frame"]
                prev = f
            for side in ("taken", "dealt"):
                if run[side]:
                    (ct if side == "taken" else cd).append(run[side])
                    seq[side][2][op[side]].append(run[side])
            end = r[-1]
            rounds.append((len(r), end["P1"]["hp"], end["P2"]["hp"]))
    return s, rounds, ct, cd, guard / max(frames, 1), seq


def top(counter, n=10):
    total = sum(counter.values()) or 1
    return ", ".join(f"{k} {v} ({100*v/total:.0f}%)" for k, v in counter.most_common(n))


def report(name, paths):
    s, rounds, ct, cd, guard, seq = analyse(paths)
    taken, dealt = sum(s["taken_by"].values()), sum(s["dealt_by"].values())
    print(f"## {name}: {len(paths)} games, {len(rounds)} rounds")
    print(f"rounds KO'd us {sum(r[1] <= 0 for r in rounds)}, KO'd them {sum(r[2] <= 0 for r in rounds)}; "
          f"mean round frames {st.mean(r[0] for r in rounds):.0f}")
    print(f"HP taken {taken}, dealt {dealt}; per game {taken/len(paths):.0f} / {dealt/len(paths):.0f}; "
          f"guard frames {100*guard:.1f}%")
    print(f"sequences taken {len(ct)} (mean {st.mean(ct):.1f} HP), dealt {len(cd)} (mean {st.mean(cd):.1f} HP)")
    for side in ("taken", "dealt"):
        ops, victim, by_op, (o, fu) = seq[side]
        print(f" {side}: follow-up share {100*fu/max(o+fu,1):.0f}%")
        print(f"  opener: " + ", ".join(f"{k} {v} (seq {st.mean(by_op[k]) if by_op[k] else 0:.0f})"
                                        for k, v in ops.most_common(8)))
        print(f"  victim was doing: {top(victim, 8)}")
    print("taken by opp action:", top(s["taken_by"], 10))
    print("dealt by our action:", top(s["dealt_by"], 10))
    print("our prev action when hit:", top(s["our_state_when_hit"], 8))
    print("distance when hit:", ", ".join(f"{k}: {v}" for k, v in sorted(s["dist_when_hit"].items())))
    print("opp action starts:", top(s["opp_starts"], 12))
    print("our action starts:", top(s["our_starts"], 12))
    print()


if __name__ == "__main__":
    w = windows()
    for (arm, opp), (a, b) in sorted(w.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if len(sys.argv) > 1 and opp not in sys.argv[1:]:
            continue
        report(f"{opp} {arm}", files(opp, a, b))
