#!/usr/bin/env python3
"""Reviewer diagnosis, 9.4c: how BlackMamba beats s23-s77, against ReiwaThunder.

Reads FightingICE 7.1 JSON replays (one entry per frame). P1 is ours
(PufferAgent). A hit is a frame where a side's HP drops; it is credited to
the attacker's action on that frame, or to "projectile" when the attacker
has a live projectile and is not in an attack action.
"""
from __future__ import annotations
import json, sys, statistics as st
from collections import Counter, defaultdict
from pathlib import Path

REPLAY = Path(__file__).resolve().parents[4] / "third_party/FightingICE7.1/log/replay"

def files(opp, start, end):
    out = []
    for p in sorted(REPLAY.glob(f"HPMode_PufferAgent_{opp}_*.json")):
        stamp = p.stem.rsplit("_", 1)[1]
        if start <= stamp <= end:
            out.append(p)
    return out

ATTACK_PREFIX = ("STAND_A", "STAND_B", "CROUCH_A", "CROUCH_B", "AIR_", "THROW", "STAND_F", "STAND_D",
                 "CROUCH_F", "BACK_STEP")

def analyse(paths):
    s = defaultdict(Counter)
    rounds = []
    combos_taken, combos_dealt = [], []
    guard_frames = frames = 0
    for p in paths:
        d = json.load(open(p))
        for r in (r for r in d["rounds"] if r):
            prev = r[0]
            run_taken = run_dealt = 0
            last_taken = last_dealt = -999
            for f in r[1:]:
                frames += 1
                a, b = f["P1"], f["P2"]
                if "GUARD" in a["action"]:
                    guard_frames += 1
                s["our_action_frames"][a["action"]] += 1
                s["opp_action_frames"][b["action"]] += 1
                if a["action"] != prev["P1"]["action"]:
                    s["our_starts"][a["action"]] += 1
                if b["action"] != prev["P2"]["action"]:
                    s["opp_starts"][b["action"]] += 1
                lost = prev["P1"]["hp"] - a["hp"]
                dealt = prev["P2"]["hp"] - b["hp"]
                if lost > 0:
                    src = b["action"] if b["action"].startswith(ATTACK_PREFIX) or b["projectiles"] == [] else "projectile"
                    s["taken_by"][src] += lost
                    s["our_state_when_hit"][a["state"] + ":" + prev["P1"]["action"]] += lost
                    s["our_state_only"][a["state"]] += lost
                    dist = abs((a["left"] + a["right"]) / 2 - (b["left"] + b["right"]) / 2)
                    s["dist_when_hit"][int(dist // 50) * 50] += lost
                    corner = min(a["left"], 960 - a["right"]) < 60
                    s["hit_cornered"][corner] += lost
                    if f["current_frame"] - last_taken > 40:
                        if run_taken: combos_taken.append(run_taken)
                        run_taken = 0
                    run_taken += lost; last_taken = f["current_frame"]
                if dealt > 0:
                    src = a["action"] if a["action"].startswith(ATTACK_PREFIX) or a["projectiles"] == [] else "projectile"
                    s["dealt_by"][src] += dealt
                    if f["current_frame"] - last_dealt > 40:
                        if run_dealt: combos_dealt.append(run_dealt)
                        run_dealt = 0
                    run_dealt += dealt; last_dealt = f["current_frame"]
                prev = f
            if run_taken: combos_taken.append(run_taken)
            if run_dealt: combos_dealt.append(run_dealt)
            end = r[-1]
            rounds.append((len(r), end["P1"]["hp"], end["P2"]["hp"], max(x["P2"]["energy"] for x in r)))
    return s, rounds, combos_taken, combos_dealt, guard_frames / max(frames, 1)

def top(counter, n=10):
    total = sum(counter.values()) or 1
    return ", ".join(f"{k} {v} ({100*v/total:.0f}%)" for k, v in counter.most_common(n))

def report(name, paths):
    s, rounds, ct, cd, guard = analyse(paths)
    ko_us = sum(1 for _, h1, _, _ in rounds if h1 <= 0)
    ko_them = sum(1 for _, _, h2, _ in rounds if h2 <= 0)
    print(f"## {name}: {len(paths)} games, {len(rounds)} rounds")
    print(f"rounds KO'd us {ko_us}, KO'd them {ko_them}; mean round frames {st.mean(x[0] for x in rounds):.0f}")
    print(f"damage taken {sum(s['taken_by'].values())}, dealt {sum(s['dealt_by'].values())}; guard frames {100*guard:.1f}%")
    print(f"hit sequences taken: n {len(ct)}, mean {st.mean(ct):.1f}, max {max(ct)}; dealt: n {len(cd)}, mean {st.mean(cd) if cd else 0:.1f}, max {max(cd) if cd else 0}")
    print("taken by opp action:", top(s["taken_by"], 12))
    print("dealt by our action:", top(s["dealt_by"], 10))
    print("our state when hit:", top(s["our_state_only"], 5))
    print("our prev action when hit:", top(s["our_state_when_hit"], 10))
    print("distance when hit:", ", ".join(f"{k}-{k+49}: {v}" for k, v in sorted(s["dist_when_hit"].items())))
    print("cornered when hit:", dict(s["hit_cornered"]))
    print("opp action starts:", top(s["opp_starts"], 14))
    print("our action starts:", top(s["our_starts"], 14))
    print()

if __name__ == "__main__":
    report("BlackMamba", files("BlackMamba", "2026.10.18-09.07.19", "2026.10.18-09.17.17"))
    report("ReiwaThunder", files("ReiwaThunder", "2026.10.18-06.24.39", "2026.10.18-06.32.01"))
