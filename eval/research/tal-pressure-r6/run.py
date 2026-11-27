#!/usr/bin/env python3
"""Reviewer R6: pressure-suite development gate (ticket 10.6c notes).

Ship (s23-gen2-d8-s77@299892736) and plain s30c-s75@99614720 play every
tal-pressure-v2 validation id and the bot8 reference: both seats, 20 games
each, 3 x 3600 frames, delay 14, action repeat 4, ZEN mirror, sampled policy.
One traced game per cell counts the bot's follow-up landing rate against the
real agent. Writes results.json next to this file. No training data, no
BlackMamba.
"""
from __future__ import annotations

import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import eval as ev  # noqa: E402

BINARY = ROOT / "engine/build/env_eval"
BEHAVIOURS = {
    "ship": ROOT / "eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin",
    "plain-s30c": ROOT / "eval/bridge_checkpoints/s30c-warm100m-d8-s75/0000000099614720.bin",
}
EPISODES = 20
SEED = 61


def follow_stats(trace: Path, bot_seat: int) -> dict:
    owner = "P1" if bot_seat == 0 else "P2"
    other = "P2" if bot_seat == 0 else "P1"
    stats = {"openers": 0, "follows": 0, "cancel": 0, "blind": 0, "landed": 0}
    rounds = json.loads(trace.read_text())["rounds"]
    pokes = {"STAND_B", "CROUCH_A", "CROUCH_B"}
    follows = {"STAND_F_D_DFB", "STAND_D_DB_BB"}
    for frames in rounds:
        prev = None
        for i, frame in enumerate(frames):
            action = frame[owner]["action"]
            if action != prev and action in pokes:
                stats["openers"] += 1
            if action != prev and action in follows:
                stats["follows"] += 1
                stats["cancel" if prev in pokes else "blind"] += 1
                hp = frame[other]["hp"]
                if any(later[other]["hp"] <= hp - 20 for later in frames[i:i + 40]):
                    stats["landed"] += 1
            prev = action
    return stats


def cell(job):
    behaviour, bot, seat = job
    weights = str(BEHAVIOURS[behaviour])
    with tempfile.TemporaryDirectory() as tmp:
        trace = Path(tmp) / "trace.json"
        _, games = ev.run_episodes(BINARY, bot, EPISODES, SEED, "ZEN", "ZEN", "checkpoint", weights,
                                   seat=seat, trace=str(trace), trace_episodes=1)
        mech = follow_stats(trace, 1 - seat)
    margins = [g["hp_diff_sum"] for g in games]
    return {"behaviour": behaviour, "bot": bot, "seat": seat, "games": len(games),
            "mean_margin": sum(margins) / len(margins), "margins": margins,
            "wins": sum(1 for g in games if g["hp_diff"] > 0), "mechanics": mech}


def main() -> None:
    # Reviewer R6' (10.7a): --version 3 runs the same harness on the
    # tal-pressure-v3 (forecast) validation ids and writes results-v3.json.
    version = int(sys.argv[sys.argv.index("--version") + 1]) if "--version" in sys.argv else 2
    validation = json.loads(
        (ROOT / f"engine/pressure/tal-pressure-v{version}/validation.json").read_text())
    ids = [int(c["id"]) for c in validation["combinations"]]
    jobs = [(b, bot, seat) for b in BEHAVIOURS for bot in ids + [8] for seat in (0, 1)]
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(cell, jobs))
    out = {"version": version, "validation_ids": ids, "episodes": EPISODES, "seed": SEED,
           "validation_sha256": validation.get("sha256"), "cells": results}
    name = "results.json" if version == 2 else f"results-v{version}.json"
    (HERE / name).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print("wrote", HERE / name)


if __name__ == "__main__":
    main()
