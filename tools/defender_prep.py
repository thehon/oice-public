"""14.5b-def prep. Ten matched arms, population share 0.25. Does not train."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWEEP_PATH = ROOT / "sweeps" / "s45.json"
PLAN_PATH = ROOT / "eval" / "research" / "14.5b" / "defender-plan.json"
S44_PATH = ROOT / "sweeps" / "s44.json"
BASE_COMMIT = "7565562b5a8691342880113485054a2a0365f321"
SHIP = "s41c-ctl-d14-s101@99614720"
SHIP_RUN = "s41c-ctl-d14-s101"
POPULATION = (
    "s32-exp-ship-s94@99614720,s40a2-exp-picksearch-frompick-s99@99614720"
)
SHA = {
    "s32-exp-ship-s94": "815527a8d09ee9f1daa8a13b88a4e5626536b4c5d48e56465046fa2a33294955",
    "s40a2-exp-picksearch-frompick-s99": "75d891c07c1e1e2ba0e78c11c70fa678470fc61ef1e366764924558ae15c868c",
}
SEEDS = (131, 132, 133, 134, 135)
LETTERS = "abcdefghij"
WALL_S = 10800
# 4 buffers x 1024 hist envs, share 0.25, two members.
POPULATION_LINE = (
    "population on 1024 envs members "
    "s32-exp-ship-s94:512,s40a2-exp-picksearch-frompick-s99:512 "
    "share 0.250 buffer0 256/1024"
)


def _s44a_overrides() -> dict:
    document = json.loads(S44_PATH.read_text(encoding="utf-8"))
    for arm in document["arms"]:
        if arm["id"] == "s44a-ord-d14-s121":
            return dict(arm["overrides"])
    raise SystemExit("s44a is missing")


def _proposal(kind: str, seed: int, overrides: dict, versus: str) -> dict:
    if kind == "control":
        hypothesis = (
            f"14.5b defender control, seed {seed}: s41c's delay-14 recipe continued "
            f"from {SHIP} for 99,614,720 steps, with resets off."
        )
    else:
        hypothesis = (
            f"14.5b defender, seed {seed}: the same continuation with population "
            "share 0.25 on s32 and s40a2. The primary contrast is this arm minus "
            "its paired control on searched M."
        )
    return {
        "hypothesis": hypothesis,
        "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": versus},
        "parent": SHIP_RUN,
        "proposer": "14.5b-def prep, ARCHITECTURE_IMPLEMENTATION.md",
        "rationale": (
            "Pre-registered before launch. Seeds 131-135 are paired control then defender. "
            "Seeds 122-126 stay reserved for 14.3c. This study is exploratory. "
            "The scored checkpoint is the final 99614720. No launch until Henry's go."
        ),
        "overrides": overrides,
    }


def _arm(index: int, kind: str, seed: int, versus: str) -> dict:
    overrides = _s44a_overrides()
    overrides["base.seed"] = str(seed)
    if kind == "defender":
        overrides["selfplay.population_runs"] = POPULATION
        overrides["selfplay.population_share"] = "0.25"
    letter = LETTERS[index]
    tag = "ctl" if kind == "control" else "def"
    return {
        "id": f"s45{letter}-{tag}-d14-s{seed}",
        "wall_clock_s": WALL_S,
        "panel": "v4",
        "ladder": "fast",
        "overrides": overrides,
        "proposal": _proposal(kind, seed, overrides, versus),
    }


def sweep_document() -> dict:
    arms = []
    for index, seed in enumerate(SEEDS):
        arms.append(_arm(index, "control", seed, SHIP_RUN))
    for index, seed in enumerate(SEEDS):
        control_id = arms[index]["id"]
        arms.append(_arm(index + 5, "defender", seed, control_id))
    return {
        "note": (
            "14.5b defender. Five paired seeds, control then defender. "
            "Population share 0.25 on s32 and s40a2. No launch until Henry's go."
        ),
        "base_commit": BASE_COMMIT,
        "launch_allowed": False,
        "arms": arms,
    }


def plan_document() -> dict:
    return {
        "ticket": "14.5b-def",
        "launch_allowed": False,
        "base_commit": BASE_COMMIT,
        "seeds": list(SEEDS),
        "population_runs": POPULATION,
        "population_share": 0.25,
        "sha256": SHA,
        "population_line": POPULATION_LINE,
        "scored_step": 99614720,
        "primary": "defender minus control, searched M, 5 paired seeds, t at 4 df (2.776)",
        "secondary": "the same contrast on plain M",
        "cells": 320,
        "exploratory": True,
    }


def _dump(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def write_files() -> None:
    _dump(SWEEP_PATH, sweep_document())
    _dump(PLAN_PATH, plan_document())


def _population_problem():
    import sys
    for name in ("tools.sweep", "sweep", "__main__"):
        mod = sys.modules.get(name)
        fn = getattr(mod, "population_override_problem", None) if mod else None
        if fn is not None:
            return fn
    # Reviewer: `python3 tools/defender_prep.py` puts tools/, not the repo, on sys.path.
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from tools.sweep import population_override_problem
    return population_override_problem


def validate() -> dict:
    population_override_problem = _population_problem()
    sweep = json.loads(SWEEP_PATH.read_text(encoding="utf-8"))
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    if sweep != sweep_document():
        raise SystemExit("sweeps/s45.json differs from the frozen defender")
    if plan != plan_document():
        raise SystemExit("defender-plan.json differs from the frozen defender")
    if sweep.get("launch_allowed") is not False:
        raise SystemExit("s45 is marked launchable")
    raw = SWEEP_PATH.read_text(encoding="utf-8")
    for banned in ("s43", "s39b2", "s34a2", "s40b2", "s42"):
        if banned in raw:
            raise SystemExit(f"s45 names {banned}")
    base = _s44a_overrides()
    for index, arm in enumerate(sweep["arms"]):
        overrides = dict(arm["overrides"])
        seed = SEEDS[index % 5]
        if str(overrides.get("base.seed")) != str(seed):
            raise SystemExit(f"{arm['id']} seed is {overrides.get('base.seed')}")
        expect = dict(base)
        expect["base.seed"] = str(seed)
        kind = "control" if index < 5 else "defender"
        if kind == "defender":
            expect["selfplay.population_runs"] = POPULATION
            expect["selfplay.population_share"] = "0.25"
            problem = population_override_problem(overrides)
            if problem:
                raise SystemExit(f"{arm['id']}: {problem}")
        else:
            problem = population_override_problem(overrides)
            if problem:
                raise SystemExit(f"{arm['id']}: {problem}")
        if overrides != expect:
            raise SystemExit(f"{arm['id']} overrides are not the s44a recipe")
    refused = population_override_problem({
        "selfplay.population_share": "0.25",
        "selfplay.population_runs": "s43a-atk-ship_plain-L1-s111@99614720",
        "selfplay.frozen_runs": base["selfplay.frozen_runs"],
        "vec.hist_policy_percent": "1.0",
    })
    if refused is None or "s43" not in refused:
        raise SystemExit("an s43 population member was accepted")
    return sweep


if __name__ == "__main__":
    import sys
    if "--write" in sys.argv:
        write_files()
    else:
        validate()
        print("14.5b defender ok")
