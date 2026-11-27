"""16.2 prep. Twenty paired arms for the hold actions. Does not train.

Warm start: s41c's recipe (the s45 control recipe) continued 100M at delay 14 from
s41c-ctl-d14-s101@99614720, with env.hold_actions 1 (warm-padded head) against the same
continuation with 0 (masked-padded head). From scratch: the s39d recipe (delay 14, 300M) with and
without env.hold_actions. Five fresh seeds each, the same seed in both arms of a pair. Every pool
member is 42 wide and is padded masked on the host by tools/sweep.py; a hold arm's own grow
snapshots are hold-enabled through the learner's flag.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWEEP_PATH = ROOT / "sweeps" / "s46.json"
S45_PATH = ROOT / "sweeps" / "s45.json"
S39D_PATH = ROOT / "sweeps" / "s39d.json"
# The commit that carries the 46-wide head, the trainer patch and the sweep's action pad.
BASE_COMMIT = "436f2cc66ed50a8f7feee7c7c9a40c4d70ce8413"
WARM_INIT = "s41c-ctl-d14-s101@99614720"
WARM_PARENT = "s41c-ctl-d14-s101"
SCRATCH_PARENT = "s39d-gen2-d14-s77"
WARM_SEEDS = (141, 142, 143, 144, 145)
SCRATCH_SEEDS = (151, 152, 153, 154, 155)
LETTERS = "abcdefghijklmnopqrst"
WARM_WALL_S = 10800
SCRATCH_WALL_S = 21600


def _warm_base() -> dict:
    document = json.loads(S45_PATH.read_text(encoding="utf-8"))
    overrides = dict(document["arms"][0]["overrides"])
    if overrides.get("train.init_run") != WARM_INIT or "selfplay.population_runs" in overrides:
        raise SystemExit("s45a is not the s41c continuation recipe")
    return overrides


def _scratch_base() -> dict:
    document = json.loads(S39D_PATH.read_text(encoding="utf-8"))
    for arm in document["arms"]:
        if arm["id"] == "s39d-gen2-d14-s77":
            overrides = dict(arm["overrides"])
            if "train.init_run" in overrides or overrides.get("train.total_timesteps") != "300000000":
                raise SystemExit("s39d is not the 300M from-scratch recipe")
            return overrides
    raise SystemExit("s39d-gen2-d14-s77 is missing")


def _overrides(base: dict, seed: int, hold: bool) -> dict:
    overrides = dict(base)
    overrides["base.seed"] = str(seed)
    # 16.1c ruling (Henry, 2026-11-15, superseding the 16.1a "v6" ruling): every 16.2 arm, the controls too, trains on obs v7 (572 = v4 + the hold block). The ini default is 3.
    overrides["env.obs_spec"] = "7"
    if hold:
        overrides["env.hold_actions"] = "1"
    return overrides


def _arm(index: int, line: str, hold: bool, seed: int, versus: str) -> dict:
    warm = line == "warm"
    overrides = _overrides(_warm_base() if warm else _scratch_base(), seed, hold)
    tag = f"{'hold' if hold else 'ctl'}-{line}"
    if warm:
        what = (f"s41c's delay-14 recipe continued 100M from {WARM_INIT}, "
                + ("with the four hold actions (warm-padded head: each hold starts at its tap's logit)"
                   if hold else "with a masked-padded 46-wide head (no holds), the matched control"))
    else:
        what = ("the s39d delay-14 recipe from scratch at 300M, "
                + ("with the four hold actions" if hold else "without hold actions, the matched control"))
    return {
        "id": f"s46{LETTERS[index]}-{tag}-d14-s{seed}",
        "wall_clock_s": WARM_WALL_S if warm else SCRATCH_WALL_S,
        "panel": "v4",
        "ladder": "fast",
        "overrides": overrides,
        "proposal": {
            "hypothesis": f"16.2 seed {seed}: {what}.",
            "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": versus},
            "parent": WARM_PARENT if warm else SCRATCH_PARENT,
            "proposer": "16.2 prep, ARCHITECTURE_IMPLEMENTATION.md (D3)",
            "rationale": (
                "Pre-registered before launch. Paired seeds: control then hold arm, the same seed. "
                "Pool members from earlier runs are masked (tap-only); the run's own grow snapshots "
                "are hold-enabled in the hold arms. The decision rule is frozen in an amendment "
                "before any launch. No launch until Henry's go."),
            "overrides": overrides,
        },
    }


def sweep_document() -> dict:
    arms = []
    for line, seeds in (("warm", WARM_SEEDS), ("scratch", SCRATCH_SEEDS)):
        first = len(arms)
        for i, seed in enumerate(seeds):
            arms.append(_arm(first + i, line, False, seed,
                             WARM_PARENT if line == "warm" else SCRATCH_PARENT))
        for i, seed in enumerate(seeds):
            arms.append(_arm(first + 5 + i, line, True, seed, arms[first + i]["id"]))
    return {
        "note": ("16.2 hold actions. Warm start (s41c recipe, 100M) and from scratch (s39d recipe, 300M), "
                 "each five paired seeds, control then hold arm. No launch until Henry's go."),
        "base_commit": BASE_COMMIT,
        "launch_allowed": False,
        "arms": arms,
    }


def write_files() -> None:
    SWEEP_PATH.write_text(json.dumps(sweep_document(), indent=2) + "\n", encoding="utf-8")


def validate() -> dict:
    sweep = json.loads(SWEEP_PATH.read_text(encoding="utf-8"))
    if sweep != sweep_document():
        raise SystemExit("sweeps/s46.json differs from the 16.2 plan")
    if sweep.get("launch_allowed") is not False:
        raise SystemExit("s46 is marked launchable")
    arms = sweep["arms"]
    if len(arms) != 20 or len({a["id"] for a in arms}) != 20:
        raise SystemExit("s46 needs 20 distinct arms")
    used = set()
    for path in (ROOT / "sweeps").glob("s*.json"):
        if path.name == "s46.json":
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for arm in doc.get("arms", []):
            seed = (arm.get("overrides") or {}).get("base.seed")
            if seed:
                used.add(int(seed))
    for group, seeds in ((arms[:10], WARM_SEEDS), (arms[10:], SCRATCH_SEEDS)):
        ctl, hold = group[:5], group[5:]
        for i, seed in enumerate(seeds):
            if seed in used:
                raise SystemExit(f"seed {seed} is not fresh")
            a, b = dict(ctl[i]["overrides"]), dict(hold[i]["overrides"])
            if b.pop("env.hold_actions", None) != "1" or "env.hold_actions" in a:
                raise SystemExit(f"{hold[i]['id']}: env.hold_actions must be 1 only in the hold arm")
            if a != b or a["base.seed"] != str(seed):
                raise SystemExit(f"{hold[i]['id']} differs from its control beyond env.hold_actions")
    for arm in arms:
        if str(arm["overrides"].get("env.obs_spec")) != "7":
            raise SystemExit(f"{arm['id']}: every 16.2 arm trains on env.obs_spec 7")
    for arm in arms[:10]:
        if arm["overrides"].get("train.init_run") != WARM_INIT:
            raise SystemExit(f"{arm['id']}: warm arms start from {WARM_INIT}")
    for arm in arms[10:]:
        if "train.init_run" in arm["overrides"] or arm["overrides"]["train.total_timesteps"] != "300000000":
            raise SystemExit(f"{arm['id']}: scratch arms are 300M with no init")
    return sweep


if __name__ == "__main__":
    import sys
    if "--write" in sys.argv:
        write_files()
    validate()
    print("16.2 hold plan ok")
