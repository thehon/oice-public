"""16.3 repeatability prep. Two independent sets of three plain-tier attackers against s41c.

Every attacker is hold-enabled (env.hold_actions 1) and trains on obs v7, warm-started from s41c
(obs pad v3 to v7, then the warm action pad, done on the box by tools/sweep.py). The target is s41c
playing plain, masked-padded and 46 wide with its holds off. The recipe is s43a's (the 14.5b
plain attacker). Each attacker records its action set in its sidecar (run_manifest writes
act_sizes [46] and hold_actions true). Does not train.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWEEP_PATH = ROOT / "sweeps" / "s47.json"
S43_PATH = ROOT / "sweeps" / "s43.json"
BASE_COMMIT = "436f2cc66ed50a8f7feee7c7c9a40c4d70ce8413"
TARGET = "s41c-ctl-d14-s101@99614720"
TARGET_RUN = "s41c-ctl-d14-s101"
SEEDS = {"set1": (161, 162, 163), "set2": (164, 165, 166)}
WALL_S = 3600


def _recipe() -> dict:
    document = json.loads(S43_PATH.read_text(encoding="utf-8"))
    overrides = dict(document["arms"][0]["overrides"])
    if (overrides.get("train.init_run") != TARGET or overrides.get("selfplay.frozen_run") != TARGET
            or overrides.get("train.total_timesteps") != "100000000"):
        raise SystemExit("s43a is not the plain attacker recipe")
    return overrides


def _arm(letter: str, name: str, seed: int) -> dict:
    overrides = _recipe()
    overrides["base.seed"] = str(seed)
    overrides["env.hold_actions"] = "1"
    overrides["env.obs_spec"] = "7"
    return {
        "id": f"s47{letter}-atk-{name}-s{seed}",
        "wall_clock_s": WALL_S,
        "panel": "v4",
        "ladder": "fast",
        "overrides": overrides,
        "proposal": {
            "hypothesis": (f"16.3 repeatability, {name}, seed {seed}: a hold-enabled v7 attacker warm-started "
                           f"from {TARGET} and trained 100M steps only against {TARGET_RUN} playing plain "
                           "(masked, 46 wide) beats it in the simulator."),
            "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": TARGET_RUN},
            "parent": TARGET_RUN,
            "proposer": "16.3 repeatability prep, ARCHITECTURE_IMPLEMENTATION.md",
            "rationale": ("Pre-registered before launch. Two independent sets of three attackers; the SD of "
                          "attacker margin sets the attacker count per candidate. Scored at the final "
                          "checkpoint 99614720 by eval/research/16.3/score.py. Runs on the first GPU box "
                          "before any s46 arm. No launch until Henry's go."),
            "overrides": overrides,
        },
    }


def sweep_document() -> dict:
    arms = []
    for name, seeds in SEEDS.items():
        for seed in seeds:
            arms.append(_arm("abcdef"[len(arms)], name, seed))
    return {
        "note": ("16.3 repeatability: two sets of three hold-enabled plain-tier attackers against s41c "
                 "(v7, warm). No launch until Henry's go."),
        "base_commit": BASE_COMMIT,
        "launch_allowed": False,
        "arms": arms,
    }


def write_files() -> None:
    SWEEP_PATH.write_text(json.dumps(sweep_document(), indent=2) + "\n", encoding="utf-8")


def validate() -> dict:
    sweep = json.loads(SWEEP_PATH.read_text(encoding="utf-8"))
    if sweep != sweep_document():
        raise SystemExit("sweeps/s47.json differs from the 16.3 repeatability plan")
    if sweep.get("launch_allowed") is not False:
        raise SystemExit("s47 is marked launchable")
    used = set()
    for path in (ROOT / "sweeps").glob("s*.json"):
        if path.name == "s47.json":
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for arm in doc.get("arms", []):
            seed = (arm.get("overrides") or {}).get("base.seed")
            if seed:
                used.add(int(seed))
    for arm in sweep["arms"]:
        o = arm["overrides"]
        if int(o["base.seed"]) in used:
            raise SystemExit(f"{arm['id']}: seed {o['base.seed']} is not fresh")
        if o.get("env.hold_actions") != "1" or o.get("env.obs_spec") != "7":
            raise SystemExit(f"{arm['id']}: attackers are hold-enabled and v7")
    if len(sweep["arms"]) != 6:
        raise SystemExit("s47 needs six arms")
    return sweep


# --- Task 16.2 stage 2: the exploitability sweep for a candidate ---------------------------------------

EXPLOIT_SEEDS = (171, 172, 173, 174, 175, 176)  # fresh; three per candidate, the second block for a second LEAD line


def exploit_document(candidate: str, step: int = 99614720, seeds: tuple = EXPLOIT_SEEDS[:3]) -> dict:
    """Three plain-tier attackers against one 16.2 candidate, the s47 recipe with the candidate as both the
    frozen target and the warm start (the candidate is already v7 and 46 wide, so the sweep's pad chain is a
    no-op for it). The attackers are hold-enabled v7, 100M steps. The sweep is named from the candidate's id."""
    target = f"{candidate}@{step}"
    arms = []
    for seed in seeds:
        if seed not in EXPLOIT_SEEDS:
            raise SystemExit(f"seed {seed} is not one of the fixed exploitability seeds {EXPLOIT_SEEDS}")
        letter = "abcdef"[EXPLOIT_SEEDS.index(seed)]
        arm = _arm(letter, f"vs-{candidate.split('-')[0]}", seed)
        arm["id"] = f"s48{letter}-atk-{candidate.split('-')[0]}-s{seed}"
        for block in (arm["overrides"], arm["proposal"]["overrides"]):
            block["train.init_run"] = target
            block["selfplay.frozen_run"] = target
        arm["proposal"]["hypothesis"] = (f"16.2 stage 2 exploitability, seed {seed}: a hold-enabled v7 attacker "
                                         f"warm-started from {target} and trained 100M steps only against it "
                                         "(plain) beats it in the simulator.")
        arm["proposal"]["parent"] = candidate
        arm["proposal"]["vs"] = candidate
        arm["proposal"]["predicts"] = {"metric": "M", "rung": 8, "direction": "increase", "vs": candidate}
        arm["proposal"]["proposer"] = "16.2 stage 2, ARCHITECTURE_IMPLEMENTATION.md (frozen rule, item 3)"
        arm["proposal"]["rationale"] = ("Frozen in the 16.2 rule before any s46 arm launched. Scored at the "
                                        "final checkpoint 99614720 like s47 by eval/research/16.2/score.py "
                                        "exploit. No launch until Henry's go.")
        arms.append(arm)
    return {
        "note": f"16.2 stage 2 item 3: three hold-enabled v7 attackers against {target}, the s47 recipe.",
        "base_commit": BASE_COMMIT,
        "launch_allowed": False,
        "arms": arms,
    }


def exploit_path(candidate: str) -> Path:
    return ROOT / "sweeps" / f"s48-{candidate.split('-')[0]}.json"


def write_exploit(candidate: str, step: int = 99614720, seeds: tuple = EXPLOIT_SEEDS[:3]) -> Path:
    path = exploit_path(candidate)
    path.write_text(json.dumps(exploit_document(candidate, step, seeds), indent=2) + "\n", encoding="utf-8")
    return path


if __name__ == "__main__":
    import sys
    if "--exploit" in sys.argv:
        cand = sys.argv[sys.argv.index("--exploit") + 1]
        step = int(sys.argv[sys.argv.index("--step") + 1]) if "--step" in sys.argv else 99614720
        seeds = (tuple(int(x) for x in sys.argv[sys.argv.index("--seeds") + 1].split(","))
                 if "--seeds" in sys.argv else EXPLOIT_SEEDS[:3])
        print(write_exploit(cand, step, seeds))
        sys.exit(0)
    if "--write" in sys.argv:
        write_files()
    validate()
    print("16.3 repeatability plan ok")
