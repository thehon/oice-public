#!/usr/bin/env python3
"""16.10b prep. Writes sweeps/s49.json: ten arms, five paired fresh seeds 181-185, control (C) then block (B).

Every arm is obs spec 8, warm-started from s41c-ctl-d14-s101@99614720 (padded v3 -> v8 by the sweep's init chain), 100M
steps, delay 14, s41c's recipe (grow pool, PFSP p 2, ent_coef 0.0003, the 16.2 warm line's frozen members, no holds).
EXP1 (s34a2-exp-shipsearch-s95@99614720, plain) plays a fixed share of the training envs in every arm through the
trainer's population mechanism (14.5b-def): those episodes stay out of PFSP and are not grow-pool anchors.
  C: env.read_block_off = 1 (the block is written as zeros). B: env.read_block_off = 0. Nothing else differs.

The share: the ticket says 20%. The trainer takes population envs = round(share * 1024) per buffer and needs it to be
even and (1024 - it) to be a multiple of 16 (eight frozen anchors, both seats each), so 20% (205 envs) is refused. The
nearest accepted count is 208 envs, share 208/1024 = 0.203125, which the arm records and the trainer log prints.
s34a2 is the calibration split of the 14.5b population rules; `population_allow` waives that for these arms only (the
ticket trains against EXP1 on purpose and scores against it). launch_allowed is false.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEEDS = (181, 182, 183, 184, 185)
SHIP = "s41c-ctl-d14-s101@99614720"
EXP1 = "s34a2-exp-shipsearch-s95@99614720"
SHARE = "0.203125"
FROZEN = ("s21-exp-s76-s91@99614720,s6-exp-s75-s92@99614720,s21-exp-s76-s93@99614720,s7-league-d8-s75@99614720,"
          "bot:8,bot:9,s39d-gen2-d14-s77@299892736,s3-obsv3-d8-s75@99614720")
LETTERS = "abcdefghij"


def arm(index, kind, seed):
    off = "1" if kind == "C" else "0"
    overrides = {
        "env.delay": "14", "vec.hist_policy_percent": "1.0", "selfplay.frozen_runs": FROZEN,
        "train.ent_coef": "0.0003", "selfplay.pool_mode": "grow", "base.checkpoint_interval": "10",
        "selfplay.opp_timeout_steps": "10000000", "base.seed": str(seed), "train.total_timesteps": "100000000",
        "selfplay.pfsp_p": "2", "train.init_run": SHIP, "env.obs_spec": "8", "env.read_block_off": off,
        "selfplay.population_runs": EXP1, "selfplay.population_share": SHARE,
    }
    what = ("the control: the block's 16 inputs are written as zeros, so the net cannot read the history"
            if kind == "C" else "the block: the opponent-reading block is on")
    return {
        "id": f"s49{LETTERS[index]}-{kind}-d14-s{seed}", "wall_clock_s": 10800, "panel": "v4", "ladder": "fast",
        "population_allow": ["s34a2-exp-shipsearch-s95"],
        "overrides": overrides,
        "proposal": {
            "hypothesis": f"16.10b seed {seed}: an obs v8 arm warm-started from {SHIP}, 100M steps, EXP1 in the mix "
                          f"(208 of 1024 envs per buffer), {what}.",
            "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": "s41c-ctl-d14-s101"},
            "parent": "s41c-ctl-d14-s101", "proposer": "16.10b prep, ARCHITECTURE_IMPLEMENTATION.md",
            "rationale": "Pre-registered before launch. Paired seeds 181-185, control then block, the same seed. "
                         "Scored at the final checkpoint 99614720 by eval/research/16.10/score.py under the frozen "
                         "16.10b rule. No launch until Henry's go and the 16.10a box order.",
            "overrides": overrides,
        },
    }


def smoke_arm(kind):
    """The pool smoke: the same arm (seed 181) at 2M steps, B and C. Not part of the pre-registered ten."""
    a = arm(0 if kind == "C" else 5, kind, 181)
    a["id"] = f"s49smoke-{kind}-d14-s181"
    a["wall_clock_s"] = 1800
    a["overrides"]["train.total_timesteps"] = "2000000"
    a["proposal"]["overrides"] = dict(a["overrides"])
    a["proposal"]["hypothesis"] = f"16.10b pool smoke ({kind}): 2M steps of the seed-181 arm; no result is read from it."
    return a


def main():
    import subprocess
    commit = subprocess.run(["git", "rev-parse", "313dc8771"], cwd=ROOT, capture_output=True, text=True,
                            check=True).stdout.strip()
    arms = [arm(i, "C", s) for i, s in enumerate(SEEDS)] + [arm(i + 5, "B", s) for i, s in enumerate(SEEDS)]
    sweep = {"note": "16.10b: EXP1 in the training mix (208 of 1024 envs per buffer), with the opponent-reading block (B) and "
                     "without it (C). Five paired seeds. No launch until Henry's go; the reviewer sets base_commit "
                     "to the launch commit and launch_allowed after the 16.10a box order (gpu phase, "
                     "schedule-pool-test, the s50 leak check).",
             "base_commit": commit, "launch_allowed": False, "arms": arms}
    path = ROOT / "sweeps/s49.json"
    path.write_text(json.dumps(sweep, indent=1) + "\n")
    print(f"wrote {path} ({len(arms)} arms)")
    smoke = dict(sweep, note="16.10b pool smoke: one B and one C arm at 2M steps (the EXP1 share in the trainer log, the "
                             "block's columns at zero for C). No launch until Henry's go.",
                 arms=[smoke_arm("B"), smoke_arm("C")])
    path = ROOT / "sweeps/s49-smoke.json"
    path.write_text(json.dumps(smoke, indent=1) + "\n")
    print(f"wrote {path} ({len(smoke['arms'])} arms)")


if __name__ == "__main__":
    main()
