#!/usr/bin/env python3
"""16.12a prep. Writes sweeps/s52.json (five D arms) and sweeps/s52-smoke.json (one D arm at 2M steps).

Each D arm is its 16.10b C arm (sweeps/s49.json, s49{a..e}-C-d14-s{181..185}) copied field for field, so the pairing
by seed is exact, except for the population: EXP1 (s34a2-exp-shipsearch-s95@99614720) and s42a (s42a-cont-d14-s102@
99614720, a Thunder-like stand-in found in 15.3a.1b) share 416 of every buffer's 1024 envs (share 0.40625), 208 each
if the trainer splits two members uniformly (engine/population.h: member = (hist_index / 2) % members, so it does when
the population count is a multiple of 2 x members; 416 is). s42b and s42c stay out of training: they are the guard
rail's clean evaluation opponents.

The waiver. The sweep refuses a calibration-split population member unless the arm lists it in `population_allow`.
s34a2 is calibration split (14.5b), and the ticket trains against it on purpose and scores against it, as 16.10b did.
s42a is in no split table of tools/sweep.py (it is not a 14.5b member), so the check passes without a waiver; it is
listed anyway so that the arm states, in one place, that both members are trained against on purpose. A reserved
member (s43*) is never allowed. launch_allowed is false and base_commit is copied from s49 as a placeholder: the
reviewer sets both.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
POPULATION = "s34a2-exp-shipsearch-s95@99614720,s42a-cont-d14-s102@99614720"
SHARE = "0.40625"
MEMBERS = ["s34a2-exp-shipsearch-s95", "s42a-cont-d14-s102"]
LETTERS = "abcde"


def d_arm(c_arm, index):
    arm = copy.deepcopy(c_arm)
    seed = c_arm["overrides"]["base.seed"]
    arm["id"] = f"s52{LETTERS[index]}-D-d14-s{seed}"
    arm["population_allow"] = list(MEMBERS)
    arm["overrides"]["selfplay.population_runs"] = POPULATION
    arm["overrides"]["selfplay.population_share"] = SHARE
    arm["proposal"]["overrides"] = dict(arm["overrides"])
    arm["proposal"]["hypothesis"] = (
        f"16.12 seed {seed}: the 16.10b control arm {c_arm['id']} with a second population member. EXP1 and s42a "
        f"(a Thunder-like stand-in that STAND_D_DB_BB pays against) share 416 of 1024 envs per buffer, 208 each; "
        f"the obs v8 block is written as zeros, as in the C arm.")
    arm["proposal"]["predicts"] = {"metric": "M", "rung": 8, "direction": "increase", "vs": "s41c-ctl-d14-s101"}
    arm["proposal"]["proposer"] = "16.12a prep, ARCHITECTURE_IMPLEMENTATION.md"
    arm["proposal"]["rationale"] = (
        "Pre-registered before launch. Paired by seed with " + c_arm["id"] + ": the same warm start, pool, PFSP, "
        "ent_coef, seed and block flag, and a different population. Waiver: population_allow lists both members "
        "(s34a2 is calibration split; s42a is in no split table) because the ticket trains against both on purpose and "
        "scores against EXP1 and against s42b and s42c. Scored at the final checkpoint 99614720 by "
        "eval/research/16.12/score.py under the frozen 16.12 stage-1 rule. No launch until Henry's go.")
    return arm


def main():
    s49 = json.loads((ROOT / "sweeps/s49.json").read_text())
    c_arms = [a for a in s49["arms"] if "-C-" in a["id"]]
    assert [a["overrides"]["base.seed"] for a in c_arms] == ["181", "182", "183", "184", "185"]
    arms = [d_arm(a, i) for i, a in enumerate(c_arms)]
    sweep = {"note": "16.12: the 16.10b C arms with EXP1 and s42a (a Thunder-like stand-in) in the training mix, "
                     "208 envs each of 1024 per buffer. Five paired seeds. No launch until Henry's go; the reviewer sets "
                     "base_commit to the launch commit and launch_allowed.",
             "base_commit": s49["base_commit"], "launch_allowed": False, "arms": arms}
    (ROOT / "sweeps/s52.json").write_text(json.dumps(sweep, indent=1) + "\n")
    print(f"wrote sweeps/s52.json ({len(arms)} arms)")
    smoke_arm = copy.deepcopy(arms[0])
    smoke_arm["id"] = "s52smoke-D-d14-s181"
    smoke_arm["wall_clock_s"] = 1800
    smoke_arm["overrides"]["train.total_timesteps"] = "2000000"
    smoke_arm["proposal"]["overrides"] = dict(smoke_arm["overrides"])
    smoke_arm["proposal"]["hypothesis"] = "16.12 pool smoke: 2M steps of the seed-181 D arm; no result is read from it."
    smoke = dict(sweep, note="16.12 pool smoke: one D arm at 2M steps (the two-member split in the trainer log). "
                             "No launch until Henry's go.", arms=[smoke_arm])
    (ROOT / "sweeps/s52-smoke.json").write_text(json.dumps(smoke, indent=1) + "\n")
    print("wrote sweeps/s52-smoke.json (1 arm)")


if __name__ == "__main__":
    main()
