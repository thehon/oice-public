#!/usr/bin/env python3
"""17.7b prep. Writes sweeps/s56.json: the 16.12 D recipe with a constant retention anchor (A arms).

Five arms s56{a..e}-A-d14-s{181..185}. Each is its 16.12 D arm (sweeps/s52.json, s52{a..e}-D-d14-s{181..185}) copied field for field
(same seed, pool, population and share, warm start, 100M, population_allow) except for three keys and the id:
  train.anchor_run        s41c-ctl-d14-s101@99614720   the ship's own checkpoint (a v3 net under the v8 learner: the prefix path)
  train.anchor_coef       1.0
  train.anchor_coef_end   1.0                          constant, no decay (the 17.7a smoke: the learner barely drifts early)
The pairing is A against D by seed; the D arms' 16.12 stage-1 rows and checkpoints are reused. launch_allowed is false and
base_commit is s52's placeholder: the reviewer sets both on Henry's go.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ANCHOR = "s41c-ctl-d14-s101@99614720"
LETTERS = "abcde"


def a_arm(d_arm, index):
    arm = copy.deepcopy(d_arm)
    seed = d_arm["overrides"]["base.seed"]
    arm["id"] = f"s56{LETTERS[index]}-A-d14-s{seed}"
    arm["overrides"]["train.anchor_run"] = ANCHOR
    arm["overrides"]["train.anchor_coef"] = "1.0"
    arm["overrides"]["train.anchor_coef_end"] = "1.0"
    p = arm["proposal"]
    p["overrides"] = dict(arm["overrides"])
    p["hypothesis"] = (
        f"17.7b seed {seed}: the 16.12 arm {d_arm['id']} with a constant retention anchor, KL(ship || learner) on the learner's "
        f"rows at coefficient 1.0 for the whole run (anchor {ANCHOR}). Paired by seed with {d_arm['id']}.")
    p["proposer"] = "17.7b prep, ARCHITECTURE_IMPLEMENTATION.md"
    p["rationale"] = (
        "Pre-registered before launch (17.7b). Identical to " + d_arm["id"] + " except the three anchor keys: same warm start, "
        "pool, population, share and seed. Stage 1 by eval/research/17.7/score.py under the frozen 16.12 stage-1 rule "
        "(pooled s43 M within -50 of the ship's, STAND_D_DB_BB starts at least 0.8 of the ship's), the D rows reused. "
        "Waiver: population_allow as in s52. No launch until Henry's go.")
    return arm


def main():
    s52 = json.loads((ROOT / "sweeps/s52.json").read_text())
    d_arms = [a for a in s52["arms"] if "-D-" in a["id"]]
    assert [a["overrides"]["base.seed"] for a in d_arms] == ["181", "182", "183", "184", "185"]
    arms = [a_arm(a, i) for i, a in enumerate(d_arms)]
    sweep = {"note": "17.7b: the 16.12 D arms with a constant retention anchor (A), five paired seeds 181-185. No launch until "
                     "Henry's go; the reviewer sets base_commit and launch_allowed.",
             "base_commit": s52["base_commit"], "launch_allowed": False, "arms": arms}
    (ROOT / "sweeps/s56.json").write_text(json.dumps(sweep, indent=1) + "\n")
    print(f"wrote sweeps/s56.json ({len(arms)} arms)")


if __name__ == "__main__":
    main()
