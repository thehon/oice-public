#!/usr/bin/env python3
"""17.1b prep. Writes sweeps/s54.json: the paired comparison of learner_rows_only (L) against the ordinary run (K).

Ten arms, five paired seeds 1301-1305 (the reviewer's seeds; none used before). Each is the s41 recipe's matched control
s41c-ctl-d14-s101 copied field for field (a continuation of s39d-gen2-d14-s77@299892736, 100M steps, the s41 pool, pfsp 2,
ent_coef 0.0003, obs v3, no population, no read block) except base.seed and the flag:
  K  s54{a..e}-K-d14-s130{1..5}   train.learner_rows_only absent (off): fresh matched controls
  L  s54{f..j}-L-d14-s130{1..5}   train.learner_rows_only 1; learner_rows_value stays 1 (the default, value fitted on every row)
K a and L f share seed 1301, b/g 1302, and so on. The reviewer froze this in ARCHITECTURE_IMPLEMENTATION.md (17.1b); V
(learner_rows_value 0) and L2 (replay_ratio 2) are not in it. launch_allowed is false and base_commit is s41's placeholder: the
reviewer sets both on Henry's go for a rental.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SEEDS = (1301, 1302, 1303, 1304, 1305)


def arm(base, letter, kind, seed):
    a = copy.deepcopy(base)
    a["id"] = f"s54{letter}-{kind}-d14-s{seed}"
    o = a["overrides"]
    o["base.seed"] = str(seed)
    if kind == "L":
        o["train.learner_rows_only"] = "1"
    a["proposal"]["overrides"] = dict(o)
    twin = "L" if kind == "K" else "K"
    a["proposal"]["hypothesis"] = (
        f"17.1b seed {seed} ({kind}): the s41c matched control with "
        + ("the flag off" if kind == "K" else "train.learner_rows_only 1 (opponent-seat rows leave the PPO loss)")
        + f". Paired by seed with the {twin} arm of seed {seed}.")
    a["proposal"]["predicts"] = {"metric": "M", "rung": 8, "direction": "increase", "vs": "s41c-ctl-d14-s101"}  # K: a control, as s41c
    a["proposal"]["parent"] = "s39d-gen2-d14-s77"
    a["proposal"]["proposer"] = "17.1b prep, ARCHITECTURE_IMPLEMENTATION.md"
    a["proposal"]["rationale"] = (
        "Pre-registered before launch (17.1b). Equal environment steps and settings: the steps the flag skips are the "
        "treatment. Stage 1 by eval/research/17.1/score.py: pooled s43 L - K paired over the five seeds with the paired-t "
        "lower bound above 0, EXP1 M not worse than K by more than 50, STAND_D_DB_BB starts per game against s42b+s42c at "
        "least 0.8 of K's. No launch until Henry's go.")
    return a


def main():
    s41 = json.loads((ROOT / "sweeps/s41.json").read_text())
    base = next(a for a in s41["arms"] if a["id"] == "s41c-ctl-d14-s101")
    arms = [arm(base, "abcde"[i], "K", s) for i, s in enumerate(SEEDS)] + \
           [arm(base, "fghij"[i], "L", s) for i, s in enumerate(SEEDS)]
    sweep = {"note": "17.1b: learner_rows_only (L) against the ordinary run (K), five paired seeds 1301-1305, 100M continuations "
                     "of the s41c recipe. No launch until Henry's go; the reviewer sets base_commit and launch_allowed.",
             "base_commit": s41["base_commit"], "launch_allowed": False, "arms": arms}
    (ROOT / "sweeps/s54.json").write_text(json.dumps(sweep, indent=1) + "\n")
    print(f"wrote sweeps/s54.json ({len(arms)} arms)")


if __name__ == "__main__":
    main()
