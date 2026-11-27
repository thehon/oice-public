#!/usr/bin/env python3
"""17.1a prep. Writes sweeps/s17a-smoke.json: the 20M-step box smoke for train.learner_rows_only.

Two arms, both the 16.10b control arm s49a-C-d14-s181 (EXP1 in the mix, obs v8 block written as zeros, warm from s41c) at 20M
steps with the flag on (2M ends before [metrics] is written and the arm does not collect; 20M worked on the box, 17.1a rework 2): L (learner_rows_only 1) and V (learner_rows_only 1, learner_rows_value 0). Nothing is read from them
for a result; eval/research/17.1/check_smoke.py reads each trainer log and the census. launch_allowed is false and
base_commit is s49's placeholder: the reviewer sets both. 17.1b's pre-registered sweep is a separate ticket.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def arm(base, kind):
    a = copy.deepcopy(base)
    a["id"] = f"s17asmoke20-{kind}-d14-s181"
    a["wall_clock_s"] = 3600
    o = a["overrides"]
    o["train.total_timesteps"] = "20000000"
    o["train.learner_rows_only"] = "1"
    if kind == "V":
        o["train.learner_rows_value"] = "0"
    a["proposal"]["overrides"] = dict(o)
    a["proposal"]["hypothesis"] = (f"17.1a smoke ({kind}): 20M steps of the s49a control arm with train.learner_rows_only 1"
                                   + (" and learner_rows_value 0" if kind == "V" else "") + "; no result is read from it.")
    a["proposal"]["proposer"] = "17.1a prep, ARCHITECTURE_IMPLEMENTATION.md"
    a["proposal"]["rationale"] = ("Engineering smoke: no NaN, the kept-row share equals the census, the optimizer steps per epoch "
                                  "equal the census. No launch until the reviewer sets launch_allowed.")
    return a


def main():
    s49 = json.loads((ROOT / "sweeps/s49.json").read_text())
    base = next(a for a in s49["arms"] if a["id"] == "s49a-C-d14-s181")
    sweep = {"note": "17.1a smoke: train.learner_rows_only on a 20M-step control arm, with and without the value-loss "
                     "switch. No launch until the reviewer's go.",
             "base_commit": s49["base_commit"], "launch_allowed": False, "arms": [arm(base, "L"), arm(base, "V")]}
    (ROOT / "sweeps/s17a-smoke.json").write_text(json.dumps(sweep, indent=1) + "\n")
    print("wrote sweeps/s17a-smoke.json (2 arms)")


if __name__ == "__main__":
    main()
