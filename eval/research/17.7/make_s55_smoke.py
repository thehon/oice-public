#!/usr/bin/env python3
"""17.7a prep. Writes sweeps/s55-smoke.json: the 20M-step box smoke for train.anchor_run.

One arm: the 16.12 D recipe, s52a-D-d14-s181 field for field (the 16.10b control arm with EXP1 and s42a in the mix, obs v8 with
the read block written as zeros, warm from s41c), at 20M steps (2M ends before [metrics] is written and the arm does not collect; 17.1a
rework 2), with train.anchor_run s41c-ctl-d14-s101@99614720, train.anchor_coef 1.0 and train.anchor_coef_end 0. The learner is v8 and
the anchor is the v3 ship, so the smoke exercises the prefix path. Nothing is read from it for a result: eval/research/17.7/check_smoke.py
reads the console. launch_allowed is false and base_commit is s52's placeholder: the reviewer sets both. 17.7b's comparison arms are a
separate ticket.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ANCHOR = "s41c-ctl-d14-s101@99614720"


def main():
    s52 = json.loads((ROOT / "sweeps/s52.json").read_text())
    base = next(a for a in s52["arms"] if a["id"] == "s52a-D-d14-s181")
    a = copy.deepcopy(base)
    a["id"] = "s55smoke-D-d14-s181"
    a["wall_clock_s"] = 3600
    o = a["overrides"]
    o["train.total_timesteps"] = "20000000"
    o["train.anchor_run"] = ANCHOR
    o["train.anchor_coef"] = "1.0"
    o["train.anchor_coef_end"] = "0"
    a["proposal"]["overrides"] = dict(o)
    a["proposal"]["hypothesis"] = ("17.7a smoke: 20M steps of the s52a D arm with train.anchor_run " + ANCHOR +
                                   ", train.anchor_coef 1.0 falling to 0; no result is read from it.")
    a["proposal"]["predicts"] = {"metric": "M", "rung": 8, "direction": "increase", "vs": "s41c-ctl-d14-s101"}
    a["proposal"]["proposer"] = "17.7a prep, ARCHITECTURE_IMPLEMENTATION.md"
    a["proposal"]["rationale"] = ("Engineering smoke: anchor_kl is finite and positive, the coefficient falls linearly, no NaN, "
                                  "steps per second against the 17.1a smoke. No launch until the reviewer sets launch_allowed.")
    sweep = {"note": "17.7a smoke: train.anchor_run on a 20M-step D arm. No launch until the reviewer's go.",
             "base_commit": s52["base_commit"], "launch_allowed": False, "arms": [a]}
    (ROOT / "sweeps/s55-smoke.json").write_text(json.dumps(sweep, indent=1) + "\n")
    print("wrote sweeps/s55-smoke.json (1 arm)")


if __name__ == "__main__":
    main()
