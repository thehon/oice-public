#!/usr/bin/env python3
"""18.2b box smoke check. Reads one 20M-step console and the arm it came from.

  adv  train.norm_adv 1 and train.reward_clip 2.0 on plain self-play: every "adv_std_raw X decision_row_frac Y" line has a
       finite positive X (the advantage spread before normalization) and Y 1.0 (the draining mask is off);
  cc   cadence cc, learner_rows_only 1, mask_draining_frames 1, norm_adv 1: the same lines have Y strictly between 0 and 1 (a
       3-key motion leaves draining frames, a legal decision is most rows), the epoch-0 console has "learner_steps_per_epoch K
       of M" with 0 < K <= M, and X is finite and positive.

Both: no NaN, crash or assertion in the console and at least one counter line. Exit 0 on pass, 1 with the reasons.

    check_smoke.py CONSOLE.log adv|cc
"""
import math
import re
import sys
from pathlib import Path

LINE = re.compile(r"^adv_std_raw (\S+) decision_row_frac (\S+)\s*$", re.M)
STEPS = re.compile(r"learner_steps_per_epoch (\d+) of (\d+) \(replay_ratio (\S+), minibatch_size (\d+), batch_size (\d+)\)")


def check(text, arm):
    problems = []
    if re.search(r"\bnan\b|segfault|assertion|core dumped", text, re.I):
        problems.append("the console has a NaN, a crash or an assertion")
    rows = [(float(a), float(b)) for a, b in LINE.findall(text)]
    if not rows:
        problems.append("no 'adv_std_raw X decision_row_frac Y' line: the counters were not printed")
    for std, frac in rows:
        if not (math.isfinite(std) and std > 0.0):
            problems.append(f"adv_std_raw {std} is not finite and positive")
            break
    if arm == "adv":
        if any(frac != 1.0 for _, frac in rows):
            problems.append("decision_row_frac is not 1.0 with the draining mask off")
    elif arm == "cc":
        if any(not (0.0 < frac < 1.0) for _, frac in rows):
            problems.append("decision_row_frac is not strictly between 0 and 1 under cc")
        steps = STEPS.search(text)
        if not steps:
            problems.append("no learner_steps_per_epoch line")
        elif not 0 < int(steps.group(1)) <= int(steps.group(2)):
            problems.append(f"learner_steps_per_epoch {steps.group(1)} of {steps.group(2)}")
    else:
        problems.append(f"arm {arm!r} is not adv or cc")
    return problems


def main(argv):
    if len(argv) != 3:
        print(__doc__)
        return 2
    problems = check(Path(argv[1]).read_text(encoding="utf-8", errors="replace"), argv[2])
    for p in problems:
        print("FAIL:", p)
    if not problems:
        print(f"check_smoke {argv[2]}: ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
