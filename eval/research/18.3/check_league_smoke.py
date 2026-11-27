#!/usr/bin/env python3
"""18.3c box smoke check. Reads one 20M-step league console (own-snapshot PFSP slots, six bot population members, live self-play).

  1. the epoch-0 "league census:" line is there, with the live, PFSP-slot and population env counts the layout predicts;
  2. no NaN, crash or assertion in the console.

    check_league_smoke.py CONSOLE.log [LIVE PFSP POP]   (the three default to the starter pool's 120 240 120 at 480 envs a buffer)
"""
import re
import sys
from pathlib import Path

CENSUS = re.compile(r"league census: envs=(\d+) live_selfplay=(\d+) pfsp_slots=(\d+) \((\d+) slots\) bot_slots=(\d+) \((\d+) slots\) "
                    r"population_slots=(\d+) \[([^\]]*)\] \((\d+) bot members\) learner_row_frac=([0-9.]+)")


def check(text, expect_live=120, expect_pfsp=240, expect_pop=120):
    problems = []
    if re.search(r"\bnan\b|segfault|assertion|core dumped", text, re.I):
        problems.append("the console has a NaN, a crash or an assertion")
    m = CENSUS.search(text)
    if not m:
        problems.append("no 'league census:' line")
        return problems
    envs, live, pfsp, _, _, _, pop = (int(m.group(i)) for i in (1, 2, 3, 4, 5, 6, 7))
    if live != expect_live:
        problems.append(f"live_selfplay {live}, the layout predicts {expect_live}")
    if pfsp != expect_pfsp:
        problems.append(f"pfsp_slots {pfsp}, the layout predicts {expect_pfsp}")
    if pop != expect_pop:
        problems.append(f"population_slots {pop}, the layout predicts {expect_pop}")
    frac = float(m.group(10))
    want = (2.0 * live + (envs - live)) / (2.0 * envs)
    if abs(frac - want) > 1e-3:
        problems.append(f"learner_row_frac {frac}, from the counts it is {want:.4f}")
    return problems


def main(argv):
    if len(argv) not in (2, 5):
        print(__doc__)
        return 2
    live, pfsp, pop = (int(v) for v in argv[2:5]) if len(argv) == 5 else (120, 240, 120)
    problems = check(Path(argv[1]).read_text(encoding="utf-8", errors="replace"), live, pfsp, pop)
    for p in problems:
        print("FAIL:", p)
    if not problems:
        print("check_league_smoke: ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
