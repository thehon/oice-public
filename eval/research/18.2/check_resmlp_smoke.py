#!/usr/bin/env python3
"""18.2c3 box smoke check. Reads one 20M-step resmlp console (sweeps/s18c-smoke.json, either arm).

  1. no NaN, crash or assertion in the console;
  2. every "aux_loss A vf_loss_priv V actor_ent E" line (one per log interval, printed by the 18.2c3 patch) is finite;
  3. at least 6 such lines, and the mean of V and of A over the last third of them is below the mean over the first third
     (the critic and the aux head are learning something);
  4. the SPS the dashboard printed, reported (it sizes 18.2d).

    check_resmlp_smoke.py CONSOLE.log
"""
import math
import re
import sys
from pathlib import Path

LINE = re.compile(r"^aux_loss (\S+) vf_loss_priv (\S+) actor_ent (\S+)\s*$", re.M)
SPS = re.compile(r"SPS\s+([0-9.]+)\s*([kKmM]?)")


def check(text):
    problems = []
    if re.search(r"\bnan\b|segfault|assertion|core dumped", text, re.I):
        problems.append("the console has a NaN, a crash or an assertion")
    rows = [tuple(float(v) for v in m) for m in LINE.findall(text)]
    if len(rows) < 6:
        problems.append(f"{len(rows)} aux_loss lines, need at least 6")
        return problems, None
    if any(not all(math.isfinite(v) for v in row) for row in rows):
        problems.append("a non-finite aux_loss, vf_loss_priv or actor_ent")
        return problems, None
    third = len(rows) // 3
    first, last = rows[:third], rows[-third:]
    mean = lambda part, col: sum(r[col] for r in part) / len(part)
    for col, name in ((1, "vf_loss_priv"), (0, "aux_loss")):
        if name == "aux_loss" and all(r[0] == 0.0 for r in rows):
            continue   # arm without the aux head
        if not mean(last, col) < mean(first, col):
            problems.append(f"{name}: last third mean {mean(last, col):.6f} is not below first third {mean(first, col):.6f}")
    sps = SPS.findall(text)
    return problems, (sps[-1] if sps else None)


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    problems, sps = check(Path(argv[1]).read_text(encoding="utf-8", errors="replace"))
    for p in problems:
        print("FAIL:", p)
    print("SPS (last printed):", "".join(sps) if sps else "not found")
    if not problems:
        print("check_resmlp_smoke: ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
