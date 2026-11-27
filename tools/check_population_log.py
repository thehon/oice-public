#!/usr/bin/env python3
"""16.10b. Does a trainer console log show EXP1 playing its fixed share of the training envs?

The trainer prints, once, "population on <N> envs members <id>:<N> share <s> buffer0 <a>/<b>". This exits 1 unless the
line is there with the expected member and counts. Defaults are the 16.10b arms': s34a2-exp-shipsearch-s95 on 832 envs
(4 buffers of 1024 hist envs, 208 each, share 0.203125), 208 of 1024 in buffer 0.

    check_population_log.py CONSOLE.log [CONSOLE.log ...] [--member ID] [--envs N] [--buffer0 N]
    check_population_log.py CONSOLE.log --members ID:N,ID:N [--buffer0 N]          (16.12: two members, uniform split)

With --members the line must name exactly those members with exactly those env counts (the total is their sum). The 16.12
arms use s34a2-exp-shipsearch-s95:832,s42a-cont-d14-s102:832 and buffer0 416 of 1024 (4 buffers, 208 each per member).
"""
import argparse
import re
import sys
from pathlib import Path

LINE = re.compile(r"population on (\d+) envs members (\S+) share ([0-9.]+) buffer0 (\d+)/(\d+)")


def check(path, member, envs, buffer0=208, buffer0_hist=1024):
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    match = LINE.search(text)
    if not match:
        return False, "no 'population on ... envs' line"
    n, members, share, b0, b0_hist = int(match[1]), match[2], float(match[3]), int(match[4]), int(match[5])
    want = f"{member}:{envs}"
    ok = n == envs and members == want and b0 == buffer0 and b0_hist == buffer0_hist
    return ok, f"{n} envs, members {members}, share {share}, buffer0 {b0}/{b0_hist}" + ("" if ok else f" (want {want}, buffer0 {buffer0}/{buffer0_hist})")


def check_members(path, members, buffer0, buffer0_hist=1024):
    """members: [(id, envs), ...] in the order the trainer prints them."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    match = LINE.search(text)
    if not match:
        return False, "no 'population on ... envs' line"
    n, got, share, b0, b0_hist = int(match[1]), match[2], float(match[3]), int(match[4]), int(match[5])
    want = ",".join(f"{member}:{envs}" for member, envs in members)
    total = sum(envs for _, envs in members)
    ok = n == total and got == want and b0 == buffer0 and b0_hist == buffer0_hist
    return ok, (f"{n} envs, members {got}, share {share}, buffer0 {b0}/{b0_hist}"
                + ("" if ok else f" (want {want}, {total} envs, buffer0 {buffer0}/{buffer0_hist})"))


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("logs", nargs="+")
    parser.add_argument("--members", default=None, help="ID:ENVS,ID:ENVS, in the trainer's order")
    parser.add_argument("--member", default="s34a2-exp-shipsearch-s95")
    parser.add_argument("--envs", type=int, default=832)
    parser.add_argument("--buffer0", type=int, default=208)
    args = parser.parse_args(argv)
    bad = 0
    members = None
    if args.members:
        members = []
        for part in args.members.split(","):
            name, _, count = part.rpartition(":")
            if not name or not count.isdigit():
                parser.error(f"--members entry {part!r} is not ID:ENVS")
            members.append((name, int(count)))
        if args.buffer0 == 208:  # the one-member default; with --members the caller states it
            parser.error("--members needs --buffer0 (416 for the 16.12 arms)")
    for log in args.logs:
        if members:
            ok, what = check_members(log, members, args.buffer0)
        else:
            ok, what = check(log, args.member, args.envs, args.buffer0)
        print(f"{log}: {'ok' if ok else 'FAIL'}: {what}")
        bad += not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
