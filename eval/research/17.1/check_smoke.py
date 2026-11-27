#!/usr/bin/env python3
"""17.1a box smoke check. Reads one 20M-step learner_rows_only run's console, and the census of the same layout.

  1. the console has "learner_rows_only on: K of M minibatches per epoch ..." and K, M are the census's (32 of 64 for the 16.10b
     layout at minibatch_size 8192, horizon 64, replay ratio 1). Arm V (--arm-v) skips nothing: its line is
     "learner_rows_only on (value only on opponent rows): 64 of 64 ... value only on 32";
  2. the console's "learner_rows_kept K learner_row_frac F forced_minibatch_skips S free_row_frac R" lines (one per log interval,
     printed by the 17.1a patch; the run ini's [metrics] never carries loss/ keys, which is why rework 2 moved this to the
     console) carry loss/learner_row_frac (a minibatch with no learner row is skipped before the loss, so it is
     the learner share of the minibatches that ran: exactly 1.0 for the 16.10b layout, whose learner blocks are whole
     minibatches), loss/learner_rows_kept is positive and loss/forced_minibatch_skips is 0;
  3. no NaN or crash in the console and no non-finite metric.

    check_smoke.py CONSOLE.log [RUN.ini, ignored] [--census-console CONSOLE.log] [--minibatch-size N] [--horizon N] [--replay-ratio X]
"""
import argparse
import importlib.util
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("census171", HERE / "census.py")
census = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(census)
ON = re.compile(r"learner_rows_only on: (\d+) of (\d+) minibatches per epoch")
ON_V = re.compile(r"learner_rows_only on \(value only on opponent rows\): (\d+) of (\d+) minibatches per epoch take an "
                  r"optimizer step; value only on (\d+)")


COUNTERS = re.compile(r"^learner_rows_kept (\S+) learner_row_frac (\S+) forced_minibatch_skips (\S+) free_row_frac (\S+)\s*$",
                      re.M)


def metrics(console_text):
    """The 17.1a counter lines of a console, one value per log interval, under their loss/ names."""
    out = {"loss/learner_rows_kept": [], "loss/learner_row_frac": [], "loss/forced_minibatch_skips": [],
           "loss/free_row_frac": []}
    for m in COUNTERS.finditer(console_text):
        for key, raw in zip(out, m.groups()):
            out[key].append(float(raw))
    return out if out["loss/learner_rows_kept"] else {}


def check(console, ini=None, census_console=None, minibatch_size=8192, horizon=64, replay_ratio=1.0, buffers=4,
          envs_per_buffer=1024, value_only=False):
    text = Path(console).read_text(encoding="utf-8", errors="replace")
    problems = []
    if re.search(r"\bnan\b|segfault|assertion|core dumped", text, re.I):
        problems.append("nan or crash in the console")
    rows, info = census.from_console(census_console or console)
    pop = census.POP.search(Path(census_console or console).read_text(encoding="utf-8", errors="replace"))
    checkpoints = sum(1 for n, _, _ in info["seat_split"] if not n.startswith("bot:"))
    members = len(pop[2].split(",")) if pop else 0
    share = int(pop[4]) / int(pop[5]) if pop else 0.0
    lay, _ = census.layout(buffers, envs_per_buffer, 1.0, checkpoints, info["slots"] - checkpoints, share, members)
    if lay != rows:
        problems.append(f"the console's slot lines do not match the layout: {rows} vs {lay}")
    kept, total = census.minibatches(buffers, 2 * envs_per_buffer, lay["learner"] // buffers, minibatch_size, horizon,
                                     replay_ratio)
    if value_only:
        # V (learner_rows_value 0) skips nothing: every minibatch takes a step, the opponent-only ones on the value loss.
        m = ON_V.search(text)
        if not m:
            problems.append("no 'learner_rows_only on (value only on opponent rows): K of M ...' line (arm V)")
        elif (int(m[1]), int(m[2]), int(m[3])) != (total, total, total - kept):
            problems.append(f"arm V line says {m[1]} of {m[2]}, value only on {m[3]}; the census says {total} of {total}, "
                            f"value only on {total - kept}")
    else:
        m = ON.search(text)
        if not m:
            problems.append("no 'learner_rows_only on: K of M minibatches' line")
        elif (int(m[1]), int(m[2])) != (kept, total):
            problems.append(f"minibatches with a learner row {m[1]} of {m[2]}, the census says {kept} of {total}")
    met = metrics(text)
    frac = met.get("loss/learner_row_frac")
    if not frac:
        problems.append("no 'learner_rows_kept ... learner_row_frac ...' counter line in the console")
    elif not value_only:
        # The loss kernel only sees the minibatches that ran. When both blocks of a buffer are whole numbers of
        # minibatches, every one that ran is all learner rows, so the share is exactly 1.
        mb_segs, per_buffer = minibatch_size // horizon, lay["learner"] // buffers
        if per_buffer % mb_segs == 0 and (2 * envs_per_buffer - per_buffer) % mb_segs == 0:
            if not all(abs(v - 1.0) < 1e-6 for v in frac):
                problems.append(f"loss/learner_row_frac is {frac[:3]}, expected 1.0 over the minibatches that ran")
    kept_rows = met.get("loss/learner_rows_kept")
    if not kept_rows or not all(v > 0 for v in kept_rows):
        problems.append("loss/learner_rows_kept is missing or not positive")
    skips = met.get("loss/forced_minibatch_skips")
    if value_only:
        # Arm V runs the opponent-only minibatches through the loss, where every row is masked: the kernel counts them.
        if not skips or not any(v > 0 for v in skips):
            problems.append(f"loss/forced_minibatch_skips is {skips}, expected positive in arm V (opponent-only minibatches)")
    elif skips is None or any(v != 0 for v in skips):
        problems.append(f"loss/forced_minibatch_skips is {skips}, expected 0 (empty minibatches are skipped before the loss)")
    for key, values in met.items():
        if any(not math.isfinite(v) for v in values):
            problems.append(f"{key} has a non-finite value")
    return problems, {"census_minibatches": [kept, total], "console_line": m.group(0) if m else None}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("console")
    parser.add_argument("ini", nargs="?", default=None, help="ignored: the counters are on the console")
    parser.add_argument("--census-console")
    parser.add_argument("--minibatch-size", type=int, default=8192)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--replay-ratio", type=float, default=1.0)
    parser.add_argument("--arm-v", action="store_true", help="the arm set learner_rows_value 0: expect 64 of 64 steps")
    args = parser.parse_args(argv)
    problems, info = check(args.console, args.ini, args.census_console, args.minibatch_size, args.horizon,
                           args.replay_ratio, value_only=args.arm_v)
    print(info)
    for p in problems:
        print("FAIL:", p)
    print("17.1a smoke checks ok" if not problems else "17.1a smoke checks FAILED")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
