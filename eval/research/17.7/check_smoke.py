#!/usr/bin/env python3
"""17.7a box smoke check. Reads one 20M-step anchor run's console (the sweep log).

  1. an "anchor on: PATH coef A to B over the run" line, with A and B the arm's train.anchor_coef and train.anchor_coef_end;
  2. one "anchor_kl K anchor_coef C anchor_rows N anchor_ent E anchor_ent_uniform U" line per log interval (printed by the 17.7a patch; the run ini's [metrics]
     never carries loss/ keys), every value finite, anchor_kl positive from the first interval whose rows are counted, anchor_rows
     positive; anchor_ent (the mean entropy of the anchor's probabilities on the learner rows) below anchor_ent_uniform (the mean ln of the
     legal actions) on some line, since equal on every line is a constant net;
  3. the coefficient falls linearly in the epoch: each anchor line is paired with the dashboard's last "Epoch N" row before it,
     a straight line is fitted, its largest residual is under --tol, it starts at A (within --tol of A + slope*epoch0, the 0-based epoch) and never rises;
     with --total-epochs the line reaches B there;
  4. no NaN or crash.

    check_smoke.py CONSOLE.log [--coef 1.0] [--coef-end 0] [--total-epochs N] [--tol 0.01]
"""
import argparse
import math
import re
import sys
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")
ON = re.compile(r"^anchor on: (\S+) coef (\S+) to (\S+) over the run\s*$", re.M)
LINE = re.compile(r"^anchor_kl (\S+) anchor_coef (\S+) anchor_rows (\S+) anchor_ent (\S+) anchor_ent_uniform (\S+)\s*$")
EPOCH = re.compile(r"Epoch\s+(\d+)")


def lines_of(text):
    """(epoch, kl, coef, rows, ent, ent_uniform) per anchor line; epoch is the last dashboard Epoch row before it (None if there is none)."""
    out, epoch = [], None
    for raw in ANSI.sub("", text).splitlines():
        m = EPOCH.search(raw)
        if m:
            epoch = int(m.group(1))
        m = LINE.match(raw.strip("│ \t"))
        if m:
            out.append((epoch, float(m[1]), float(m[2]), float(m[3]), float(m[4]), float(m[5])))
    return out


def fit(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx if sxx else 0.0
    icpt = my - slope * mx
    return slope, icpt, max(abs(y - (icpt + slope * x)) for x, y in zip(xs, ys))


def check(console, coef=1.0, coef_end=0.0, total_epochs=None, tol=0.01):
    text = Path(console).read_text(encoding="utf-8", errors="replace")
    problems = []
    if re.search(r"\bnan\b|segfault|assertion|core dumped", text, re.I):
        problems.append("nan or crash in the console")
    on = ON.search(ANSI.sub("", text))
    if not on:
        problems.append("no 'anchor on: PATH coef A to B over the run' line")
    elif abs(float(on[2]) - coef) > 1e-6 or abs(float(on[3]) - coef_end) > 1e-6:
        problems.append(f"the console says coef {on[2]} to {on[3]}, the arm has {coef} to {coef_end}")
    rows = lines_of(text)
    if not rows:
        problems.append("no 'anchor_kl K anchor_coef C anchor_rows N anchor_ent E anchor_ent_uniform U' lines in the console")
        return problems, {"lines": 0}
    for _, kl, c, n, ent, uni in rows:
        if not all(math.isfinite(v) for v in (kl, c, n, ent, uni)):
            problems.append("a non-finite value in an anchor line")
            break
    counted = [r for r in rows if r[3] > 0]
    if not counted:
        problems.append("anchor_rows is 0 on every line")
    elif any(r[1] <= 0 for r in counted):
        problems.append("anchor_kl is not positive on a line with counted rows")
    if any(r[3] < 0 for r in rows):
        problems.append("a negative anchor_rows")
    # A net whose output is the same on every row has entropy ln(legal actions) on every row, so the two columns coincide.
    # A partial last interval prints 0 and 0 (empty accumulators); it carries no entropy, so it is skipped.
    full = [r for r in counted if not (r[4] == 0.0 and r[5] == 0.0)]
    if counted and not full:
        problems.append("anchor_ent and anchor_ent_uniform are 0 on every line (no entropy was accumulated)")
    elif full and all(abs(r[4] - r[5]) < 1e-4 for r in full):
        problems.append("anchor_ent equals anchor_ent_uniform on every line: the anchor's output is uniform (its weights did not load)")
    if any(r[4] > r[5] + 1e-3 for r in full):
        problems.append("anchor_ent is above anchor_ent_uniform on a line (an entropy cannot exceed ln of the legal actions)")
    info = {"lines": len(rows), "first": rows[0], "last": rows[-1]}
    paired = [r for r in rows if r[0] is not None]
    if len(paired) < 3:
        problems.append(f"only {len(paired)} anchor lines have an Epoch row before them: cannot check the decay")
        return problems, info
    # The dashboard's Epoch label is 1-based; the trainer's coefficient is a line in its 0-based current_epoch (the LR schedule's
    # convention), so the fit is against label - 1.
    xs, ys = [r[0] - 1 for r in paired], [r[2] for r in paired]
    slope, icpt, resid = fit(xs, ys)
    info.update(slope=slope, intercept=icpt, max_residual=resid)
    if coef_end < coef and not slope < -1e-9:
        problems.append(f"the coefficient does not fall (fitted slope {slope:.3g} per epoch)")
    if resid > tol:
        problems.append(f"the coefficient is not a straight line in the epoch: largest residual {resid:.4g} (> {tol})")
    if abs(icpt - coef) > tol:
        problems.append(f"the fitted coefficient at epoch 0 is {icpt:.4g}, expected {coef}")
    if any(b > a + 1e-6 for a, b in zip(ys, ys[1:])):
        problems.append("the coefficient rises between two lines")
    if total_epochs and slope:
        zero = (coef_end - icpt) / slope
        info["reaches_end_at_epoch"] = zero
        if abs(zero - total_epochs) > 0.02 * total_epochs + 1:
            problems.append(f"the line reaches {coef_end} at epoch {zero:.1f}, expected {total_epochs}")
    return problems, info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("console")
    parser.add_argument("--coef", type=float, default=1.0)
    parser.add_argument("--coef-end", type=float, default=0.0)
    parser.add_argument("--total-epochs", type=int)
    parser.add_argument("--tol", type=float, default=0.01)
    args = parser.parse_args(argv)
    problems, info = check(args.console, args.coef, args.coef_end, args.total_epochs, args.tol)
    print(info)
    for p in problems:
        print("FAIL:", p)
    print("17.7a smoke checks ok" if not problems else "17.7a smoke checks FAILED")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
