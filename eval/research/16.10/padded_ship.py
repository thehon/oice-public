#!/usr/bin/env python3
"""16.10a acceptance 3 (env_eval leg). s41c@99614720 padded v3 -> v8 (zero block columns) must play exactly like
s41c itself, plain and searched with the ship's contract, over 20 games per mode (10 per seat), same seeds.

For every cell the per-round result lines and the sha256 of the first TRACED games (every frame of every action of
both seats) must be identical between the original and the padded net; a differing byte is a FAIL. The searched cells
use --search 3,4,16 --honest 4 --search-threads 2 --search-lead 1. The opponent is EXP1 (s34a2, plain, v3).

    padded_ship.py --out DIR [--episodes 10] [--traced 2]

A printed number may differ in its last digit (see close_lines); the traces must be byte-identical.
Writes DIR/padded_ship.json. The C policy leg (logits on rows) is engine/tests/test_policy.c; the bridge leg is
eval/research/16.10/box.sh PHASE=padded on a machine with the Java jar.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import eval_cell  # noqa: E402
from tools import pad_obs  # noqa: E402

SHIP = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
EXP1 = ROOT / "eval/bridge_checkpoints/s34a2-exp-shipsearch-s95/0000000099614720.bin"
SEED = 1610
MODES = {"plain": None, "searched": ("3,4,16", 4, 2, 1)}


def run_cell(weights, opponent, mode, seat, episodes, traced, workdir):
    search = MODES[mode]
    trace = workdir / f"{mode}-{seat}-{weights.stem}.trace.json"
    argv = eval_cell.command(eval_cell.BINARY, weights, opponent, episodes, SEED, seat,
                             *(search if search else (None, None, None, None)),
                             trace=trace, trace_episodes=traced)
    out = subprocess.run(argv, capture_output=True, text=True, cwd=ROOT, check=False,
                         env={"LD_LIBRARY_PATH": str(eval_cell.RAYLIB), "PATH": "/usr/bin:/bin"})
    if out.returncode != 0:
        raise SystemExit(f"env_eval failed: {out.stderr[-400:]}")
    lines = []
    for ln in out.stdout.splitlines():
        if ln.startswith(("HEADER", "WORK", "LATENCY", "LEAD")):
            continue                       # LEAD's collect/fallback split is wall-clock
        fields = ln.split()
        if fields and fields[0].isdigit():
            fields = fields[:-1]           # the last column of a game line is its wall seconds
        lines.append(" ".join(fields))
    digests = []
    for path in sorted(workdir.glob(trace.stem + "*")):
        digests.append(hashlib.sha256(path.read_bytes()).hexdigest())
        path.unlink()
    return {"lines": lines, "traces": digests}


def close_lines(a, b, tol=1e-5):
    """Same words; numbers equal to a relative `tol`. A summary statistic computed from the logits (an entropy mean)
    can differ in its last printed digit when the wider first layer sums in another order; the traces, which hold every
    action, are compared exactly and decide whether the play is the same. Returns (equal, worst relative difference)."""
    if len(a) != len(b):
        return False, None
    worst = 0.0
    for x, y in zip(a, b):
        fx, fy = x.split(), y.split()
        if len(fx) != len(fy):
            return False, None
        for u, v in zip(fx, fy):
            if u == v:
                continue
            try:
                du, dv = float(u), float(v)
            except ValueError:
                return False, None
            rel = abs(du - dv) / max(abs(du), abs(dv), 1e-12)
            worst = max(worst, rel)
            if rel > tol:
                return False, worst
    return True, worst


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--traced", type=int, default=2)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    eval_cell.ensure_binary()
    padded = out / "s41c-v8.bin"
    pad_obs.pad(str(SHIP), str(SHIP.with_suffix(".json")), str(padded), str(padded.with_suffix(".json")), 8)
    report = {"cells": {}, "identical": True, "episodes_per_mode": 2 * args.episodes}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for mode in MODES:
            for seat in (0, 1):
                a = run_cell(SHIP, EXP1, mode, seat, args.episodes, args.traced, work)
                b = run_cell(padded, EXP1, mode, seat, args.episodes, args.traced, work)
                lines_ok, worst = close_lines(a["lines"], b["lines"])
                same = (lines_ok and a["traces"] == b["traces"] and len(a["traces"]) == args.traced
                        and len(a["lines"]) > 0)
                report["cells"][f"{mode}-p{seat + 1}"] = {"same": same, "worst_relative_line_difference": worst,
                                                         "lines_exact": a["lines"] == b["lines"],
                                                         "round_lines": len(a["lines"]),
                                                         "traces": len(a["traces"])}
                if not same:
                    report["cells"][f"{mode}-p{seat + 1}"]["differing_lines"] = [
                        [x, y] for x, y in zip(a["lines"], b["lines"]) if x != y]
                    report["cells"][f"{mode}-p{seat + 1}"]["traces_equal"] = a["traces"] == b["traces"]
                report["identical"] &= same
                print(f"{mode} seat {seat}: {'identical' if same else 'DIFFERENT'} "
                      f"({len(a['lines'])} result lines, {len(a['traces'])} traces)", flush=True)
    (out / "padded_ship.json").write_text(json.dumps(report, indent=1) + "\n")
    print("padded ship (env_eval):", "PASS" if report["identical"] else "FAIL")
    return 0 if report["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
