#!/usr/bin/env python3
"""14.1b factorial scorer.

`--capture` builds the frozen rows and the verdict. It runs only when
`freeze.json` matches the code constants. The runner does not invoke it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tools.research14_probe import (
    ProbeRefused, factor_report, factor_rows, freeze_matches,
)


FREEZE = Path(__file__).resolve().parent / "freeze.json"


def load_freeze(path=FREEZE):
    if not path.is_file():
        raise ProbeRefused(f"missing freeze {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not freeze_matches(payload):
        raise ProbeRefused("freeze does not match the code constants")
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description="Score a 14.1b axis matrix.")
    parser.add_argument("--rows", type=Path, help="JSON list of axis rows already probed")
    parser.add_argument("--capture", type=Path, help="14.1 capture; runs only against the freeze")
    parser.add_argument("--score", type=Path, help="14.1 score.json, required with --capture")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--freeze", type=Path, default=FREEZE)
    args = parser.parse_args(argv)
    try:
        if args.capture is not None:
            if args.score is None:
                raise ProbeRefused("--capture requires --score")
            freeze = load_freeze(args.freeze)
            rows = factor_rows(args.score, args.capture, jobs=args.jobs)
            print(json.dumps(factor_report(rows, freeze), indent=2))
            return 0
        if args.rows is None:
            raise ProbeRefused("pass --rows or --capture")
        rows = json.loads(args.rows.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ProbeRefused("rows must be a list")
        freeze = None
        if args.freeze.is_file() and freeze_matches(json.loads(args.freeze.read_text(encoding="utf-8"))):
            freeze = json.loads(args.freeze.read_text(encoding="utf-8"))
        print(json.dumps(factor_report(rows, freeze), indent=2))
    except ProbeRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
