#!/usr/bin/env python3
"""Reviewer 10.7c: panel v4 held-out mean M and bot8 M for one run, read
from its run branch (eval/panel-reports/v4/<run>/), as in the s30 gates."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def cell(run: str, member: str, seat: int) -> float:
    ref = f"origin/run/{run}:eval/panel-reports/v4/{run}/{member}-seat{seat}.json"
    data = json.loads(subprocess.check_output(["git", "show", ref], cwd=ROOT))
    return float(data["results"]["hp_differential"]["mean"])


def score(run: str) -> dict:
    subprocess.run(["git", "fetch", "-q", "origin", f"run/{run}"], cwd=ROOT, check=True)
    held = json.loads((ROOT / "eval/panel/v4.json").read_text())["sets"]["held_out"]
    cells = {f"{m}-seat{s}": cell(run, m, s) for m in held + ["bot8", "bot9"] for s in (0, 1)}
    ho = [cells[f"{m}-seat{s}"] for m in held for s in (0, 1)]
    return {"run": run, "held_out_mean_M": sum(ho) / len(ho),
            "bot8_M": (cells["bot8-seat0"] + cells["bot8-seat1"]) / 2,
            "bot9_M": (cells["bot9-seat0"] + cells["bot9-seat1"]) / 2, "cells": cells}


if __name__ == "__main__":
    print(json.dumps([score(run) for run in sys.argv[1:]], indent=1))
