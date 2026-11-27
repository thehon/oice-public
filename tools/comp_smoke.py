#!/usr/bin/env python3
"""One ZEN mirror game against every jar named in third_party/comp_ais.sha256.

Not part of make gate. An entry passes when the game finishes, our HP lost
is above 0, and the Java stderr has no exception. The weights are the last
s23-gen2-d8-s77 checkpoint.
"""
from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHECKSUMS = ROOT / "third_party/comp_ais.sha256"
WEIGHTS = ROOT / "eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin"
LINE = re.compile(r"EVAL BRIDGE (\S+): (\d+) games hp_lost=([0-9eE.+-]+)")


def entries() -> list[str]:
    names = []
    for raw in CHECKSUMS.read_text(encoding="utf-8").splitlines():
        raw = raw.strip()
        if not raw or raw.startswith("#"):
            continue
        _digest, path = raw.split()
        rel = Path(path)
        # Data files sit under comp_ais/<name>/ and are not opponents.
        if rel.parent.as_posix() != "comp_ais" or rel.suffix != ".jar":
            continue
        names.append(rel.stem)
    return names


def main() -> int:
    if not WEIGHTS.is_file():
        print(f"comp-smoke: missing weights {WEIGHTS}", file=sys.stderr)
        return 1
    if not CHECKSUMS.is_file():
        print(f"comp-smoke: missing {CHECKSUMS}", file=sys.stderr)
        return 1
    failed = 0
    for name in entries():
        started = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(ROOT / "tools/eval_bridge.py"),
             "--opponents", name, "--games", "1", "--seed", "1",
             "--weights", str(WEIGHTS), "--c1", "ZEN", "--c2", "ZEN"],
            cwd=ROOT, capture_output=True, text=True)
        seconds = time.perf_counter() - started
        match = LINE.search(proc.stdout)
        games = int(match.group(2)) if match else 0
        hp_lost = float(match.group(3)) if match else 0.0
        # A stack trace names Exception even when the process still exits 0.
        threw = "Exception" in proc.stderr
        if proc.returncode != 0 or games != 1 or hp_lost <= 0 or threw:
            reason = "threw" if threw else "did not finish" if proc.returncode != 0 or games != 1 else "stood still"
            failed += 1
            print(f"FAIL {name}: {reason} games={games} hp_lost={hp_lost:g} {seconds:.0f}s")
        else:
            print(f"PASS {name}: hp_lost={hp_lost:g} {seconds:.0f}s")
    if failed:
        print(f"comp-smoke: {failed} failed")
        return 1
    print("comp-smoke: ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
