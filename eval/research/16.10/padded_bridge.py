#!/usr/bin/env python3
"""16.10a acceptance 3, the bridge leg. s41c and s41c padded v3 -> v8 (zero block columns) play the same input-synced
Java games against Thunder2021 (seed 1610, 2 games), plain and with the ship's search contract. The reports' `results`
must be identical (every HP and round count), the padded cell must have run the v8 row (engine obs_spec 8, a
`BRIDGE READ` line), and its tracker must have seen every frame (read_gaps 0: input-synced games skip none).

    padded_bridge.py --out DIR [--games 2]

Needs the Java stack and Thunder2021 (the VM has both). Writes DIR/padded_bridge.json; exit 1 on any difference.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from tools import pad_obs  # noqa: E402

SHIP = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
SEARCH = ["--search", "3,4,16", "--honest", "4", "--search-threads", "2", "--search-lead", "1"]


def cell(weights, mode, out, port, games):
    before = set(glob.glob(str(ROOT / "eval/reports/*Thunder2021.json")))
    py = ROOT / ".venv/bin/python"
    argv = [str(py) if py.is_file() else sys.executable, "tools/eval_bridge.py", "--port", str(port), "--checkpoint-dir", str(out / "ck" / f"{mode}-{Path(weights).stem}"),
            "--seed", "1610", "--games", str(games), "--weights", str(weights), "--opponents", "Thunder2021"]
    if mode == "searched":
        argv += SEARCH
    run = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=str(ROOT)))
    (out / f"{mode}-{Path(weights).stem}.log").write_text(run.stdout + run.stderr)
    new = sorted(set(glob.glob(str(ROOT / "eval/reports/*Thunder2021.json"))) - before)
    if run.returncode != 0 or len(new) != 1:
        raise SystemExit(f"bridge cell failed ({mode} {weights}): rc {run.returncode}, {len(new)} reports")
    report = json.loads(Path(new[0]).read_text())
    Path(new[0]).replace(out / f"{mode}-{Path(weights).stem}.report.json")
    gaps = re.search(r"BRIDGE READ seat0 games (\d+) read_gaps (\d+)", run.stdout + run.stderr)
    return report, (int(gaps.group(2)) if gaps else None)


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--games", type=int, default=2)
    parser.add_argument("--port", type=int, default=29830)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    padded = out / "s41c-v8.bin"
    pad_obs.pad(str(SHIP), str(SHIP.with_suffix(".json")), str(padded), str(padded.with_suffix(".json")), 8)
    summary = {"cells": {}, "identical": True}
    port = args.port
    for mode in ("plain", "searched"):
        orig, _ = cell(SHIP, mode, out, port, args.games)
        wide, gaps = cell(padded, mode, out, port + 2, args.games)
        port += 4
        same = orig["results"] == wide["results"]
        v8 = wide["engine"]["obs_spec"] == 8 and wide["policy"]["obs_spec"] == 8 and gaps == 0
        summary["cells"][mode] = {"results_identical": same, "ran_v8_with_no_gaps": v8, "read_gaps": gaps}
        summary["identical"] &= same and v8
        print(f"{mode}: results {'identical' if same else 'DIFFERENT'}; v8 row {'yes' if v8 else 'NO'}; gaps {gaps}",
              flush=True)
    (out / "padded_bridge.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("padded ship (bridge):", "PASS" if summary["identical"] else "FAIL")
    return 0 if summary["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
