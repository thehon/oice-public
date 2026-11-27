#!/usr/bin/env python3
"""16.10a amendment 1. The obs_spec and obs_size of every 16.10b pool member, read from its sidecar: the local
eval/bridge_checkpoints copy where there is one, otherwise the run branch (origin/run/<id>) at the checkpoint's
step. A v8 learner serves a v2 or v3 member by prefix; a v4 to v7 member is refused (tools/sweep.py and the trainer
patch), so every row here must say 2 or 3 (or a bot). Writes a table; exit 1 if any member is not v2/v3.

    member_specs.py [--out FILE]
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
MEMBERS = [  # the 16.2 warm line's frozen list (sweeps/s46.json), then EXP1 and the ship
    ("s21-exp-s76-s91", 99614720), ("s6-exp-s75-s92", 99614720), ("s21-exp-s76-s93", 99614720),
    ("s7-league-d8-s75", 99614720), ("s39d-gen2-d14-s77", 299892736), ("s3-obsv3-d8-s75", 99614720),
    ("s34a2-exp-shipsearch-s95", 99614720), ("s41c-ctl-d14-s101", 99614720),
]


def sidecar(run, step):
    local = ROOT / "eval/bridge_checkpoints" / run / f"{step:016d}.json"
    if local.is_file():
        return json.loads(local.read_text()), f"local {local.relative_to(ROOT)}"
    for ref in (f"origin/run/{run}", f"run/{run}"):
        for path in (f"checkpoints/{step:016d}.json", f"{step:016d}.json"):
            out = subprocess.run(["git", "show", f"{ref}:{path}"], cwd=ROOT, capture_output=True, text=True)
            if out.returncode == 0:
                return json.loads(out.stdout), f"{ref}:{path}"
        listing = subprocess.run(["git", "ls-tree", "-r", "--name-only", ref], cwd=ROOT, capture_output=True, text=True)
        names = [n for n in listing.stdout.split() if n.endswith(f"{step:016d}.json")]
        if names:
            out = subprocess.run(["git", "show", f"{ref}:{names[0]}"], cwd=ROOT, capture_output=True, text=True)
            return json.loads(out.stdout), f"{ref}:{names[0]}"
    return None, "not found"


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--out")
    args = parser.parse_args(argv)
    rows, bad = [], 0
    for run, step in MEMBERS:
        side, where = sidecar(run, step)
        spec = side.get("obs_spec") if side else None
        size = side.get("obs_size") if side else None
        ok = spec in (2, 3)
        bad += not ok
        rows.append({"member": f"{run}@{step}", "obs_spec": spec, "obs_size": size, "source": where, "ok": ok})
        print(f"{run}@{step}: obs_spec {spec} obs_size {size} ({where}) {'ok' if ok else 'NOT v2/v3'}")
    rows.append({"member": "bot:8", "obs_spec": None, "note": "a bot, no net"})
    rows.append({"member": "bot:9", "obs_spec": None, "note": "a bot, no net"})
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
