#!/usr/bin/env python3
"""18.4a. Publish validated BC clones (eval/research/18.3/clones_manifest.json) as local run branches, so a league can name them.

A league member is RUN@STEP resolved from origin/run/<id> (tools/sweep.py resolve_frozen_run: eval/runs/<id>/checkpoints/<step:016d>.bin,
the sidecar beside it, and eval/runs/<id>/SHA256SUMS listing the .bin). A clone is a file, so for each qualified clone this writes a
local branch run/c18-<bot>-<sha8> holding the clone at step 0 in exactly that layout. It uses git plumbing only (hash-object, mktree,
commit-tree, update-ref): the working tree and the index are never touched, so the reviewer can work in the same tree. It never pushes;
the reviewer pushes. The clone's sha256 is checked against the manifest first, and a bot whose name contains BlackMamba, in any case,
is refused (exit 2).

    publish_clone_run.py MANIFEST --live-control {0,1} [--hidden 512 --layers 4] [--repo DIR] [--dry-run]

clone_run_id(entry) is the one place the id is made; tools/ and eval/research/18.4/make_psro_gen.py take clone ids from it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEP = 0
BOT = re.compile(r"^[A-Za-z0-9_]+$")


class Refusal(SystemExit):
    pass


def refuse(message, code=2):
    print(f"REFUSED: {message}", file=sys.stderr)
    raise Refusal(code)


def refuse_blackmamba(text, where):
    if "blackmamba" in str(text).lower():
        refuse(f"{where} names BlackMamba. It is held out and is never cloned, published or put in a league.")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clone_run_id(entry):
    """c18-<bot>-<first 8 hex of the .bin sha256>. Pure: the manifest entry's bot and sha256 name the clone."""
    refuse_blackmamba(entry.get("bot", ""), "clone bot")
    bot = str(entry["bot"])
    sha = str(entry["sha256"]).lower()
    if not BOT.fullmatch(bot) or not re.fullmatch(r"[0-9a-f]{64}", sha):
        refuse(f"clone entry {bot!r} has a bad bot name or sha256")
    return f"c18-{bot}-{sha[:8]}"


def clone_member(entry):
    """The league member string for a clone: RUN@0."""
    return f"{clone_run_id(entry)}@{STEP}"


def arch_problem(side, hidden, layers, live):
    """What the trainer's frozen_opponent_check / sidecar_cadence_check would refuse for a league member of a grow run: one
    architecture for the learner and the pool, and the member's cadence_mode and use_live_control equal the run's."""
    want = {"arch": "resmlp", "obs_spec": 9, "obs_size": 752, "hidden_size": hidden, "num_layers": layers, "cadence_mode": "cc"}
    for key, value in want.items():
        if side.get(key) != value:
            return f"sidecar {key} is {side.get(key)!r}, the league run needs {value!r}"
    if int(bool(side.get("use_live_control", False))) != int(live):
        return (f"sidecar use_live_control is {side.get('use_live_control', False)!r}, the league run's env.use_live_control is {live}; "
                "the trainer refuses a member whose cadence or live-control entry differs")
    return None


def git(repo, *args, data=None):
    res = subprocess.run(["git", "-C", str(repo), *args], input=data, capture_output=True)
    if res.returncode != 0:
        raise SystemExit(f"git {' '.join(args[:2])} failed: {res.stderr.decode(errors='replace').strip()}")
    return res.stdout.decode().strip()


def blob(repo, content):
    return git(repo, "hash-object", "-w", "--stdin", data=content)


def tree(repo, entries):
    """entries: [(mode, type, sha, name)] -> tree sha."""
    text = "".join(f"{mode} {kind} {sha}\t{name}\n" for mode, kind, sha, name in entries)
    return git(repo, "mktree", data=text.encode())


def publish_one(repo, entry, dry_run=False, hidden=512, layers=4, live=0):
    refuse_blackmamba(json.dumps(entry), "manifest entry")
    run_id = clone_run_id(entry)
    path = Path(entry["bin"])
    refuse_blackmamba(path, "clone path")
    side = path.with_suffix(".json")
    if not path.is_file() or not side.is_file():
        raise SystemExit(f"{run_id}: {path} or its sidecar is missing")
    got = sha256_file(path)
    if got != str(entry["sha256"]).lower():
        raise SystemExit(f"{run_id}: sha256 of {path} is {got}, the manifest says {entry['sha256']}")
    got_side = sha256_file(side)
    if entry.get("sidecar_sha256") and got_side != str(entry["sidecar_sha256"]).lower():
        raise SystemExit(f"{run_id}: sha256 of {side} is {got_side}, the manifest says {entry['sidecar_sha256']}")
    problem = arch_problem(json.loads(side.read_text()), hidden, layers, live)
    if problem:
        raise SystemExit(f"{run_id}: {problem}. Train the clone with --hidden {hidden} --layers {layers}.")
    name = f"{STEP:016d}"
    bin_rel = f"eval/runs/{run_id}/checkpoints/{name}.bin"
    sums = f"{got}  {bin_rel}\n{got_side}  {bin_rel[:-4]}.json\n"
    branch = f"refs/heads/run/{run_id}"
    if dry_run:
        return {"run": run_id, "step": STEP, "branch": branch, "created": False}
    bin_blob = blob(repo, path.read_bytes())
    side_blob = blob(repo, side.read_bytes())
    sums_blob = blob(repo, sums.encode())
    ck = tree(repo, [("100644", "blob", bin_blob, f"{name}.bin"), ("100644", "blob", side_blob, f"{name}.json")])
    run = tree(repo, [("040000", "tree", ck, "checkpoints"), ("100644", "blob", sums_blob, "SHA256SUMS")])
    runs = tree(repo, [("040000", "tree", run, run_id)])
    ev = tree(repo, [("040000", "tree", runs, "runs")])
    top = tree(repo, [("040000", "tree", ev, "eval")])
    existing = subprocess.run(["git", "-C", str(repo), "rev-parse", "--verify", "-q", branch], capture_output=True, text=True)
    if existing.returncode == 0:
        old_tree = git(repo, "rev-parse", f"{existing.stdout.strip()}^{{tree}}")
        if old_tree != top:
            raise SystemExit(f"{branch} exists with different contents; not overwritten")
        return {"run": run_id, "step": STEP, "branch": branch, "created": False}
    commit = git(repo, "commit-tree", top, "-m", f"{run_id}: BC clone of {entry['bot']} at step {STEP} (sha256 {got})")
    git(repo, "update-ref", branch, commit)
    return {"run": run_id, "step": STEP, "branch": branch, "created": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--repo", type=Path, default=ROOT)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--hidden", type=int, default=512, help="the league run's policy.hidden_size (the grow pool needs one architecture)")
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--live-control", type=int, choices=(0, 1), required=True,
                        help="the league run's env.use_live_control; a clone's sidecar says 0, so 1 refuses every clone")
    args = parser.parse_args(argv)
    refuse_blackmamba(" ".join(sys.argv if argv is None else argv), "arguments")
    manifest = json.loads(args.manifest.read_text())
    refuse_blackmamba(json.dumps(manifest), "manifest")
    qualified = manifest.get("qualified") or []
    if not qualified:
        raise SystemExit("the manifest has no qualified clone")
    out = [publish_one(args.repo, entry, args.dry_run, args.hidden, args.layers, args.live_control) for entry in qualified]
    for row in out:
        print(f"{row['branch']}  {row['run']}@{row['step']}  {'created' if row['created'] else 'present'}")
    print("local branches only; the reviewer pushes them (git push origin <branch>).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
