#!/usr/bin/env python3
"""18.2c3 box export check, on one checkpoint the trainer wrote (a resmlp run with the separate critic).

  1. the .json says arch resmlp, abi 6, obs_spec 9, act_sizes [46], and no encoder field;
  2. the .bin has exactly fice_resmlp_weight_count floats (actor only: no critic, no aux head);
  3. when value_row is "zero", the decoder's row 46 (the value) is all zero;
  4. the CPU loader (engine/build/test_resmlp --load) accepts the pair;
  5. a <same stem>.train.bin exists, and tools/panel.live_checkpoint_names does not list it;
  6. env_eval plays one cc game with the checkpoint against C bot 8 (cc cadence, spec 9 from the sidecar, one round of 600
     frames): exit 0, and a game row with frames played.

    check_resmlp_export.py CHECKPOINT.bin
"""
import array
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import panel  # noqa: E402


def align8(n):
    return (n + 7) & ~7


def weight_count(obs, hidden, layers):
    n = 0
    for size in (hidden * obs, hidden * hidden, hidden, hidden, 47 * hidden):
        n = align8(n + size)
    for _ in range(layers):
        for size in (hidden, hidden, hidden * hidden, hidden * hidden):
            n = align8(n + size)
    return align8(align8(n + hidden) + hidden)


def play_one_game(bin_path):
    """env_eval, one episode of one 600-frame round against bot 8, a cc seat. Returns the problems, empty on a game with frames."""
    import eval as eval_tool   # tools/eval.py: builds env_eval the way every other leg does
    binary = eval_tool.build_env_eval()
    env = os.environ | {"LD_LIBRARY_PATH": str(eval_tool.RAYLIB)}
    res = subprocess.run([str(binary), "--bot", "8", "--episodes", "1", "--seed", "1", "--c1", "ZEN", "--c2", "ZEN",
                          "--policy", "checkpoint", "--weights", str(bin_path), "--rounds", "1", "--round-frames", "600",
                          "--cadence-mode", "cc"], cwd=ROOT, capture_output=True, text=True, env=env)
    if res.returncode != 0:
        return [f"env_eval exited {res.returncode}: {res.stderr.strip()[:300]}"]
    rows = [line.split() for line in res.stdout.splitlines()
            if line.split() and line.split()[0].isdigit() and len(line.split()) > 5]
    if not rows:
        return ["env_eval printed no game row"]
    if not any(float(row[5]) > 0 for row in rows):
        return [f"env_eval's game had no frames: {rows[0]}"]
    return []


def check(bin_path, game=True):
    problems = []
    side = json.loads(bin_path.with_suffix(".json").read_text())
    for key, want in (("arch", "resmlp"), ("abi", 6), ("obs_spec", 9), ("act_sizes", [46])):
        if side.get(key) != want:
            problems.append(f"sidecar {key} is {side.get(key)!r}, want {want!r}")
    if "encoder" in side:
        problems.append("sidecar has an encoder field")
    H, L, obs = int(side["hidden_size"]), int(side["num_layers"]), int(side["obs_size"])
    data = array.array("f")
    with bin_path.open("rb") as fh:
        data.frombytes(fh.read())
    if len(data) != weight_count(obs, H, L):
        problems.append(f"{len(data)} floats, fice_resmlp_weight_count is {weight_count(obs, H, L)}")
    elif side.get("value_row") == "zero":
        off = align8(align8(align8(align8(H * obs) + H * H) + H) + H) + 46 * H
        if any(v != 0.0 for v in data[off:off + H]):
            problems.append("value_row is zero but the decoder's row 46 is not")
    exe = ROOT / "engine/build/test_resmlp"
    if not exe.exists():
        subprocess.run(["make", "-C", str(ROOT / "engine"), "build/test_resmlp"], check=True, capture_output=True)
    res = subprocess.run([str(exe), "--load", str(bin_path)], capture_output=True, text=True)
    if res.returncode != 0:
        problems.append(f"the CPU loader refused it: {res.stdout.strip()}")
    train = bin_path.with_name(bin_path.name[:-4] + ".train.bin")
    if not train.is_file():
        problems.append(f"no {train.name} beside the checkpoint")
    elif panel.live_checkpoint_names([bin_path.name, train.name]) != [bin_path.name]:
        problems.append("the checkpoint scan lists the .train.bin")
    if game and not problems:
        problems += play_one_game(bin_path)
    return problems


def main(argv):
    if len(argv) != 2:
        print(__doc__)
        return 2
    problems = check(Path(argv[1]))
    for p in problems:
        print("FAIL:", p)
    if not problems:
        print("check_resmlp_export: ok")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
