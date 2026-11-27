#!/usr/bin/env python3
"""Task 16.10a, amendment 3. Does a spec-8 checkpoint ever read the opponent-reading block?

With the block's input forced to zero (16.10b's C arm, env `read_block_off`), a zero input gives zero gradient to its
first-layer weights, so a C arm that starts from a padded v3 net keeps those 16 columns exactly zero through training.
This prints the largest absolute weight in columns 264 to 279 of the first layer and exits 1 unless it is exactly 0.

    check_zero_block.py CHECKPOINT.bin [CHECKPOINT.json ...]     (a checkpoint's sidecar is read beside it)

First layer: out[o] = sum_i x[i] * W[o * obs_size + i], row-major, hidden rows (linear and mlp encoders alike, as
tools/pad_obs.py pads it).
"""
import array
import json
import sys
from pathlib import Path

BLOCK_FIRST, BLOCK_WIDTH, SPEC = 264, 16, 8


def block_columns_max(bin_path, side=None):
    side = json.loads(Path(side or Path(bin_path).with_suffix(".json")).read_text(encoding="utf-8"))
    if side.get("obs_spec") != SPEC or side.get("obs_size") != BLOCK_FIRST + BLOCK_WIDTH:
        raise SystemExit(f"check_zero_block: {bin_path} is obs_spec {side.get('obs_spec')} obs_size "
                         f"{side.get('obs_size')}, not a spec-{SPEC} checkpoint")
    hidden, width = int(side["hidden_size"]), int(side["obs_size"])
    weights = array.array("f")
    weights.frombytes(Path(bin_path).read_bytes())
    if len(weights) < hidden * width:
        raise SystemExit(f"check_zero_block: {bin_path} is shorter than its first layer")
    return max(abs(weights[row * width + col]) for row in range(hidden)
               for col in range(BLOCK_FIRST, BLOCK_FIRST + BLOCK_WIDTH))


def main(argv=None):
    paths = list(argv if argv is not None else sys.argv[1:])
    if not paths:
        raise SystemExit(__doc__)
    bad = 0
    for path in paths:
        worst = block_columns_max(path)
        print(f"{path}: largest |weight| in the 16 block columns = {worst!r} -> {'ZERO' if worst == 0.0 else 'NOT ZERO'}")
        bad += worst != 0.0
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
