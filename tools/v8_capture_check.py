#!/usr/bin/env python3
"""16.10a. Structural check of a FICE_AGREE capture taken at obs_spec 8 (the trainer env's own rows).

Entries 264..279 are the opponent-reading block. Every row must satisfy:
  * at least 280 floats;
  * per class (STAND_D_DB_BB, STAND_F_D_DFB, the pokes): the count n/8 is a multiple of 1/8 in [0, 1], each share is in
    [0, 1], and the four shares sum to 1 when n > 0 and are all 0 when n = 0;
  * the in-flight flag is 0 or 1;
  * with --off (16.10b's C arm, env.read_block_off=1) every block float is exactly 0;
  * otherwise at least one row has a start in flight and at least one has a resolved start (the block was exercised).
usage: v8_capture_check.py gpu_actions.jsonl [--off]
"""
import json
import sys
from pathlib import Path

BLOCK, WIDTH = 264, 280


def check(rows, off=False):
    if not rows:
        raise SystemExit("v8 capture: no rows")
    flight = resolved = 0
    for n, row in enumerate(rows):
        obs = row["obs"]
        if len(obs) < WIDTH:
            raise SystemExit(f"v8 capture: row {n} has {len(obs)} floats, a v8 row has {WIDTH}")
        block = obs[BLOCK:WIDTH]
        if off:
            if any(block):
                raise SystemExit(f"v8 capture: row {n} has a nonzero block with read_block_off: {block}")
            continue
        for cls in range(3):
            count, shares = block[cls * 5], block[cls * 5 + 1:cls * 5 + 5]
            if not 0.0 <= count <= 1.0 or abs(count * 8 - round(count * 8)) > 1e-6:
                raise SystemExit(f"v8 capture: row {n} class {cls} count {count}")
            if any(not 0.0 <= v <= 1.0 for v in shares):
                raise SystemExit(f"v8 capture: row {n} class {cls} shares {shares}")
            total = sum(shares)
            if (count > 0 and abs(total - 1.0) > 1e-5) or (count == 0 and total != 0.0):
                raise SystemExit(f"v8 capture: row {n} class {cls} count {count} but shares sum to {total}")
            resolved += count > 0
        if block[15] not in (0.0, 1.0):
            raise SystemExit(f"v8 capture: row {n} in-flight flag {block[15]}")
        flight += block[15] == 1.0
    if not off and (flight == 0 or resolved == 0):
        raise SystemExit("v8 capture: the block was never exercised (no start in flight or none resolved)")
    return {"rows": len(rows), "rows_in_flight": int(flight), "rows_with_a_resolved_class": int(resolved), "off": off}


def main(argv):
    off = "--off" in argv
    path = [a for a in argv[1:] if not a.startswith("--")][0]
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    print(json.dumps(check(rows, off)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
