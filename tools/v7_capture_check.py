#!/usr/bin/env python3
"""16.1c. Structural check of a FICE_AGREE capture taken at obs_spec 7 (the trainer env's own rows).

The capture records agent 0's row, mask and action per decision, with a reset flag; the other seat's
actions are not recorded, so the game cannot be replayed on the CPU. What the rows must still satisfy:
  * at least 572 floats (a v7 row), entries 516..571 are the hold block;
  * each of the four lever one-hots sums to 1 and its age is in [0, 1], 0 when the entry is absent;
  * the macro history's 12 floats are 0/1 with at most one 1 in each of the three slots of four;
  * hold back is legal (block[52] == 1) in every state;
  * when the mask allows any hold (a hold net), the four legality bits equal mask[42..45];
  * the first row of each round (reset flag) has no history: every lever one-hot sits on lever 5 ("absent"),
    ages 0, no macros;
  * at least one row has a non-neutral lever and, for a hold net (--holds), one has a hold in the history.
usage: v7_capture_check.py gpu_actions.jsonl [--holds]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BLOCK = 516
WIDTH = 572


def check(rows: list, holds: bool = False) -> dict:
    lever_rows = hold_rows = resets = 0
    if not rows:
        raise SystemExit("v7 capture: no rows")
    for n, row in enumerate(rows):
        obs, mask = row["obs"], row["mask"]
        if len(obs) < WIDTH:
            raise SystemExit(f"v7 capture: row {n} has {len(obs)} floats, a v7 row has {WIDTH}")
        block = obs[BLOCK:WIDTH]
        for k in range(4):
            group = block[k * 9:(k + 1) * 9]
            if abs(sum(group) - 1.0) > 1e-6 or any(v not in (0.0, 1.0) for v in group):
                raise SystemExit(f"v7 capture: row {n} lever {k} is not a one-hot: {group}")
            age = block[36 + k]
            if not 0.0 <= age <= 1.0 or (group[4] == 1.0 and age != 0.0):
                raise SystemExit(f"v7 capture: row {n} lever {k} age {age}")
        for slot in range(3):
            bits = block[40 + slot * 4:44 + slot * 4]
            if any(v not in (0.0, 1.0) for v in bits) or sum(bits) > 1.0:
                raise SystemExit(f"v7 capture: row {n} macro slot {slot} is {bits}")
        legal = block[52:56]
        if legal[0] != 1.0:
            raise SystemExit(f"v7 capture: row {n} says hold back is illegal")
        mask_holds = [int(c) for c in mask[42:46]]
        if len(mask) >= 46 and any(mask_holds) and [int(v) for v in legal] != mask_holds:
            raise SystemExit(f"v7 capture: row {n} legality {legal} but the mask allows {mask_holds}")
        if row.get("reset"):
            resets += 1
            if any(block[k * 9 + 4] != 1.0 for k in range(4)) or any(block[36:40]) or any(block[40:52]):
                raise SystemExit(f"v7 capture: row {n} starts a round with history in its block")
        if any(block[k * 9 + j] for k in range(4) for j in range(9) if j != 4):
            lever_rows += 1
        if any(block[40:52]):
            hold_rows += 1
    if lever_rows == 0:
        raise SystemExit("v7 capture: no row has a non-neutral lever; the block was never exercised")
    if holds and hold_rows == 0:
        raise SystemExit("v7 capture: a hold net never put a hold in the macro history")
    return {"rows": len(rows), "resets": resets, "rows_with_lever": lever_rows, "rows_with_hold_history": hold_rows}


def main(argv: list) -> int:
    holds = "--holds" in argv
    paths = [a for a in argv[1:] if not a.startswith("--")]
    rows = [json.loads(line) for line in Path(paths[0]).read_text().splitlines() if line.strip()]
    print(json.dumps(check(rows, holds)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
