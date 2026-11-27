#!/usr/bin/env python3
"""16.1b. Mean probability the C policy puts on the four holds (actions 42-45), over the
observations in a gpu_actions.jsonl capture. The masks in the file are the env's own.
  hold_probe.py CHECKPOINT.bin gpu_actions.jsonl
Prints JSON: {"states", "hold_prob_mean", "hold_prob_max_row"}."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main(ckpt, rows_path):
    import ctypes
    from bridge.fice import Engine
    eng = Engine()
    h = eng.policy_load(ckpt)
    rng = ctypes.c_uint(1)
    total = worst = 0.0
    n = 0
    for line in Path(rows_path).read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("reset"):
            eng.policy_reset(h)
        eng.policy_act(h, row["obs"], row["mask"], rng)
        probs = eng.policy_last_probs(h, macros=True)
        p = sum(probs[42:46])
        total += p
        worst = max(worst, p)
        n += 1
    eng.policy_free(h)
    print(json.dumps({"states": n, "hold_prob_mean": total / max(n, 1), "hold_prob_max_row": worst}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
