#!/usr/bin/env python3
"""Reviewer (10.2f): freeze the tal-probe-v2 corpus. Copy of v1's freeze.py;
only the paths and the split change. Seeds 46-50 are all validation (no
discovery split), as registered in ticket 10.2f.

For each capture: list its decision frames, pick the natural rows with
teacher_probe.rows_for_game, replay every picked row through the capture's
own checkpoint (which re-checks every recorded decision on the way), and
record the row with its history and state hashes. No teacher, search or Q
value is computed here. Writes rows.jsonl and SHA256SUMS next to this file.

Frame numbering for selection: round_index * 10000 + tick (ticks < 3600).
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from teacher_probe import replay, select_natural  # noqa: E402

CAPTURES = HERE / "captures"
STRIDE = 10000


def round_lengths(capture: Path, manifest: dict) -> list[int]:
    if manifest["producer"] == "env_eval":
        trace = json.load(gzip.open(capture / manifest["files"]["sim_trace"]))
    else:
        trace = json.load(gzip.open(capture / manifest["files"]["java_log"]))
    return [len(frames) for frames in trace["rounds"]]


def main() -> None:
    rows_out, sums = [], []
    captures = sorted(p.parent for p in CAPTURES.glob("*/*/manifest.json"))
    for capture in captures:
        manifest = json.loads((capture / "manifest.json").read_text())
        game_id, repeat = manifest["game_id"], int(manifest["action_repeat"])
        frames = [r * STRIDE + t for r, n in enumerate(round_lengths(capture, manifest))
                  for t in range(0, n, repeat)]
        if int(manifest["seed"]) not in (46, 47, 48, 49, 50):
            raise ValueError(f"{game_id}: seed {manifest['seed']} is outside tal-probe-v2")
        picked = {"natural": [{"frame": frame, "tag": "natural", "split": "validation"}
                              for frame in select_natural(game_id, frames)]}
        ids = [f"{row['frame'] // STRIDE}:{row['frame'] % STRIDE}" for row in picked["natural"]]
        result = replay(capture, ids)
        by_id = {row["frame_id"]: row for row in result["frames"]}
        for row, frame_id in zip(picked["natural"], ids):
            got = by_id[frame_id]
            rows_out.append({
                "game_id": game_id, "frame_id": frame_id, "tag": row["tag"], "split": row["split"],
                "producer": manifest["producer"], "seat": manifest["seat"], "seed": manifest["seed"],
                "behavior": manifest["checkpoint"]["path"], "opponent": manifest["opponent"],
                "history_id": got["history_id"], "state_id": got["state_id"],
            })
        for path in sorted(capture.iterdir()):
            sums.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(HERE)}")
        print(f"{game_id}: {len(ids)} rows of {len(frames)} decisions", flush=True)
    (HERE / "rows.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows_out))
    (HERE / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(f"froze {len(captures)} captures, {len(rows_out)} rows")


if __name__ == "__main__":
    main()
