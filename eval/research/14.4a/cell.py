#!/usr/bin/env python3
"""14.4a screen cell (reviewer). One env_eval cell through tools/eval_cell.py's
argv and parser, against a checkpoint (--opponent-weights) or a ladder bot
(--bot N). Writes checkpoint.jsonl and header.json as eval_cell does, plus the
raw stdout (stdout.txt), so the WORK and LEAD lines are kept."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import eval_cell  # noqa: E402


def parse_lead(text: str) -> dict | None:
    for line in text.splitlines():
        if line.startswith("LEAD "):
            f = line.split()
            return {"collects": int(f[2]), "waits": int(f[4]), "fallbacks": int(f[6]),
                    "wait_mean": float(f[8]), "wait_max": float(f[10])}
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path, required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--opponent-weights", type=Path)
    g.add_argument("--bot", type=int)
    ap.add_argument("--seat", type=int, choices=(0, 1), required=True)
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--search", required=True)
    ap.add_argument("--honest", type=int, default=4)
    ap.add_argument("--search-threads", type=int, default=2)
    ap.add_argument("--search-lead", type=int, default=1)
    ap.add_argument("--search-extend", default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        raise SystemExit(f"cell: refusing non-empty {a.out}")
    a.out.mkdir(parents=True, exist_ok=True)
    binary = eval_cell.BINARY
    opp = a.opponent_weights if a.opponent_weights is not None else a.weights
    argv = eval_cell.command(binary, a.weights, opp, a.episodes, a.seed, a.seat, a.search,
                             a.honest, a.search_threads, a.search_lead, a.search_extend)
    if a.bot is not None:
        k = argv.index("--opponent-weights")
        argv[k:k + 2] = ["--bot", str(a.bot)]
    t0 = time.perf_counter()
    r = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True,
                       env=os.environ | {"LD_LIBRARY_PATH": str(eval_cell.RAYLIB)})
    wall = time.perf_counter() - t0
    (a.out / "stdout.txt").write_text(r.stdout)
    if r.returncode != 0:
        (a.out / "stderr.txt").write_text(r.stderr)
        raise SystemExit(f"cell: env_eval exited {r.returncode}")
    bh, games = eval_cell.rows_from_stdout(r.stdout, a.seat)
    if len(games) != a.episodes or bh["seat"] != a.seat or bh["seed"] != a.seed:
        raise SystemExit("cell: episodes, seat or seed disagree with the request")
    got = bh["search"] or {}
    k, n, h = (int(x) for x in a.search.split(","))
    if (got.get("k"), got.get("n"), got.get("h"), got.get("honest"), got.get("threads"),
            got.get("lead")) != (k, n, h, a.honest, a.search_threads, a.search_lead):
        raise SystemExit(f"cell: HEADER search {got} disagrees with the request")
    header = {
        "binary_sha256": eval_cell.sha256_file(binary),
        "weights": {"path": str(a.weights), "sha256": eval_cell.sha256_file(a.weights)},
        "opponent": ({"bot": a.bot} if a.bot is not None else
                     {"path": str(a.opponent_weights),
                      "sha256": eval_cell.sha256_file(a.opponent_weights)}),
        "seat": a.seat, "seed": a.seed, "episodes": a.episodes,
        "search": bh["search"], "extend": a.search_extend, "wall_s": wall,
        "work": eval_cell.parse_work(r.stdout), "lead": parse_lead(r.stdout), "argv": argv,
    }
    (a.out / "checkpoint.jsonl").write_text("".join(json.dumps(g) + "\n" for g in games))
    (a.out / "header.json").write_text(json.dumps(header, indent=2) + "\n")
    print(f"cell {a.out.name} games {a.episodes} wall {wall:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
