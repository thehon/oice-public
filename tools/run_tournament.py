#!/usr/bin/env python3
"""Round robin of a run's last ten live checkpoints and its last EMA file.

M is the mean hp_diff_sum of the row candidate. Each unordered pair is
played once, both seat orders: the second swaps the files and flips the
records, as panel does. The opposite cell is that mean negated. The EMA
plays. The pick is the best live checkpoint; a tie takes the later step.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import eval as eval_tool  # noqa: E402
import eval_match  # noqa: E402
import panel  # noqa: E402


def candidate_rows(checkpoint_dir: Path) -> list[dict]:
    found = sorted(p for p in checkpoint_dir.glob("*.bin") if not p.name.endswith(".train.bin"))
    names = [path.name for path in found]
    by_name = {path.name: path for path in found}
    live = panel.live_checkpoint_names(names)[-10:]
    ema = panel.ema_checkpoint_names(names)[-1:]
    rows = []
    for name in live + ema:
        path = by_name[name]
        step = panel.checkpoint_step(name)
        if step is None:
            raise SystemExit(f"tournament: {name} has no step")
        rows.append({
            "name": name,
            "step": step,
            "ema": name.endswith(".ema.bin"),
            "sha256": panel.sha256_file(path),
            "path": str(path),
        })
    if len(rows) < 2:
        raise SystemExit(f"tournament: {checkpoint_dir} needs at least two checkpoints")
    return rows


def _pair(binary: Path, left: dict, right: dict, episodes: int, seed: int,
          round_frames: int) -> dict:
    _, first = eval_match.run_match(
        binary, left["path"], right["path"], episodes, seed, "ZEN", "ZEN",
        delay=14, round_frames=round_frames)
    _, second = eval_match.run_match(
        binary, right["path"], left["path"], episodes, seed, "ZEN", "ZEN",
        delay=14, round_frames=round_frames)
    flipped = [panel._flip_episode(record) for record in second]
    pooled = list(first) + flipped
    mean = sum(int(record["hp_diff_sum"]) for record in pooled) / len(pooled)
    return {
        "a": left["name"],
        "b": right["name"],
        "m": mean,
        "n": len(pooled),
        "orders": [
            {"seat0": left["name"], "m": sum(int(r["hp_diff_sum"]) for r in first) / len(first)},
            {"seat0": right["name"], "m": sum(int(r["hp_diff_sum"]) for r in second) / len(second)},
        ],
    }


def _negate(cell: dict) -> dict:
    return {
        "a": cell["b"],
        "b": cell["a"],
        "m": -cell["m"],
        "n": cell["n"],
        "orders": cell["orders"],
    }


def tournament(checkpoint_dir: Path, episodes: int, seed: int, jobs: int,
               round_frames: int = 3600) -> dict:
    rows = candidate_rows(checkpoint_dir)
    started = time.perf_counter()
    binary = eval_tool.compile_env_eval(ROOT / "engine/build/env_eval_tournament")
    pairs = [(rows[i], rows[j]) for i in range(len(rows)) for j in range(i + 1, len(rows))]
    workers = max(1, jobs)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        played = list(pool.map(
            lambda pair: _pair(binary, pair[0], pair[1], episodes, seed, round_frames),
            pairs))
    matrix = []
    for cell in played:
        matrix.append(cell)
        matrix.append(_negate(cell))
    means = {}
    for row in rows:
        against = [cell["m"] for cell in matrix if cell["a"] == row["name"]]
        means[row["name"]] = sum(against) / len(against)
    live = [row for row in rows if not row["ema"]]
    def rank(row: dict) -> tuple:
        return (means[row["name"]], row["step"])
    pick = max(live, key=rank)
    return {
        "commit": eval_match.git_head(),
        "binary_flags": eval_tool.ENV_EVAL_CFLAGS,
        "delay": 14,
        "decoding": "sample",
        "episodes": episodes,
        "seed": seed,
        "candidates": [{key: row[key] for key in ("name", "step", "ema", "sha256")} for row in rows],
        "matrix": matrix,
        "mean_m": means,
        "pick": {
            "name": pick["name"],
            "step": pick["step"],
            "mean_m": means[pick["name"]],
        },
        "elapsed_s": time.perf_counter() - started,
    }


def resolve_dir(run_dir: Path) -> Path:
    if (run_dir / "checkpoints").is_dir():
        return run_dir / "checkpoints"
    return run_dir


def self_test() -> None:
    import tempfile
    from fabricate_checkpoint import fabricate
    with tempfile.TemporaryDirectory(prefix="oice-tournament-") as tmp:
        root = Path(tmp)
        fabricate(root / "0000000000000010.bin", hidden=16, layers=1, run_id="t-live-10")
        fabricate(root / "0000000000000020.bin", hidden=16, layers=1, run_id="t-live-20")
        fabricate(root / "0000000000000020.ema.bin", hidden=8, layers=1, run_id="t-ema")
        report = tournament(root, episodes=10, seed=1, jobs=2, round_frames=180)
    if report["pick"]["name"].endswith(".ema.bin"):
        raise SystemExit(f"tournament self-test: the pick was the EMA file ({report['pick']})")
    live_means = {
        name: value for name, value in report["mean_m"].items() if not name.endswith(".ema.bin")}
    best = max(live_means.values())
    if report["pick"]["mean_m"] != best:
        raise SystemExit(f"tournament self-test: pick was not the best live mean ({report['pick']})")
    tied = [name for name, value in live_means.items() if value == best]
    if len(tied) > 1 and report["pick"]["step"] != max(
            panel.checkpoint_step(name) or 0 for name in tied):
        raise SystemExit(f"tournament self-test: a tie did not take the later step ({report['pick']})")
    if not any(row["ema"] for row in report["candidates"]):
        raise SystemExit("tournament self-test: the EMA candidate did not play")
    if any(len(cell["orders"]) != 2 for cell in report["matrix"]):
        raise SystemExit("tournament self-test: a pair did not play both orders")
    by_pair = {(cell["a"], cell["b"]): cell["m"] for cell in report["matrix"]}
    n = len(report["candidates"])
    if len(by_pair) != n * (n - 1):
        raise SystemExit(f"tournament self-test: expected {n * (n - 1)} directed cells, got {len(by_pair)}")
    for (left, right), margin in by_pair.items():
        opposite = by_pair.get((right, left))
        if opposite is None or opposite != -margin:
            raise SystemExit(f"tournament self-test: {(left, right)} is not the negation of its opposite")
    if not isinstance(report["elapsed_s"], float) or report["elapsed_s"] < 0:
        raise SystemExit("tournament self-test: elapsed_s was not recorded")
    print(f"TOURNAMENT SELF-TEST ok: pick {report['pick']['name']} "
          f"mean_m {report['pick']['mean_m']:.3f} in {report['elapsed_s']:.1f}s")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--jobs", type=int, default=0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.run_dir is None or args.out is None:
        parser.error("pass --run-dir and --out, or --self-test")
    jobs = args.jobs if args.jobs > 0 else eval_tool.usable_cpus()
    report = tournament(resolve_dir(args.run_dir), args.episodes, args.seed, jobs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"tournament pick {report['pick']['name']} mean_m {report['pick']['mean_m']:.3f} "
          f"elapsed {report['elapsed_s']:.1f}s")


if __name__ == "__main__":
    main()
