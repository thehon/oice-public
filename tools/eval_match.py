#!/usr/bin/env python3
"""F6 Task 3: milestone vs milestone, on CPU. Drives engine/tests/env_eval.c
with a checkpoint on *both* seats (no built-in bot) -- PLAN.md assigned this
to `./puffer match`, which asserts a CUDA device and cannot even be built
here, same argument as F5 D1 / PHASE5.md Task 2.

Two things this file exists to get right, both because the F5 review's S5
and M1 already showed this harness can be seat-biased without anybody
noticing:

- **Both seat orders are measured and reported separately**, not averaged.
  A/B (checkpoint A on seat 0, B on seat 1) and B/A must be read
  independently; PHASE6.md Task 3 explicitly asks that a disagreement
  between them be treated as a finding, not noise to average away.
- **A checkpoint against itself must score 0.5** (`check_self`), the same
  one-line invariant tools/eval.py's `check_mirror` runs for the bot
  ladder's mirror rung -- and the same class of bug (an evaluated policy
  resampled every frame instead of once per decision) would show up here
  first, before any A-vs-B number could be trusted.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = 1
# Duplicated from tools/eval.py rather than imported, matching how
# tools/eval_bridge.py already does this: these scripts are invoked
# directly (`python3 tools/eval_match.py`), not as `python3 -m
# tools.eval_match`, so `tools` is not reliably importable as a package.
INCLUDES = [
    "-Ithird_party/PufferLib/ocean/fice", "-Ithird_party/PufferLib/src",
    "-Ithird_party/PufferLib/raylib-5.5_linux_amd64/include",
]
LIBS = ["-Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib", "-lraylib", "-lm", "-ldl", "-lpthread"]
RAYLIB = ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib"
FIELDS = ("episode", "outcome", "perf", "hp_diff", "hp_diff_sum", "episode_length", "entropy_in_range",
          "attacks_into_block", "mean_distance", "fireballs_per_round", "time_cornered",
          "attacks_landed_per_round", "decision_policy_entropy", "decision_top_prob",
          "damage_taken", "damage_dealt", "search_ms")


def wilson_interval(p_hat: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    denom = 1.0 + z * z / n
    centre = p_hat + z * z / (2 * n)
    spread = z * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n))
    low, high = (centre - spread) / denom, (centre + spread) / denom
    return max(0.0, low), min(1.0, high)


def mean_interval(values: list[float], z: float = 1.96) -> tuple[float, float, float]:
    n = len(values)
    mean = sum(values) / n if n else 0.0
    if n < 2:
        return mean, mean, mean
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    stderr = math.sqrt(variance / n)
    return mean, mean - z * stderr, mean + z * stderr


def stat_block(mean: float, low: float, high: float, n: int, key: str = "mean") -> dict:
    return {key: mean, "low": low, "high": high, "n": n}


def git_head() -> str:
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.strip()
    return head + ("-dirty" if status.strip() else "")


def build_env_eval() -> Path:
    subprocess.run(["bash", "tools/build_env.sh"], cwd=ROOT, check=True)
    output = ROOT / "engine/build/env_eval"
    command = ["cc", "-std=c11", "-O2", "-D_POSIX_C_SOURCE=200809L", "-DFICE_WIRE_SEPARATE",
               "-Wall", "-Wextra"]
    command += INCLUDES + ["-Iengine", "engine/tests/env_eval.c", "engine/fice_policy.c",
                            "engine/fice_wire.c"] + LIBS + ["-o", str(output)]
    subprocess.run(command, cwd=ROOT, check=True)
    return output


def run_match(binary: Path, weights_a: str, weights_b: str, episodes: int, seed: int, c1: str, c2: str,
              rounds: int = 3, round_frames: int = 3600, delay: int = 14,
              action_repeat: int = 4, policy_cadence: str = "frame") -> tuple[dict, list[dict]]:
    """weights_a plays seat 0, weights_b plays seat 1. Returns (header,
    per-episode records) exactly as tools/eval.py's run_episodes does --
    seat 0 is always "the policy" in env_eval.c's own output columns."""
    command = [str(binary), "--policy", "checkpoint", "--weights", weights_a,
               "--opponent-weights", weights_b, "--episodes", str(episodes), "--seed", str(seed),
               "--c1", c1, "--c2", c2, "--rounds", str(rounds), "--round-frames", str(round_frames),
               "--delay", str(delay), "--action-repeat", str(action_repeat),
               "--policy-cadence", policy_cadence]
    environment = os.environ | {"LD_LIBRARY_PATH": str(RAYLIB)}
    result = subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True, env=environment)
    lines = result.stdout.splitlines()
    if not lines or not lines[0].startswith("HEADER "):
        raise RuntimeError(f"env_eval's first line wasn't a HEADER: {lines[0] if lines else '<empty>'!r}")
    header_fields = lines[0].split()[1:]
    header = {
        "rounds": int(header_fields[0]), "round_frames": int(header_fields[1]),
        "delay": int(header_fields[2]), "action_repeat": int(header_fields[3]),
        "char_p1": header_fields[4], "char_p2": header_fields[5],
    }
    records = []
    for line in lines[1:]:
        values = line.split()
        if len(values) != len(FIELDS):
            raise RuntimeError(f"env_eval printed an unparseable line: {line!r}")
        record = dict(zip(FIELDS, values))
        record["episode"] = int(record["episode"])
        record["hp_diff"] = int(record["hp_diff"])
        record["hp_diff_sum"] = int(record["hp_diff_sum"])
        if "damage_taken" in record:
            record["damage_taken"] = int(record["damage_taken"])
            record["damage_dealt"] = int(record["damage_dealt"])
        for key in FIELDS:
            if key not in ("episode", "hp_diff", "hp_diff_sum", "outcome",
                           "damage_taken", "damage_dealt"):
                record[key] = float(record[key])
        records.append(record)
    return header, records


def side_stats(games: list[dict]) -> dict:
    n = len(games)
    wins = sum(1 for g in games if g["outcome"] == "W")
    losses = sum(1 for g in games if g["outcome"] == "L")
    draws = sum(1 for g in games if g["outcome"] == "D")
    results = {}
    for label, count in (("win_rate", wins), ("loss_rate", losses), ("draw_rate", draws)):
        p_hat = count / n if n else 0.0
        low, high = wilson_interval(p_hat, n)
        results[label] = stat_block(p_hat, low, high, n, "value")
    mean, low, high = mean_interval([g["perf"] for g in games])
    results["mean_score"] = stat_block(mean, low, high, n)
    # PHASE7.md Task 2: hp_differential is the per-episode sum, not the
    # final round alone; hp_differential_final keeps the old number.
    for key in ("hp_diff_sum", "hp_diff", "episode_length", "mean_distance", "time_cornered",
                "attacks_landed_per_round", "decision_policy_entropy", "decision_top_prob"):
        mean, low, high = mean_interval([float(g[key]) for g in games])
        name = {"hp_diff_sum": "hp_differential", "hp_diff": "hp_differential_final"}.get(key, key)
        results[name] = stat_block(mean, low, high, n)
    return results


def check_self(binary: Path, weights: str, episodes: int, seed: int, c1: str, c2: str,
               delay: int = 14, policy_cadence: str = "frame") -> dict:
    """Same argument as tools/eval.py's check_mirror: a checkpoint's score
    against itself is known a priori (0.5, by the same seat-symmetry
    fice_env's own Task 9 test already verifies), so this is a free
    regression test that runs on every eval_match invocation, not just when
    A and B happen to be the same file."""
    _, games = run_match(binary, weights, weights, episodes, seed, c1, c2,
                         delay=delay, policy_cadence=policy_cadence)
    mean, low, high = mean_interval([g["perf"] for g in games])
    passed = low <= 0.5 <= high
    if not passed:
        print(f"SELF-CHECK FAILED: {weights} scored {mean:.4f} [{low:.4f}, {high:.4f}] against itself "
              f"over {len(games)} episodes -- 0.5 is not inside that interval, which means something in "
              "the harness is biasing a seat.", file=sys.stderr)
    return {"weights": weights, "episodes": len(games), "mean_score": stat_block(mean, low, high, len(games)),
            "passed": passed}


def complement(block: dict) -> tuple[float, float, float]:
    """1 - a stat_block's mean/low/high, with low/high swapped (the
    complement of a value in [0, 1] reverses which bound is which)."""
    return 1.0 - block["mean"], 1.0 - block["high"], 1.0 - block["low"]


def overlaps(low_a: float, high_a: float, low_b: float, high_b: float) -> bool:
    return low_a <= high_b and low_b <= high_a


def policy_manifest(weights: str) -> dict:
    sidecar_path = Path(weights).with_suffix(".json")
    sidecar = json.loads(sidecar_path.read_text(encoding="utf-8")) if sidecar_path.exists() else {}
    return {"kind": "checkpoint", "weights": weights, "sidecar": sidecar}


def build_report(weights_a: str, weights_b: str, header: dict, seed: int,
                  a_vs_b: list[dict], b_vs_a: list[dict], self_check: dict) -> dict:
    a_vs_b_stats = side_stats(a_vs_b)
    b_vs_a_stats = side_stats(b_vs_a)
    # F6 Task 3's "A-vs-B and B-vs-A agree": A's implied score as seat 1
    # (1 - B's own score from the b_vs_a run, since scores are
    # complementary in a two-player {0, 0.5, 1} outcome) should overlap A's
    # measured score as seat 0 from the a_vs_b run, if seat doesn't matter
    # for this pairing.
    a_seat1_mean, a_seat1_low, a_seat1_high = complement(b_vs_a_stats["mean_score"])
    agree = overlaps(a_vs_b_stats["mean_score"]["low"], a_vs_b_stats["mean_score"]["high"],
                      a_seat1_low, a_seat1_high)
    return {
        "schema": SCHEMA,
        "harness": "eval_match",  # F7 Task 18: which driver produced the report
        "source": "match",  # F5 review S7's pattern: schema 1 covers several report shapes
        "policy_a": policy_manifest(weights_a),
        "policy_b": policy_manifest(weights_b),
        "setup": {"episodes": len(a_vs_b), "seed": seed, **header},
        "self_check": self_check,
        "results": {"a_vs_b": a_vs_b_stats, "b_vs_a": b_vs_a_stats},
        "agreement": {
            "a_score_as_seat0": a_vs_b_stats["mean_score"],
            "a_score_as_seat1_implied": {"mean": a_seat1_mean, "low": a_seat1_low, "high": a_seat1_high,
                                          "n": b_vs_a_stats["mean_score"]["n"]},
            "overlap": agree,
        },
        "commit": git_head(),
    }


def write_report(report: dict, label: str, out: Path | None = None) -> Path:
    if out is not None:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return out
    out_dir = ROOT / "eval/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"{stamp}-match-{label}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a", required=True, help="checkpoint A's .bin path")
    parser.add_argument("--b", required=True, help="checkpoint B's .bin path")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--self-check-episodes", type=int, default=600,
                         help="matches tools/eval.py's check_mirror default")
    parser.add_argument("--delay", type=int, default=14)
    parser.add_argument("--policy-cadence", default="frame", choices=("decision", "frame"))
    parser.add_argument("--c1", default="ZEN")
    parser.add_argument("--c2", default="ZEN")
    parser.add_argument("--label", default=None)
    parser.add_argument("--out", type=Path, default=None,
                        help="write the report here instead of eval/reports/<stamp>-match-*.json")
    args = parser.parse_args()

    if args.episodes < 200:
        print(f"warning: {args.episodes} episodes is below the 200 D4 asks for; "
              "intervals will be wide.", file=sys.stderr)

    binary = build_env_eval()
    self_check = check_self(binary, args.a, args.self_check_episodes, args.seed, args.c1, args.c2,
                             delay=args.delay, policy_cadence=args.policy_cadence)
    header, a_vs_b = run_match(binary, args.a, args.b, args.episodes, args.seed, args.c1, args.c2,
                               delay=args.delay, policy_cadence=args.policy_cadence)
    _, b_vs_a = run_match(binary, args.b, args.a, args.episodes, args.seed, args.c1, args.c2,
                          delay=args.delay, policy_cadence=args.policy_cadence)
    report = build_report(args.a, args.b, header, args.seed, a_vs_b, b_vs_a, self_check)

    label = args.label or f"{Path(args.a).stem}-vs-{Path(args.b).stem}"
    path = write_report(report, label, args.out)
    try:
        shown = path.relative_to(ROOT)
    except ValueError:
        shown = path
    print(f"EVAL MATCH {label}: {len(a_vs_b)} episodes/side -> {shown}")
    print(f"  self-check ({self_check['episodes']} eps): "
          f"{'ok' if self_check['passed'] else 'FAILED'} {self_check['mean_score']}")
    print(f"  agreement: {'ok' if report['agreement']['overlap'] else 'DISAGREE'} "
          f"a_as_seat0={report['agreement']['a_score_as_seat0']} "
          f"a_as_seat1_implied={report['agreement']['a_score_as_seat1_implied']}")
    # prfeedback.md M1: a warning-and-record, not a hard exit(1). Before M1's
    # seeded sampling, a checkpoint's self-check interval was a single point
    # that almost never landed exactly on 0.5 -- this would have hard-failed
    # on the first real pair of milestones. It is still printed (above, and
    # in the report's own self_check block) because a genuine seat bias is a
    # real finding; it just should not be indistinguishable from an
    # unrelated harness crash.


if __name__ == "__main__":
    main()
