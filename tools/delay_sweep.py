#!/usr/bin/env python3
"""Run the deterministic random-policy delay experiment and write its CSV."""
import argparse
import csv
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parent.parent
DELAYS = (0, 4, 8, 14, 20)


def build() -> Path:
    output = ROOT / "engine/build/env_measure"
    command = [
        "cc", "-std=c11", "-O2", "-D_POSIX_C_SOURCE=200809L", "-Wall", "-Wextra",
        "-Ithird_party/PufferLib/ocean/fice", "-Ithird_party/PufferLib/src",
        "-Ithird_party/PufferLib/raylib-5.5_linux_amd64/include", "engine/tests/env_measure.c",
        "-Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib", "-lraylib", "-lm", "-ldl", "-lpthread",
        "-o", str(output),
    ]
    subprocess.run(command, cwd=ROOT, check=True)
    return output


def records(executable: Path, delay: int, matches: int, seed: int) -> list[tuple[int, int, int, int]]:
    env = {"LD_LIBRARY_PATH": str(ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib")}
    result = subprocess.run([str(executable), "--delay", str(delay), "--matches", str(matches), "--seed", str(seed)],
                            cwd=ROOT, check=True, text=True, capture_output=True, env=env)
    rows = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if fields and fields[0] == "MATCH":
            _, _, dealt, taken, ko, length = fields
            rows.append((int(dealt), int(taken), int(ko), int(length)))
    if len(rows) != matches:
        raise RuntimeError(f"delay {delay}: expected {matches} records, got {len(rows)}\n{result.stderr}")
    return rows


def mean_stdev(values: list[int]) -> tuple[float, float]:
    return statistics.mean(values), statistics.stdev(values) if len(values) > 1 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=int, default=200)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--output", type=Path, default=Path("env/DELAY_SWEEP.csv"))
    args = parser.parse_args()
    if args.matches < 1:
        parser.error("--matches must be positive")
    executable = build()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for delay in DELAYS:
        samples = records(executable, delay, args.matches, args.seed)
        dealt, taken, kos, lengths = zip(*samples)
        mean_dealt, stdev_dealt = mean_stdev(list(dealt))
        mean_taken, stdev_taken = mean_stdev(list(taken))
        mean_length, _ = mean_stdev(list(lengths))
        rows.append({
            "delay": delay, "effective_delay": min(delay, 14), "matches": args.matches, "seed": args.seed,
            "mean_damage_dealt": f"{mean_dealt:.6f}", "stdev_damage_dealt": f"{stdev_dealt:.6f}",
            "mean_damage_taken": f"{mean_taken:.6f}", "stdev_damage_taken": f"{stdev_taken:.6f}",
            "ko_matches": sum(kos), "mean_episode_length": f"{mean_length:.6f}",
        })
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print(f"WROTE {output.relative_to(ROOT)}")
    for row in rows:
        print(",".join(str(row[key]) for key in ("delay", "effective_delay", "mean_damage_dealt", "stdev_damage_dealt",
                                                     "mean_damage_taken", "stdev_damage_taken", "ko_matches",
                                                     "mean_episode_length")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
