#!/usr/bin/env python3
"""Benchmark the C replay driver against one committed oracle fixture."""
import argparse
import gzip
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time


KEY_FIELDS = (
    ("key_a", "A"), ("key_b", "B"), ("key_c", "C"), ("key_up", "U"),
    ("key_down", "D"), ("key_left", "L"), ("key_right", "R"),
)
ROOT = Path(__file__).resolve().parent.parent


def load_json(path: Path) -> dict:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def java_log_path(fixture: Path) -> Path:
    plain = fixture / "java_log.json"
    return plain if plain.exists() else plain.with_suffix(".json.gz")


def write_keys(log: dict, path: Path) -> int:
    total = 0
    with path.open("w", encoding="utf-8") as stream:
        for round_index, frames in enumerate(log["rounds"]):
            for frame in frames:
                keys = []
                for player in ("P1", "P2"):
                    key = "".join(letter for field, letter in KEY_FIELDS if frame[player].get(field))
                    keys.append(key or "-")
                stream.write(f"{round_index} {frame['current_frame']} {keys[0]} {keys[1]}\n")
                total += 1
    return total


def sizes() -> dict[str, int]:
    result = subprocess.run([str(ROOT / "engine/build/fice_sizes")], cwd=ROOT,
                            check=True, text=True, capture_output=True)
    return {name: int(value) for name, value in (line.split() for line in result.stdout.splitlines())}


def machine() -> tuple[str, str, str]:
    uname = subprocess.run(["uname", "-srm"], check=True, text=True, capture_output=True).stdout.strip()
    gcc = subprocess.run(["gcc", "--version"], check=True, text=True, capture_output=True).stdout.splitlines()[0]
    cores = subprocess.run(["nproc"], check=True, text=True, capture_output=True).stdout.strip()
    return uname, gcc, cores


def write_markdown(path: Path, fixture: Path, repetitions: int, c_best: float,
                   c_median: float, java_fps: float | None, sizes_data: dict[str, int], max_proj: int,
                   machine_data: tuple[str, str, str]) -> None:
    java_text = f"{java_fps:,.0f}" if java_fps is not None else "unavailable (legacy metadata)"
    lines = [
        "# Replay benchmark",
        "",
        f"Fixture: `{fixture.name}`; {repetitions} C replays with `--out -`.",
        "",
        f"Machine: `{machine_data[0]}`; `{machine_data[1]}`; `{machine_data[2]}` logical CPUs.",
        "",
        "| Engine | Best frames/s | Median frames/s | Median ns/frame |",
        "| --- | ---: | ---: | ---: |",
        f"| C replay | {c_best:,.0f} | {c_median:,.0f} | {1_000_000_000 / c_median:,.0f} |",
        f"| Java oracle | — | {java_text} | — |",
        "",
        f"`sizeof(FiceGame)` is {sizes_data['FiceGame']:,} bytes; `sizeof(FiceFrame)` is "
        f"{sizes_data['FiceFrame']:,} bytes; the coverage baseline's maximum concurrent projectiles "
        f"on one side is {max_proj}.",
        "",
        "For F3, the C figure is a single-core replay ceiling; 2,048 parallel agents need memory "
        "capacity and aggregate throughput measurements on the target training machine.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--chars", type=Path, default=Path("third_party/FightingICE7.1/data/characters"))
    parser.add_argument("--output", type=Path, default=Path("fixtures/BENCH.md"))
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")
    fixture = args.fixture.resolve()
    meta = load_json(fixture / "meta.json")
    log = load_json(java_log_path(fixture))
    subprocess.run(["make", "-C", "engine", "all"], cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory(prefix="fice-bench-") as temp:
        keys = Path(temp) / "keys.txt"
        frames = write_keys(log, keys)
        hp = meta.get("max_hp", [400, 400])
        command = [
            str(ROOT / "engine/build/fice_replay"), "--chars", str(args.chars),
            "--c1", meta["c1"], "--c2", meta["c2"], "--frames", str(meta["frames"]),
            "--rounds", str(meta["rounds"]), "--hp1", str(hp[0]), "--hp2", str(hp[1]),
            "--keys", str(keys), "--out", "-",
        ]
        durations = []
        for _ in range(args.repetitions):
            started = time.perf_counter_ns()
            subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            durations.append(time.perf_counter_ns() - started)
    rates = [frames * 1_000_000_000 / duration for duration in durations]
    c_best, c_median = max(rates), statistics.median(rates)
    wall_seconds = meta.get("wall_seconds")
    java_fps = frames / wall_seconds if isinstance(wall_seconds, (int, float)) and wall_seconds > 0 else None
    baseline_path = ROOT / "fixtures/coverage_baseline.json"
    baseline = load_json(baseline_path) if baseline_path.exists() else {}
    size_data, machine_data = sizes(), machine()
    output = args.output if args.output.is_absolute() else ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    observed = baseline.get("observed", baseline)
    max_proj = int(observed.get("max_concurrent_projectiles_one_side", 0))
    write_markdown(output, fixture, args.repetitions, c_best, c_median, java_fps, size_data,
                   max_proj, machine_data)
    java_text = f"{java_fps:,.0f}" if java_fps is not None else "unavailable (legacy metadata)"
    print("| Engine | Best frames/s | Median frames/s | Median ns/frame |")
    print("| --- | ---: | ---: | ---: |")
    print(f"| C replay | {c_best:,.0f} | {c_median:,.0f} | {1_000_000_000 / c_median:,.0f} |")
    print(f"| Java oracle | — | {java_text} | — |")
    print(f"sizeof(FiceGame)={size_data['FiceGame']} sizeof(FiceFrame)={size_data['FiceFrame']} "
          f"max_concurrent_projectiles_one_side={max_proj}")
    print(f"WROTE {output.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
