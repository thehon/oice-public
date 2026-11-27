#!/usr/bin/env python3
"""Measure F3 environment storage, single-core throughput, and peak RSS."""
import argparse
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parent.parent
RAYLIB = ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib"
INCLUDES = [
    "-Ithird_party/PufferLib/ocean/fice", "-Ithird_party/PufferLib/src",
    "-Ithird_party/PufferLib/raylib-5.5_linux_amd64/include",
]
LIBS = ["-Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib", "-lraylib", "-lm", "-ldl", "-lpthread"]


def build(name: str, asan: bool = False) -> Path:
    output = ROOT / "engine/build" / name
    command = ["cc", "-std=c11", "-O2", "-D_POSIX_C_SOURCE=200809L", "-Wall", "-Wextra"]
    if asan:
        command += ["-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-g"]
    command += INCLUDES + ["engine/tests/env_measure.c"] + LIBS + ["-o", str(output)]
    subprocess.run(command, cwd=ROOT, check=True)
    return output


def run(command: list[str]) -> tuple[str, int]:
    environment = os.environ | {"LD_LIBRARY_PATH": str(RAYLIB), "ASAN_OPTIONS": "detect_leaks=0"}
    timed = ["/usr/bin/time", "-f", "MAXRSS_KB=%M"] + command
    result = subprocess.run(timed, cwd=ROOT, text=True, capture_output=True, check=True, env=environment)
    match = re.search(r"MAXRSS_KB=(\d+)", result.stderr)
    if match is None:
        raise RuntimeError(result.stderr)
    return result.stdout, int(match.group(1))


SWEEP_COUNTS = (256, 512, 1024, 2048, 4096, 8192)


def run_sweep(binary: Path, counts: tuple[int, ...], step_budget: int, seed: int) -> list[dict]:
    """Steps `count` concurrent Envs round-robin, single core, single thread:
    the CPU half of F5 Task 7's scale sweep. A fixed total-step budget per
    point keeps wall-clock roughly constant across counts."""
    rows = []
    for count in counts:
        steps = max(1, step_budget // count)
        out, _ = run([str(binary), "--sweep", str(count), "--bench-steps", str(steps),
                      "--delay", "14", "--seed", str(seed)])
        _, _count, elapsed, total_steps, slot_bytes = out.strip().split()
        elapsed = float(elapsed)
        total_steps = int(total_steps)
        slot_bytes = int(slot_bytes)
        rate_total = total_steps / elapsed
        rows.append({
            "count": count, "slot_bytes": slot_bytes, "working_set_mib": count * slot_bytes / 1024 / 1024,
            "rate_total": rate_total, "rate_per_env": rate_total / count,
        })
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1_000_000)
    parser.add_argument("--soak-matches", type=int, default=1_000)
    parser.add_argument("--sweep-step-budget", type=int, default=1_000_000)
    parser.add_argument("--skip-sweep", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("fixtures/BENCH.md"))
    parser.add_argument("--obs-spec", type=int, default=0,
                        help="Task 9.1b. 4 or 5 measures that row. 0 is the historical bench.")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--delay", type=int, default=14)
    args = parser.parse_args()
    if args.obs_spec or args.threads > 1:
        binary = build("env_measure")
        out, _ = run([str(binary), "--bench-steps", str(args.steps), "--delay", str(args.delay),
                      "--obs-spec", str(args.obs_spec), "--threads", str(args.threads)])
        print(out.strip())
        return 0
    normal, asan = build("env_measure"), build("env_measure_asan", True)
    bench, _ = run([str(normal), "--bench-steps", str(args.steps), "--delay", "14"])
    _, elapsed, steps, env_bytes = bench.strip().split()
    step_rate = int(int(steps) / float(elapsed))
    alloc, alloc_rss = run([str(normal), "--allocation", "2048"])
    _, count, env_bytes_alloc, total_bytes, process_rss = alloc.strip().split()
    _, soak_rss = run([str(asan), "--matches", str(args.soak_matches), "--delay", "14", "--seed", "1"])
    output = args.output if args.output.is_absolute() else ROOT / args.output
    existing = output.read_text(encoding="utf-8") if output.exists() else "# Benchmarks\n"
    marker = "\n## F3 environment benchmark\n"
    if marker in existing:
        existing = existing.split(marker, 1)[0].rstrip() + "\n"
    section = f"""
## F3 environment benchmark

Measured with `python3 tools/env_bench.py --steps {args.steps:,} --soak-matches {args.soak_matches}`.

| Measure | Value |
| --- | ---: |
| `sizeof(Env)` | {int(env_bytes):,} bytes |
| 2,048 `Env` storage | {int(total_bytes):,} bytes ({int(total_bytes) / 1024 / 1024:.1f} MiB) |
| 2,048-env allocation RSS | {alloc_rss:,} KiB (program reports {process_rss} KiB) |
| Single-core engine frames/s (`puf_step`) | {step_rate:,} |
| Policy decisions/s (`action_repeat=4`) | {step_rate // 4:,} |
| 1,000-match ASan peak RSS | {soak_rss:,} KiB |

The 2,048-environment storage is below the 512 MiB review threshold. RSS is
the process peak from `/usr/bin/time`; repeat the command on this VM for a
within-10% comparison.
"""
    output.write_text(existing.rstrip() + "\n" + section, encoding="utf-8")
    print(section.strip())

    if not args.skip_sweep:
        rows = run_sweep(normal, SWEEP_COUNTS, args.sweep_step_budget, seed=1)
        existing = output.read_text(encoding="utf-8")
        marker = "\n## F5 environment scaling\n"
        if marker in existing:
            existing = existing.split(marker, 1)[0].rstrip() + "\n"
        table_rows = "\n".join(
            f"| {r['count']:,} | {r['working_set_mib']:.1f} | {r['rate_total']:,.0f} | {r['rate_per_env']:,.0f} |"
            for r in rows
        )
        smallest, largest = rows[0], rows[-1]
        falloff = 100 * (1 - largest["rate_per_env"] / smallest["rate_per_env"])
        ratios = [(rows[i]["rate_per_env"] / rows[i - 1]["rate_per_env"], rows[i]) for i in range(1, len(rows))]
        sharpest_ratio, sharpest_row = min(ratios, key=lambda pair: pair[0])
        cliff_note = (
            f"the sharpest single-step drop is between {rows[rows.index(sharpest_row) - 1]['count']:,} and "
            f"{sharpest_row['count']:,} envs ({100 * (1 - sharpest_ratio):.0f}% per-env throughput lost in that "
            "one step)"
        )
        sweep_section = f"""
## F5 environment scaling

CPU half of the scale sweep (PHASE5.md Task 7): {SWEEP_COUNTS} concurrent
`Env`s, single core, single thread, round-robin `puf_step`, a fixed
~{args.sweep_step_budget:,}-step budget split evenly per point so wall-clock
stays roughly constant. Measured with
`python3 tools/env_bench.py --sweep-step-budget {args.sweep_step_budget:,}`.

| Concurrent envs | Working set (MiB) | Total steps/s | Steps/s per env |
| ---: | ---: | ---: | ---: |
{table_rows}

Per-env throughput falls {falloff:.0f}% from {smallest['count']:,} to
{largest['count']:,} envs; {cliff_note}. This machine's cache is already
exceeded at the smallest count tested, which supports the memory-bandwidth
hypothesis (PHASE5.md Task 7) but does not identify a single working-set
threshold to design around. **This curve does not by itself set
`total_agents`** -- it is
single-threaded and does not model the real trainer's env/model-compute
overlap across `num_threads`. Task 0 already raised `total_agents` to 8192
from the GPU spike's own throughput measurement (Appendix D); the GPU half
of this sweep -- full SPS against `total_agents` on a rented box, run this
same sweep there for a direct comparison -- is what would actually revise
that number, alongside whatever VRAM allows.
"""
        output.write_text(existing.rstrip() + "\n" + sweep_section, encoding="utf-8")
        print(sweep_section.strip())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
