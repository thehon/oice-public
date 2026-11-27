#!/usr/bin/env python3
"""F5 Task 2: the CPU evaluation harness. Builds and runs engine/tests/env_eval.c
against the bot ladder (engine/BOTS.md) and writes a traceable report.

A report that cannot be traced back to a commit is not a result: every report
records the policy's identity, the opponent's id and BOTS.md version, the seed
set, the episode count, and the engine build (PHASE5.md Task 2).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
INCLUDES = [
    "-Ithird_party/PufferLib/ocean/fice", "-Ithird_party/PufferLib/src",
    "-Ithird_party/PufferLib/raylib-5.5_linux_amd64/include",
]
LIBS = ["-Lthird_party/PufferLib/raylib-5.5_linux_amd64/lib", "-lraylib", "-lm", "-ldl", "-lpthread"]
RAYLIB = ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib"
SCHEMA = 1

# Task 7.0e. The same string as engine/Makefile ENV_EVAL_CFLAGS. Recorded
# on every ladder and panel cell as setup.cflags. Not -ffast-math.
ENV_EVAL_CFLAGS = (
    "-O3 -march=native -ffp-contract=fast -fassociative-math "
    "-fno-signed-zeros -fno-trapping-math -fno-math-errno"
)

# PHASE7.md Task 2: hp_diff is the *final round's* margin only (PHASE6.md
# D3); hp_diff_sum is the whole episode's, every round summed. The two
# disagree whenever a match isn't a rout in every round.
# Task 8.0 appends damage_taken and damage_dealt. Task 8.1 appends
# search_ms. A report written before either task simply lacks the key;
# compare.py and panel.py do not require it.
FIELDS = ("episode", "outcome", "perf", "hp_diff", "hp_diff_sum", "episode_length", "entropy_in_range",
          "attacks_into_block", "mean_distance", "fireballs_per_round", "time_cornered",
          "attacks_landed_per_round", "decision_policy_entropy", "decision_top_prob",
          "damage_taken", "damage_dealt", "search_ms")
OPTIONAL_FIELDS = ("damage_taken", "damage_dealt", "search_ms")


def usable_cpus() -> int:
    """CPUs this process may run on: affinity, capped by the cgroup quota.
    os.cpu_count() counts the host, and a container with 64 effective cores
    on a 256-thread host oversubscribes 4x with it."""
    count = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 4)
    for quota_path, period_path in (("/sys/fs/cgroup/cpu.max", None),
                                    ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us",
                                     "/sys/fs/cgroup/cpu/cpu.cfs_period_us")):
        try:
            if period_path is None:
                quota, period = Path(quota_path).read_text().split()
                if quota == "max":
                    return count
            else:
                quota, period = Path(quota_path).read_text(), Path(period_path).read_text()
            q, p = int(quota), int(period)
        except (OSError, ValueError):
            continue
        return count if q <= 0 or p <= 0 else min(count, max(1, q // p))
    return count


def compile_env_eval(output: Path) -> Path:
    """Build env_eval at `output`. The ladder passes its own directory;
    engine/build/ is only the smoke and match binaries."""
    subprocess.run(["bash", "tools/build_env.sh"], cwd=ROOT, check=True)
    # Task 8.10b2. The search object is the .so's flags. The plain policy
    # in this binary stays at ENV_EVAL_CFLAGS.
    subprocess.run(["make", "-C", "engine", "build/pic_fice_search_eval.o"], cwd=ROOT, check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    # F6 Task 1: fice_policy.c (--policy checkpoint) is compiled as an extra
    # source, not through libfice.a -- see engine/Makefile's POLICY_CFLAGS
    # comment for why -- so no -Werror/-Wshadow/-Wconversion here (those are
    # for engine/'s own sources, not the puffercpu.c it wraps).
    # -Iengine must come after INCLUDES: engine/fice.h and
    # third_party/PufferLib/ocean/fice/fice.h are different files with the
    # same name (the latter is the one env_eval.c's own "fice.h" must
    # resolve to for Env/Log; -Iengine only needs to be found for
    # "fice_policy.h", which has no name collision).
    command = ["cc", "-std=c11", *ENV_EVAL_CFLAGS.split(), "-D_POSIX_C_SOURCE=200809L",
               "-DFICE_SEARCH_DECL_ONLY", "-DFICE_WIRE_SEPARATE", "-Wall", "-Wextra"]
    # fice_wire.c is its own TU here. The trainer embeds it; this binary
    # must not, or the symbols collide. fice_policy.c calls
    # fice_abi_version(), which only fice_wire.c defines.
    command += INCLUDES + ["-Iengine", "engine/tests/env_eval.c", "engine/fice_policy.c",
                            "engine/fice_wire.c", "engine/build/pic_fice_search_eval.o"] + LIBS + ["-o", str(output)]
    subprocess.run(command, cwd=ROOT, check=True)
    return output


def build_env_eval() -> Path:
    return compile_env_eval(ROOT / "engine/build/env_eval")


def prebuilt_env_eval() -> Path:
    """18.4a. --no-build: the binary a driver built once before its cells. Never builds, so a driver's parallel cells cannot race."""
    binary = ROOT / "engine/build/env_eval"
    if not binary.is_file():
        raise SystemExit(f"eval: --no-build but {binary} does not exist; build it once first")
    return binary


def run_episodes(binary: Path, bot: int, episodes: int, seed: int, c1: str, c2: str,
                  policy: str, weights: str | None, rounds: int = 3, round_frames: int = 3600,
                  delay: int = 14, action_repeat: int = 4, seat: int = 0,
                  mirror_spawn: int = 0, policy_cadence: str = "frame",
                  trace: str | None = None, trace_episodes: int = 1,
                  search: str | None = None, search_threads: int | None = None,
                  honest: int | None = None, honest_proto: bool = False,
                  java_round_start: int | None = None,
                  bot_cadence: str | None = None) -> tuple[dict, list[dict]]:
    command = [str(binary), "--bot", str(bot), "--episodes", str(episodes), "--seed", str(seed),
               "--c1", c1, "--c2", c2, "--policy", policy, "--rounds", str(rounds),
               "--round-frames", str(round_frames), "--delay", str(delay),
               "--action-repeat", str(action_repeat), "--seat", str(seat),
               "--policy-cadence", policy_cadence]
    if mirror_spawn:
        command += ["--mirror-spawn", "1"]
    if weights is not None:
        command += ["--weights", weights]
    if trace is not None:
        command += ["--trace", trace, "--trace-episodes", str(trace_episodes)]
    if search is not None:
        command += ["--search", search]
    if search_threads is not None:
        command += ["--search-threads", str(search_threads)]
    if honest is not None:
        command += ["--honest", str(honest)]
    if honest_proto:
        command += ["--honest-proto"]
    # 18.2d. The fixed bot's cadence. A cc checkpoint seat takes its own from its sidecar; the bot's is this flag (absent is repeat).
    if bot_cadence is not None:
        command += ["--cadence-mode", bot_cadence]
    # Absent: env_eval's default, which is Java's round start. The seat
    # telemetry pin passes 0, the clock that digest was measured on.
    if java_round_start is not None:
        command += ["--java-round-start", str(java_round_start)]
    environment = os.environ | {"LD_LIBRARY_PATH": str(RAYLIB)}
    try:
        result = subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True, env=environment)
    except subprocess.CalledProcessError as exc:
        # The binary's own words, not the argv. A box ladder that dies on
        # its first cell reports through this line and nothing else.
        said = [line.strip() for line in (exc.stderr or exc.stdout or "").splitlines() if line.strip()]
        detail = said[-1][:300] if said else "no stderr"
        raise SystemExit(
            f"eval: {Path(binary).name} exited {exc.returncode} on bot {bot} seat {seat} "
            f"seed {seed}: {detail}") from None
    lines = result.stdout.splitlines()
    # F5 review M3: env_eval.c's actual setup, not a second, independent copy
    # of the same literals that could silently drift out of sync with a CLI
    # override here.
    if not lines or not lines[0].startswith("HEADER "):
        raise RuntimeError(f"env_eval's first line wasn't a HEADER: {lines[0] if lines else '<empty>'!r}")
    header_fields = lines[0].split()[1:]
    header = {
        "rounds": int(header_fields[0]), "round_frames": int(header_fields[1]),
        "delay": int(header_fields[2]), "action_repeat": int(header_fields[3]),
        "char_p1": header_fields[4], "char_p2": header_fields[5],
        "seat": int(header_fields[7]) if len(header_fields) > 7 else 0,
        # A header from before Task 44 has no cadence word. Those runs
        # stepped the policy once per decision.
        "policy_cadence": header_fields[8] if len(header_fields) > 8 else "decision",
    }
    # Task 8.1. "search off", or "K,N,H". A header from before the task
    # has no search word; that run did not search.
    if len(header_fields) > 10 and header_fields[9] == "search":
        if header_fields[10] == "off":
            header["search"] = "off"
        else:
            header["search"] = ",".join(header_fields[10:13])
            # Task 8.1b. Absent on a search-off line and on a header from
            # before threaded rollouts. compare.py does not read it.
            if len(header_fields) > 14 and header_fields[13] == "threads":
                header["search_threads"] = int(header_fields[14])
                # Task 8.9. Absent on an oracle line. compare.py treats it
                # as part of the search setting.
                if len(header_fields) > 16 and header_fields[15] == "honest":
                    header["search_honest"] = int(header_fields[16])
                    if len(header_fields) > 17 and header_fields[17] == "proto":
                        header["search_honest_proto"] = 1
    else:
        header["search"] = "off"
    records = []
    for line in lines[1:]:
        values = line.split()
        # 18.1c. A cc or live-control run prints one "cadence_mode seat0 .. seat1 .. use_live_control .." line after the header.
        if values and values[0] == "cadence_mode":
            continue
        if len(values) != len(FIELDS):
            raise RuntimeError(f"env_eval printed an unparseable line: {line!r}")
        record = dict(zip(FIELDS, values))
        record["episode"] = int(record["episode"])
        record["hp_diff"] = int(record["hp_diff"])
        record["hp_diff_sum"] = int(record["hp_diff_sum"])
        record["damage_taken"] = int(record["damage_taken"])
        record["damage_dealt"] = int(record["damage_dealt"])
        for key in FIELDS:
            if key not in ("episode", "hp_diff", "hp_diff_sum", "outcome",
                           "damage_taken", "damage_dealt"):
                record[key] = float(record[key])
        records.append(record)
    return header, records


def wilson_interval(p_hat: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion (D4): behaves near 0 and 1,
    where a ladder's bottom and top rungs live."""
    if n == 0:
        return 0.0, 1.0
    denom = 1.0 + z * z / n
    centre = p_hat + z * z / (2 * n)
    spread = z * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n))
    low, high = (centre - spread) / denom, (centre + spread) / denom
    return max(0.0, low), min(1.0, high)


def mean_interval(values: list[float], z: float = 1.96) -> tuple[float, float, float]:
    """Normal-approximation CI on the mean. Wilson is specific to a bounded
    proportion (win_rate); these metrics are not, so a mean +/- z*stderr is
    used instead (documented in eval/README.md)."""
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


_HOST: dict | None = None


def host_record() -> dict:
    """The machine that ran the cell. lscpu's model name, nproc, and the
    first line of `cc --version`. gate.py and compare.py do not read it."""
    global _HOST
    if _HOST is not None:
        return dict(_HOST)
    cpu = ""
    listed = subprocess.run(["lscpu"], capture_output=True, text=True)
    for line in (listed.stdout or "").splitlines():
        if line.lower().startswith("model name:"):
            cpu = line.split(":", 1)[1].strip()
            break
    compiled = subprocess.run(["cc", "--version"], capture_output=True, text=True)
    compiler_text = compiled.stdout or compiled.stderr or ""
    compiler = compiler_text.splitlines()[0].strip() if compiler_text.splitlines() else ""
    _HOST = {"cpu": cpu, "vcpu": os.cpu_count() or 0, "compiler": compiler}
    return dict(_HOST)


def describe_host(host: dict) -> str:
    cpu = str(host.get("cpu") or "").strip()
    compiler = str(host.get("compiler") or "").strip()
    return f"{cpu}, {host.get('vcpu')} vcpu, {compiler}"


def obs_spec_version() -> int:
    text = (ROOT / "engine/OBS_SPEC.md").read_text(encoding="utf-8")
    match = re.search(r"^version:\s*(\d+)", text, re.MULTILINE)
    if not match:
        raise RuntimeError("OBS_SPEC.md has no version: line")
    return int(match.group(1))


def checkpoint_obs_spec(weights: str | None) -> int | None:
    """The sidecar's obs_spec. A v2 checkpoint plays through the 210-float
    prefix and a v3 checkpoint through the 264-float prefix, so the engine's
    spec is not the policy's."""
    if not weights:
        return None
    try:
        side = json.loads(Path(weights).with_suffix(".json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    spec = side.get("obs_spec") if isinstance(side, dict) else None
    return spec if isinstance(spec, int) and not isinstance(spec, bool) else None


def abi_version() -> int:
    text = (ROOT / "engine/fice.h").read_text(encoding="utf-8")
    match = re.search(r"#define FICE_ABI_VERSION (\d+)", text)
    if not match:
        raise RuntimeError("engine/fice.h has no FICE_ABI_VERSION")
    return int(match.group(1))


def bots_md_version() -> int:
    text = (ROOT / "engine/BOTS.md").read_text(encoding="utf-8")
    match = re.search(r"^version:\s*(\d+)", text, re.MULTILINE)
    if not match:
        raise RuntimeError("BOTS.md has no version: line")
    return int(match.group(1))


def check_bot_ids(bots: list[int] | None) -> None:
    """--bots names rungs. An id past FiceBotId is a typo, not a ladder."""
    if not bots:
        return
    limit = num_bots()
    for bot in bots:
        if bot < 0 or bot >= limit:
            raise SystemExit(f"eval: --bots {bot} is not in 0..{limit - 1}")


def weights_name_problem(step: int | None, path: str | None) -> str | None:
    """--arm run@N --weights-local f: f's name is that checkpoint."""
    if step is None or not path:
        return None
    import panel as panel_tool
    expect = panel_tool.checkpoint_name(step)
    if Path(path).name != expect:
        return f"eval: --weights-local {path} is not {expect}"
    return None


# Reviewer 10.6: the ladder is the ten frozen rungs, ids 0-9 (BOTS.md). The
# tal-pressure family (ids 10-89) is valid to name with --bots but is never
# part of `--bots all` or a full ladder, which would otherwise grow from 20
# cells to 180 and stop matching every historical ladder and baseline.
LADDER_RUNGS = 10


def ladder_bots() -> range:
    if num_bots() < LADDER_RUNGS:
        raise RuntimeError(f"engine/fice.h has {num_bots()} bot ids, ladder needs {LADDER_RUNGS}")
    return range(LADDER_RUNGS)


def num_bots() -> int:
    """F6 Task 2 follow-up: `--bots all` used to hardcode range(6), silently
    dropping rungs 6/7 the moment they existed. FiceBotId's entries between
    FICE_BOT_IDLE and the terminating FICE_NUM_BOTS, counted from the enum
    text itself, so a rung added at the end (BOTS.md's own freezing rule)
    is picked up here with no second place to remember to update."""
    text = (ROOT / "engine/fice.h").read_text(encoding="utf-8")
    match = re.search(r"typedef enum \{(.*?)\}\s*FiceBotId;", text, re.DOTALL)
    if not match:
        raise RuntimeError("engine/fice.h has no FiceBotId enum")
    # Tokens only, not a comma-split: a comment inside the enum body (there
    # is one, marking where the frozen rungs end) can itself contain commas.
    entries = re.findall(r"\bFICE_BOT_\w+\b|\bFICE_NUM_BOTS\b", match.group(1))
    if not entries or entries[-1] != "FICE_NUM_BOTS":
        raise RuntimeError("FiceBotId's last entry is not FICE_NUM_BOTS")
    return len(entries) - 1


def build_report(policy: str, weights: str | None, seeds: list[int], bot: int, header: dict,
                  episodes: list[dict]) -> dict:
    n = len(episodes)
    # F5 review M2: log.perf averages score0 in {0, 0.5, 1}, so a mean of
    # 0.5 cannot distinguish "every episode drew" from "half won, half
    # lost" -- and a Wilson interval on that mean isn't valid anyway, since
    # Wilson is defined for k successes in n Bernoulli trials, not a mean of
    # a three-valued score. Report win/loss/draw as three actual Bernoulli
    # proportions (each gets its own valid Wilson interval, and they sum to
    # 1), plus the mean score with a normal-approximation interval for
    # anyone who still wants the single number.
    wins = sum(1 for e in episodes if e["outcome"] == "W")
    losses = sum(1 for e in episodes if e["outcome"] == "L")
    draws = sum(1 for e in episodes if e["outcome"] == "D")
    assert wins + losses + draws == n, "env_eval's outcome column disagrees with its own count"
    results = {}
    for label, count in (("win_rate", wins), ("loss_rate", losses), ("draw_rate", draws)):
        p_hat = count / n if n else 0.0
        low, high = wilson_interval(p_hat, n)
        results[label] = stat_block(p_hat, low, high, n, "value")
    mean, low, high = mean_interval([e["perf"] for e in episodes])
    results["mean_score"] = stat_block(mean, low, high, n)
    for key in ("hp_diff_sum", "hp_diff", "episode_length", "entropy_in_range", "attacks_into_block",
                "mean_distance", "fireballs_per_round", "time_cornered", "attacks_landed_per_round",
                "decision_policy_entropy", "decision_top_prob",
                "damage_taken", "damage_dealt", "search_ms"):
        # Tasks 8.0 and 8.1. Optional: records from a harness that does not
        # print them (the panel self-test's fakes) leave the block out.
        if key in OPTIONAL_FIELDS and any(key not in e for e in episodes):
            continue
        mean, low, high = mean_interval([float(e[key]) for e in episodes])
        # PHASE7.md Task 2: hp_differential is now the per-episode sum (every
        # round), not the final round alone -- a game with rounds > 1 must not
        # have rounds 1..rounds-1 silently drop out of the headline margin,
        # the same argument M2 already made for score0. hp_differential_final
        # keeps the old (final-round-only) number so existing tables that
        # quote it stay readable.
        name = {"hp_diff_sum": "hp_differential", "hp_diff": "hp_differential_final"}.get(key, key)
        results[name] = stat_block(mean, low, high, n)
    return {
        "schema": SCHEMA,
        "harness": "env_eval",  # F7 Task 18: which driver produced the report
        "source": "ladder",  # F5 review S7: schema 1 covers two report shapes
        "policy": {"kind": "checkpoint" if weights else policy, "weights": weights,
                   "seeds": seeds, "commit": git_head(), "obs_spec": obs_spec_version(),
                   "abi": abi_version()},
        "opponent": {"bot": bot, "bots_md": bots_md_version(), "char": header["char_p2"]},
        "setup": {"episodes": n, "seeds": seeds, **header, "host": host_record()},
        "results": results,
    }


def write_report(report: dict, label: str) -> Path:
    out_dir = ROOT / "eval/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = out_dir / f"{stamp}-{label}"
    base.with_suffix(".json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = [f"# {label}", "", f"Commit: `{report['policy']['commit']}`", "",
              f"Policy: `{report['policy']['kind']}` vs bot {report['opponent']['bot']} "
              f"({report['setup']['char_p1']} vs {report['setup']['char_p2']})", ""]
    lines.append(f"episodes={report['setup']['episodes']} seeds={report['setup']['seeds']}")
    lines.append("")
    lines.append("| metric | value | low | high |")
    lines.append("| --- | ---: | ---: | ---: |")
    for key, block in report["results"].items():
        value = block.get("value", block.get("mean"))
        lines.append(f"| {key} | {value:.4f} | {block['low']:.4f} | {block['high']:.4f} |")
    base.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return base.with_suffix(".json")


def check_mirror(binary: Path, episodes: int = 600, seed: int = 1, c1: str = "ZEN", c2: str = "ZEN",
                  rounds: int = 3, round_frames: int = 3600, delay: int = 14, action_repeat: int = 4) -> None:
    """F5 review M1: rung 1 (FICE_BOT_RANDOM) in a mirror matchup is a free,
    exact self-test -- a uniform-random policy against the same distribution
    playing the other seat must score 0.5. Any harness bug that biases one
    seat over the other (e.g. resampling the policy every frame instead of
    once per action_repeat decision, which decimates the shared LCG) shows
    up here first, before it reaches a bot rung whose true value isn't
    known in advance.

    rounds/round_frames/delay/action_repeat default to run_episodes' own
    defaults but must be threaded from the actual invocation under test
    (prfeedback.md S7): this self-test is supposed to catch a seat bias in
    *this* setup, not always re-verify the defaults while `--rounds 1
    --delay 0` runs unchecked."""
    _, games = run_episodes(binary, 1, episodes, seed, c1, c2, "random", None,
                             rounds, round_frames, delay, action_repeat)
    n = len(games)
    # Seat-symmetry (verified separately: mirror bot-vs-bot matches score
    # exactly 0.5) makes E[score0] = 0.5 the invariant here, not P(win) =
    # 0.5 -- score0 is a three-valued {0, 0.5, 1} mean, not a Bernoulli
    # proportion, so this uses the same normal-approximation interval M2
    # uses for mean_score, not a Wilson interval.
    p_hat, low, high = mean_interval([g["perf"] for g in games])
    if not (low <= 0.5 <= high):
        raise SystemExit(
            f"MIRROR SELF-TEST FAILED: rung 1 (RANDOM mirror) scored {p_hat:.4f} "
            f"[{low:.4f}, {high:.4f}] over {n} episodes -- 0.5 is not inside that "
            "interval, which means something in the harness is biasing a seat.")
    print(f"MIRROR SELF-TEST ok: {p_hat:.4f} [{low:.4f}, {high:.4f}] over {n} episodes")


def check_seat_symmetry(binary: Path, bot: int = 6, episodes: int = 600, seed: int = 1,
                         c1: str = "ZEN", c2: str = "ZEN") -> None:
    """PHASE7.md Task 0 asks for "win rates summing to 1.0" between --seat 0
    and --seat 1, reasoning from env_eval.c's raw score0 (always "does game
    index 0 win"): swap which index the policy occupies without correcting
    the sign, and a fixed matchup's raw win rate necessarily complements
    itself. But PHASE7.md Task 0 also requires "the reported metrics are
    the policy's, whichever seat it is in" -- and once that correction is
    actually applied (run_episodes' outcome/hp_diff/perf all read from the
    policy's own index, not raw index 0 -- see env_eval.c's header comment),
    the two numbers are the *same* quantity measured twice, not
    complements: random's win rate against a fixed bot does not care which
    side of the stage it started on. Measured: bot 6 gave 0.994
    [0.982, 0.998] at seat 0 (bit-identical to engine/BOTS.md's committed
    table) and 0.992 [0.980, 0.997] at seat 1 -- overlapping intervals, not
    complementary ones. Corrected here and in PHASE7.md itself; this is the
    actual self-test that proves --seat swaps the physical index without
    silently reporting the opponent's numbers as the policy's own (the
    literal failure mode this task exists to catch), using the same
    overlapping-intervals pattern tools/eval_match.py's `agreement.overlap`
    already established for the same kind of seat-order check."""
    _, seat0 = run_episodes(binary, bot, episodes, seed, c1, c2, "random", None, seat=0)
    _, seat1 = run_episodes(binary, bot, episodes, seed, c1, c2, "random", None, seat=1)
    w0 = sum(1 for g in seat0 if g["outcome"] == "W") / len(seat0)
    w1 = sum(1 for g in seat1 if g["outcome"] == "W") / len(seat1)
    low0, high0 = wilson_interval(w0, len(seat0))
    low1, high1 = wilson_interval(w1, len(seat1))
    if not (low0 <= high1 and low1 <= high0):
        raise SystemExit(
            f"SEAT SYMMETRY SELF-TEST FAILED: the policy's win rate against bot {bot} was {w0:.4f} "
            f"[{low0:.4f}, {high0:.4f}] at seat 0 and {w1:.4f} [{low1:.4f}, {high1:.4f}] at "
            f"seat 1 over {len(seat0)}/{len(seat1)} episodes -- non-overlapping intervals, which "
            "means --seat is either not swapping the index or not correcting the reported metrics "
            "for it (one report is describing the opponent, not the policy).")
    print(f"SEAT SYMMETRY SELF-TEST ok: {w0:.4f} [{low0:.4f}, {high0:.4f}] (seat 0) overlaps "
          f"{w1:.4f} [{low1:.4f}, {high1:.4f}] (seat 1)")


# F7 Task 20, re-measured after Task 1.2. sha256 of
# "bot:seat episode outcome perf hp_diff hp_diff_sum" for random vs rungs
# 0-9, both seats, 20 episodes, seed 1, rounds=3. Task 20 captured this
# before the counters followed policy_seat and required W and M to stay
# byte-identical. Task 1.1 cleared every neutral macro slot (pin
# c7d96ac7…). Task 1.2 restarts the controller at each round, which changes
# three-round outcomes again, so the digest was re-measured. Later tasks
# must not move it without measuring again. attacks_landed at seat 1 is
# not in the digest. Task 8.10d's default clock is Java's round start;
# this pin is the previous clock, so the check passes --java-round-start 0.
WM_UNCHANGED = "ac051d9d3f7f707d1965b811d9dd79750299aca8217783db33a55ed083175a4b"


def check_seat_telemetry(binary: Path) -> None:
    """PHASE7.md Task 20. At --seat 1, attacks_landed_per_round against rung
    3 (BLOCK, which never attacks) is the policy's own count: non-zero, and
    the policy still wins every episode. W and M for every rung and seat
    match the digest re-measured after the Task 1.2 round-boundary reset."""
    lines = []
    landed = wins = None
    # The pin is the frozen rungs 0-9; tal-pressure ids 10-89 are a separate
    # family and do not rewrite an old W/M digest.
    for bot in ladder_bots():
        for seat in (0, 1):
            _, games = run_episodes(binary, bot, 20, 1, "ZEN", "ZEN", "random", None, seat=seat,
                                     java_round_start=0)
            for i, game in enumerate(games):
                lines.append(f"{bot}:{seat} {i} {game['outcome']} {game['perf']:.6f} "
                             f"{game['hp_diff']} {game['hp_diff_sum']}")
            if bot == 3 and seat == 1:
                landed = sum(game["attacks_landed_per_round"] for game in games) / len(games)
                wins = sum(game["outcome"] == "W" for game in games)
    digest = hashlib.sha256(("\n".join(lines) + "\n").encode()).hexdigest()
    if digest != WM_UNCHANGED:
        raise SystemExit(f"SEAT TELEMETRY SELF-TEST FAILED: W/M digest {digest} != {WM_UNCHANGED} "
                         "(this pins the ladder's W/M digits re-measured after Task 1.2; "
                         "no task may move them without re-measuring the baseline)")
    if wins != 20 or landed is None or landed < 1.0:
        raise SystemExit(f"SEAT TELEMETRY SELF-TEST FAILED: rung 3 seat 1 won {wins}/20 with "
                         f"attacks_landed_per_round {landed} -- a policy that wins every episode "
                         "against BLOCK has to be landing hits")
    print(f"SEAT TELEMETRY SELF-TEST ok: W/M unchanged, rung 3 seat 1 landed {landed:.2f} "
          f"while winning {wins}/20")


def check_bots_all(binary: Path) -> None:
    """PHASE7.md Task 1: `--bots all` silently stopped at rung 5 until
    `ac5d714` replaced a hardcoded `range(6)` with `range(num_bots())`.
    num_bots() itself is a regex count of engine/fice.h's FiceBotId enum --
    a regression test needs to confirm that count actually matches what the
    compiled binary accepts, not just that the Python source changed.
    Both directions: the last id num_bots() implies is legal, and one past
    it is refused (env_eval.c's own bot_policy >= FICE_NUM_BOTS check)."""
    n = num_bots()
    environment = os.environ | {"LD_LIBRARY_PATH": str(RAYLIB)}
    ok = subprocess.run([str(binary), "--bot", str(n - 1), "--episodes", "1", "--seed", "1",
                         "--policy", "random"], cwd=ROOT, capture_output=True, text=True, env=environment)
    if ok.returncode != 0:
        raise SystemExit(f"BOTS ALL SELF-TEST FAILED: num_bots()={n} but --bot {n - 1} "
                          f"(its own last id) was refused:\n{ok.stderr}")
    bad = subprocess.run([str(binary), "--bot", str(n), "--episodes", "1", "--seed", "1",
                          "--policy", "random"], cwd=ROOT, capture_output=True, text=True, env=environment)
    if bad.returncode == 0:
        raise SystemExit(f"BOTS ALL SELF-TEST FAILED: num_bots()={n} but --bot {n} "
                          "(one past its last id) was accepted -- num_bots() undercounts.")
    print(f"BOTS ALL SELF-TEST ok: num_bots()={n}, --bot {n - 1} legal, --bot {n} refused")


# The ladder that produced a number is the engine and this file. A dirty
# markdown file is not that, which is why sweeps and *.md are excluded,
# the same pathspec vast.py uses before it will rent. Nor is a frozen
# proposal (the sweep drops one under eval/research/ on the box before
# it collects; the second step-4 arm's ladder refused on exactly that,
# 2026-09-30) or the ladder's own cells, under eval/runs/<id>/ladder/ on a
# box and under eval/reports/ here: an adopted arm's cells, not yet
# committed, refused the next arm's adopt (2026-09-30, 08:40).
LADDER_DIFF = (".", ":!sweeps", ":!*.md", ":!eval/research", ":!eval/runs/*/ladder/*", ":!eval/reports/*")
ARM_EPISODES = 500
ARM_SEEDS = (1, 2, 3)
ARM_ROUNDS = 3
ARM_ROUND_FRAMES = 3600
ARM_DELAY = 14
ARM_ACTION_REPEAT = 4


def refuse_dirty(porcelain: str) -> None:
    if porcelain.strip():
        raise SystemExit(f"eval: refusing a dirty tree:\n{porcelain.strip()}")


def measured_tree_porcelain(root: Path | None = None) -> str:
    # --untracked-files=all: git otherwise collapses an untracked directory
    # to one entry, and the pathspec exclusions never see the files in it.
    proc = subprocess.run(
        ["git", "status", "--porcelain", "--untracked-files=all", "--", *LADDER_DIFF],
        cwd=root or ROOT, capture_output=True, text=True, check=True)
    return proc.stdout


def cell_name(bot: int, seat: int) -> str:
    return f"bot{bot}-seat{seat}.json"


def refuse_other_cadence(out_dir: Path, policy_cadence: str, *, out_root_set: bool) -> None:
    """The default directory is one cadence. Writing the other cadence
    over it leaves a directory gate.py refuses. --out-root is a separate
    directory and is how both are kept."""
    if out_root_set or not out_dir.is_dir():
        return
    seen: dict[str, int] = {}
    for path in sorted(out_dir.glob("bot*-seat*.json")):
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        cadence = (report.get("setup") or {}).get("policy_cadence") or "decision"
        seen[cadence] = seen.get(cadence, 0) + 1
    other = {cadence: count for cadence, count in seen.items() if cadence != policy_cadence}
    if not other:
        return
    named = ", ".join(
        f"policy_cadence={cadence} ({count} cells)" for cadence, count in sorted(other.items()))
    raise SystemExit(
        f"eval: {out_dir} holds {named}; refusing to write policy_cadence={policy_cadence} there. "
        "Pass --out-root to write a separate directory.")


def cell_is_current(path: Path, checkpoint_sha: str, cadence: str = "decision",
                    sidecar_sha: str | None = None) -> bool:
    """A cell already written for this checkpoint at this cadence is not
    run again. A missing policy_cadence is decision: that is what every
    report before Task 44 was. The other cadence is a different measurement."""
    if not path.is_file():
        return False
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return False
    policy = report.get("policy") or {}
    if policy.get("checkpoint_sha256") != checkpoint_sha:
        return False
    if sidecar_sha is not None and policy.get("sidecar_sha256") != sidecar_sha:
        return False
    recorded = (report.get("setup") or {}).get("policy_cadence") or "decision"
    return recorded == cadence


def verify_sums(dest: Path, run_id: str) -> None:
    proc = subprocess.run(
        ["sha256sum", "-c", f"eval/runs/{run_id}/SHA256SUMS"],
        cwd=dest, capture_output=True, text=True)
    if proc.returncode != 0:
        detail = (proc.stdout or proc.stderr or "").strip()
        raise SystemExit(f"eval: sha256sum -c failed for {run_id}:\n{detail}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_seed(payload: dict) -> tuple[int, dict, list[dict]]:
    """One (bot, seat, seed): a third of a cell. The ladder's unit of
    parallel work, so the slow rungs do not leave a box's cores idle at
    the tail. The parent assembles the cell in seed order."""
    seeds = payload["seeds"]
    per_seed = max(1, payload["episodes"] // len(seeds))
    header, recs = run_episodes(
        Path(payload["binary"]), payload["bot"], per_seed, payload["seed"], "ZEN", "ZEN",
        "checkpoint", payload["weights"], ARM_ROUNDS, ARM_ROUND_FRAMES,
        ARM_DELAY, ARM_ACTION_REPEAT, payload["seat"],
        policy_cadence=payload["policy_cadence"])
    return payload["seed"], header, recs


def _finish_cell(payload: dict, parts: list[tuple[int, dict, list[dict]]]) -> dict:
    """The cell from its seed parts, in the seeds' own order, so the
    report is byte-identical to one measured seed after seed."""
    seeds = payload["seeds"]
    by_seed = {seed: (header, recs) for seed, header, recs in parts}
    missing = [seed for seed in seeds if seed not in by_seed]
    if missing:
        raise RuntimeError(f"cell bot {payload['bot']} seat {payload['seat']} lacks seeds {missing}")
    episodes: list[dict] = []
    header = None
    for seed in seeds:
        header, recs = by_seed[seed]
        episodes += recs
    report = build_report(
        "checkpoint", payload["weights_record"], seeds, payload["bot"], header, episodes)
    report["policy"]["branch"] = payload["branch"]
    report["policy"]["commit"] = payload["commit"]
    report["policy"]["checkpoint"] = payload["checkpoint"]
    report["policy"]["checkpoint_sha256"] = payload["checkpoint_sha256"]
    report["policy"]["weights"] = payload["weights_record"]
    spec = checkpoint_obs_spec(payload.get("weights"))
    if spec is not None:
        report["policy"]["obs_spec"] = spec
    # The binary's sha sits beside the commit. cell_is_current does not
    # read it; a later cell can be resumed across a rebuild.
    report["setup"]["binary_sha256"] = payload["binary_sha256"]
    report["setup"]["cflags"] = ENV_EVAL_CFLAGS
    report["setup"]["host"] = host_record()
    if payload.get("sidecar_sha256"):
        report["policy"]["sidecar_sha256"] = payload["sidecar_sha256"]
        report["setup"]["sidecar_sha256_committed"] = payload.get("sidecar_sha256_committed")
        report["setup"]["candidate_sampling"] = payload.get("candidate_sampling")
        report["setup"]["candidate_temperature"] = payload.get("candidate_temperature")
    return report


def _run_cell(payload: dict) -> dict:
    """One (bot, seat), seed after seed. The inline path and the
    self-tests use this; the pool runs _run_seed."""
    parts = [_run_seed(dict(payload, seed=seed)) for seed in payload["seeds"]]
    return _finish_cell(payload, parts)


def _write_cell(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".json.partial")
    partial.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    partial.replace(path)


def _resolve_out_dir(run_id: str, out_dir: Path | None, out_root: Path | None,
                     report_name: str | None = None) -> tuple[Path, bool]:
    """The default directory is eval/reports/f7/<id>/. --out-root is the
    parent of that directory. --out-dir is the directory itself, which is
    how the box writes eval/runs/<id>/ladder/."""
    explicit = out_dir is not None or out_root is not None
    if out_dir is None:
        parent = Path(out_root) if out_root else (ROOT / "eval/reports/f7")
        if not parent.is_absolute():
            parent = ROOT / parent
        out_dir = parent / (report_name or run_id)
    else:
        out_dir = Path(out_dir)
        if not out_dir.is_absolute():
            out_dir = ROOT / out_dir
    return out_dir, explicit


def adopt_cells(tree: Path, run_id: str, out_dir: Path, digest: str, cadence: str,
                pending: list[tuple[int, int, Path]],
                ladder_subdir: str | None = None) -> list[tuple[int, int, Path]]:
    """Copy ladder cells that name this checkpoint and cadence. A cell
    that fails either check is left in the returned list, to be run here,
    and the line names the check. Sums were already verified."""
    ladder = tree / "eval/runs" / run_id / "ladder"
    if ladder_subdir:
        ladder = ladder / ladder_subdir
    if not ladder.is_dir():
        return pending
    still: list[tuple[int, int, Path]] = []
    copied = 0
    hosts: list[str] = []
    for bot, seat, path in pending:
        src = ladder / cell_name(bot, seat)
        if not src.is_file():
            still.append((bot, seat, path))
            continue
        try:
            report = json.loads(src.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            print(f"eval: {cell_name(bot, seat)} not adopted: unreadable; to run")
            still.append((bot, seat, path))
            continue
        failed: list[str] = []
        if report.get("policy", {}).get("checkpoint_sha256") != digest:
            failed.append("checkpoint_sha256")
        recorded = (report.get("setup") or {}).get("policy_cadence") or "decision"
        if recorded != cadence:
            failed.append("policy_cadence")
        if failed:
            print(
                f"eval: {cell_name(bot, seat)} not adopted: "
                f"{', '.join(failed)} failed; to run")
            still.append((bot, seat, path))
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(src.read_bytes())
        copied += 1
        phrase = describe_host((report.get("setup") or {}).get("host") or {})
        if phrase not in hosts:
            hosts.append(phrase)
    if copied:
        shown = " | ".join(hosts) if hosts else "unknown"
        print(f"adopted {copied} cells from run/{run_id} (host: {shown})")
    return still


def adopt_match(tree: Path, run_id: str, out_dir: Path) -> None:
    """The match report rides home with the cells, beside them. The run
    branch is where --match-followup put it. A branch without one still
    adopts the ladder, and says so."""
    src = tree / "eval/runs" / run_id / "match.json"
    if not src.is_file():
        print(f"no match on run/{run_id}")
        return
    dest = out_dir / "match.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(src.read_bytes())
    print(f"adopted match.json from run/{run_id} beside the cells at {dest}")


def origin_run_commit(run_id: str, git_root: Path | None = None) -> str:
    """The run branch's commit. --weights-local records this, not the
    machine's HEAD: a cell whose commit is not the run's is the mix
    Task 46 exists to keep out of the report."""
    root = git_root or ROOT
    proc = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"origin/run/{run_id}^{{commit}}"],
        cwd=root, capture_output=True, text=True)
    sha = proc.stdout.strip()
    if proc.returncode != 0 or len(sha) != 40:
        raise SystemExit(
            f"eval: origin/run/{run_id} does not exist; "
            "refusing to record HEAD for --weights-local")
    return sha


def origin_run_checkpoint_sha(run_id: str, name: str, git_root: Path | None = None) -> str:
    """The digest origin/run/<id>'s SHA256SUMS records for this checkpoint.
    --weights-local is a copy. The copy is checked against the run's own
    record before anything is built, so a wrong file is refused in seconds
    and not laddered for an hour and refused at adopt time."""
    root = git_root or ROOT
    rel = f"eval/runs/{run_id}/checkpoints/{name}"
    proc = subprocess.run(
        ["git", "show", f"origin/run/{run_id}:eval/runs/{run_id}/SHA256SUMS"],
        cwd=root, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(
            f"eval: origin/run/{run_id} has no eval/runs/{run_id}/SHA256SUMS; "
            "refusing --weights-local")
    for line in proc.stdout.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[1].strip().lstrip("*") == rel:
            return parts[0].strip().lower()
    raise SystemExit(
        f"eval: {rel} is not in origin/run/{run_id}'s SHA256SUMS; refusing --weights-local")


def _open_run_tree(run_id: str) -> Path:
    fetched = subprocess.run(
        ["git", "fetch", "origin", f"run/{run_id}"], cwd=ROOT, capture_output=True, text=True)
    if fetched.returncode != 0:
        detail = (fetched.stderr or fetched.stdout or "").strip()
        raise SystemExit(f"eval: git fetch origin/run/{run_id} failed: {detail}")
    dest = Path(f"/tmp/oice-ladder-{run_id}")
    if dest.exists():
        subprocess.run(["git", "worktree", "remove", "--force", str(dest)], cwd=ROOT)
    added = subprocess.run(
        ["git", "worktree", "add", "--detach", str(dest), f"origin/run/{run_id}"],
        cwd=ROOT, capture_output=True, text=True)
    if added.returncode != 0:
        detail = (added.stderr or added.stdout or "").strip()
        raise SystemExit(f"eval: worktree for origin/run/{run_id} failed: {detail}")
    return dest


def _close_run_tree(dest: Path) -> None:
    subprocess.run(["git", "worktree", "remove", "--force", str(dest)], cwd=ROOT)


def _run_pending(run_id: str, pending: list[tuple[int, int, Path]], payload_base: dict,
                 binary: Path, jobs: int, inline: bool) -> None:
    payload_base = dict(payload_base, binary=str(binary), binary_sha256=sha256_file(binary))
    if (ROOT / "engine/build") in Path(binary).resolve().parents:
        raise SystemExit(f"eval: ladder binary {binary} is under engine/build/")
    if inline:
        for bot, seat, path in pending:
            _write_cell(path, _run_cell(dict(payload_base, bot=bot, seat=seat)))
            print(f"EVAL {run_id} bot {bot} seat {seat}: wrote {path}")
        return
    # One job per (cell, seed): sixty on a full ladder, so a 36-core box
    # is two waves of twenty minutes and the slow rungs do not hold the
    # tail. A cell is written when its last seed lands, in seed order.
    seeds = list(payload_base["seeds"])
    workers = min(jobs, len(pending) * len(seeds))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {}
        parts: dict[tuple[int, int], list] = {}
        for bot, seat, path in pending:
            parts[(bot, seat)] = []
            for seed in seeds:
                payload = dict(payload_base, bot=bot, seat=seat, seed=seed)
                futures[pool.submit(_run_seed, payload)] = (bot, seat, path)
        for future in as_completed(futures):
            bot, seat, path = futures[future]
            parts[(bot, seat)].append(future.result())
            if len(parts[(bot, seat)]) < len(seeds):
                continue
            payload = dict(payload_base, bot=bot, seat=seat)
            _write_cell(path, _finish_cell(payload, parts.pop((bot, seat))))
            try:
                shown = path.relative_to(ROOT)
            except ValueError:
                shown = path
            print(f"EVAL {run_id} bot {bot} seat {seat}: wrote {shown}")


def ladder_arm(run_id: str, jobs: int = 0, out_dir: Path | None = None,
               episodes: int = ARM_EPISODES, bots: range | None = None,
               seats: tuple[int, ...] = (0, 1), policy_cadence: str = "frame",
               out_root: Path | None = None, weights_local: Path | None = None,
               tree: Path | None = None, inline: bool = False,
               _check_dirty: bool = True, _as_default_dir: bool = False,
               _git_root: Path | None = None,
               report_name: str | None = None,
               ladder_subdir: str | None = None,
               checkpoint_step: int | None = None,
               candidate_sampling: str | None = None,
               candidate_temperature: float | None = None,
               sidecar_sha256: str | None = None,
               sidecar_committed: str | None = None) -> Path:
    """Fetch origin/run/<id>, check its sums, and ladder the latest
    checkpoint at the baseline's own settings. The default directory is
    eval/reports/f7/<id>/. --out-root is the parent of that directory.
    --weights-local ladders a checkpoint already on disk and does not
    fetch. The binary is the run's own file, never engine/build/env_eval."""
    if policy_cadence not in ("decision", "frame"):
        raise SystemExit(f"eval: --policy-cadence must be decision or frame, not {policy_cadence}")
    if _check_dirty:
        refuse_dirty(measured_tree_porcelain())
    if jobs <= 0:
        jobs = usable_cpus()
    out_dir, explicit = _resolve_out_dir(run_id, out_dir, out_root, report_name)
    # Before any copy. Adopting the other cadence into the default
    # directory is the same refusal as writing it.
    if _as_default_dir:
        explicit = False
    refuse_other_cadence(out_dir, policy_cadence, out_root_set=explicit)
    out_dir.mkdir(parents=True, exist_ok=True)
    bot_ids = ladder_bots() if bots is None else bots

    def pending_for(digest: str, sidecar: str | None = None) -> list[tuple[int, int, Path]]:
        pending = []
        for bot in bot_ids:
            for seat in seats:
                path = out_dir / cell_name(bot, seat)
                if cell_is_current(path, digest, policy_cadence, sidecar):
                    print(f"EVAL {run_id} bot {bot} seat {seat}: already measured, skipped")
                    continue
                pending.append((bot, seat, path))
        return pending

    if weights_local is not None:
        weights = Path(weights_local)
        if not weights.is_file():
            raise SystemExit(f"eval: --weights-local {weights} is not a file")
        digest = sha256_file(weights)
        # The file on disk may be a copy. The cell names the checkpoint
        # the way the run branch does, and the commit is that branch's.
        run_sha = origin_run_commit(run_id, _git_root)
        recorded = f"eval/runs/{run_id}/checkpoints/{weights.name}"
        expected = origin_run_checkpoint_sha(run_id, weights.name, _git_root)
        if expected != digest:
            raise SystemExit(
                f"eval: --weights-local {weights} is sha256 {digest}, but origin/run/{run_id} "
                f"records {expected} for {recorded}; refusing to ladder a different file")
        label_side = sidecar_sha256
        if ladder_subdir and label_side is None:
            side = weights.with_suffix(".json")
            if side.is_file():
                label_side = sha256_file(side)
                if sidecar_committed is None:
                    sidecar_committed = label_side
        pending = pending_for(digest, label_side if ladder_subdir else None)
        if not pending:
            print(f"EVAL {run_id}: {len(list(bot_ids)) * len(seats)} cells already measured")
            return out_dir
        owned = Path(tempfile.mkdtemp(prefix=f"oice-ladder-{run_id}-"))
        try:
            binary = compile_env_eval(owned / "env_eval")
            payload = {
                "weights": str(weights),
                "weights_record": recorded,
                "episodes": episodes,
                "seeds": list(ARM_SEEDS),
                "branch": f"origin/run/{run_id}",
                "commit": run_sha,
                "checkpoint": weights.name,
                "checkpoint_sha256": digest,
                "policy_cadence": policy_cadence,
            }
            if ladder_subdir and label_side:
                payload["sidecar_sha256"] = label_side
                payload["sidecar_sha256_committed"] = sidecar_committed
                payload["candidate_sampling"] = candidate_sampling or "sample"
                payload["candidate_temperature"] = (
                    1.0 if candidate_temperature is None else candidate_temperature)
            _run_pending(run_id, pending, payload, binary, jobs, inline)
        finally:
            shutil.rmtree(owned, ignore_errors=True)
        return out_dir

    dest = tree if tree is not None else _open_run_tree(run_id)
    try:
        verify_sums(dest, run_id)
        bins = sorted(p for p in (dest / "eval/runs" / run_id / "checkpoints").glob("*.bin") if not p.name.endswith(".train.bin"))
        import panel as panel_tool
        live = [
            path for path in bins
            if path.name in panel_tool.live_checkpoint_names([item.name for item in bins])]
        if not live:
            raise SystemExit(f"eval: {run_id} has no checkpoint")
        if checkpoint_step is None:
            weights = panel_tool.default_live_checkpoint(bins)
        else:
            name = panel_tool.checkpoint_name(checkpoint_step)
            matches = [path for path in bins if path.name == name]
            if not matches:
                raise SystemExit(f"eval: {run_id} has no checkpoint at step {checkpoint_step}")
            weights = matches[-1]
        digest = sha256_file(weights)
        label_side = sidecar_sha256
        label_committed = sidecar_committed
        if ladder_subdir and label_side is None:
            side = weights.with_suffix(".json")
            if side.is_file():
                label_committed = sha256_file(side)
                label_side = label_committed
        if tree is None:
            run_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=dest, capture_output=True, text=True, check=True
            ).stdout.strip()
            if not run_sha or run_sha.endswith("-dirty"):
                raise SystemExit(f"eval: {run_id} commit is {run_sha!r}")
        else:
            run_sha = "fabricated"
        pending = pending_for(digest, label_side if ladder_subdir else None)
        if not pending:
            print(f"EVAL {run_id}: {len(list(bot_ids)) * len(seats)} cells already measured")
            adopt_match(dest, run_id, out_dir)
            return out_dir
        pending = adopt_cells(
            dest, run_id, out_dir, digest, policy_cadence, pending, ladder_subdir)
        adopt_match(dest, run_id, out_dir)
        if not pending:
            return out_dir
        # The fetched worktree is /tmp/oice-ladder-<id>, and the binary
        # lives in it. A fabricated tree is not removed afterwards, so
        # its binary goes in a directory this call deletes.
        owned_binary = None
        run_weights = weights
        if ladder_subdir and (candidate_sampling is not None or candidate_temperature is not None):
            import panel as panel_tool
            owned_binary = Path(tempfile.mkdtemp(prefix=f"oice-label-{run_id}-"))
            run_weights = owned_binary / weights.name
            shutil.copy2(weights, run_weights)
            side = weights.with_suffix(".json")
            if side.is_file():
                shutil.copy2(side, run_weights.with_suffix(".json"))
                panel_tool.apply_candidate_sidecar(run_weights.with_suffix(".json"), panel_tool.Candidate(
                    report_name or run_id, run_id, checkpoint_step,
                    candidate_sampling, candidate_temperature))
                label_side = sha256_file(run_weights.with_suffix(".json"))
        if tree is None:
            binary = compile_env_eval(dest / "env_eval")
        else:
            if owned_binary is None:
                owned_binary = Path(tempfile.mkdtemp(prefix=f"oice-ladder-{run_id}-"))
            binary = compile_env_eval(owned_binary / "env_eval")
        try:
            payload = {
                "weights": str(run_weights),
                "weights_record": f"eval/runs/{run_id}/checkpoints/{weights.name}",
                "episodes": episodes,
                "seeds": list(ARM_SEEDS),
                "branch": f"origin/run/{run_id}",
                "commit": run_sha,
                "checkpoint": weights.name,
                "checkpoint_sha256": digest,
                "policy_cadence": policy_cadence,
            }
            if ladder_subdir and label_side:
                payload["sidecar_sha256"] = label_side
                payload["sidecar_sha256_committed"] = label_committed
                payload["candidate_sampling"] = candidate_sampling or "sample"
                payload["candidate_temperature"] = (
                    1.0 if candidate_temperature is None else candidate_temperature)
            _run_pending(run_id, pending, payload, binary, jobs, inline)
        finally:
            if owned_binary is not None:
                shutil.rmtree(owned_binary, ignore_errors=True)
        return out_dir
    finally:
        if tree is None:
            _close_run_tree(dest)


def ladder_self_test() -> None:
    """Resume skips the same checkpoint. A bad SHA256SUMS is a refusal.
    A dirty measured tree is a refusal. None of this runs the engine."""
    try:
        refuse_dirty(" M engine/fice.h\n")
    except SystemExit as exc:
        if "engine/fice.h" not in str(exc):
            raise SystemExit(f"eval self-test: dirty refusal was {exc}")
    else:
        raise SystemExit("eval self-test: a dirty tree was accepted")
    refuse_dirty("")
    # What counts as dirty: the measured sources. A frozen proposal and
    # the ladder's own cells do not, or every sweep box refuses its
    # second arm.
    with tempfile.TemporaryDirectory(prefix="oice-eval-dirty-") as tmp:
        repo = Path(tmp)

        def git(*args: str) -> None:
            proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
            if proc.returncode != 0:
                raise SystemExit(f"eval self-test: git {' '.join(args)} failed: {proc.stderr}")

        git("init", "-b", "main")
        git("config", "user.email", "eval-self-test@example.com")
        git("config", "user.name", "eval-self-test")
        git("config", "commit.gpgsign", "false")
        (repo / "engine").mkdir()
        (repo / "engine" / "fice.h").write_text("a\n", encoding="utf-8")
        git("add", "engine/fice.h")
        git("commit", "-m", "engine")
        (repo / "eval/research/f7-x").mkdir(parents=True)
        (repo / "eval/research/f7-x/proposal.json").write_text("{}\n", encoding="utf-8")
        (repo / "eval/runs/f7-x/ladder").mkdir(parents=True)
        (repo / "eval/runs/f7-x/ladder/bot0-seat0.json").write_text("{}\n", encoding="utf-8")
        (repo / "eval/reports/f7/f7-x").mkdir(parents=True)
        (repo / "eval/reports/f7/f7-x/bot0-seat0.json").write_text("{}\n", encoding="utf-8")
        (repo / "notes.md").write_text("x\n", encoding="utf-8")
        if measured_tree_porcelain(repo).strip():
            raise SystemExit(
                f"eval self-test: a proposal, a ladder cell or a note counted as dirty: "
                f"{measured_tree_porcelain(repo)!r}")
        (repo / "engine" / "fice.h").write_text("b\n", encoding="utf-8")
        if "engine/fice.h" not in measured_tree_porcelain(repo):
            raise SystemExit("eval self-test: a dirty engine source was not counted")
    with tempfile.TemporaryDirectory(prefix="oice-eval-") as tmp:
        root = Path(tmp)
        current = root / cell_name(3, 1)
        _write_cell(current, {"policy": {"checkpoint_sha256": "abc"}})
        if not cell_is_current(current, "abc"):
            raise SystemExit("eval self-test: the same checkpoint was not skipped")
        if cell_is_current(current, "def"):
            raise SystemExit("eval self-test: a different checkpoint was skipped")
        if cell_is_current(current, "abc", "frame"):
            raise SystemExit("eval self-test: a decision cell was treated as frame")
        _write_cell(current, {
            "policy": {"checkpoint_sha256": "abc"},
            "setup": {"policy_cadence": "frame"},
        })
        if cell_is_current(current, "abc", "decision"):
            raise SystemExit("eval self-test: a frame cell was treated as decision")
        if not cell_is_current(current, "abc", "frame"):
            raise SystemExit("eval self-test: the same checkpoint at frame was not skipped")
        occupied = root / "f7-occupied"
        occupied.mkdir()
        _write_cell(occupied / cell_name(0, 0), {"setup": {}})
        try:
            refuse_other_cadence(occupied, "frame", out_root_set=False)
        except SystemExit as exc:
            if "policy_cadence=decision" not in str(exc):
                raise SystemExit(f"eval self-test: cadence refusal was {exc}")
        else:
            raise SystemExit("eval self-test: a decision directory accepted a frame write")
        refuse_other_cadence(occupied, "frame", out_root_set=True)
        refuse_other_cadence(occupied, "decision", out_root_set=False)
        run_id = "f7-43-sums"
        dest = root / "tree"
        (dest / "eval/runs" / run_id).mkdir(parents=True)
        blob = dest / "eval/runs" / run_id / "note"
        blob.write_text("no\n", encoding="utf-8")
        sums = dest / "eval/runs" / run_id / "SHA256SUMS"
        sums.write_text("0" * 64 + "  eval/runs/" + run_id + "/note\n", encoding="utf-8")
        try:
            verify_sums(dest, run_id)
        except SystemExit as exc:
            if "sha256sum -c failed" not in str(exc):
                raise SystemExit(f"eval self-test: checksum refusal was {exc}")
        else:
            raise SystemExit("eval self-test: a bad SHA256SUMS was accepted")
    _ladder_adopt_self_test()
    _label_adopt_self_test()
    _seed_order_self_test()


def _fabricate_ladder(tree: Path, run_id: str, bad: tuple[int, int] | None = None) -> None:
    """A run directory with a checkpoint, twenty frame cells, and sums.
    `bad` is one cell whose checkpoint sha does not match the bin."""
    run = tree / "eval/runs" / run_id
    ckpt = run / "checkpoints" / "final.bin"
    ckpt.parent.mkdir(parents=True)
    blob = b"weights-bytes"
    ckpt.write_bytes(blob)
    digest = hashlib.sha256(blob).hexdigest()
    lines = [f"{digest}  eval/runs/{run_id}/checkpoints/final.bin\n"]
    ladder = run / "ladder"
    ladder.mkdir()
    for bot in ladder_bots():
        for seat in (0, 1):
            cell_sha = "ab" * 32 if (bot, seat) == bad else digest
            report = {
                "policy": {"checkpoint_sha256": cell_sha},
                "setup": {
                    "policy_cadence": "frame",
                    "host": {"cpu": "Test CPU", "vcpu": 16, "compiler": "cc 1"},
                },
            }
            raw = (json.dumps(report, sort_keys=True) + "\n").encode()
            name = cell_name(bot, seat)
            (ladder / name).write_bytes(raw)
            lines.append(
                f"{hashlib.sha256(raw).hexdigest()}  eval/runs/{run_id}/ladder/{name}\n")
    (run / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")


def _seed_order_self_test() -> None:
    """Seed parts land in any order from the pool; the cell is assembled
    in the seeds' order, and a missing seed is an error, not a short cell."""
    payload = {
        "seeds": [1, 2, 3], "bot": 0, "seat": 0, "weights_record": "w", "branch": "b",
        "commit": "c", "checkpoint": "k", "checkpoint_sha256": "s", "binary_sha256": "x",
    }
    header, _ = _one_episode(Path("/nonexistent"))

    def part(seed: int):
        _, recs = _one_episode(Path("/nonexistent"))
        recs = [dict(recs[0], hp_diff=seed * 10)]
        return seed, header, recs

    report = _finish_cell(payload, [part(3), part(1), part(2)])
    if report["results"]["hp_differential"]["n"] != 3:
        raise SystemExit("eval self-test: the assembled cell has the wrong n")
    ordered = _finish_cell(payload, [part(1), part(2), part(3)])
    if json.dumps(report, sort_keys=True) != json.dumps(ordered, sort_keys=True):
        raise SystemExit("eval self-test: seed order changed the assembled cell")
    try:
        _finish_cell(payload, [part(1), part(3)])
    except RuntimeError as exc:
        if "lacks seeds [2]" not in str(exc):
            raise SystemExit(f"eval self-test: a missing seed said {exc}")
    else:
        raise SystemExit("eval self-test: a cell with a missing seed was assembled")


def _one_episode(binary: Path):
    header = {
        "rounds": ARM_ROUNDS, "round_frames": ARM_ROUND_FRAMES, "delay": ARM_DELAY,
        "action_repeat": ARM_ACTION_REPEAT, "char_p1": "ZEN", "char_p2": "ZEN",
        "seat": 0, "policy_cadence": "frame", "search": "off",
    }
    record = {
        "episode": 0, "outcome": "W", "perf": 1.0, "hp_diff": 10, "hp_diff_sum": 10,
        "episode_length": 100.0, "entropy_in_range": 1.0, "attacks_into_block": 0.0,
        "mean_distance": 1.0, "fireballs_per_round": 0.0, "time_cornered": 0.0,
        "attacks_landed_per_round": 0.0, "decision_policy_entropy": 0.0,
        "decision_top_prob": 0.0, "damage_taken": 0, "damage_dealt": 10,
        "search_ms": 0.0,
    }
    return header, [record]


def _label_adopt_self_test() -> None:
    """An ~argmax ladder on a toy run branch is adopted. A label without
    --weights-local takes that path; the box path is a file the caller named."""
    import panel as panel_tool
    parsed = panel_tool.parse_candidate("toy~argmax")
    if parsed.suffix != "argmax":
        raise SystemExit(f"eval self-test: argmax suffix was {parsed.suffix}")
    try:
        check_bot_ids([num_bots()])
    except SystemExit as exc:
        if "not in 0.." not in str(exc):
            raise SystemExit(f"eval self-test: --bots said {exc}")
    else:
        raise SystemExit("eval self-test: a bot id past the enum was accepted")
    named = weights_name_problem(5, "other.bin")
    if named is None or "0000000000000005.bin" not in named:
        raise SystemExit(f"eval self-test: a mismatched weights name said {named!r}")
    run_id = "f7-label-adopt"
    with tempfile.TemporaryDirectory(prefix="oice-label-adopt-") as tmp:
        root = Path(tmp)
        tree = root / "tree"
        _fabricate_ladder(tree, run_id)
        run = tree / "eval/runs" / run_id
        suffix = run / "ladder" / "argmax"
        suffix.mkdir()
        for cell in list((run / "ladder").glob("bot*-seat*.json")):
            cell.rename(suffix / cell.name)
        sums = run / "SHA256SUMS"
        sums.write_text(sums.read_text(encoding="utf-8").replace(
            f"eval/runs/{run_id}/ladder/bot",
            f"eval/runs/{run_id}/ladder/argmax/bot"), encoding="utf-8")
        spawned: list[Path] = []

        def boom(output: Path) -> Path:
            spawned.append(output)
            raise SystemExit("env_eval spawned")

        saved = globals()["compile_env_eval"]
        globals()["compile_env_eval"] = boom
        try:
            ladder_arm(
                run_id, out_dir=root / "out", tree=tree, _check_dirty=False, jobs=1,
                ladder_subdir=parsed.suffix, report_name=parsed.text)
        finally:
            globals()["compile_env_eval"] = saved
        if spawned:
            raise SystemExit("eval self-test: an argmax ladder was re-run")
        if len(list((root / "out").glob("bot*-seat*.json"))) != LADDER_RUNGS * 2:
            raise SystemExit("eval self-test: the argmax ladder was not adopted")


def _ladder_adopt_self_test() -> None:
    """Adopt twenty matching cells and do not spawn env_eval. One wrong
    sha is that cell alone to run. The other cadence is the existing
    refusal, and the ladder binary is not engine/build/env_eval."""
    run_id = "f7-46-adopt"
    with tempfile.TemporaryDirectory(prefix="oice-adopt-") as tmp:
        root = Path(tmp)
        tree = root / "tree"
        _fabricate_ladder(tree, run_id)
        out = root / "out"
        spawned: list[Path] = []

        def boom(output: Path) -> Path:
            spawned.append(output)
            raise SystemExit("env_eval spawned")

        saved_compile = globals()["compile_env_eval"]
        globals()["compile_env_eval"] = boom
        printed = io.StringIO()
        old_out = sys.stdout
        sys.stdout = printed
        try:
            ladder_arm(run_id, out_dir=out, tree=tree, _check_dirty=False, jobs=1)
        finally:
            sys.stdout = old_out
            globals()["compile_env_eval"] = saved_compile
        text = printed.getvalue()
        if spawned:
            raise SystemExit("eval self-test: a matching ladder spawned env_eval")
        if f"adopted {LADDER_RUNGS * 2} cells from run/{run_id} (host: Test CPU, 16 vcpu, cc 1)" not in text:
            raise SystemExit(f"eval self-test: adopt line was {text!r}")
        if f"no match on run/{run_id}" not in text:
            raise SystemExit(f"eval self-test: a branch without a match did not say so ({text!r})")
        if len(list(out.glob("bot*-seat*.json"))) != LADDER_RUNGS * 2:
            raise SystemExit("eval self-test: adopt did not write 20 cells")
        report = '{"source": "match"}\n'
        (tree / "eval/runs" / run_id / "match.json").write_text(report, encoding="utf-8")
        globals()["compile_env_eval"] = boom
        printed = io.StringIO()
        sys.stdout = printed
        try:
            ladder_arm(run_id, out_dir=out, tree=tree, _check_dirty=False, jobs=1)
        finally:
            sys.stdout = old_out
            globals()["compile_env_eval"] = saved_compile
        text = printed.getvalue()
        if spawned:
            raise SystemExit("eval self-test: adopting a match spawned env_eval")
        if f"adopted match.json from run/{run_id} beside the cells at {out / 'match.json'}" not in text:
            raise SystemExit(f"eval self-test: match adopt line was {text!r}")
        if (out / "match.json").read_text(encoding="utf-8") != report:
            raise SystemExit("eval self-test: adopted match.json was not the branch's")

        occupied = root / "occupied"
        occupied.mkdir()
        _write_cell(occupied / cell_name(0, 0), {"setup": {"policy_cadence": "decision"}})
        before = sorted(path.name for path in occupied.iterdir())
        try:
            ladder_arm(
                run_id, out_dir=occupied, tree=tree, _check_dirty=False,
                policy_cadence="frame", _as_default_dir=True)
        except SystemExit as exc:
            message = str(exc)
            if "refusing to write" not in message or "policy_cadence=decision" not in message:
                raise SystemExit(f"eval self-test: other-cadence ladder said {exc}")
        else:
            raise SystemExit("eval self-test: a ladder at the other cadence was adopted")
        if sorted(path.name for path in occupied.iterdir()) != before:
            raise SystemExit("eval self-test: the refused ladder wrote a cell")

        bad = (9, 1)
        bad_tree = root / "bad-tree"
        _fabricate_ladder(bad_tree, run_id, bad)
        bad_out = root / "bad-out"

        def fake_compile(output: Path) -> Path:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(b"not-env-eval\n")
            return output

        saved_run = globals()["run_episodes"]
        globals()["compile_env_eval"] = fake_compile
        globals()["run_episodes"] = lambda binary, *args, **kwargs: _one_episode(Path(binary))
        printed = io.StringIO()
        sys.stdout = printed
        try:
            ladder_arm(
                run_id, out_dir=bad_out, tree=bad_tree, _check_dirty=False,
                jobs=1, inline=True, episodes=1)
        finally:
            sys.stdout = old_out
            globals()["compile_env_eval"] = saved_compile
            globals()["run_episodes"] = saved_run
        text = printed.getvalue()
        listed = [line for line in text.splitlines() if "to run" in line]
        if listed != [f"eval: {cell_name(*bad)} not adopted: checkpoint_sha256 failed; to run"]:
            raise SystemExit(f"eval self-test: the bad cell was {listed!r}")
        if f"adopted {LADDER_RUNGS * 2 - 1} cells from run/{run_id}" not in text:
            raise SystemExit(f"eval self-test: the other cells were not adopted ({text!r})")

    with tempfile.TemporaryDirectory(prefix="oice-eval-bin-") as tmp:
        root = Path(tmp)
        repo = root / "repo"
        repo.mkdir()

        def git(*args: str) -> None:
            proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
            if proc.returncode != 0:
                raise SystemExit(f"eval self-test: git {' '.join(args)} failed: {proc.stderr}")

        git("init", "-b", "main")
        git("config", "user.email", "eval-self-test@example.com")
        git("config", "user.name", "eval-self-test")
        git("config", "commit.gpgsign", "false")
        weights = root / "0000000099614720.bin"
        weights.write_bytes(b"local-weights")
        # The run branch records its checkpoint's digest, as a real one does.
        sums = repo / "eval/runs/f7-46-bin/SHA256SUMS"
        sums.parent.mkdir(parents=True)
        sums.write_text(
            f"{sha256_file(weights)}  eval/runs/f7-46-bin/checkpoints/{weights.name}\n",
            encoding="utf-8")
        git("add", "eval/runs/f7-46-bin/SHA256SUMS")
        git("commit", "-m", "run")
        run_sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True, check=True
        ).stdout.strip()
        git("update-ref", "refs/remotes/origin/run/f7-46-bin", run_sha)

        def boom(output: Path) -> Path:
            raise SystemExit(f"env_eval spawned for a refused --weights-local ({output})")

        saved_compile = globals()["compile_env_eval"]
        globals()["compile_env_eval"] = boom
        try:
            ladder_arm(
                "f7-46-missing", weights_local=weights, out_dir=root / "missing",
                _check_dirty=False, _git_root=repo, jobs=1, inline=True, episodes=1,
                bots=range(1), seats=(0, 1))
        except SystemExit as exc:
            message = str(exc)
            if "does not exist" not in message or "HEAD" not in message:
                raise SystemExit(f"eval self-test: a missing run said {exc}")
        else:
            raise SystemExit("eval self-test: --weights-local with no run branch was accepted")
        finally:
            globals()["compile_env_eval"] = saved_compile

        # A copy whose bytes are not the run's: refused before any build,
        # naming both digests.
        wrong = root / "wrong" / weights.name
        wrong.parent.mkdir()
        wrong.write_bytes(b"other-bytes")
        globals()["compile_env_eval"] = boom
        try:
            ladder_arm(
                "f7-46-bin", weights_local=wrong, out_dir=root / "wrong-cells",
                _check_dirty=False, _git_root=repo, jobs=1, inline=True, episodes=1,
                bots=range(1), seats=(0, 1))
        except SystemExit as exc:
            message = str(exc)
            if (sha256_file(wrong) not in message or sha256_file(weights) not in message
                    or "different file" not in message):
                raise SystemExit(f"eval self-test: a wrong --weights-local said {exc}")
        else:
            raise SystemExit("eval self-test: a --weights-local that is not the run's checkpoint was laddered")
        finally:
            globals()["compile_env_eval"] = saved_compile

        built = ROOT / "engine/build/env_eval"
        before_mtime = built.stat().st_mtime_ns if built.exists() else None
        seen: list[Path] = []

        def recording_run(binary, *args, **kwargs):
            seen.append(Path(binary))
            return _one_episode(Path(binary))

        cell_dir = root / "cells"
        saved_run = globals()["run_episodes"]
        globals()["run_episodes"] = recording_run
        try:
            ladder_arm(
                "f7-46-bin", weights_local=weights, out_dir=cell_dir, _check_dirty=False,
                _git_root=repo, jobs=1, inline=True, episodes=1, bots=range(1), seats=(0, 1))
        finally:
            globals()["run_episodes"] = saved_run
        after_mtime = built.stat().st_mtime_ns if built.exists() else None
        if after_mtime != before_mtime:
            raise SystemExit("eval self-test: the ladder rewrote engine/build/env_eval")
        if len(seen) != 2 * len(ARM_SEEDS) or len(set(seen)) != 1:
            raise SystemExit(f"eval self-test: one ladder ran {seen}")
        build_dir = ROOT / "engine/build"
        if any(build_dir in path.resolve().parents for path in seen):
            raise SystemExit(f"eval self-test: ladder binary was {seen}")
        reports = [
            json.loads(path.read_text(encoding="utf-8"))
            for path in cell_dir.glob("bot*-seat*.json")]
        if len(reports) != 2:
            raise SystemExit(f"eval self-test: wrote {len(reports)} cells")
        shas = {report["setup"].get("binary_sha256") for report in reports}
        if len(shas) != 1 or not next(iter(shas)):
            raise SystemExit(f"eval self-test: binary shas were {shas}")
        flags = {report["setup"].get("cflags") for report in reports}
        if flags != {ENV_EVAL_CFLAGS}:
            raise SystemExit(f"eval self-test: cflags were {flags}")
        makefile = (ROOT / "engine/Makefile").read_text(encoding="utf-8")
        if f"ENV_EVAL_CFLAGS := {ENV_EVAL_CFLAGS}" not in makefile:
            raise SystemExit("eval self-test: engine/Makefile ENV_EVAL_CFLAGS drifted")
        if "BRIDGE_POLICY_CFLAGS := -std=c11 -O2 -Wall -Wextra" not in makefile:
            raise SystemExit("eval self-test: the bridge policy flags are no longer -O2")
        policy = reports[0]["policy"]
        if policy.get("checkpoint") != weights.name:
            raise SystemExit(f"eval self-test: checkpoint was {policy.get('checkpoint')!r}")
        if policy.get("weights") != f"eval/runs/f7-46-bin/checkpoints/{weights.name}":
            raise SystemExit(f"eval self-test: weights was {policy.get('weights')!r}")
        if policy.get("branch") != "origin/run/f7-46-bin" or policy.get("commit") != run_sha:
            raise SystemExit(
                f"eval self-test: branch/commit were {policy.get('branch')!r} {policy.get('commit')!r}")

        # The real binary on the real loader: a .bin with no .json beside it
        # is refused, and the refusal carries the loader's words, not the
        # argv. This is the 22:23 box, reproduced.
        try:
            ladder_arm(
                "f7-46-bin", weights_local=weights, out_dir=root / "no-sidecar",
                _check_dirty=False, _git_root=repo, jobs=1, inline=True, episodes=1,
                bots=range(1), seats=(0,))
        except SystemExit as exc:
            message = str(exc)
            if "missing mandatory sidecar" not in message or "exited 1" not in message:
                raise SystemExit(f"eval self-test: a checkpoint without its sidecar said {exc}")
        else:
            raise SystemExit("eval self-test: a checkpoint without its sidecar was laddered")
        if list((root / "no-sidecar").glob("bot*-seat*.json")):
            raise SystemExit("eval self-test: a refused cell was written")


def _search_threads_token(text: str):
    """A positive integer, or auto. Omitted is the argparse default, None."""
    if text == "auto":
        return "auto"
    if text.isdigit() and int(text) >= 1:
        return int(text)
    raise argparse.ArgumentTypeError("--search-threads is a positive integer or auto")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bots", default="all", help="comma list of bot ids, or 'all'")
    parser.add_argument("--episodes", type=int, default=500)
    parser.add_argument("--seeds", default="1,2,3")
    parser.add_argument("--c1", default="ZEN")
    parser.add_argument("--c2", default="ZEN")
    parser.add_argument("--policy", default="random")
    parser.add_argument("--weights", default=None)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--round-frames", type=int, default=3600)
    parser.add_argument("--delay", type=int, default=14)
    parser.add_argument("--action-repeat", type=int, default=4)
    parser.add_argument("--seat", type=int, default=0, choices=(0, 1),
                         help="which physical index the policy under test plays (PHASE7.md Task 0)")
    parser.add_argument("--mirror-spawn", type=int, default=0, choices=(0, 1),
                         help="F7 Task 23: put index 0 on the right after the committed spawn")
    parser.add_argument("--label", default=None)
    parser.add_argument("--smoke-check", action="store_true",
                         help="assert the report has every Appendix B field and exit")
    parser.add_argument("--arm", default=None,
                         help="ladder origin/run/<id> into eval/reports/f7/<id>/ at the baseline settings")
    parser.add_argument("--weights-local", type=Path, default=None,
                         help="ladder this checkpoint file instead of fetching origin/run/<id>")
    parser.add_argument("--jobs", type=int, default=0,
                         help="parallel (bot, seat) cells; 0 uses nproc")
    parser.add_argument("--policy-cadence", default="frame", choices=("decision", "frame"),
                         help="frame advances state every frame and samples once per decision; decision is the pre-Task-44 ladder")
    parser.add_argument("--out-root", default=None,
                         help="parent directory for --arm reports; default eval/reports/f7")
    parser.add_argument("--out-dir", default=None,
                         help="exact directory for --arm cells; the box uses eval/runs/<id>/ladder")
    parser.add_argument("--trace", default=None,
                         help="directory for a match trace of a single-cell run; refused with --arm")
    parser.add_argument("--trace-episodes", type=int, default=1,
                         help="how many episodes to trace (default 1)")
    parser.add_argument("--search", default=None,
                         help="K,N,H lookahead for a checkpoint cell; recorded as setup.search")
    parser.add_argument("--search-threads", default=None, type=_search_threads_token,
                         help="rollout threads for a search cell; recorded as setup.search_threads. "
                              "Omit to keep 1. auto is 2 when this process has a spare core")
    parser.add_argument("--honest", type=int, default=None,
                         help="particle count for honest search; recorded as setup.search_honest")
    parser.add_argument("--honest-proto", action="store_true",
                         help="rebuild honest search from the wire; recorded as setup.search_honest_proto")
    parser.add_argument("--cadence-mode", default=None, choices=("repeat", "cc"),
                         help="18.2d: the fixed bot's cadence (a checkpoint seat takes its own from its sidecar)")
    parser.add_argument("--no-build", action="store_true",
                         help="18.4a: use the engine/build/env_eval a driver built once; never compile (default off)")
    args = parser.parse_args()

    if args.arm:
        if args.trace:
            parser.error("--trace is for a single-cell run; it is refused with --arm")
        if args.search:
            parser.error("--search is for a single-cell run; it is refused with --arm")
        if args.honest is not None:
            parser.error("--honest is for a single-cell run; it is refused with --arm")
        if args.honest_proto:
            parser.error("--honest-proto is for a single-cell run; it is refused with --arm")
        if args.out_dir and args.out_root:
            parser.error("pass only one of --out-dir and --out-root")
        bots = None if args.bots == "all" else [int(part) for part in args.bots.split(",")]
        check_bot_ids(bots)
        import panel as panel_tool
        parsed = panel_tool.parse_candidate(args.arm)
        named = weights_name_problem(parsed.step, args.weights_local)
        if named:
            raise SystemExit(named)
        # A label without --weights-local adopts ladder/<suffix>/ from the
        # run branch. Staging a copy would skip that adopt.
        weights = args.weights_local if parsed.is_default or args.weights_local else None
        owned = None
        sidecar_sha = None
        committed_sha = None
        try:
            if not parsed.is_default and args.weights_local:
                owned = Path(tempfile.mkdtemp(prefix=f"oice-label-{parsed.run_id}-"))
                staged = owned / "candidate" / Path(args.weights_local).name
                staged.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(args.weights_local, staged)
                side = Path(args.weights_local).with_suffix(".json")
                if side.is_file():
                    shutil.copy2(side, staged.with_suffix(".json"))
                    committed_sha = sha256_file(side)
                weights = staged
                if parsed.sampling is not None or parsed.temperature is not None:
                    panel_tool.apply_candidate_sidecar(Path(weights).with_suffix(".json"), parsed)
                side_now = Path(weights).with_suffix(".json")
                if side_now.is_file():
                    sidecar_sha = sha256_file(side_now)
            ladder_arm(
                parsed.run_id, jobs=args.jobs, policy_cadence=args.policy_cadence,
                out_root=args.out_root, out_dir=Path(args.out_dir) if args.out_dir else None,
                weights_local=weights, bots=bots,
                report_name=None if parsed.is_default else parsed.text,
                ladder_subdir=parsed.suffix,
                checkpoint_step=parsed.step,
                candidate_sampling=parsed.sampling,
                candidate_temperature=parsed.temperature,
                sidecar_sha256=sidecar_sha,
                sidecar_committed=committed_sha)
        finally:
            if owned is not None:
                shutil.rmtree(owned, ignore_errors=True)
        return

    seeds = [int(s) for s in args.seeds.split(",")]
    bots = ladder_bots() if args.bots == "all" else [int(b) for b in args.bots.split(",")]
    if args.bots != "all":
        check_bot_ids(list(bots))
    bot_list = list(bots)
    if args.trace and len(bot_list) != 1:
        parser.error("--trace is for a single-cell run; pass one bot")
    if args.search and (args.policy != "checkpoint" or not args.weights):
        parser.error("--search requires --policy checkpoint --weights")
    if args.search_threads == "auto" and not args.search:
        parser.error("--search-threads auto requires --search")
    if args.search and args.search_threads is not None:
        # 14P.1b rework 1. Omitted stays 1 (the flag is not passed). auto
        # resolves against this process's affinity and quota, and the
        # resolved count is what the header records.
        tools_dir = str(Path(__file__).resolve().parent)
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import sweep
        args.search_threads = sweep.cli_search_threads(
            args.search_threads, sweep.effective_cpu_count())
    if args.honest is not None and args.honest < 1:
        parser.error("--honest needs an integer >= 1")
    if args.honest is not None and not args.search:
        parser.error("--honest requires --search")
    if args.honest_proto and args.honest is None:
        parser.error("--honest-proto requires --honest")
    binary = prebuilt_env_eval() if args.no_build else build_env_eval()
    label = args.label or args.policy

    if args.smoke_check:
        ladder_self_test()
        check_mirror(binary, seed=seeds[0], c1=args.c1, c2=args.c2, rounds=args.rounds,
                     round_frames=args.round_frames, delay=args.delay, action_repeat=args.action_repeat)
        check_seat_symmetry(binary, seed=seeds[0], c1=args.c1, c2=args.c2)
        check_seat_telemetry(binary)
        check_bots_all(binary)

    written = []
    trace_dir = Path(args.trace) if args.trace else None
    if trace_dir is not None:
        trace_dir.mkdir(parents=True, exist_ok=True)
    for bot in bot_list:
        per_seed = max(1, args.episodes // len(seeds))
        episodes: list[dict] = []
        header = None
        for seed in seeds:
            trace = None
            if trace_dir is not None:
                trace = str(trace_dir / f"bot{bot}-seat{args.seat}-seed{seed}.json")
            header, recs = run_episodes(binary, bot, per_seed, seed, args.c1, args.c2, args.policy,
                                         args.weights, args.rounds, args.round_frames, args.delay,
                                         args.action_repeat, args.seat, args.mirror_spawn,
                                         policy_cadence=args.policy_cadence,
                                         trace=trace, trace_episodes=args.trace_episodes,
                                         search=args.search, search_threads=args.search_threads,
                                         honest=args.honest, honest_proto=args.honest_proto,
                                         bot_cadence=args.cadence_mode)
            episodes += recs
        if len(episodes) < 200:
            print(f"warning: bot {bot} collected {len(episodes)} episodes, below the 200 D4 asks "
                  "for; intervals will be wide.", file=sys.stderr)
        report = build_report(args.policy, args.weights, seeds, bot, header, episodes)
        if args.mirror_spawn:
            report["setup"]["mirror_spawn"] = 1
        path = write_report(report, f"{label}-bot{bot}")
        written.append(path)
        print(f"EVAL bot {bot}: {len(episodes)} episodes -> {path.relative_to(ROOT)}")

    if args.smoke_check:
        report = json.loads(written[-1].read_text(encoding="utf-8"))
        required_top = ("schema", "source", "policy", "opponent", "setup", "results")
        required_results = ("win_rate", "loss_rate", "draw_rate", "mean_score", "hp_differential",
                             "hp_differential_final", "episode_length", "entropy_in_range",
                             "attacks_into_block", "mean_distance", "fireballs_per_round", "time_cornered",
                             "attacks_landed_per_round", "decision_policy_entropy", "decision_top_prob",
                             "damage_taken", "damage_dealt", "search_ms")
        for key in required_top:
            assert key in report, f"eval-smoke: report missing {key!r}"
        host = report["setup"].get("host")
        if not isinstance(host, dict) or not host.get("cpu") or not host.get("compiler") or not host.get("vcpu"):
            raise SystemExit(f"eval-smoke: setup.host is missing or empty ({host!r})")
        for key in required_results:
            assert key in report["results"], f"eval-smoke: results missing {key!r}"
            block = report["results"][key]
            assert "low" in block and "high" in block and "n" in block, f"eval-smoke: {key!r} has no interval"
        print("EVAL SMOKE ok")


if __name__ == "__main__":
    main()
