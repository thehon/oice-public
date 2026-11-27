#!/usr/bin/env python3
"""14P.1a. Worker, affinity and waiting screen.

--prepare resolves this host and writes the plan. --run executes a plan on
the box the reviewer chose, under the cap, and --score writes the result
matrix. It never rents a machine. A verdict from one host is not a policy
for every host; with no completed timings the verdict is no-change.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# Run as `python tools/topology_screen.py`, the `tools.` imports need the repo root.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
MANIFEST = ROOT / "eval" / "research" / "14P.1a" / "manifest.json"
REFERENCE = ROOT / "eval" / "research" / "14P.0c" / "manifest.json"

BUFFERS = 4
AGENTS = 8192
HORIZON = 64
BATCH = AGENTS * HORIZON
PLAIN_UPDATES = 60
SEARCH_UPDATES = 12
WARMUP_UPDATES = 2
SMALL_THREADS = 8
SHIP = "s41c-ctl-d14-s101@99614720"
SHIP_SHA = "c13cbd374297e19e6f40f4f7b8127547da9bc30858b030c7a64b57142b9590d5"
S32 = "eval/bridge_checkpoints/s32-exp-ship-s94/0000000099614720.bin"
S41C = "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"

BLAS = {
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
}


def quota_cores(cpu_max: str | None = None, cfs_quota: str | None = None,
                cfs_period: str | None = None) -> int | None:
    """Cgroup cpu quota in whole cores. None means the quota is unset."""
    if cpu_max:
        parts = cpu_max.split()
        if parts and parts[0] != "max":
            quota, period = int(parts[0]), int(parts[1])
            if quota > 0 and period > 0:
                return max(1, quota // period)
    if cfs_quota and cfs_period:
        quota, period = int(cfs_quota), int(cfs_period)
        if quota > 0 and period > 0:
            return max(1, quota // period)
    return None


def read_host_quota() -> int | None:
    try:
        return quota_cores(cpu_max=Path("/sys/fs/cgroup/cpu.max").read_text())
    except (OSError, ValueError, IndexError):
        pass
    try:
        return quota_cores(
            cfs_quota=Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text(),
            cfs_period=Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
    except (OSError, ValueError):
        return None


def physical_groups(lscpu_text: str, affinity: set[int]) -> list[list[int]]:
    """Physical cores whose logical CPUs are all inside the affinity mask."""
    groups: dict[int, list[int]] = {}
    for line in lscpu_text.splitlines():
        if not line or line.startswith("#"):
            continue
        cpu_text, core_text = line.split(",")
        groups.setdefault(int(core_text), []).append(int(cpu_text))
    kept = []
    for core in sorted(groups):
        cpus = sorted(groups[core])
        if all(cpu in affinity for cpu in cpus):
            kept.append(cpus)
    return kept


def effective_capacity(affinity: list[int], quota: int | None,
                       physical: list[list[int]]) -> dict:
    """Usable CPUs are the affinity set, cut by the quota when one is set.

    The quota is a count, not a second mask. It cannot add a CPU the
    affinity mask excluded.
    """
    ordered = sorted(affinity)
    if quota is None:
        logical = ordered
    else:
        logical = ordered[:quota]
    # A quota is CPU time, not a CPU set: the scheduler may use any core in
    # the mask. Count the cores inside the mask, at most `quota` of them.
    # (Cutting to the first `quota` IDs found no whole core on a 2x128 host
    # whose siblings are i and i+128, and the physical arm ran on 4 threads.)
    inside = set(ordered)
    phys = [group for group in physical if all(cpu in inside for cpu in group)]
    if quota is not None:
        phys = phys[:quota]
    return {
        "affinity": ordered,
        "quota": quota,
        "logical_ids": logical,
        "physical": phys,
        "logical_count": len(logical),
        "physical_count": len(phys),
    }


def round_to_buffers(count: int, buffers: int = BUFFERS) -> int:
    if buffers < 1:
        raise ValueError("buffers must be >= 1")
    if count < buffers:
        return buffers
    return count - (count % buffers)


def effective_threads(logical_count: int, buffers: int = BUFFERS) -> int:
    """The sweep's auto rule applied to the affinity-and-quota count."""
    threads = logical_count - 2
    if threads < buffers:
        threads = buffers
    return threads - (threads % buffers)


def local_run(command: str) -> tuple[int, str, str]:
    proc = subprocess.run(command, shell=True, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout, proc.stderr


def today_auto(run=local_run) -> int:
    """`vec.num_threads auto` exactly as tools/sweep.py resolves it today:
    the quota or nproc, minus 2, rounded to buffers. It ignores affinity."""
    from tools.sweep import resolve_num_threads
    return int(resolve_num_threads(
        {"vec.num_threads": "auto", "vec.num_buffers": str(BUFFERS)}, run))


def thread_settings(capacity: dict, auto: int, *, plain: bool) -> list[dict]:
    """auto (today's rule), effective, physical, logical, and small for plain.

    A count that repeats an earlier one is kept as an alias of that arm, so
    the box does not run the same command twice."""
    logical = capacity["logical_count"]
    wanted = [
        ("auto", auto, "tools/sweep.py resolve_num_threads: quota or nproc, minus 2"),
        ("effective", effective_threads(logical), "affinity and quota, minus 2"),
        ("physical", round_to_buffers(capacity["physical_count"]), "physical cores in the effective set"),
        ("logical", round_to_buffers(logical), "effective logical CPUs"),
    ]
    if plain:
        wanted.append(("small", SMALL_THREADS, "ini vec.num_threads, the plain-training default"))
    settings: list[dict] = []
    for name, threads, note in wanted:
        same = next((item for item in settings if item["threads"] == threads), None)
        if same is not None:
            same["aliases"].append(name)
            continue
        settings.append({
            "name": name, "threads": threads, "note": note, "aliases": [],
            "oversubscribed": threads > logical,
            "oversubscription": (threads / logical) if logical else None,
        })
    return settings


def omp_runtime() -> dict:
    """Name the linked OpenMP runtime. Wait-policy arms exist only after that."""
    path = shutil.which("gcc")
    lib = None
    if path:
        probe = subprocess.run([path, "-print-file-name=libgomp.so"],
                               capture_output=True, text=True, check=False)
        candidate = (probe.stdout or "").strip()
        if candidate and candidate != "libgomp.so" and Path(candidate).exists():
            lib = candidate
    if lib is None:
        return {"identified": False, "name": None, "path": None}
    return {"identified": True, "name": "libgomp", "path": lib}


def numa_nodes() -> dict:
    base = Path("/sys/devices/system/node")
    nodes = sorted(base.glob("node[0-9]*")) if base.is_dir() else []
    return {"supported": len(nodes) > 1, "nodes": len(nodes), "tool": shutil.which("numactl")}


def factor_arms(capacity: dict, omp: dict, numa: dict) -> list[dict]:
    """Baseline, then one arm per factor. Each changes exactly one of the
    command prefix or one environment group."""
    ids = ",".join(str(cpu) for cpu in capacity["logical_ids"])
    arms = [
        {"factor": "baseline", "prefix": [], "env": {}},
        {"factor": "process-bind", "prefix": ["taskset", "-c", ids], "env": {}},
        {"factor": "thread-bind", "prefix": [],
         "env": {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}},
    ]
    if numa.get("supported") and numa.get("tool"):
        arms.append({"factor": "numa", "prefix": [numa["tool"], "--cpunodebind=0", "--membind=0"],
                     "env": {}})
    if omp.get("identified"):
        arms.append({"factor": "omp-wait", "prefix": [], "env": {"OMP_WAIT_POLICY": "passive"}})
    return arms


SEARCH_SPECS = {"plain": None, "full": "3,4,16,4,1", "half": "3,4,8,4,1"}
UPDATES = {"plain": PLAIN_UPDATES, "full": SEARCH_UPDATES, "half": SEARCH_UPDATES}


def trainer_overrides(workload: str, threads: int) -> dict:
    """Frozen counts. Post-training evaluation is off so the box time is training."""
    overrides = {
        "train.total_timesteps": str(UPDATES[workload] * BATCH),
        "vec.total_agents": str(AGENTS),
        "train.horizon": str(HORIZON),
        "vec.num_buffers": str(BUFFERS),
        "vec.num_threads": str(threads),
        "vec.buffer_profile": "1",
        "selfplay.eval_bot_games": "0",
        "selfplay.eval_games": "0",
        "base.eval_episodes": "0",
    }
    spec = SEARCH_SPECS[workload]
    if spec:
        overrides.update({
            "selfplay.frozen_search": spec,
            "selfplay.frozen_run": SHIP,
            "vec.hist_policy_percent": "1.0",
        })
        # sweep.py insists on auto for frozen search (8 threads trained at
        # 1.6K SPS). The screen sets explicit counts on purpose, so the
        # check runs with the count in its auto form.
        from tools.sweep import frozen_override_problem
        problem = frozen_override_problem({**overrides, "vec.num_threads": "auto"})
        if problem:
            raise SystemExit(f"14P.1a {workload}: {problem}")
    return overrides


def trainer_argv(run_id: str, overrides: dict, frozen: dict | None) -> list[str]:
    from tools.sweep import train_command
    line = train_command(
        run_id, overrides,
        frozen_path=None if frozen is None else frozen["path"],
        frozen_sha256=None if frozen is None else frozen["sha256"])
    return shlex.split(line)


def search_argv(threads: int) -> list[str]:
    argv = ["engine/build/env_eval", "--search-bench", "eval/research/14P.0c/corpus.bench"]
    if threads != 1:
        argv += ["--search-bench-threads", str(threads)]
    return argv


def pipeline_manifest() -> dict:
    common = ["--honest", "4", "--search-threads", "2",
              "--search-lead", "1", "--rounds", "3", "--round-frames", "3600",
              "--c1", "ZEN", "--c2", "ZEN"]
    return {
        "ticket": "14P.1a",
        "launch": False,
        "cells": [
            {"name": "seat0", "kind": "lock", "seed": 14, "games": 5, "chunk": 5,
             "args": ["--weights", S41C, "--opponent-weights", S32,
                      "--search", "3,4,16", *common]},
            {"name": "seat1", "kind": "lock", "seed": 14, "games": 5, "chunk": 5,
             "args": ["--weights", S32, "--opponent-weights", S41C,
                      "--opponent-search", "3,4,16", *common]},
        ],
    }


# Seconds per run before any run of that workload has finished. The cap
# check then uses the longest finished run of the workload.
ESTIMATE_S = {"search": 30, "plain": 180, "full": 900, "half": 600, "pipeline": 1800}
ORDER = ("search", "plain", "full", "half", "pipeline")


def plan_arms(capacity: dict, auto: int, omp: dict, numa: dict) -> list[dict]:
    arms = []
    for threads in (1, 2):
        arms.append({"id": f"search-t{threads}", "workload": "search",
                     "setting": f"threads-{threads}", "factor": "baseline", "threads": threads,
                     "repeats": 3, "prefix": [], "env": {}, "argv": search_argv(threads)})
    factors = factor_arms(capacity, omp, numa)
    for workload in ("plain", "full", "half"):
        for setting in thread_settings(capacity, auto, plain=(workload == "plain")):
            arms.append({"id": f"{workload}-{setting['name']}", "workload": workload,
                         "setting": setting["name"], "aliases": setting["aliases"],
                         "factor": "baseline", "threads": setting["threads"],
                         "oversubscribed": setting["oversubscribed"], "repeats": 2,
                         "prefix": [], "env": {},
                         "overrides": trainer_overrides(workload, setting["threads"])})
        for factor in factors[1:]:
            arms.append({"id": f"{workload}-auto-{factor['factor']}", "workload": workload,
                         "setting": "auto", "factor": factor["factor"], "threads": auto,
                         "repeats": 2, "prefix": factor["prefix"], "env": factor["env"],
                         "overrides": trainer_overrides(workload, auto)})
    arms.append({"id": "pipeline", "workload": "pipeline", "setting": "baseline",
                 "factor": "baseline", "repeats": 1, "prefix": [], "env": {},
                 "manifest": pipeline_manifest()})
    return arms


def schedule(arms: list[dict]) -> list[tuple[dict, int]]:
    """Workload by workload. Repeat r runs the arms forward when r is even
    and backward when odd: ABAB...BA order inside a workload."""
    runs = []
    for workload in ORDER:
        group = [arm for arm in arms if arm["workload"] == workload]
        depth = max((arm["repeats"] for arm in group), default=0)
        for repeat in range(depth):
            ordered = group if repeat % 2 == 0 else list(reversed(group))
            runs.extend((arm, repeat) for arm in ordered if repeat < arm["repeats"])
    return runs


def prepare(affinity: list[int], quota: int | None, lscpu_text: str,
            omp: dict | None = None, numa: dict | None = None, auto: int | None = None) -> dict:
    physical = physical_groups(lscpu_text, set(affinity))
    capacity = effective_capacity(affinity, quota, physical)
    omp = omp if omp is not None else omp_runtime()
    numa = numa if numa is not None else numa_nodes()
    auto = auto if auto is not None else today_auto()
    return {
        "ticket": "14P.1a",
        "launch": False,
        "cap": {"hours": 3, "dollars": 6},
        "fixed": {"agents": AGENTS, "buffers": BUFFERS, "horizon": HORIZON, "batch_steps": BATCH,
                  "plain_steps": PLAIN_UPDATES * BATCH, "search_steps": SEARCH_UPDATES * BATCH,
                  "warmup_updates": WARMUP_UPDATES},
        "capacity": capacity,
        "auto": {"threads": auto, "effective_threads": effective_threads(capacity["logical_count"]),
                 "oversubscribed": auto > capacity["logical_count"]},
        "omp": omp,
        "numa": numa,
        "blas": BLAS,
        "spin_note": "OMP_WAIT_POLICY does not change the atomic spins in vec_thread_main or rollout_finish",
        "frozen_run": SHIP,
        "frozen_sha256": SHIP_SHA,
        "arms": plan_arms(capacity, auto, omp, numa),
    }


# ---------------------------------------------------------------- execution

STEPS_RE = re.compile(r"\bSteps\b\s+([\d.]+[KMBT]?)")
NONFINITE_RE = re.compile(r"\b(?:policy|value|entropy|kl|grad_norm)\s+-?(?:nan|inf)\b", re.IGNORECASE)


def trainer_samples(lines: list[tuple[float, str]]) -> list[tuple[float, float]]:
    """(arrival time, dashboard Steps) for each training frame, before any ladder."""
    from tools.box_collect import _unabbrev, strip_ansi
    samples = []
    for stamp, line in lines:
        clean = strip_ansi(line)
        if "bot_eval policy=" in clean:
            break
        for token in STEPS_RE.findall(clean):
            samples.append((stamp, _unabbrev(token)))
    return samples


def steady_sps(samples: list[tuple[float, float]], warmup_steps: int) -> float | None:
    """Steps per second between the first frame past warm-up and the last frame."""
    late = [item for item in samples if item[1] >= warmup_steps]
    if len(late) < 2:
        return None
    (t0, s0), (t1, s1) = late[0], late[-1]
    if t1 - t0 < 1.0 or s1 <= s0:
        return None
    return (s1 - s0) / (t1 - t0)


def cap_seconds(hours: float, dollars: float, rate: float, spent_hours: float = 0.0) -> float:
    """The tighter of the time and dollar caps, less box time already spent."""
    if rate <= 0:
        raise ValueError("dollars per hour must be positive")
    return max(0.0, min(hours, dollars / rate) - spent_hours) * 3600.0


def fits(used_s: float, estimate_s: float, limit_s: float) -> bool:
    return used_s + estimate_s <= limit_s


def _env(arm: dict) -> dict:
    env = dict(os.environ)
    env.update(BLAS)
    env.update(arm.get("env") or {})
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    return env


# ./puffer and its config/fice.ini resolve from the PufferLib root (RUNNING_ON_GPU.md step 3).
TRAINER_CWD = ROOT / "third_party" / "PufferLib"


def _stream(argv: list[str], env: dict, log: Path,
            cwd: Path = ROOT) -> tuple[int, list[tuple[float, str]], float]:
    started = time.monotonic()
    lines: list[tuple[float, str]] = []
    proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace")
    for line in proc.stdout:
        lines.append((time.monotonic() - started, line))
    code = proc.wait()
    seconds = time.monotonic() - started
    with gzip.open(log, "wt", encoding="utf-8") as handle:
        handle.writelines(line for _, line in lines)
    return code, lines, seconds


def run_search(arm: dict, log: Path) -> dict:
    from tools.performance_bench import _bench_timing, frozen_reference, output_digest
    # stdout holds the digested rows and stderr the timing line; merging the
    # two pipes interleaves them, so they are read apart.
    started = time.monotonic()
    proc = subprocess.run(arm["prefix"] + arm["argv"], cwd=ROOT, env=_env(arm),
                          capture_output=True, text=True, check=False)
    seconds = time.monotonic() - started
    code = proc.returncode
    with gzip.open(log, "wt", encoding="utf-8") as handle:
        handle.write(proc.stdout or "")
        handle.write("--- stderr ---\n")
        handle.write(proc.stderr or "")
    digest = output_digest(proc.stdout or "") if code == 0 else None
    reference = frozen_reference()
    timing = _bench_timing(proc.stderr or "")
    median_ms = float(timing["begin_decide_median_ms"]) if "begin_decide_median_ms" in timing else None
    ok = code == 0 and digest == reference and median_ms
    return {"exit": code, "seconds": seconds, "requested": 200,
            "completed": 200 if ok else 0, "digest": digest, "digest_ok": digest == reference,
            "metric": (1000.0 / median_ms) if ok else None, "unit": "decisions/s (1/median begin+decide)",
            "timing": timing}


def run_trainer(arm: dict, log: Path, frozen: dict | None) -> dict:
    from tools.performance_bench import gpu_present
    updates = UPDATES[arm["workload"]]
    if not gpu_present():
        return {"exit": None, "seconds": 0.0, "requested": updates, "completed": 0,
                "metric": None, "reason": "refused: no GPU"}
    argv = arm["prefix"] + trainer_argv(f"14P1a-{arm['id']}", arm["overrides"],
                                        frozen if SEARCH_SPECS[arm["workload"]] else None)
    code, lines, seconds = _stream(argv, _env(arm), log, cwd=TRAINER_CWD)
    samples = trainer_samples(lines)
    done = round(samples[-1][1] / BATCH) if samples else 0
    nonfinite = any(NONFINITE_RE.search(line) for _, line in lines)
    sps = steady_sps(samples, WARMUP_UPDATES * BATCH)
    ok = code == 0 and done >= updates and not nonfinite and sps is not None
    return {"exit": code, "seconds": seconds, "argv": argv, "requested": updates,
            "completed": done if ok else 0, "nonfinite": nonfinite, "frames": len(samples),
            "metric": sps if ok else None, "unit": "agent steps/s after warm-up",
            "perf_counters": "not on the console; perf/ goes to the stats log only"}


def run_pipeline(arm: dict, out: Path, log: Path, trees: Path) -> dict:
    work = out / "pipeline" / arm["run_key"]
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    manifest = work / "manifest.json"
    manifest.write_text(json.dumps(arm["manifest"], indent=2) + "\n", encoding="utf-8")
    argv = arm["prefix"] + [sys.executable, "tools/bridge_queue.py", "--manifest", str(manifest),
                            "--out", str(work / "run"), "--trees", str(trees), "--workers", "1"]
    code, _, seconds = _stream(argv, _env(arm), log)
    rows = []
    for cell in arm["manifest"]["cells"]:
        path = work / "run" / "ck" / cell["name"] / "games.jsonl"
        if path.is_file():
            rows += [json.loads(line)["round_results"]
                     for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    games = sum(cell["games"] for cell in arm["manifest"]["cells"])
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() if rows else None
    ok = code == 0 and len(rows) == games
    return {"exit": code, "seconds": seconds, "requested": games, "completed": len(rows) if ok else 0,
            "digest": digest, "metric": games / seconds * 3600.0 if ok else None, "unit": "games/hour"}


def run_plan(plan: dict, out: Path, *, rate: float, spent_hours: float = 0.0,
             trees: Path = Path("/root/cells"), runner=None) -> dict:
    """Run every arm in schedule order. A finished record is not run again.

    Before a run starts, its estimate (the longest finished run of the same
    workload, else ESTIMATE_S) must fit inside the cap; otherwise it is
    recorded as skipped. ``runner(arm, log)`` replaces the real launch in tests."""
    out = Path(out)
    (out / "records").mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    limit = cap_seconds(plan["cap"]["hours"], plan["cap"]["dollars"], rate, spent_hours)
    frozen = None
    used = 0.0
    longest: dict[str, float] = {}
    summary = {"ran": 0, "resumed": 0, "skipped": [], "limit_s": limit}
    for arm, repeat in schedule(plan["arms"]):
        key = f"{arm['id']}-r{repeat}"
        path = out / "records" / f"{key}.json"
        if path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("status") != "skipped":
                used += float(record.get("seconds") or 0.0)
                longest[arm["workload"]] = max(longest.get(arm["workload"], 0.0),
                                               float(record.get("seconds") or 0.0))
                summary["resumed"] += 1
                continue
        estimate = longest.get(arm["workload"], ESTIMATE_S[arm["workload"]])
        base = {"arm": arm["id"], "repeat": repeat, "workload": arm["workload"],
                "setting": arm["setting"], "factor": arm["factor"], "threads": arm.get("threads"),
                "prefix": arm["prefix"], "env_delta": {**BLAS, **arm["env"]}}
        if not fits(used, estimate, limit):
            record = {**base, "status": "skipped", "reason":
                      f"cap: used {used:.0f}s + estimate {estimate:.0f}s > {limit:.0f}s"}
            path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
            summary["skipped"].append(key)
            continue
        log = out / "raw" / f"{key}.log.gz"
        if runner is not None:
            result = runner(arm, log)
        elif arm["workload"] == "search":
            result = run_search(arm, log)
        elif arm["workload"] == "pipeline":
            result = run_pipeline({**arm, "run_key": key}, out, log, trees)
        else:
            if SEARCH_SPECS[arm["workload"]] and frozen is None:
                from tools.performance_bench import gpu_present
                if gpu_present():
                    from tools.sweep import resolve_frozen_run
                    frozen = resolve_frozen_run(plan["frozen_run"], local_run)
                    if frozen.get("sha256") != plan["frozen_sha256"]:
                        raise SystemExit(f"14P.1a: frozen sha {frozen.get('sha256')} "
                                         f"is not {plan['frozen_sha256']}")
            result = run_trainer(arm, log, frozen)
        status = "ok" if result.get("metric") is not None else "failed"
        record = {**base, **result, "status": status, "raw": str(log)}
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        seconds = float(result.get("seconds") or 0.0)
        used += seconds
        longest[arm["workload"]] = max(longest.get(arm["workload"], 0.0), seconds)
        summary["ran"] += 1
    summary["used_s"] = used
    (out / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


# ---------------------------------------------------------------- scoring

GAIN = 0.05


def baseline_arm(workload: str) -> str:
    return {"search": "search-t1", "pipeline": "pipeline"}.get(workload, f"{workload}-auto")


def score(out: Path) -> dict:
    """Result matrix and the declared per-workload rule.

    An arm is scored only when every planned repeat finished with its full
    work and a good digest. A setting is recommended over the workload's
    baseline only when its slowest repeat beats the baseline's fastest and
    its median is at least 5% higher. Otherwise the verdict is no-change.
    """
    out = Path(out)
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    records: dict[str, list[dict]] = {}
    for path in sorted((out / "records").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        records.setdefault(record["arm"], []).append(record)
    matrix = []
    for arm in plan["arms"]:
        rows = records.get(arm["id"], [])
        values = [row["metric"] for row in rows if row.get("status") == "ok"]
        complete = len(values) == arm["repeats"]
        digests = {row.get("digest") for row in rows if row.get("status") == "ok"}
        matrix.append({
            "arm": arm["id"], "workload": arm["workload"], "setting": arm["setting"],
            "factor": arm["factor"], "threads": arm.get("threads"),
            "oversubscribed": arm.get("oversubscribed", False),
            "unit": next((row.get("unit") for row in rows if row.get("unit")), None),
            "repeats": arm["repeats"], "ok": len(values),
            "skipped": sum(row.get("status") == "skipped" for row in rows),
            "median": statistics.median(values) if values else None,
            "min": min(values) if values else None, "max": max(values) if values else None,
            "digest_consistent": len(digests) <= 1, "scored": complete and len(digests) <= 1,
        })
    by_arm = {row["arm"]: row for row in matrix}
    verdicts = {}
    for workload in ORDER:
        base = by_arm.get(baseline_arm(workload))
        if base is None or not base["scored"]:
            verdicts[workload] = {"verdict": "no-change", "reason": "baseline not complete"}
            continue
        best = None
        for row in matrix:
            if row["workload"] != workload or row["arm"] == base["arm"] or not row["scored"]:
                continue
            gain = row["median"] / base["median"] - 1.0
            if row["min"] > base["max"] and gain >= GAIN and (best is None or gain > best[1]):
                best = (row["arm"], gain)
        if best is None:
            verdicts[workload] = {"verdict": "no-change", "baseline": base["arm"],
                                  "reason": "no arm beat the baseline on every repeat by 5% or more"}
        else:
            verdicts[workload] = {"verdict": "adopt", "arm": best[0], "gain": best[1],
                                  "baseline": base["arm"]}
    result = {"rule": f"slowest repeat > baseline fastest and median gain >= {GAIN:.0%}",
              "matrix": matrix, "verdicts": verdicts,
              "note": "One host. A verdict is for this host type only."}
    (out / "matrix.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def host_prepare() -> dict:
    text = subprocess.run(["lscpu", "-p=CPU,CORE"], capture_output=True, text=True, check=False)
    if text.returncode != 0:
        raise RuntimeError(text.stderr.strip() or "lscpu failed")
    return prepare(sorted(os.sched_getaffinity(0)), read_host_quota(), text.stdout)


def smoke() -> None:
    """On this VM: the search arm at one repeat, end to end, with a fake rate,
    and a trainer arm that must refuse without a GPU."""
    import tempfile
    plan = host_prepare()
    if plan["launch"]:
        raise SystemExit("14P.1a: prepare launched work")
    search = next(arm for arm in plan["arms"] if arm["id"] == "search-t1")
    plain = next(arm for arm in plan["arms"] if arm["id"] == "plain-auto")
    small = dict(plan, arms=[dict(search, repeats=1), dict(plain, repeats=1)])
    with tempfile.TemporaryDirectory() as tmp:
        summary = run_plan(small, Path(tmp), rate=2.0)
        result = score(Path(tmp))
        rows = {row["arm"]: row for row in result["matrix"]}
        if not rows["search-t1"]["scored"]:
            raise SystemExit(f"14P.1a: the search arm did not score ({rows['search-t1']})")
        refused = json.loads((Path(tmp) / "records" / "plain-auto-r0.json").read_text())
        if refused.get("reason") != "refused: no GPU" and refused.get("status") != "ok":
            raise SystemExit(f"14P.1a: trainer arm did not refuse ({refused})")
    print(f"14P.1a smoke ok: search {rows['search-t1']['median']:.1f} decisions/s, "
          f"cap {summary['limit_s']:.0f}s at $2/h, trainer {refused.get('reason') or refused['status']}, "
          f"{len(plan['arms'])} arms planned, auto {plan['auto']['threads']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="14P.1a topology screen.")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--run", type=Path, metavar="PLAN")
    parser.add_argument("--score", type=Path, metavar="OUT")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--dollars-per-hour", type=float)
    parser.add_argument("--spent-hours", type=float, default=0.0,
                        help="box time already used before this run (setup, earlier sessions)")
    parser.add_argument("--trees", type=Path, default=Path("/root/cells"))
    args = parser.parse_args(argv)
    if args.smoke:
        smoke()
        return 0
    if args.score:
        print(json.dumps(score(args.score)["verdicts"], indent=2))
        return 0
    if args.run:
        if args.out is None or args.dollars_per_hour is None:
            parser.error("--run needs --out and --dollars-per-hour")
        plan = json.loads(args.run.read_text(encoding="utf-8"))
        summary = run_plan(plan, args.out, rate=args.dollars_per_hour,
                           spent_hours=args.spent_hours, trees=args.trees)
        score(args.out)
        print(json.dumps(summary))
        return 0
    if not args.prepare:
        parser.error("--prepare, --run, --score or --smoke")
    text = json.dumps(host_prepare(), indent=2) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
