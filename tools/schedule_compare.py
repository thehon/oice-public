#!/usr/bin/env python3
"""14P.2c prep. Paired fixed-work plan and scorer. It does not run or rent.

The limits in eval/research/14P.2c/limits.json are frozen before any
measurement. Half-search wall time is the adoption test. Plain and full
search may not regress past their frozen ratios. Two sessions have to
agree. A digest mismatch, a missing session, or no half-search gain
keeps today's scheduler.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LIMITS_PATH = ROOT / "eval" / "research" / "14P.2c" / "limits.json"
WORKLOADS = ("plain", "full", "half")
# Half is a half share of the full budget, not a half budget. Every env
# searching at 3,4,8 is a balanced load and gives the pool nothing to steal.
SEARCH = {"plain": None, "full": "3,4,16,4,1", "half": "3,4,16,4,1"}
SHARE = {"half": "0.5"}
UPDATES = {"plain": 60, "full": 12, "half": 12}
AGENTS = 8192
HORIZON = 64
BUFFERS = 4
BATCH = AGENTS * HORIZON
WARMUP_UPDATES = 2
SHIP = "s41c-ctl-d14-s101@99614720"
SHIP_SHA = "c13cbd374297e19e6f40f4f7b8127547da9bc30858b030c7a64b57142b9590d5"
UNRESOLVED = "<resolved on the box>"
STEPS_RE = re.compile(r"\bSteps\b\s+([\d.]+[KMBT]?)")
FROZEN_ON_RE = re.compile(
    r"frozen_search on (\d+,\d+,\d+,\d+,\d+) envs (\d+) seats (\d+)/(\d+) owner sha ([0-9a-f]+)")
SERVED_RE = re.compile(r"fail=(\d+)\s+rollouts=\d+\s+served=([0-9.]+)")
METRIC_RE = re.compile(r"^(perf/\S+)\s*=\s*([0-9.eE+-]+)\s*$")
ASYNC_RE = re.compile(r"^base\.async\s*=\s*([01])\s*$")
RSS_RE = re.compile(r"VmHWM:\s*(\d+)\s*kB")


def frozen_limits() -> dict:
    text = json.loads(LIMITS_PATH.read_text(encoding="utf-8"))
    expected = {
        "half_min_median_speedup": 1.05,
        "plain_max_wall_ratio": 1.05,
        "full_max_wall_ratio": 1.05,
        "sessions_required": 2,
        "repeats": 2,
    }
    for key, value in expected.items():
        if text.get(key) != value:
            raise SystemExit(f"14P.2c: limits.json {key} is {text.get(key)!r}, frozen at {value}")
    return text


def _overrides(workload: str, pool: int) -> dict:
    overrides = {
        "train.total_timesteps": str(UPDATES[workload] * BATCH),
        "vec.total_agents": str(AGENTS),
        "train.horizon": str(HORIZON),
        "vec.num_buffers": "4",
        "vec.num_threads": "auto",
        "vec.buffer_profile": "1",
        "vec.schedule_pool": str(pool),
        "selfplay.eval_bot_games": "0",
        "selfplay.eval_games": "0",
        "base.eval_episodes": "0",
    }
    spec = SEARCH[workload]
    if spec:
        overrides["selfplay.frozen_search"] = spec
        overrides["selfplay.frozen_run"] = SHIP
        overrides["vec.hist_policy_percent"] = "1.0"
        if workload in SHARE:
            overrides["selfplay.frozen_search_share"] = SHARE[workload]
        from tools.sweep import frozen_override_problem
        problem = frozen_override_problem({**overrides, "vec.num_threads": "auto"})
        if problem:
            raise SystemExit(f"14P.2c {workload}: {problem}")
    return overrides


def _argv(workload: str, pool: int) -> list[str]:
    from tools.sweep import train_command
    spec = SEARCH[workload]
    line = train_command(
        f"14P2c-{workload}-pool{pool}", _overrides(workload, pool),
        frozen_path=UNRESOLVED if spec else None,
        frozen_sha256=SHIP_SHA if spec else None)
    return shlex.split(line)


def prepare() -> dict:
    """The plan only. Nothing is launched."""
    limits = frozen_limits()
    arms = []
    for workload in WORKLOADS:
        for pool in (0, 1):
            arms.append({
                "id": f"{workload}-pool{pool}",
                "workload": workload,
                "pool": pool,
                "repeats": limits["repeats"],
                "updates": UPDATES[workload],
                "argv": _argv(workload, pool),
            })
    return {
        "limits": {key: limits[key] for key in (
            "half_min_median_speedup", "plain_max_wall_ratio", "full_max_wall_ratio",
            "sessions_required", "repeats")},
        "sessions_required": limits["sessions_required"],
        "arms": arms,
        "frozen_run": SHIP,
        "frozen_sha256": SHIP_SHA,
        "launch": False,
        "note": "Half is share 0.5 of the full budget. The reviewer resolves the frozen path and runs two sessions.",
    }


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2


def _matching(records: list[dict], workload: str, pool: int, session: str) -> list[dict]:
    return [row for row in records
            if row.get("workload") == workload and int(row.get("pool")) == pool
            and row.get("session") == session]


def _arm_rows(records: list[dict], workload: str, pool: int, session: str) -> list[dict]:
    return [row for row in _matching(records, workload, pool, session)
            if row.get("exit") == 0 and row.get("completed") == row.get("requested")
            and row.get("requested", 0) >= 1 and not row.get("reason")]


def _locality(rows: list[dict]) -> dict:
    per_frame = [row["steals_per_frame"] for row in rows if row.get("steals_per_frame") is not None]
    share = [row["off_home_share"] for row in rows if row.get("off_home_share") is not None]
    steals = sum(float(row.get("schedule_steals") or 0) for row in rows)
    steps = sum(float(row.get("schedule_steps") or 0) for row in rows)
    off = sum(float(row.get("schedule_off_home") or 0) for row in rows)
    frames = sum(float(row.get("frames") or 0) for row in rows)
    return {
        "steals_per_frame": _median(per_frame) if per_frame else ((steals / frames) if frames else None),
        "off_home_share": _median(share) if share else ((off / steps) if steps else None),
        "useful_s": _median([float(row["useful_s"]) for row in rows]) if rows else None,
        "wait_s": _median([float(row["wait_s"]) for row in rows]) if rows else None,
        "rss_mb": _median([float(row["rss_mb"]) for row in rows]) if rows else None,
        "search_served": _median([float(row.get("search_served") or 0) for row in rows]) if rows else None,
        "async_lag_updates": sorted({row.get("async_lag_updates") for row in rows}),
    }


def _pair(records: list[dict], workload: str, session: str, repeats: int) -> dict:
    refused = [row.get("reason") for row in
               _matching(records, workload, 0, session) + _matching(records, workload, 1, session)
               if row.get("reason")]
    if refused:
        return {"ok": False, "reason": f"{workload} session {session}: {refused[0]}"}
    off = _arm_rows(records, workload, 0, session)
    pool = _arm_rows(records, workload, 1, session)
    if len(off) != repeats or len(pool) != repeats:
        return {"ok": False, "reason": f"{workload} session {session} is incomplete"}
    digests = {row.get("digest") for row in off + pool}
    if len(digests) != 1 or None in digests:
        return {"ok": False, "reason": f"{workload} session {session} digests differ"}
    lags = {row.get("async_lag_updates") for row in off + pool}
    if len(lags) != 1:
        return {"ok": False, "reason": f"{workload} session {session} async lag differs"}
    off_s = [float(row["seconds"]) for row in off]
    pool_s = [float(row["seconds"]) for row in pool]
    return {
        "ok": True,
        "off_median_s": _median(off_s),
        "pool_median_s": _median(pool_s),
        "off_fastest_s": min(off_s),
        "pool_slowest_s": max(pool_s),
        "speedup": _median(off_s) / _median(pool_s),
        "wall_ratio": _median(pool_s) / _median(off_s),
        "digest": next(iter(digests)),
        "wall_median_s": _median([float(row["wall_s"]) for row in off + pool
                                  if row.get("wall_s") is not None]) if any(
                                      row.get("wall_s") is not None for row in off + pool) else None,
        "pool_report": _locality(pool),
        "off_report": _locality(off),
    }


def score_records(records: list[dict], limits: dict | None = None) -> dict:
    limits = limits or frozen_limits()
    sessions = sorted({row.get("session") for row in records if row.get("session")})
    report = {"limits": {key: limits[key] for key in (
        "half_min_median_speedup", "plain_max_wall_ratio", "full_max_wall_ratio",
        "sessions_required", "repeats")}, "sessions": {}}
    needed = int(limits["sessions_required"])
    repeats = int(limits["repeats"])
    if len(sessions) < needed:
        report["verdict"] = "retain"
        report["reason"] = f"{len(sessions)} session(s); {needed} are required"
        return report
    adopt = True
    reasons = []
    for session in sessions[:needed]:
        pairs = {}
        for workload in WORKLOADS:
            pair = _pair(records, workload, session, repeats)
            pairs[workload] = pair
            if not pair["ok"]:
                adopt = False
                reasons.append(pair["reason"])
        if all(pairs[w]["ok"] for w in WORKLOADS):
            half = pairs["half"]
            half_ok = (half["speedup"] >= limits["half_min_median_speedup"]
                       and half["pool_slowest_s"] < half["off_fastest_s"])
            plain_ok = pairs["plain"]["wall_ratio"] <= limits["plain_max_wall_ratio"]
            full_ok = pairs["full"]["wall_ratio"] <= limits["full_max_wall_ratio"]
            if not half_ok:
                adopt = False
                reasons.append(f"{session} half speedup {half['speedup']:.3f}")
            if not plain_ok:
                adopt = False
                reasons.append(f"{session} plain wall ratio {pairs['plain']['wall_ratio']:.3f}")
            if not full_ok:
                adopt = False
                reasons.append(f"{session} full wall ratio {pairs['full']['wall_ratio']:.3f}")
        report["sessions"][session] = pairs
    report["verdict"] = "adopt" if adopt else "retain"
    report["reason"] = "half-search gain with plain and full inside the frozen limits" if adopt else "; ".join(reasons)
    return report


def searched_counts(agents: int, buffers: int, searched: int) -> list[int]:
    total = agents // 2
    per = total // buffers
    counts = []
    for buf in range(buffers):
        start = buf * per
        counts.append(sum(1 for env in range(start, start + per) if env < searched))
    return counts


def training_digest(facts: dict) -> str:
    counts = ",".join(str(item) for item in facts["searched_counts"])
    return (
        f"steps={facts['completed']}/{facts['requested']}"
        f";agents={facts['agents']};horizon={facts['horizon']};buffers={facts['buffers']}"
        f";spec={facts['spec'] or '-'};envs={facts['envs']};seats={facts['seats']}"
        f";sha={facts['sha'] or '-'};counts={counts}"
    )


def _body(line: str) -> str:
    stamp, sep, rest = line.strip().partition(" ")
    try:
        float(stamp)
    except ValueError:
        return line.strip()
    return rest if sep else line.strip()


def _section(text: str, name: str) -> list[str]:
    rows = []
    inside = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            inside = stripped == f"[{name}]"
            continue
        if inside and stripped:
            rows.append(stripped)
    return rows


def _mean_metric(ini: str, key: str) -> float | None:
    """Mean of a [metrics] line. Values are the trainer's binned means, key = v1,v2,."""
    prefix = key + " "
    for line in _section(ini, "metrics"):
        if line.startswith(prefix) or line.startswith(key + "="):
            _, _, rest = line.partition("=")
            values = [float(item) for item in rest.split(",") if item.strip()]
            if values:
                return sum(values) / len(values)
    return None


def _async_lag(ini: str) -> int | None:
    """base.async in default.ini. 1 is Cleanba's one-update actor lag."""
    for line in _section(ini, "base"):
        if line.startswith("async"):
            _, _, rest = line.partition("=")
            return 1 if float(rest.strip().split(",")[0]) != 0 else 0
    return None


def _samples(text: str) -> list[tuple[float, float]]:
    from tools.box_collect import _unabbrev
    samples = []
    for line in text.splitlines():
        stamp, _, rest = line.partition(" ")
        try:
            when = float(stamp)
        except ValueError:
            continue
        found = STEPS_RE.findall(rest)
        if found:
            samples.append((when, _unabbrev(found[-1])))
    return samples


def post_warmup_seconds(samples: list[tuple[float, float]], batch: int) -> float | None:
    """Seconds from the end of update 2 to the last update. Updates 1 and 2 are warm-up."""
    start = WARMUP_UPDATES * batch
    late = [item for item in samples if item[1] >= start]
    if len(late) < 2:
        return None
    begin, end = late[0][0], late[-1][0]
    if end <= begin:
        return None
    return end - begin


UNIT = ("seconds from the first Steps reading at or above 2 updates to the last; "
        "an abbreviated Steps value can place that start at update 3")


def parse_log(console: str, ini: str = "", *, workload: str, pool: int, updates: int,
              agents: int = AGENTS, horizon: int = HORIZON, buffers: int = BUFFERS) -> dict:
    """Console plus the run ini. The digest is the facts that must not move."""
    reasons = []
    on = FROZEN_ON_RE.search(console)
    spec = envs = seats = sha = None
    searched = 0
    if on:
        spec, envs_s, seat0, seat1, sha = on.groups()
        envs = int(envs_s)
        seats = f"{seat0}/{seat1}"
        searched = envs
    elif workload != "plain":
        reasons.append("missing frozen_search on")
    served = SERVED_RE.findall(console)
    fail = int(served[-1][0]) if served else None
    served_share = float(served[-1][1]) if served else None
    if workload != "plain":
        if served_share is None or abs(served_share - 1.0) > 1e-9 or fail != 0:
            reasons.append(f"served {served_share} fail {fail}")
    steps_mean = _mean_metric(ini, "perf/schedule_steps")
    if pool == 0 and steps_mean not in (None, 0.0):
        reasons.append("off arm reported perf/schedule_steps")
    if pool == 1 and steps_mean is None:
        reasons.append("pool arm omitted perf/schedule_steps")
    lag = _async_lag(ini)
    if lag is None:
        reasons.append("missing base.async")
    samples = _samples(console)
    seconds = post_warmup_seconds(samples, agents * horizon)
    if seconds is None:
        reasons.append("no post-warmup interval")
    last_steps = samples[-1][1] if samples else 0
    completed = int(round(last_steps / (agents * horizon))) if samples else 0
    if completed != updates:
        reasons.append(f"completed {completed} of {updates}")
    counts = searched_counts(agents, buffers, searched)
    facts = {
        "completed": completed, "requested": updates, "agents": agents,
        "horizon": horizon, "buffers": buffers, "spec": spec, "envs": searched,
        "seats": seats or "0/0", "sha": sha, "searched_counts": counts,
    }
    useful = _mean_metric(ini, "perf/buffer_useful_sum")
    ready = _mean_metric(ini, "perf/buffer_ready_sum")
    barrier = _mean_metric(ini, "perf/buffer_barrier_ms")
    steals = _mean_metric(ini, "perf/schedule_steals")
    off_home = _mean_metric(ini, "perf/schedule_off_home")
    waits = _mean_metric(ini, "perf/schedule_waits")
    frames = _mean_metric(ini, "perf/buffer_frames")
    rss = [int(item) for item in RSS_RE.findall(console)]
    wall = re.search(r"process_wall_s\s+([0-9.]+)", console)
    record = {
        "workload": workload, "pool": pool, "exit": 0 if not reasons else 1,
        "reason": reasons[0] if reasons else None,
        "unit": UNIT,
        "seconds": seconds or 0.0,
        "wall_s": float(wall.group(1)) if wall else None,
        "requested": updates, "completed": completed if not reasons else 0,
        "digest": training_digest(facts),
        "agents": agents, "horizon": horizon, "buffers": buffers,
        "searched_counts": counts, "spec": spec, "envs": searched,
        "seats": seats, "sha": sha,
        "useful_s": None if useful is None else useful / 1000.0,
        "wait_s": None if ready is None else ready / 1000.0 + (barrier or 0.0) / 1000.0,
        "search_served": served_share,
        "search_fail": fail,
        "async_lag_updates": lag,
        "schedule_steals": steals,
        "schedule_steps": steps_mean,
        "schedule_off_home": off_home,
        "schedule_waits": waits,
        "frames": frames,
        "steals_per_frame": (steals / frames) if steals is not None and frames else None,
        "off_home_share": (off_home / steps_mean) if off_home is not None and steps_mean else None,
        "perf_are_means": True,
        "rss_mb": (max(rss) / 1024.0) if rss else None,
    }
    return record


def abab(arms: list[dict]) -> list[tuple[dict, int]]:
    """Off, pool, off, pool inside each workload."""
    by_id = {arm["id"]: arm for arm in arms}
    order = []
    for workload in WORKLOADS:
        off = by_id[f"{workload}-pool0"]
        pool = by_id[f"{workload}-pool1"]
        for repeat in range(int(off["repeats"])):
            order.append((off, repeat))
            order.append((pool, repeat))
    return order


def resolve_frozen(plan: dict, path: str | None) -> str:
    if not path or path == UNRESOLVED or "<resolved" in path:
        raise SystemExit("14P.2c: frozen path is unresolved")
    file = Path(path)
    if not file.is_file():
        raise SystemExit(f"14P.2c: frozen path {path} is missing")
    digest = hashlib.sha256(file.read_bytes()).hexdigest()
    if digest != plan["frozen_sha256"]:
        raise SystemExit(f"14P.2c: frozen sha {digest} is not {plan['frozen_sha256']}")
    return str(file.resolve())


def _poll_rss(pid: int) -> float | None:
    try:
        text = Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return None
    match = RSS_RE.search(text)
    return int(match.group(1)) / 1024.0 if match else None


# ./puffer and its config resolve from the PufferLib root, as in 14P.1a; the
# run ini is written under that root's logs/<env_name>/.
TRAINER_CWD = ROOT / "third_party" / "PufferLib"


def _stream(argv: list[str], log: Path) -> tuple[int, str, float, float | None]:
    log.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    peak = None
    chunks = []
    proc = subprocess.Popen(argv, cwd=TRAINER_CWD, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace")
    assert proc.stdout is not None
    with log.open("w", encoding="utf-8") as handle:
        for line in proc.stdout:
            stamp = time.monotonic() - started
            stamped = f"{stamp:.6f} {line}"
            handle.write(stamped)
            chunks.append(stamped)
            rss = _poll_rss(proc.pid)
            if rss is not None:
                peak = rss if peak is None else max(peak, rss)
        code = proc.wait()
    wall = time.monotonic() - started
    return code, "".join(chunks), wall, peak


def run_session(plan: dict, out: Path, session: str, *, gpu_present, frozen_path: str | None = None,
                runner=None) -> None:
    """One box session. Refuses without a GPU. Does not rent."""
    if not gpu_present():
        raise SystemExit("14P.2c: refused: no GPU")
    search = any(SEARCH[arm["workload"]] for arm in plan["arms"])
    resolved = resolve_frozen(plan, frozen_path) if search else None
    out = Path(out)
    (out / "records").mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    for arm, repeat in abab(plan["arms"]):
        argv = list(arm["argv"])
        if resolved is not None and UNRESOLVED in " ".join(argv):
            # Reviewer: substitute inside the flag; replacing the whole token
            # left a bare path that the trainer refused (box 2026-11-09).
            argv = [item.replace(UNRESOLVED, resolved) for item in argv]
        run_id = f"14P2c-{session}-{arm['id']}-r{repeat}"
        argv = [item if not item.startswith("--base.run_id=") else f"--base.run_id={run_id}"
                for item in argv]
        log = out / "raw" / f"{session}-{arm['id']}-r{repeat}.log"
        ini_copy = out / "raw" / f"{session}-{arm['id']}-r{repeat}.ini"
        if runner is None:
            code, text, wall, rss = _stream(argv, log)
            ini_path = TRAINER_CWD / "logs" / "fice" / f"{run_id}.ini"
            ini_text = ini_path.read_text(encoding="utf-8") if ini_path.is_file() else ""
        else:
            code, text, wall, rss, ini_text = runner(arm, repeat, log)
        ini_copy.write_text(ini_text, encoding="utf-8")
        record = parse_log(text, ini_text, workload=arm["workload"], pool=arm["pool"],
                           updates=arm["updates"])
        record.update({"session": session, "repeat": repeat, "arm": arm["id"], "argv": argv,
                       "wall_s": wall, "raw": str(log)})
        if rss is not None:
            record["rss_mb"] = rss
        if code != 0:
            record["exit"] = code
            record["reason"] = record.get("reason") or f"exit {code}"
            record["completed"] = 0
        path = out / "records" / f"{session}-{arm['id']}-r{repeat}.json"
        path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="14P.2c plan and scorer")
    parser.add_argument("--prepare", type=Path, help="write plan.json here and launch nothing")
    parser.add_argument("--score", type=Path, help="score records/*.json in this directory")
    parser.add_argument("--run", type=Path, help="run one session into this directory")
    parser.add_argument("--session", help="session name for --run")
    parser.add_argument("--frozen-path", help="resolved s41c checkpoint for --run")
    args = parser.parse_args(argv)
    if args.prepare:
        payload = prepare()
        args.prepare.mkdir(parents=True, exist_ok=True)
        (args.prepare / "plan.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"14P.2c plan: {len(payload['arms'])} arms, launch {payload['launch']}")
        return 0
    if args.score:
        records = [json.loads(path.read_text(encoding="utf-8"))
                   for path in sorted((args.score / "records").glob("*.json"))]
        result = score_records(records)
        (args.score / "matrix.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(result["verdict"])
        return 0
    if args.run:
        if not args.session:
            parser.error("--run requires --session")
        plan_path = args.run / "plan.json"
        plan = json.loads(plan_path.read_text(encoding="utf-8")) if plan_path.is_file() else prepare()
        from tools.performance_bench import gpu_present
        run_session(plan, args.run, args.session, gpu_present=gpu_present,
                    frozen_path=args.frozen_path)
        print(f"14P.2c session {args.session}")
        return 0
    parser.error("choose --prepare, --score or --run")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
