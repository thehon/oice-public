#!/usr/bin/env python3
"""14P.0d. A game-level queue for a bridge block.

A cell's games are independent once ``--per-game-seed`` is on, so workers
can pull (cell, index) tasks. The runner does not rent a machine. Legacy
``eval_bridge`` cells, which keep one continuing RNG stream, are not
queued through this tool.
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from bridge.agent import per_game_seed

ROOT = Path(__file__).resolve().parent.parent

# The same paths the 14.0b and 14.2b cell trees delete.
BLACKMAMBA = (
    "third_party/comp_ais/BlackMamba.jar",
    "third_party/comp_ais/BlackMamba",
    "third_party/FightingICE7.1/data/ai/BlackMamba.jar",
    "third_party/FightingICE7.1/data/ai/BlackMamba",
)
LOG_DIR = "third_party/FightingICE7.1/log"

# eval_bridge starts one JVM per invocation. A chunk of games shares that
# process when the opponent is a checkpoint. Jar opponents that reset their
# model still restart inside the process. The chunk size is the manifest's.
JVM_NOTE = "one eval_bridge process per task; chunk games share that process"


def default_cost(cell: dict) -> int:
    text = " ".join(str(part) for part in (cell.get("args") or []))
    if "robust" in text:
        return 3
    if "--search" in text or "--opponent-search" in text:
        return 2
    return 1


def tasks_for(manifest: dict) -> list[dict]:
    """One task per chunk, longest expected cost first."""
    tasks = []
    for cell in manifest.get("cells") or []:
        name = cell.get("name")
        if not name:
            raise ValueError("a cell needs a name")
        games = int(cell["games"])
        chunk = int(cell.get("chunk") or DEFAULT_CHUNK)
        if games < 1 or chunk < 1:
            raise ValueError(f"{name}: games and chunk must be >= 1")
        cost = int(cell["cost"]) if "cost" in cell else default_cost(cell)
        start = 0
        while start < games:
            end = min(start + chunk, games)
            tasks.append({
                "cell": name,
                "kind": cell.get("kind") or "lock",
                "seed": int(cell["seed"]),
                "args": [str(part) for part in (cell.get("args") or [])],
                "games": games,
                "start": start,
                "end": end,
                "cost": cost,
            })
            start = end
    tasks.sort(key=lambda item: (-item["cost"], item["cell"], item["start"]))
    return tasks


def partition(tasks: list[dict], hosts: list[str] | None, host: str | None) -> list[dict]:
    """Stride the already-sorted list. The same host always gets the same tasks."""
    if not hosts:
        return list(tasks)
    if host not in hosts:
        raise ValueError(f"host {host!r} is not in {hosts}")
    index = hosts.index(host)
    return [task for i, task in enumerate(tasks) if i % len(hosts) == index]


def disk_fraction(path: Path) -> float:
    usage = shutil.disk_usage(path)
    if usage.total <= 0:
        return 0.0
    return usage.used / usage.total


def _inside(path: Path, parent: Path) -> bool:
    path = path.resolve()
    parent = parent.resolve()
    return path == parent or parent in path.parents


def physical_cores() -> list[str]:
    """One entry per physical core the process may use, siblings joined.

    ``lscpu -p=CPU,CORE`` grouped by core, kept only when every logical CPU
    of that core is in ``os.sched_getaffinity``. The same mapping as
    ``eval/research/14.2b/run.sh``.
    """
    listed = subprocess.run(
        ["lscpu", "-p=CPU,CORE"], capture_output=True, text=True, check=False)
    if listed.returncode != 0:
        raise RuntimeError(listed.stderr.strip() or "lscpu failed")
    allowed = os.sched_getaffinity(0)
    groups: dict[int, list[int]] = {}
    for line in listed.stdout.splitlines():
        if not line or line.startswith("#"):
            continue
        cpu_text, core_text = line.split(",")
        groups.setdefault(int(core_text), []).append(int(cpu_text))
    cores = []
    for core in sorted(groups):
        cpus = sorted(groups[core])
        if all(cpu in allowed for cpu in cpus):
            cores.append(",".join(str(cpu) for cpu in cpus))
    return cores


def hardlink_tree(source: Path, dest: Path, exclude: list[Path] | None = None) -> None:
    """Hardlink a cell tree and drop BlackMamba, the log dir, and excluded outputs."""
    source = Path(source).resolve()
    dest = Path(dest).resolve()
    if _inside(dest, source):
        raise ValueError(f"trees path {dest} is inside {source}")
    skipped = [Path(path).resolve() for path in (exclude or [])]
    if dest.exists():
        shutil.rmtree(dest)

    def ignore(directory, names):
        ignored = {"BlackMamba", "BlackMamba.jar"}
        here = Path(directory)
        for name in names:
            full = (here / name).resolve()
            if any(full == item or item in full.parents or _inside(full, item) for item in skipped):
                ignored.add(name)
        return ignored

    shutil.copytree(source, dest, copy_function=os_link, symlinks=True, ignore=ignore)
    for relative in (*BLACKMAMBA, LOG_DIR):
        target = dest / relative
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        elif target.exists() or target.is_symlink():
            target.unlink()


def os_link(src, dst):
    import os
    os.link(src, dst)


def _done_path(out: Path, task: dict) -> Path:
    return out / "done" / task["cell"] / f"{task['start']}.json"


def _load_done(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    return payload


def _write_progress(out: Path, progress: dict) -> None:
    path = out / "progress.json"
    path.write_text(json.dumps(progress, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _rows_cover(cell: str, games: int, out: Path) -> list[dict] | None:
    rows = []
    for path in sorted((out / "done" / cell).glob("*.json")) if (out / "done" / cell).is_dir() else []:
        payload = _load_done(path)
        if payload is None or payload.get("status") != "ok":
            continue
        rows.extend(payload.get("rows") or [])
    by_index = {}
    for row in rows:
        index = row.get("game_index")
        if not isinstance(index, int):
            return None
        by_index[index] = row
    if sorted(by_index) != list(range(games)):
        return None
    return [by_index[index] for index in range(games)]


def assemble(manifest: dict, out: Path) -> dict:
    """Write each cell's JSONL in game_index order. A gap leaves the cell incomplete."""
    report = {}
    for cell in manifest["cells"]:
        name = cell["name"]
        rows = _rows_cover(name, int(cell["games"]), out)
        if rows is None:
            report[name] = "incomplete"
            continue
        path = out / "ck" / name / "games.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows),
                        encoding="utf-8")
        report[name] = "complete"
    return report


def _play_once(task: dict, port: int, play) -> list[dict]:
    rows = play(task, port)
    if not isinstance(rows, list) or len(rows) != task["end"] - task["start"]:
        raise RuntimeError(f"{task['cell']} {task['start']}: play did not return its games")
    for offset, row in enumerate(rows):
        if row.get("game_index") != task["start"] + offset:
            raise RuntimeError(f"{task['cell']}: row index is not {task['start'] + offset}")
    return rows


def _eta(progress: dict, durations: list[float], started: float, total: int) -> None:
    done = len(durations)
    left = total - progress["done"] - progress["failed"]
    if done <= 0:
        progress["eta_s"] = None
        return
    progress["eta_s"] = (sum(durations) / done) * max(left, 0)


def run_block(manifest: dict, out: Path, *, workers: int = 1, hosts: list[str] | None = None,
              host: str | None = None, play=None, disk=None, disk_limit: float = 0.85,
              port_base: int = 34000, cores: list[str] | None = None,
              tree_source: Path | None = None, trees_root: Path | None = None) -> dict:
    """Pull this host's tasks. A finished done-file is not played again.

    ``play(task, port)`` returns one row per game in the chunk. The default
    play is not used by the smoke; a caller that wants Java passes one.
    ``disk(path)`` returns the used fraction. Above ``disk_limit`` the runner
    stops taking new tasks.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if play is None:
        raise ValueError("play is required; this runner does not launch Java on its own")
    if workers < 1:
        raise ValueError("workers must be >= 1")
    mine = partition(tasks_for(manifest), hosts, host)
    disk_fn = disk or (lambda path: disk_fraction(path))
    progress = {
        "done": 0, "failed": 0, "running": 0, "skipped": 0, "stopped": None,
        "jvm": JVM_NOTE, "host": host, "cells": {},
    }
    lock = threading.Lock()
    started = time.monotonic()
    durations: list[float] = []
    for cell in manifest["cells"]:
        progress["cells"][cell["name"]] = {
            "done": 0, "failed": 0, "running": 0, "games": int(cell["games"]),
        }
    trees: list[Path] = []
    if tree_source is not None and mine:
        fraction = disk_fn(out)
        progress["disk_fraction"] = fraction
        if fraction > disk_limit:
            progress["stopped"] = "disk"
            _write_progress(out, progress)
            progress["assembled"] = assemble(manifest, out)
            return progress
        if trees_root is None:
            raise ValueError("trees_root is required and must sit outside the source tree")
        if cores is not None and len(cores) < workers * 2:
            raise RuntimeError(
                f"need {workers * 2} physical cores and {len(cores)} are available")
        trees = _worker_trees(Path(tree_source), trees_root, workers, exclude=[out])
    pending = []
    for task in mine:
        previous = _load_done(_done_path(out, task))
        if previous is not None and previous.get("status") == "ok":
            progress["skipped"] += 1
            progress["done"] += 1
            progress["cells"][task["cell"]]["done"] += 1
            continue
        pending.append(task)

    stop = threading.Event()
    slots: queue.Queue[int] = queue.Queue()
    for slot in range(workers):
        slots.put(slot)

    def finish(task):
        if stop.is_set():
            return
        slot = slots.get()
        try:
            port = port_base + slot * 2
            kind = task.get("kind") or "lock"
            owned, jvm = _bind_slot(cores, slot, kind)
            tree = trees[slot] if trees else None
            _finish_held(task, port, owned, jvm, tree, slot)
        finally:
            slots.put(slot)

    def _finish_held(task, port, owned, jvm, tree, slot):
        if stop.is_set():
            return
        fraction = disk_fn(out)
        with lock:
            progress["disk_fraction"] = fraction
            if fraction > disk_limit:
                progress["stopped"] = "disk"
                stop.set()
                _write_progress(out, progress)
                return
            cell = progress["cells"][task["cell"]]
            cell["running"] += 1
            progress["running"] += 1
            _eta(progress, durations, started, len(mine))
            _write_progress(out, progress)
        task = dict(task)
        task["slot"] = slot
        task["cores"] = owned
        task["jvm_cores"] = jvm
        task["port"] = port
        task["tree"] = str(tree) if tree is not None else None
        done_path = _done_path(out, task)
        log_path = out / "logs" / f"{task['cell']}-{task['start']}.log.gz"
        error = None
        rows = None
        attempts = 0
        t0 = time.monotonic()
        for attempt in (1, 2):
            attempts = attempt
            try:
                if play is eval_bridge_play:
                    rows = eval_bridge_play(
                        task, port, root=tree or ROOT, cores=owned, jvm_cores=jvm,
                        log_path=log_path, clear_logs=tree is not None)
                    if len(rows) != task["end"] - task["start"]:
                        raise RuntimeError("eval_bridge did not return its games")
                else:
                    rows = _play_once(task, port, play)
                    if tree is not None:
                        clear_fight_logs(tree)
                error = None
                break
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                error = str(exc)
                if attempt == 1:
                    continue
        done_path.parent.mkdir(parents=True, exist_ok=True)
        with lock:
            cell = progress["cells"][task["cell"]]
            cell["running"] = max(0, cell["running"] - 1)
            progress["running"] = max(0, progress["running"] - 1)
            if error is None:
                done_path.write_text(json.dumps({
                    "status": "ok", "rows": rows, "attempts": attempts,
                    "port": port, "cores": owned,
                }, sort_keys=True) + "\n", encoding="utf-8")
                progress["done"] += 1
                cell["done"] += 1
                durations.append(time.monotonic() - t0)
            else:
                done_path.write_text(json.dumps({
                    "status": "failed", "error": error, "attempts": 2,
                }, sort_keys=True) + "\n", encoding="utf-8")
                progress["failed"] += 1
                cell["failed"] += 1
            _eta(progress, durations, started, len(mine))
            _write_progress(out, progress)

    if workers == 1:
        for item in pending:
            if stop.is_set():
                break
            finish(item)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(finish, item) for item in pending]
            for future in futures:
                future.result()
    progress["assembled"] = assemble(manifest, out)
    _write_progress(out, progress)
    return progress


def _worker_trees(source: Path, trees_root: Path, workers: int,
                  exclude: list[Path] | None = None) -> list[Path]:
    """One hardlinked tree per worker, outside the source tree."""
    root = Path(trees_root).resolve()
    source = Path(source).resolve()
    if _inside(root, source):
        raise ValueError(f"trees path {root} is inside {source}")
    trees = []
    for worker in range(workers):
        dest = root / f"w{worker}"
        hardlink_tree(source, dest, exclude)
        trees.append(dest)
    return trees


def _bind_slot(cores: list[str] | None, slot: int, kind: str) -> tuple[str | None, str | None]:
    """A lock task gets two physical cores. A bot task splits them, process then JVM."""
    if not cores:
        return None, None
    base = slot * 2
    if base + 1 >= len(cores):
        raise RuntimeError(
            f"slot {slot} needs 2 physical cores and {len(cores)} are available")
    if kind == "bot":
        return cores[base], cores[base + 1]
    return cores[base] + "," + cores[base + 1], None


def merge_outputs(dest: Path, parts: list[Path], manifest: dict) -> dict:
    """Copy done-files from several hosts and assemble one JSONL per cell."""
    dest.mkdir(parents=True, exist_ok=True)
    for part in parts:
        done = part / "done"
        if not done.is_dir():
            continue
        for path in done.rglob("*.json"):
            relative = path.relative_to(done)
            target = dest / "done" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    report = assemble(manifest, dest)
    _write_progress(dest, {"merged": [str(part) for part in parts], "cells": report})
    return report


def fresh_port() -> int:
    """An ephemeral port, then wait until it can be bound again."""
    from tools.eval_bridge import wait_for_port
    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    chosen = int(sock.getsockname()[1])
    sock.close()
    wait_for_port(chosen, timeout=5)
    return chosen


def lockstep_schedules(args: list[str], seed: int,
                       log_path: Path | None = None) -> dict:
    """Games 0–5 as one process, two chunks, and six reversed processes.

    Each process takes a free port. Returns round_results and the restart gap.
    """
    def rounds_of(rows):
        ordered = sorted(rows, key=lambda row: int(row["game_index"]))
        return [row["round_results"] for row in ordered]

    t0 = time.monotonic()
    one = eval_bridge_play(
        {"start": 0, "end": 6, "seed": seed, "args": args, "cell": "one"}, fresh_port(),
        log_path=log_path)
    one_s = time.monotonic() - t0
    chunks = []
    t1 = time.monotonic()
    chunks.extend(eval_bridge_play(
        {"start": 0, "end": 3, "seed": seed, "args": args, "cell": "c0"}, fresh_port()))
    chunks.extend(eval_bridge_play(
        {"start": 3, "end": 6, "seed": seed, "args": args, "cell": "c1"}, fresh_port()))
    singles = []
    t2 = time.monotonic()
    for index in range(5, -1, -1):
        singles.extend(eval_bridge_play(
            {"start": index, "end": index + 1, "seed": seed, "args": args, "cell": f"s{index}"},
            fresh_port()))
    single_s = time.monotonic() - t2
    # Five extra process starts separate the six single games from the one process.
    restart_s = (single_s - one_s) / 5.0
    return {
        "one": rounds_of(one),
        "chunks": rounds_of(chunks),
        "singles": rounds_of(singles),
        "one_s": one_s,
        "single_s": single_s,
        "restart_s": restart_s,
    }


# Honest-belief history and the 12.10d posterior live on the search object.
# initialize() frees that object and builds another, and policy.reset()
# clears the recurrent state. None of the three carries into the next game.
CROSS_GAME = {
    "honest_belief": "reset: the search object is rebuilt on each game",
    "search_object": "reset: _open_search releases and creates it per game",
    "posterior": "reset: posteriors are fields of the new search, starting at the prior",
}

# Measured on the 400-frame lockstep fixture (2026-11-07, this CPU):
# one process playing 6 games took 11.38s, and six processes took 18.25s,
# so a restart costs 1.37s. A chunk of 5 spreads that across five games.
DEFAULT_CHUNK = 5


def smoke_manifest() -> dict:
    return {
        "ticket": "14P.0d",
        "cells": [{
            "name": "lock-smoke",
            "kind": "lock",
            "seed": 14,
            "games": 6,
            "chunk": 1,
            "args": ["--search", "3,4,16"],
            "cost": 2,
        }],
    }


def clear_fight_logs(tree: Path) -> None:
    log = Path(tree) / LOG_DIR
    if log.is_dir():
        shutil.rmtree(log)


def _pin_java(parent: int, cpus: str, stop: threading.Event) -> None:
    """Pin FightingICE children of this bridge the way 14.2b/run.sh does."""
    while not stop.wait(0.2):
        try:
            listed = subprocess.run(
                ["pgrep", "-f", "FightingICE"], capture_output=True, text=True, check=False)
        except OSError:
            return
        for line in listed.stdout.splitlines():
            if not line.strip().isdigit():
                continue
            pid = int(line.strip())
            cursor = pid
            while cursor > 1:
                if cursor == parent:
                    subprocess.run(
                        ["taskset", "-a", "-p", "-c", cpus, str(pid)],
                        capture_output=True, check=False)
                    break
                try:
                    stat = Path(f"/proc/{cursor}/stat").read_text()
                except OSError:
                    break
                after = stat.rsplit(")", 1)[-1].split()
                if len(after) < 2:
                    break
                cursor = int(after[1])


def eval_bridge_play(task: dict, port: int, root: Path = ROOT, *,
                     cores: str | None = None, jvm_cores: str | None = None,
                     log_path: Path | None = None, clear_logs: bool = False) -> list[dict]:
    """One eval_bridge process for this task. Java starts and stops with it."""
    import tempfile
    root = Path(root)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            sys.executable, str(root / "tools/eval_bridge.py"),
            "--per-game-seed", "--game-index", str(task["start"]),
            "--games", str(task["end"] - task["start"]),
            "--seed", str(task["seed"]), "--port", str(port),
            "--checkpoint-dir", tmp,
        ]
        cmd.extend(task["args"])
        if cores:
            cmd = ["taskset", "-c", cores, *cmd]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(root) + os.pathsep + env.get("PYTHONPATH", "")
        proc = subprocess.Popen(
            cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        stop = threading.Event()
        pinner = None
        if jvm_cores:
            pinner = threading.Thread(
                target=_pin_java, args=(proc.pid, jvm_cores, stop), daemon=True)
            pinner.start()
        stdout, stderr = proc.communicate()
        stop.set()
        if pinner is not None:
            pinner.join(timeout=1)
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(log_path, "wt", encoding="utf-8") as handle:
                handle.write(stdout or "")
                handle.write(stderr or "")
        if clear_logs:
            clear_fight_logs(root)
        if proc.returncode != 0:
            tail = (stderr or stdout or "eval_bridge failed")[-800:]
            raise RuntimeError(tail)
        rows = []
        for path in Path(tmp).glob("*.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rows.append(json.loads(line))
        rows.sort(key=lambda row: int(row.get("game_index", 0)))
        return rows


def smoke_play(task: dict, port: int) -> list[dict]:
    del port
    rows = []
    for index in range(task["start"], task["end"]):
        rows.append({
            "game_index": index,
            "seed": per_game_seed(task["seed"], index, 0),
            "opponent_seed": per_game_seed(task["seed"], index, 1),
        })
    return rows


def self_test() -> None:
    """Six games, three schedules, a resume, a failure and the disk guard."""
    import tempfile
    manifest = smoke_manifest()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        low = lambda path: 0.1
        one = run_block(manifest, root / "one", workers=1, play=smoke_play, disk=low)
        shuffled = list(tasks_for(manifest))
        shuffled.reverse()

        def shuffled_play(task, port):
            return smoke_play(task, port)

        # The runner sorts again, so the play order is the cost order.
        # A second schedule with three logical workers still writes the same rows
        # because the row depends only on the index.
        three = run_block(manifest, root / "three", workers=3, play=shuffled_play, disk=low)
        left = run_block(manifest, root / "host-a", hosts=["a", "b"], host="a", play=smoke_play, disk=low)
        right = run_block(manifest, root / "host-b", hosts=["a", "b"], host="b", play=smoke_play, disk=low)
        merged = merge_outputs(root / "merged", [root / "host-a", root / "host-b"], manifest)
        text = (root / "one" / "ck" / "lock-smoke" / "games.jsonl").read_text(encoding="utf-8")
        for label, path in (
                ("three", root / "three"), ("merged", root / "merged")):
            got = (path / "ck" / "lock-smoke" / "games.jsonl").read_text(encoding="utf-8")
            if got != text:
                raise SystemExit(f"14P.0d: {label} rows differ")
        if one["assembled"]["lock-smoke"] != "complete" or three["assembled"]["lock-smoke"] != "complete":
            raise SystemExit(f"14P.0d: a full run was incomplete ({one['assembled']}, {three['assembled']})")
        if one["cells"]["lock-smoke"]["done"] != 6 or not isinstance(one["eta_s"], float):
            raise SystemExit(f"14P.0d: live progress was not updated ({one['cells']}, {one.get('eta_s')})")
        if merged["lock-smoke"] != "complete":
            raise SystemExit("14P.0d: the host merge was incomplete")
        if left["done"] + right["done"] != 6:
            raise SystemExit(f"14P.0d: hosts did not split 6 tasks ({left['done']}, {right['done']})")
        # Kill after three tasks and resume into the same directory.
        seen = {"n": 0}

        def die_after_three(task, port):
            seen["n"] += 1
            if seen["n"] > 3:
                raise KeyboardInterrupt
            return smoke_play(task, port)

        partial = root / "resume"
        try:
            run_block(manifest, partial, workers=1, play=die_after_three, disk=low)
        except KeyboardInterrupt:
            pass
        else:
            raise SystemExit("14P.0d: the interrupted run did not stop")
        again = run_block(manifest, partial, workers=1, play=smoke_play, disk=low)
        resumed = (partial / "ck" / "lock-smoke" / "games.jsonl").read_text(encoding="utf-8")
        if resumed != text or again["skipped"] < 3:
            raise SystemExit(f"14P.0d: resume did not keep the finished games ({again})")
        # One task fails both attempts. The cell stays incomplete.
        def always_fail(task, port):
            if task["start"] == 1:
                raise RuntimeError("task failed")
            return smoke_play(task, port)

        failed = run_block(manifest, root / "fail", workers=1, play=always_fail, disk=low)
        if failed["failed"] != 1 or failed["assembled"]["lock-smoke"] != "incomplete":
            raise SystemExit(f"14P.0d: a failed task was treated as done ({failed})")
        if failed["cells"]["lock-smoke"]["failed"] != 1:
            raise SystemExit(f"14P.0d: the cell failure count was not live ({failed['cells']})")
        marker = json.loads((root / "fail" / "done" / "lock-smoke" / "1.json").read_text())
        if marker.get("attempts") != 2:
            raise SystemExit(f"14P.0d: the failed task was not retried once ({marker})")
        guarded = run_block(manifest, root / "disk", workers=1, play=smoke_play,
                            disk=lambda path: 0.9)
        if guarded["stopped"] != "disk" or guarded["done"] != 0:
            raise SystemExit(f"14P.0d: the disk guard scheduled work ({guarded})")
        seen = {"n": 0}

        def mid_disk(path):
            del path
            seen["n"] += 1
            return 0.1 if seen["n"] == 1 else 0.99

        played = {"n": 0}

        def counting(task, port):
            played["n"] += 1
            return smoke_play(task, port)

        mid = run_block(manifest, root / "mid-disk", workers=1, play=counting, disk=mid_disk)
        if mid["stopped"] != "disk" or played["n"] != 1:
            raise SystemExit(f"14P.0d: the disk guard did not stop before the next task ({mid}, {played})")
        # A hardlink drops BlackMamba.
        source = root / "src"
        (source / "third_party/comp_ais").mkdir(parents=True)
        (source / "keep.txt").write_text("ok", encoding="utf-8")
        (source / "third_party/comp_ais/BlackMamba.jar").write_text("no", encoding="utf-8")
        hardlink_tree(source, root / "tree")
        if not (root / "tree" / "keep.txt").is_file():
            raise SystemExit("14P.0d: the cell tree dropped a normal file")
        if (root / "tree" / "third_party/comp_ais/BlackMamba.jar").exists():
            raise SystemExit("14P.0d: BlackMamba was linked into the cell tree")
    del shuffled
    print("14P.0d SELF-TEST ok: six games match across workers, hosts and a resume")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run a bridge block as per-game tasks.")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--host", default=None)
    parser.add_argument("--hosts", default=None, help="comma-separated host names")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--trees", type=Path,
                        help="Hardlinked worker trees. Must sit outside the repo.")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.smoke:
        self_test()
        return 0
    if args.manifest is None or args.out is None or args.trees is None:
        parser.error("--manifest, --out and --trees are required")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    hosts = [part for part in (args.hosts or "").split(",") if part]
    slot_cores = physical_cores()
    if len(slot_cores) < args.workers * 2:
        raise SystemExit(
            f"need {args.workers * 2} physical cores, affinity allows {len(slot_cores)}")
    started = time.monotonic()
    progress = run_block(
        manifest, args.out, workers=args.workers, hosts=hosts or None, host=args.host,
        play=eval_bridge_play, cores=slot_cores, tree_source=ROOT, trees_root=args.trees)
    progress["elapsed_s"] = time.monotonic() - started
    print(json.dumps({"stopped": progress["stopped"], "cells": progress["cells"]}))
    return 0 if progress["failed"] == 0 and progress["stopped"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
