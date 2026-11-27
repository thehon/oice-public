#!/usr/bin/env python3
"""16.11b. Driver for the short real-time Thunder2021 screen (scored by 16.11a's score.py).

The block is three Java cells against Thunder2021 only, played one after another on one quiet host in a fixed
order, each in its own working tree, on its own port and on pinned cores:

    timing     the ship alone, a host check; the block stops here if it is late or fails
    ship       the control arm
    candidate  the candidate arm

    run.py FREEZE.json --out NEWDIR --dry-run     print every argv array and the checks; play nothing
    run.py FREEZE.json --out NEWDIR --launch      the measured run (Henry's go, a quiet host, a real freeze)

A measured invocation refuses a fabricated freeze, an output directory that already has anything in it, a missing or
different checkpoint or jar, and any opponent but Thunder2021. After every cell it writes ROOT/cells/<cell>.json (the
freeze's hash, host identity, UTC start and end, elapsed time, exit status, argv, cores and port) whether the cell
succeeded or not, and keeps its raw games, report, console log and replay logs. A cell that fails aborts the block and
leaves its evidence for the scorer. At the end it calls the scorer and forwards its status (score.json).
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
_spec = importlib.util.spec_from_file_location("score1611", Path(__file__).with_name("score.py"))
score = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(score)

PY = ".venv/bin/python"
ORDER = ("timing", "ship", "candidate")
JAR = "third_party/FightingICE7.1/data/ai/Thunder2021.jar"
BLACKMAMBA = ("third_party/comp_ais/BlackMamba.jar", "third_party/comp_ais/BlackMamba",
              "third_party/FightingICE7.1/data/ai/BlackMamba.jar", "third_party/FightingICE7.1/data/ai/BlackMamba",
              "third_party/FightingICE7.1/data/aiData/BlackMamba")


class DriverRefused(RuntimeError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_freeze(path):
    freeze = json.loads(Path(path).read_text(encoding="utf-8"))
    score.check_freeze(freeze)
    return freeze, sha256_file(path)


def check_files(freeze, root=ROOT):
    """The ship, the candidate and the jar must be the frozen files. Raises DriverRefused."""
    for name, arm in freeze["arms"].items():
        path = Path(root) / arm["weights"]
        if not path.is_file():
            raise DriverRefused(f"missing {name} checkpoint {arm['weights']}")
        if sha256_file(path) != arm["weights_sha256"]:
            raise DriverRefused(f"{name} checkpoint hash is not the freeze's")
        side = path.with_suffix(".json")
        if not side.is_file() or sha256_file(side) != arm["sidecar_sha256"]:
            raise DriverRefused(f"{name} sidecar is missing or not the freeze's")
    jar = Path(root) / JAR
    if not jar.is_file() or sha256_file(jar) != freeze["opponent"]["jar_sha256"]:
        raise DriverRefused("the Thunder2021 jar is missing or not the freeze's")


def plan(freeze, out, *, root=ROOT, port0=29300, cell_cores=8, cpu_groups=None, cells_dir="/root/cells"):
    """Every cell, in the fixed order, with its exact argv and its own tree, port and cores."""
    backend, out = freeze["backend"], Path(out)
    if backend["seat"] != 0:
        raise DriverRefused("the bridge plays seat 0 (p1); the freeze says otherwise")
    groups = list(cpu_groups or [])
    half = cell_cores // 2
    cells = []
    for index, role in enumerate(ORDER):
        cell = freeze["cells"][role]
        arm = freeze["arms"][cell["arm"]]
        port = port0 + 2 * index
        argv = [PY, "tools/eval_bridge.py", "--port", str(port), "--checkpoint-dir", str(out / "ck" / cell["name"]),
                "--seed", str(cell["seed"]), "--games", str(cell["games"]), "--c1", backend["c1"],
                "--c2", backend["c2"], "--rounds", str(backend["rounds"]), "--round-frames",
                str(backend["round_frames"]), "--weights", arm["weights"], "--search", backend["search"],
                "--honest", str(backend["honest"]), "--search-threads", str(backend["search_threads"]),
                "--search-lead", str(backend["search_lead"]), "--no-input-sync",
                "--opponents", freeze["opponent"]["jar_ai"]]
        cells.append({"role": role, "name": cell["name"], "arm": cell["arm"], "port": port, "argv": argv,
                      "tree": str(Path(cells_dir) / cell["name"]), "max_late_share": cell["max_late_share"],
                      "games": cell["games"],
                      "agent_cpus": ",".join(map(str, groups[:half])) if groups else None,
                      "jvm_cpus": ",".join(map(str, groups[half:cell_cores])) if groups else None})
    if len({c["port"] for c in cells}) != len(cells) or len({c["tree"] for c in cells}) != len(cells):
        raise DriverRefused("cells must have distinct ports and trees")
    if any("BlackMamba" in " ".join(c["argv"]) for c in cells):
        raise DriverRefused("BlackMamba is not part of this screen")
    return cells


def host_identity():
    cpu = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    cores = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    return {"id": f"{platform.node()}|{cpu}|{cores}", "hostname": platform.node(), "cpu": cpu, "cores": cores,
            "platform": platform.platform()}


def utc(seconds):
    return datetime.fromtimestamp(seconds, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _timing_ok(freeze, out, freeze_sha):
    got = score.read_cell(out, "timing", freeze, freeze_sha)
    share = got["summary"].get("late_share")
    return got["ok"] and share is not None and share <= freeze["cells"]["timing"]["max_late_share"], got


def run_block(freeze, freeze_sha, out, launcher, *, root=ROOT, port0=29300, cell_cores=8, cpu_groups=None,
              cells_dir="/root/cells", clock=time.time, host=None):
    """Play the block with `launcher(spec, out) -> exit code` (the real one, or a test's fake) and score it."""
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise DriverRefused(f"refusing: {out} already has output")
    cells = plan(freeze, out, root=root, port0=port0, cell_cores=cell_cores, cpu_groups=cpu_groups,
                 cells_dir=cells_dir)
    for sub in ("ck", "reports", "logs", "cells"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    host = host or host_identity()
    (out / "host.json").write_text(json.dumps(host, indent=1) + "\n", encoding="utf-8")
    log = out / "driver.log"
    played, stopped = [], None

    def note(text):
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"{utc(clock())} {text}\n")
    for spec in cells:
        note(f"== {spec['name']} start port {spec['port']} agent {spec['agent_cpus']} jvm {spec['jvm_cpus']}")
        start = clock()
        rc = launcher(spec, out)
        end = clock()
        record = {"cell": spec["name"], "role": spec["role"], "manifest_sha256": freeze_sha, "host": host,
                  "start_utc": utc(start), "end_utc": utc(end), "elapsed_s": max(end - start, 1e-3), "exit": rc,
                  "argv": spec["argv"], "port": spec["port"], "tree": spec["tree"],
                  "agent_cpus": spec["agent_cpus"], "jvm_cpus": spec["jvm_cpus"]}
        (out / "cells" / f"{spec['name']}.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")
        played.append(spec["name"])
        note(f"exit {rc} {spec['name']}")
        if rc != 0:
            stopped = f"{spec['name']} exited {rc}"
            break
        if spec["role"] == "timing":
            ok, got = _timing_ok(freeze, out, freeze_sha)
            if not ok:
                stopped = f"the ship timing check is not clean ({'; '.join(got['problems'][:2]) or 'late share'})"
                break
    note(f"== block {'aborted: ' + stopped if stopped else 'complete'}; cells played {played}")
    result = score.score_block(freeze, out, freeze_sha)
    result["played"], result["aborted"] = played, stopped
    (out / "score.json").write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    note(f"status {result['status']}")
    return result


# ---------------------------------------------------------------------------
# The real launcher: a hard-linked copy of the tree per cell, pinned cores, the bridge's report collected.
# ---------------------------------------------------------------------------

def physical_core_groups():
    """CPU lists, one per physical core, restricted to the CPUs this process may use."""
    allowed = os.sched_getaffinity(0)
    text = subprocess.run(["lscpu", "-p=CPU,CORE"], capture_output=True, text=True, check=True).stdout
    cores = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.strip():
            continue
        cpu, core = (int(x) for x in line.split(","))
        cores.setdefault(core, []).append(cpu)
    return [",".join(map(str, sorted(c))) for _, c in sorted(cores.items()) if all(x in allowed for x in c)]


class RealLauncher:
    def __init__(self, root=ROOT, poll=2.0):
        self.root, self.poll = Path(root), poll

    def __call__(self, spec, out):
        tree = Path(spec["tree"])
        if tree.exists():
            shutil.rmtree(tree)
        tree.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["cp", "-al", str(self.root), str(tree)], check=True)
        for rel in BLACKMAMBA:
            target = tree / rel
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()
        shutil.rmtree(tree / "third_party/FightingICE7.1/log", ignore_errors=True)
        shutil.rmtree(tree / "eval/reports", ignore_errors=True)
        env = dict(os.environ, PYTHONPATH=str(tree))
        prefix = ["taskset", "-c", spec["agent_cpus"]] if spec["agent_cpus"] else []
        console = Path(out) / "ck" / f"{spec['name']}.log"
        with console.open("w", encoding="utf-8") as handle:
            proc = subprocess.Popen(prefix + spec["argv"], cwd=tree, env=env, stdout=handle,
                                    stderr=subprocess.STDOUT)
            if spec["jvm_cpus"]:
                threading.Thread(target=self._pin_java, args=(proc, spec["jvm_cpus"]), daemon=True).start()
            rc = proc.wait()
        reports = sorted((tree / "eval/reports").glob("*.json"))
        if len(reports) == 1:
            shutil.copy(reports[0], Path(out) / "reports" / f"{spec['name']}.json")
        elif rc == 0:
            rc = 99
        logs = sorted((tree / "third_party/FightingICE7.1/log/replay").glob("*.json"))
        if logs:
            dest = Path(out) / "logs" / spec["name"]
            dest.mkdir(parents=True, exist_ok=True)
            import gzip
            for i, path in enumerate(logs, 1):
                with path.open("rb") as src, gzip.open(dest / f"game-{i:03d}.json.gz", "wb") as dst:
                    shutil.copyfileobj(src, dst)
        shutil.rmtree(tree, ignore_errors=True)
        return rc

    def _pin_java(self, proc, cpus):
        while proc.poll() is None:
            for entry in Path("/proc").iterdir():
                if not entry.name.isdigit():
                    continue
                try:
                    cmd = (entry / "cmdline").read_bytes()
                except OSError:
                    continue
                if b"FightingICE.jar" not in cmd:
                    continue
                pid = int(entry.name)
                parent = pid
                while parent > 1:
                    if parent == proc.pid:
                        subprocess.run(["taskset", "-a", "-p", "-c", cpus, str(pid)], capture_output=True)
                        break
                    try:
                        fields = (Path("/proc") / str(parent) / "stat").read_text().rsplit(")", 1)[1].split()
                        parent = int(fields[1])
                    except (OSError, IndexError, ValueError):
                        break
            time.sleep(self.poll)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("freeze")
    parser.add_argument("--out", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--launch", action="store_true", help="play the block (needs the reviewer's go)")
    parser.add_argument("--cell-cores", type=int, default=8)
    parser.add_argument("--port0", type=int, default=29300)
    parser.add_argument("--cells-dir", default="/root/cells")
    args = parser.parse_args(argv)
    try:
        freeze, sha = load_freeze(args.freeze)
        groups = physical_core_groups() if not args.dry_run or args.launch else []
        if args.dry_run:
            cells = plan(freeze, args.out, cell_cores=args.cell_cores, port0=args.port0, cpu_groups=groups,
                         cells_dir=args.cells_dir)
            try:
                check_files(freeze)
                files = "files ok"
            except DriverRefused as exc:
                files = f"files not checked here: {exc}"
            print(f"freeze {freeze['id']} sha256 {sha} fixture {freeze['fabricated']}; {files}")
            for spec in cells:
                print(json.dumps({k: spec[k] for k in ("role", "name", "port", "tree", "agent_cpus", "jvm_cpus",
                                                       "argv")}))
            return 0
        if not args.launch:
            raise DriverRefused("refusing: pass --dry-run, or --launch with the reviewer's go")
        if freeze["fabricated"]:
            raise DriverRefused("refusing: the freeze is fabricated (a fixture)")
        check_files(freeze)
        if len(groups) < args.cell_cores:
            raise DriverRefused(f"a cell needs {args.cell_cores} physical cores, this host has {len(groups)}")
        result = run_block(freeze, sha, args.out, RealLauncher(), port0=args.port0, cell_cores=args.cell_cores,
                           cpu_groups=groups, cells_dir=args.cells_dir)
    except (DriverRefused, score.FreezeRefused, OSError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: result[k] for k in ("status", "reasons", "played", "aborted")}, indent=1))
    print(result["status"])
    return 0 if result["status"] in ("STOP", "ADVANCE") else 2


if __name__ == "__main__":
    sys.exit(main())
