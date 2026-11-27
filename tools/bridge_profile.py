#!/usr/bin/env python3
"""14P.4e Part 2. Time one plain and one searched s45a-vs-s43a cell.

Measurement only. The four alone cells run one at a time under the 14.5b
arguments (seed 14, 3 rounds, 3600 frames, search 3,4,16 honest 4 threads 2
lead 1 on the arm). The loaded run is not started here.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import resource
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from bridge.fice import Engine
from bridge.policy import CheckpointPolicy
from bridge.agent import PufferAgent
import eval_bridge
from pyftg.models.audio_data import AudioData
from pyftg.models.enums.flag import Flag
from pyftg.models.frame_data import FrameData
from pyftg.models.game_data import GameData
from pyftg.models.round_result import RoundResult
from pyftg.protoc import service_pb2
from pyftg.socket.aio import ai_controller as ai_mod
from pyftg.socket.utils.asyncio import recv_data

S45A = ROOT / "eval/bridge_checkpoints/s45a-ctl-d14-s131/0000000099614720.bin"
S43A = ROOT / "eval/bridge_checkpoints/s43a-atk-ship_plain-L1-s111/0000000099614720.bin"
OUT = ROOT / "eval/research/14P.4e"
LOG_DIR = ROOT / "third_party/FightingICE7.1/log"
SEARCH = "3,4,16"
TICKS = os.sysconf("SC_CLK_TCK")

# Java CPU during play overlaps the socket wait: the JVM steps while Python
# is blocked in recv. Those two are one stretch of wall time. The Java
# bucket is the CPU-attributed part of that wait; the socket bucket is the
# rest. Protocol, bridge, policy and search sit outside that wait.


# Higher beats lower. Search and policy run inside processing, and the two
# seats run at once, so the wall bucket is whichever of these is active.
# A lower one counts only while nothing above it is in progress. The parts
# then add up to wall time.
_ORDER = ("search", "policy", "processing", "bridge_pre", "protocol", "socket")


class Acc:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.depth = {name: 0 for name in _ORDER}
        self.seat = {name: 0.0 for name in _ORDER}
        self.wall = {name: 0.0 for name in _ORDER}
        self.current: str | None = None
        self.mark: float | None = None
        self.search_last_s = 0.0
        self.frames = 0
        self.play_start: float | None = None
        self.java_cpu_at_play: float | None = None
        self.java_pid: int | None = None
        self.java_cpu_last: dict[int, float] = {}

    @property
    def playing(self) -> bool:
        return self.play_start is not None

    def _winner(self) -> str | None:
        for name in _ORDER:
            if self.depth[name]:
                return name
        return None

    def _move(self, now: float) -> None:
        if not self.playing:
            self.current = None
            self.mark = None
            return
        if self.current is not None and self.mark is not None:
            self.wall[self.current] += now - self.mark
        self.current = self._winner()
        self.mark = now if self.current is not None else None

    def enter(self, name: str) -> float:
        now = time.perf_counter()
        with self.lock:
            self._move(now)
            self.depth[name] += 1
            self._move(now)
        return now

    def leave(self, name: str, started: float) -> None:
        now = time.perf_counter()
        with self.lock:
            self.seat[name] += now - started
            self._move(now)
            self.depth[name] = max(0, self.depth[name] - 1)
            self._move(now)

    def flush(self) -> None:
        with self.lock:
            self._move(time.perf_counter())
            self.current = None
            self.mark = None


ACC = Acc()
JAVA_PROCS: list[subprocess.Popen] = []
_INSTALLED = False


def proc_cpu(pid: int) -> float | None:
    try:
        with open(f"/proc/{pid}/stat") as fh:
            data = fh.read()
    except OSError:
        return None
    rest = data[data.rfind(")") + 2:].split()
    return (int(rest[11]) + int(rest[12])) / TICKS


def proc_kib(pid: int, key: str) -> int | None:
    try:
        with open(f"/proc/{pid}/status") as fh:
            for line in fh:
                if line.startswith(key + ":"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


def live_java_pid() -> int | None:
    for proc in reversed(JAVA_PROCS):
        if proc.poll() is None:
            return proc.pid
    return None


def snapshot_files(root: Path) -> set[str]:
    found: set[str] = set()
    if not root.exists():
        return found
    for dirpath, _, files in os.walk(root):
        for name in files:
            found.add(os.path.join(dirpath, name))
    return found


def drop_new_files(root: Path, before: set[str]) -> None:
    if not root.exists():
        return
    for dirpath, _, files in os.walk(root, topdown=False):
        for name in files:
            path = os.path.join(dirpath, name)
            if path not in before:
                try:
                    os.remove(path)
                except OSError:
                    pass
        if dirpath != str(root) and not os.listdir(dirpath):
            try:
                os.rmdir(dirpath)
            except OSError:
                pass


def install() -> None:
    global _INSTALLED
    if _INSTALLED:
        return
    _INSTALLED = True

    def wrap(cls, name: str, phase: str, after=None):
        orig = getattr(cls, name)

        def wrapped(self, *args, **kwargs):
            started = ACC.enter(phase)
            try:
                return orig(self, *args, **kwargs)
            finally:
                ACC.leave(phase, started)
                if after is not None:
                    after(self, args)

        setattr(cls, name, wrapped)

    def after_decide(engine, args):
        try:
            with ACC.lock:
                ACC.search_last_s += float(engine.search_last_ms(args[0])) / 1000.0
        except Exception:
            pass

    wrap(CheckpointPolicy, "act", "policy")
    wrap(CheckpointPolicy, "observe", "policy")
    wrap(Engine, "search_observe", "search")
    wrap(Engine, "search_begin", "search")
    wrap(Engine, "search_decide", "search", after_decide)
    wrap(PufferAgent, "processing", "processing")

    orig_popen = subprocess.Popen

    def popen(cmd, *args, **kwargs):
        proc = orig_popen(cmd, *args, **kwargs)
        joined = cmd if isinstance(cmd, (list, tuple)) else [str(cmd)]
        if any("run_java.sh" in str(part) for part in joined):
            JAVA_PROCS.append(proc)
        return proc

    subprocess.Popen = popen

    async def timed_run(self):
        await self.initialize()
        while True:
            started = ACC.enter("socket") if ACC.playing else None
            data = await recv_data(self.reader, 1)
            if started is not None:
                ACC.leave("socket", started)
            if not data or data == ai_mod.CLOSE:
                break
            if data != ai_mod.PROCESSING:
                continue
            started = ACC.enter("socket") if ACC.playing else None
            state_packet = await recv_data(self.reader)
            if started is not None:
                ACC.leave("socket", started)
            started = ACC.enter("protocol")
            state = service_pb2.PlayerGameState()
            state.ParseFromString(state_packet)
            flag = Flag(state.state_flag)
            ACC.leave("protocol", started)
            if flag is Flag.INITIALIZE:
                self.ai.initialize(GameData.from_proto(state.game_data), self.player_number)
            elif flag is Flag.PROCESSING:
                with ACC.lock:
                    if ACC.play_start is None:
                        ACC.play_start = time.perf_counter()
                        ACC.java_pid = live_java_pid()
                        ACC.java_cpu_at_play = proc_cpu(ACC.java_pid) if ACC.java_pid else None
                        ACC._move(ACC.play_start)
                    ACC.frames += 1
                started = ACC.enter("bridge_pre")
                if state.HasField("non_delay_frame_data"):
                    self.ai.get_non_delay_frame_data(
                        FrameData.from_proto(state.non_delay_frame_data))
                if state.HasField("screen_data"):
                    from pyftg.models.screen_data import ScreenData
                    self.ai.get_screen_data(ScreenData.from_proto(state.screen_data))
                self.ai.get_information(FrameData.from_proto(state.frame_data), state.is_control)
                self.ai.get_audio_data(AudioData.from_proto(state.audio_data))
                ACC.leave("bridge_pre", started)
                loop = asyncio.get_event_loop()
                await loop.run_in_executor(None, self.ai.processing)
                started = ACC.enter("protocol")
                await self.send_input_key(self.ai.input())
                ACC.leave("protocol", started)
            elif flag is Flag.ROUND_END:
                self.ai.round_end(RoundResult.from_proto(state.round_result))
            elif flag is Flag.GAME_END:
                self.ai.round_end(RoundResult.from_proto(state.round_result))
                self.ai.game_end()
        self.ai.close()
        self.writer.close()
        await self.writer.wait_closed()

    ai_mod.AIController.run = timed_run


def host_info() -> dict:
    model = ""
    with open("/proc/cpuinfo") as fh:
        for line in fh:
            if line.startswith("model name"):
                model = line.split(":", 1)[1].strip()
                break
    mem = 0
    with open("/proc/meminfo") as fh:
        for line in fh:
            if line.startswith("MemTotal:"):
                mem = int(line.split()[1])
                break
    return {
        "nproc": os.cpu_count(),
        "model": model,
        "mem_kib": mem,
    }


def cells(games: int) -> list[dict]:
    common = ["--seed", "14", "--games", str(games)]
    search = ["--search", SEARCH, "--honest", "4", "--search-threads", "2", "--search-lead", "1"]
    opp_search = ["--opponent-search", SEARCH, "--honest", "4",
                  "--search-threads", "2", "--search-lead", "1"]
    return [
        {"name": "pl-s45a-s43a-p1", "mode": "plain", "order": "p1",
         "argv": common + ["--weights", str(S45A), "--opponent-weights", str(S43A)]},
        {"name": "pl-s45a-s43a-p2", "mode": "plain", "order": "p2",
         "argv": common + ["--weights", str(S43A), "--opponent-weights", str(S45A)]},
        {"name": "s-s45a-s43a-p1", "mode": "searched", "order": "p1",
         "argv": common + ["--weights", str(S45A), "--opponent-weights", str(S43A)] + search},
        {"name": "s-s45a-s43a-p2", "mode": "searched", "order": "p2",
         "argv": common + ["--weights", str(S43A), "--opponent-weights", str(S45A)] + opp_search},
    ]


def run_cell(spec: dict, port: int) -> dict:
    global ACC, JAVA_PROCS
    ACC = Acc()
    JAVA_PROCS = []
    before = snapshot_files(LOG_DIR)
    stop = threading.Event()
    peak = {"python": 0, "java": 0}

    def sample() -> None:
        while not stop.wait(0.25):
            rss = proc_kib(os.getpid(), "VmRSS")
            if rss:
                peak["python"] = max(peak["python"], rss)
            pid = live_java_pid()
            if pid:
                jrss = proc_kib(pid, "VmRSS")
                if jrss:
                    peak["java"] = max(peak["java"], jrss)
                cpu = proc_cpu(pid)
                if cpu is not None:
                    ACC.java_cpu_last[pid] = cpu

    sampler = threading.Thread(target=sample, daemon=True)
    sampler.start()
    py_cpu0 = proc_cpu(os.getpid()) or 0.0
    ru0 = resource.getrusage(resource.RUSAGE_SELF)
    started = time.perf_counter()
    error = None
    report_dir = OUT / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    def write_report(report: dict, label: str) -> Path:
        path = report_dir / f"{spec['name']}.json"
        path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        return path

    eval_bridge.write_report = write_report
    try:
        rc = eval_bridge.main(spec["argv"] + ["--port", str(port)])
    except BaseException as exc:  # a failed cell is a result, not a crash of the driver
        rc = 1
        error = f"{type(exc).__name__}: {exc}"
    wall = time.perf_counter() - started
    ACC.flush()
    stop.set()
    sampler.join(timeout=1)
    py_cpu1 = proc_cpu(os.getpid()) or py_cpu0
    ru1 = resource.getrusage(resource.RUSAGE_SELF)
    java_pid = ACC.java_pid or live_java_pid()
    java_end = None
    if java_pid is not None:
        java_end = proc_cpu(java_pid)
        if java_end is None:
            java_end = ACC.java_cpu_last.get(java_pid)
    java_play = None
    if java_end is not None and ACC.java_cpu_at_play is not None:
        java_play = max(0.0, java_end - ACC.java_cpu_at_play)
    startup = (ACC.play_start - started) if ACC.play_start is not None else wall
    # processing's exclusive wall is the bridge work that is not a policy
    # forward and not a search call. bridge_pre is the proto-to-obs step
    # just before that. The two do not overlap on the clock.
    bridge_wall = ACC.wall["processing"] + ACC.wall["bridge_pre"]
    bridge_work = (ACC.seat["processing"] + ACC.seat["bridge_pre"]
                   - ACC.seat["policy"] - ACC.seat["search"])
    if bridge_work < 0:
        bridge_work = 0.0
    java_engine = min(java_play, ACC.wall["socket"]) if java_play is not None else None
    socket_rest = (ACC.wall["socket"] - java_engine) if java_engine is not None else ACC.wall["socket"]
    parts = {
        "startup": startup,
        "java_engine": java_engine,
        "pyftg_socket": socket_rest,
        "pyftg_protocol": ACC.wall["protocol"],
        "python_bridge": bridge_wall,
        "policy_forward": ACC.wall["policy"],
        "fice_search": ACC.wall["search"],
    }
    numbered = [v for v in parts.values() if v is not None]
    sum_parts = sum(numbered)
    accounted = startup + sum(ACC.wall.values())
    drop_new_files(LOG_DIR, before)
    row = {
        "name": spec["name"],
        "mode": spec["mode"],
        "order": spec["order"],
        "load": "alone",
        "argv": spec["argv"] + ["--port", str(port)],
        "exit": rc,
        "error": error,
        "games": int(spec["argv"][spec["argv"].index("--games") + 1]),
        "frames": ACC.frames,
        "wall_s": wall,
        "s_per_game": wall / max(1, int(spec["argv"][spec["argv"].index("--games") + 1])),
        "buckets_s": parts,
        "sum_parts_s": sum_parts,
        "sum_over_wall": (sum_parts / wall) if wall else None,
        "unaccounted_s": wall - accounted,
        "seat_sum_s": {
            "pyftg_socket": ACC.seat["socket"],
            "pyftg_protocol": ACC.seat["protocol"],
            "python_bridge": bridge_work,
            "policy_forward": ACC.seat["policy"],
            "fice_search": ACC.seat["search"],
            "processing": ACC.seat["processing"],
        },
        "raw_s": {
            "socket_wall": ACC.wall["socket"],
            "protocol_wall": ACC.wall["protocol"],
            "processing_wall": ACC.wall["processing"],
            "java_cpu_during_play": java_play,
            "search_last_s": ACC.search_last_s,
        },
        "rss_kib": {
            "python_peak": peak["python"],
            "java_peak": peak["java"],
            "python_hwm": proc_kib(os.getpid(), "VmHWM"),
            "java_hwm": proc_kib(java_pid, "VmHWM") if java_pid else None,
        },
        "cpu_s": {
            "python": (py_cpu1 - py_cpu0),
            "python_rusage": (ru1.ru_utime - ru0.ru_utime) + (ru1.ru_stime - ru0.ru_stime),
            "java": java_play,
        },
    }
    print(
        f"{spec['name']} exit {rc} wall {wall:.1f}s "
        f"startup {startup:.1f} search {parts['fice_search']:.1f} "
        f"policy {parts['policy_forward']:.1f} bridge {parts['python_bridge']:.1f} "
        f"socket {socket_rest:.1f} java {java_play}",
        flush=True,
    )
    return row


def summarize(payload: dict) -> None:
    modes: dict[str, dict] = {}
    grouped: dict[str, list] = {}
    for row in payload["alone"]:
        grouped.setdefault(row["mode"], []).append(row)
    for mode, rows in grouped.items():
        keys = list(rows[0]["buckets_s"])
        buckets = {}
        for key in keys:
            vals = [row["buckets_s"][key] for row in rows if row["buckets_s"][key] is not None]
            buckets[key] = (sum(vals) / len(vals)) if vals else None
        present = {key: value for key, value in buckets.items() if value is not None}
        wall = sum(row["wall_s"] for row in rows) / len(rows)
        modes[mode] = {
            "cells": [row["name"] for row in rows],
            "wall_s_mean": wall,
            "s_per_game_mean": sum(row["s_per_game"] for row in rows) / len(rows),
            "buckets_s_mean": buckets,
            "largest_bucket": max(present, key=present.get) if present else None,
            "sum_over_wall_mean": sum(row["sum_over_wall"] for row in rows) / len(rows),
        }
    payload["modes"] = modes


def write_doc(payload: dict) -> None:
    summarize(payload)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "profile.json").write_text(json.dumps(payload, indent=2) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--which", default="all",
                        help="all, or a comma list of cell names")
    parser.add_argument("--port0", type=int, default=21020)
    args = parser.parse_args()
    for path in (S45A, S43A):
        if not path.is_file():
            print(f"missing {path}", file=sys.stderr)
            return 1
    install()
    chosen = cells(args.games)
    if args.which != "all":
        want = set(args.which.split(","))
        chosen = [c for c in chosen if c["name"] in want]
    payload = {
        "ticket": "14P.4e Part 2",
        "host": host_info(),
        "arguments": {
            "seed": 14,
            "rounds": 3,
            "round_frames": 3600,
            "characters": ["ZEN", "ZEN"],
            "search": "3,4,16",
            "honest": 4,
            "search_threads": 2,
            "search_lead": 1,
            "games": args.games,
            "source": "eval/research/14.5b/eval-run.sh",
        },
        "accounting": (
            "The two seats run at the same time. Each wall bucket is the "
            "stretch where that work is the highest active one: search, then "
            "policy forward, then the rest of the Python bridge, then protocol, "
            "then the socket wait. Java engine is the JVM's CPU during play, "
            "capped at the socket wait it overlaps; the rest of that wait is "
            "pyftg socket. The parts are a split of wall time. seat_sum_s is "
            "each seat's own clock and can add up to more than the wall."
        ),
        "fice_search_split": {
            "inference_s": None,
            "simulation_s": None,
            "reason": (
                "FICE_SEARCH_PROFILE is off in the library the bridge loads. "
                "The clocks (rollout inference as sp_self and sp_opp, simulation "
                "as sp_step) are compiled out, and search_profile_print is not "
                "exported. fice_search_last_ms is one decision time. Building the "
                "clocks in also splits the fused forward into two passes, so that "
                "binary is a different workload. The fice_search bucket is the "
                "wall time of search_observe, search_begin and search_decide."
            ),
        },
        "loaded": {
            "status": "not_run",
            "reason": (
                "The loaded run needs a box and Henry's go. This host has 4 cores. "
                "A searched cell already uses 2 search threads plus the JVM and "
                "the Python process, so filling the remaining cores here is not "
                "the full-load measurement."
            ),
            "prior_s45_box_s_per_game": {"alone": 27, "loaded": 75},
        },
        "alone": [],
    }
    for i, spec in enumerate(chosen):
        payload["alone"].append(run_cell(spec, args.port0 + i))
        write_doc(payload)
    write_doc(payload)
    return 0 if all(row["exit"] == 0 and row["error"] is None for row in payload["alone"]) else 1


if __name__ == "__main__":
    sys.exit(main())
