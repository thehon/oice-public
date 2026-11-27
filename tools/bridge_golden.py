#!/usr/bin/env python3
"""Record a fresh live PufferAgent match and verify its wire-decoded
observations against an independent ground truth.

The ground truth is fice_obs_from_frame's delayed view, computed by
replaying this same match's actual keys -- as Java itself logged them,
independently of anything the bridge computed -- through the pure C engine
(engine/build/obs_dump --replay, the same replay-then-observe path
obs_golden.py already exercises against the committed F2 fixtures).

Two things are checked against that ground truth, at every frame Java
logged and for both seats:

1. A fresh re-pack of the bridge's own recorded `delayed` dict, through the
   production wire packer (bridge/fice.py's Engine.pack). This is the M1
   check: a bug in the packer (e.g. swapped fields) corrupts this side but
   not the ground truth, so it can no longer hide behind comparing a
   recording against itself.
2. The `observation` the live policy actually saw and acted on, wherever one
   was recorded (every decision tick). This catches a live agent using a
   stale observation for its recorded delayed frame -- e.g. a decision-tick
   accounting bug -- which a same-tick re-pack alone would not: it would
   dutifully reproduce whatever was recorded.
"""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import shutil
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

from pyftg.socket.aio.gateway import Gateway

from bridge.agent import PufferAgent
from bridge.fice import Engine
from bridge.policy import RandomPolicy
from obs_lib import controller_vector, field_name, parse_dump, pending_vector

ROOT = Path(__file__).resolve().parents[1]
REPLAY_DIR = ROOT / "third_party/FightingICE7.1/log/replay"
LOG_DIR = ROOT / "third_party/FightingICE7.1/log"


def objectify(value):
    if isinstance(value, dict): return SimpleNamespace(**{k: objectify(v) for k, v in value.items()})
    if isinstance(value, list): return [objectify(v) for v in value]
    return value


def wait_until_ready(proc, timeout):
    # See bridge/watch.py: the port opens before the game scene accepts run
    # requests, so a request sent in that gap is refused and pyftg then
    # waits out its own timeout instead of ever getting a reply.
    ready = threading.Event()

    def pump():
        for line in proc.stderr:
            sys.stderr.write(line)
            if "Waiting to launch a game" in line: ready.set()

    threading.Thread(target=pump, daemon=True).start()
    deadline = time.monotonic() + timeout
    while not ready.wait(0.25):
        if proc.poll() is not None:
            raise SystemExit(f"game exited with status {proc.returncode} before it was ready")
        if time.monotonic() > deadline:
            raise SystemExit(f"game was not ready within {timeout} s")


async def play(port, c1, c2, opponent, agent):
    gateway = Gateway("127.0.0.1", port)
    gateway.register_ai("PufferAgent", agent)
    try:
        await asyncio.wait_for(gateway.run_game([c1, c2], ["PufferAgent", opponent], 1), 180)
    finally:
        await gateway.close_game()


def record_match(out_dir, args):
    """Play one fresh live match. Returns the bridge's own recording and
    Java's authoritative replay log for the same match."""
    out_dir.mkdir(parents=True, exist_ok=True)
    record_path = out_dir / "agent_P1.json"
    java_log_path = out_dir / "java_log.json"
    cmd = [str(ROOT / "tools/run_java.sh"), "--port", str(args.port), "--rounds", str(args.rounds),
           "--frames", str(args.round_frames)]
    lock_path = LOG_DIR / ".fixture_gen.lock"
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        before = set(REPLAY_DIR.glob("*.json")) if REPLAY_DIR.exists() else set()
        proc = subprocess.Popen(cmd, cwd=ROOT, stderr=subprocess.PIPE, text=True)
        try:
            wait_until_ready(proc, 120)
            agent = PufferAgent(RandomPolicy(args.seed), Engine(), args.round_frames, record=str(record_path))
            asyncio.run(play(args.port, args.c1, args.c2, args.opponent, agent))
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill(); proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill(); proc.wait()
        new = list(set(REPLAY_DIR.glob("*.json")) - before)
        if len(new) != 1:
            raise SystemExit(f"expected one new Java replay log, found {len(new)}")
        shutil.move(str(new[0]), java_log_path)
        dat = new[0].with_suffix(".dat")
        if dat.exists(): dat.unlink()
        fcntl.flock(lock_file, fcntl.LOCK_UN)
    if not record_path.exists():
        raise SystemExit("bridge produced no recording -- did the match run any ticks?")
    return record_path, java_log_path


def write_keys(java_log, keys_path):
    """Extract per-frame P1/P2 keys, in call order. Returns a (round, frame)
    label per line, so a mismatch can be reported by round and frame."""
    letters = (("key_a", "A"), ("key_b", "B"), ("key_c", "C"), ("key_up", "U"),
               ("key_down", "D"), ("key_left", "L"), ("key_right", "R"))
    labels = []
    with keys_path.open("w", encoding="utf-8") as out:
        for round_id, frames in enumerate(java_log["rounds"]):
            for frame in frames:
                key = lambda player: "".join(letter for name, letter in letters if frame[player].get(name, False)) or "-"
                out.write(f"{round_id} {frame['current_frame']} {key('P1')} {key('P2')}\n")
                labels.append((round_id, frame["current_frame"]))
    return labels


def check_vector(kind, round_id, frame_no, seat, fresh, expected, base=0):
    if len(fresh) != len(expected):
        raise SystemExit(
            f"BRIDGE GOLDEN MISMATCH ({kind}) round {round_id} frame {frame_no} seat {seat} "
            f"length {len(fresh)} vs {len(expected)}")
    for i, (a, b) in enumerate(zip(fresh, expected)):
        if struct.pack("<f", a) != struct.pack("<f", b):
            element = base + i
            raise SystemExit(
                f"BRIDGE GOLDEN MISMATCH ({kind}) round {round_id} frame {frame_no} seat {seat} "
                f"element {element} ({field_name(element)}): bridge={a!r} replay={b!r}")


def reconstruct_ctrl(calls, action_repeat):
    """The context each call's observation saw, from decision actions and
    emitted keys. A tick of 0 is a round boundary: the observation is
    invalid, and the key emitted on that call is the next observation's."""
    ctrl = {"valid": False, "action": 0, "key": 0, "phase": 0, "action_repeat": action_repeat}
    seen = []
    for call in calls:
        if call.get("tick", 0) == 0:
            ctrl = {"valid": False, "action": 0, "key": 0, "phase": 0,
                    "action_repeat": action_repeat}
        seen.append(dict(ctrl))
        macro = call["action"] if call.get("action") is not None else ctrl["action"]
        ctrl = {"valid": True, "action": macro, "key": call["key"],
                "phase": call["tick"] % action_repeat, "action_repeat": action_repeat}
    return seen


def reconstruct_pending(calls):
    """The key and macro history each call's observation saw. A tick of 0
    clears it, the same rule as reconstruct_ctrl. The call's own emission
    is the next observation's."""
    keys, macros = [], []
    seen = []
    for call in calls:
        if call.get("tick", 0) == 0:
            keys, macros = [], []
        seen.append(pending_vector(keys, macros))
        keys = keys + [call.get("key", 0)]
        if len(keys) > 12:
            keys = keys[-12:]
        if call.get("action") is not None:
            macros = macros + [call["action"]]
            if len(macros) > 3:
                macros = macros[-3:]
    return seen


def check_controllers(calls, action_repeat, place=None):
    """Every recorded call's ctrl must match the reconstruction. Decision
    calls also compare observation[213:264] with that context, and a v4
    observation's entries 264-473 with the pending-input history. Returns
    the number of contexts checked. A recording whose keys are all zero
    fails: the live match has to have exercised a nonzero key."""
    contexts = reconstruct_ctrl(calls, action_repeat)
    pending = reconstruct_pending(calls)
    nonzero = 0
    for index, (call, ctx) in enumerate(zip(calls, contexts)):
        round_id, frame_no = place(index, call) if place else (call.get("tick"), call.get("call", index))
        if call.get("ctrl") != ctx:
            raise SystemExit(
                f"BRIDGE GOLDEN MISMATCH (recorded ctrl) round {round_id} frame {frame_no}: "
                f"record={call.get('ctrl')!r} reconstructed={ctx!r}")
        if ctx.get("key"):
            nonzero += 1
        if call.get("observation") is not None:
            built = controller_vector(
                ctx["valid"], ctx["action"], ctx["key"], ctx["phase"], action_repeat)
            check_vector(
                "controller", round_id, frame_no, 0, call["observation"][213:264], built, base=213)
            if len(call["observation"]) >= 474:
                check_vector(
                    "pending", round_id, frame_no, 0,
                    call["observation"][264:474], pending[index], base=264)
    if nonzero == 0:
        raise SystemExit("BRIDGE GOLDEN: no checked controller context had a nonzero key")
    return len(calls)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("runs/bridge_golden"))
    p.add_argument("--c1", default="ZEN"); p.add_argument("--c2", default="ZEN")
    p.add_argument("--opponent", default="MctsAi23i")
    p.add_argument("--seed", type=int, default=1); p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--round-frames", type=int, default=600); p.add_argument("--port", type=int, default=31415)
    args = p.parse_args()

    out = args.out if args.out.is_absolute() else ROOT / args.out
    if out.exists(): shutil.rmtree(out)
    record_path, java_log_path = record_match(out, args)

    record = json.loads(record_path.read_text(encoding="utf-8"))
    java_log = json.loads(java_log_path.read_text(encoding="utf-8"))
    labels = write_keys(java_log, out / "keys.txt")

    subprocess.run(["make", "-C", str(ROOT / "engine"), "build/obs_dump"], check=True)
    command = [str(ROOT / "engine/build/obs_dump"), "--replay", "--chars",
               str(ROOT / "third_party/FightingICE7.1/data/characters"),
               "--c1", args.c1, "--c2", args.c2, "--frames", str(args.round_frames),
               "--rounds", str(args.rounds), "--keys", str(out / "keys.txt")]
    truth = parse_dump(subprocess.run(command, check=True, text=True, capture_output=True).stdout)
    if len(truth) != 2 * len(labels):
        raise SystemExit(f"replay produced {len(truth)} vectors for {len(labels)} logged frames")

    engine = Engine()
    action_repeat = int(record.get("action_repeat", 4))

    def place(index, call):
        del index
        if call.get("delayed") is None:
            return ("-", call.get("call"))
        label = call["call"]
        if label >= len(labels):
            raise SystemExit(f"call {label} has no matching Java-logged frame")
        return labels[label]

    checked_ctrls = check_controllers(record["calls"], action_repeat, place)
    checked_frames = checked_decisions = 0
    for call in record["calls"]:
        if call["delayed"] is None: continue
        index = call["call"]
        if index >= len(labels):
            raise SystemExit(f"call {index} has no matching Java-logged frame")
        round_id, frame_no = labels[index]
        wire = engine.pack(objectify(call["delayed"]), args.round_frames)
        for seat in (0, 1):
            # The wire repack has no keys to project with. Compare the v4 prefix.
            check_vector("repack", round_id, frame_no, seat,
                         list(engine.obs(wire, seat))[:516], list(truth[(index, seat)])[:516])
        checked_frames += 1
        # Entries 0-212 are the replay. 213-263 are the controller block,
        # checked for every call above: a rejected or truncated input does
        # not identify the macro, so Java is not asked to recover it.
        if call["observation"] is not None:
            game = list(truth[(index, 0)][:213])
            check_vector("recorded decision", round_id, frame_no, 0, call["observation"][:213], game)
            # The legality tail is the delayed state's mask. History sits
            # between the two and is checked with the controller context.
            legal = list(truth[(index, 0)][474:516])
            check_vector(
                "recorded legality", round_id, frame_no, 0,
                call["observation"][474:516], legal, base=474)
            checked_decisions += 1

    if checked_frames == 0:
        raise SystemExit("no frames were checked -- the match produced no delayed views")
    print(f"BRIDGE GOLDEN MATCH {checked_frames} frames, {checked_decisions} decisions, "
          f"{checked_ctrls} controller contexts, {len(labels)} java-logged frames")


if __name__ == "__main__":
    main()
