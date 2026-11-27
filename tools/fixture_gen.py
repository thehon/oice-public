#!/usr/bin/env python3
"""Run deterministic scripted agents against the pinned FightingICE jar."""
import argparse
import asyncio
import fcntl
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

from pyftg import AIInterface, Key
from pyftg.aiinterface.command_center import CommandCenter
from pyftg.models.enums.state import State
from pyftg.socket.aio.gateway import Gateway

ROOT = Path(__file__).resolve().parent.parent
LETTERS = "ABCUDLR"
GROUND_ACTIONS = (
    "FORWARD_WALK", "DASH", "BACK_STEP", "CROUCH", "JUMP", "FOR_JUMP",
    "BACK_JUMP", "STAND_GUARD", "CROUCH_GUARD", "THROW_A", "THROW_B",
    "STAND_A", "STAND_B", "CROUCH_A", "CROUCH_B", "STAND_FA", "STAND_FB",
    "CROUCH_FA", "CROUCH_FB", "STAND_D_DF_FA", "STAND_D_DF_FB",
    "STAND_F_D_DFA", "STAND_F_D_DFB", "STAND_D_DB_BA", "STAND_D_DB_BB",
)
AIR_ACTIONS = (
    "AIR_GUARD", "AIR_A", "AIR_B", "AIR_DA", "AIR_DB", "AIR_FA", "AIR_FB",
    "AIR_UA", "AIR_UB", "AIR_D_DF_FA", "AIR_D_DF_FB", "AIR_F_D_DFA",
    "AIR_F_D_DFB", "AIR_D_DB_BA", "AIR_D_DB_BB",
)
SPECIAL_GROUND = (
    "STAND_D_DF_FA", "STAND_D_DF_FB", "STAND_F_D_DFA", "STAND_F_D_DFB",
    "STAND_D_DB_BA", "STAND_D_DB_BB",
)
SPECIAL_AIR = (
    "AIR_D_DF_FA", "AIR_D_DF_FB", "AIR_F_D_DFA", "AIR_F_D_DFB",
    "AIR_D_DB_BA", "AIR_D_DB_BB",
)
MOVEMENT_ACTIONS = {"FORWARD_WALK", "DASH", "BACK_STEP", "CROUCH", "JUMP", "FOR_JUMP", "BACK_JUMP"}


def script_key(seed, player, rnd, t):
    if t < 0:
        return ""
    block = t // 8
    h = hashlib.sha256(f"{seed}:{player}:{rnd}:{block}".encode()).digest()
    keys = ""
    if h[0] % 3 == 0: keys += "A"
    if h[1] % 5 == 0: keys += "B"
    if h[2] % 7 == 0: keys += "C"
    keys += ["", "U", "D", "L", "R", "DL", "DR", "UL", "UR"][h[3] % 9]
    return "".join(c for c in LETTERS if c in keys)


def choose(seed, player, rnd, slot, choices):
    digest = hashlib.sha256(f"{seed}:{player}:{rnd}:{slot}".encode()).digest()
    return choices[digest[0] % len(choices)], digest


def super_cost(character):
    path = ROOT / "third_party/FightingICE7.1/data/characters" / character / "Motion.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        for row in stream:
            fields = row.rstrip("\r\n").split(",")
            if fields[0] == "STAND_D_DF_FC":
                return -int(fields[19])
    raise RuntimeError(f"STAND_D_DF_FC missing from {path}")


def frame_dict(frame):
    """Serialize game state without random observer-only attack UUIDs."""
    result = frame.to_dict()
    def drop_identifiers(value):
        if isinstance(value, dict):
            for key in list(value):
                if key == "identifier":
                    del value[key]
                else:
                    drop_identifiers(value[key])
        elif isinstance(value, list):
            for child in value:
                drop_identifiers(child)
    drop_identifiers(result)
    return result


class ScriptAgent(AIInterface):
    def __init__(self, name, seed, player, script, character):
        self._name, self.seed, self.player = name, seed, player
        self.script, self.character = script, character
        self.super_cost = super_cost(character)
        self.cc = CommandCenter()
        self.records = []
        self.nd = self.delayed = None
        self.is_control = False
        self.key_letters = ""
        self.call = 0
        self.player_number = player == "P1"
        self.last_round = None
        self.probe_stage = 0
        self.probe_button = "A"

    def name(self): return self._name
    def is_blind(self): return True
    def initialize(self, game_data, player_number): self.player_number = player_number
    def get_non_delay_frame_data(self, frame_data): self.nd = frame_data
    def get_information(self, frame_data, is_control): self.delayed, self.is_control = frame_data, is_control
    def get_screen_data(self, screen_data): pass
    def get_audio_data(self, audio_data): pass
    def _letters(self, key):
        return "".join(c for c in LETTERS if getattr(key, c))

    def _record(self, t, rnd):
        self.records.append({
            "call": self.call, "nd_frame": t, "nd_round": rnd,
            "is_control": self.is_control,
            "delayed": frame_dict(self.delayed) if self.delayed is not None else None,
            "non_delayed": frame_dict(self.nd) if self.nd is not None else None,
            "key": self.key_letters,
        })
        self.call += 1

    def _action(self, t, rnd, me, other):
        slot = t // (12 if self.script == "rush" else 20)
        if self.script == "projectile":
            # NEZ's 236A travels long enough that repeated, cancellable casts
            # against a retreating opponent create overlapping live attacks.
            return "STAND_D_DF_FA"
        if self.script == "jump":
            # Keep a jumping fighter blocking while airborne.  This still
            # issues exactly one jump command per 30-frame slot, but gives an
            # opposing air attack a real guard target instead of an idle one.
            # The direction is derived from the current non-delayed frame.
            if me.state == State.AIR:
                return "AIR_GUARD"
            if t % 30:
                return None
            return choose(self.seed, self.player, rnd, t // 30, ("JUMP", "FOR_JUMP", "BACK_JUMP"))[0]
        if self.script == "rush":
            action, digest = choose(self.seed, self.player, rnd, slot, ("STAND_B", "CROUCH_B", "STAND_FA"))
            if t % 60 == 0:
                action = "THROW_A"
        else:
            choices = SPECIAL_AIR if me.state == State.AIR else SPECIAL_GROUND
            if self.script == "macro":
                choices = AIR_ACTIONS if me.state == State.AIR else GROUND_ACTIONS
            action, digest = choose(self.seed, self.player, rnd, slot, choices)
        if abs(me.x - other.x) > 250 and action not in MOVEMENT_ACTIONS:
            action = "DASH" if digest[1] & 1 else "FORWARD_WALK"
        if me.state != State.AIR and me.energy >= self.super_cost:
            action = "STAND_D_DF_FC"
        return action

    def _air_coverage_key(self, t, me, other):
        """Drive command-table holes that CommandCenter cannot express.

        pyftg's AIR_FA/AIR_FB macro is deliberately used by ``macro``.  It
        expands each into an up-forward frame followed by a button frame,
        which the Java command table resolves as AIR_A/AIR_B.  These two
        coverage scripts use one physical Key for the diagonal and button,
        matching an ordinary controller input and exercising the Java action
        that the macro spelling cannot reach.
        """
        forward = "R" if me.front else "L"
        back = "L" if me.front else "R"
        if me.state == State.AIR:
            if self.script == "airguard":
                return back
            if not self.is_control:
                return ""
            # Complete a raw probe only while Java accepts input. The fourth
            # key has history 6,8,2,3+button; malformed long-623 branches
            # must leave it as a normal air attack. Alternate A/B to cover
            # both air sibling branches, then check opposing directions.
            keys = (forward, "U", "D", "D" + forward + self.probe_button, "LR")
            key = keys[self.probe_stage]
            self.probe_stage += 1
            if self.probe_stage == len(keys):
                self.probe_stage = 0
                self.probe_button = "B" if self.probe_button == "A" else "A"
            return key
        self.probe_stage = 0
        if t % 72 == 0:
            return "U" + forward
        if abs(me.x - other.x) > 180:
            return forward
        return ""

    def _low_coverage_key(self, t, me, other):
        """Approach, then repeatedly test crouching guard recovery."""
        forward = "R" if me.front else "L"
        if abs(me.x - other.x) > 165:
            return forward
        return "D" + forward + "B" if t % 72 == 0 else ""

    def _ground_623_key(self, me):
        """Queue an invalid 623 history during recovery, then test ground A/B.

        An up input would normally turn a controllable fighter airborne. Java
        still stores keys while recovery disables commands, so this probe starts
        a harmless attack, sends 6,8,2 during its recovery, and presses 3+A/B
        on the first controllable ground frame.
        """
        forward = "R" if me.front else "L"
        if self.probe_stage == 0:
            if self.is_control and me.state != State.AIR:
                self.probe_stage = 1
                return "A"
            return ""
        if self.probe_stage in (1, 2, 3):
            if self.is_control:
                return ""
            key = (forward, "U", "D")[self.probe_stage - 1]
            self.probe_stage += 1
            return key
        if self.is_control and me.state != State.AIR:
            key = "D" + forward + self.probe_button
            self.probe_stage = 0
            self.probe_button = "B" if self.probe_button == "A" else "A"
            return key
        return ""

    def processing(self):
        t = self.nd.current_frame_number if self.nd is not None else -1
        rnd = self.nd.current_round if self.nd is not None else -1
        if self.script == "random":
            self.key_letters = script_key(self.seed, self.player, rnd, t)
        elif self.script == "idle" or self.nd is None:
            self.key_letters = ""
        else:
            me = self.nd.get_character(self.player_number)
            other = self.nd.get_character(not self.player_number)
            if self.script in ("air", "airguard") and me is not None and other is not None:
                self.key_letters = self._air_coverage_key(t, me, other)
                self._record(t, rnd)
                return
            if self.script == "ground623" and me is not None:
                self.key_letters = self._ground_623_key(me)
                self._record(t, rnd)
                return
            if self.script == "low" and me is not None and other is not None:
                self.key_letters = self._low_coverage_key(t, me, other)
                self._record(t, rnd)
                return
            if self.script in ("flee", "crouchguard") and me is not None:
                back = "L" if me.front else "R"
                self.key_letters = back + ("D" if self.script == "crouchguard" else "")
                self._record(t, rnd)
                return
            if self.last_round is not None and rnd != self.last_round:
                self.cc.skill_cancel()
            self.last_round = rnd
            self.cc.set_frame_data(self.nd, self.player_number)
            if self.cc.get_skill_flag():
                self.key_letters = self._letters(self.cc.get_skill_key())
            elif me is None or other is None:
                self.key_letters = ""
            elif self.script == "guard":
                crouch = t % 180 >= 120
                self.key_letters = ("L" if me.front else "R") + ("D" if crouch else "")
            else:
                period = 30 if self.script == "jump" else (12 if self.script == "rush" else 20)
                keep_air_guard = self.script == "jump" and me.state == State.AIR
                if t % period and not keep_air_guard:
                    self.key_letters = ""
                else:
                    action = self._action(t, rnd, me, other)
                    if action is None:
                        self.key_letters = ""
                    else:
                        self.cc.command_call(action)
                        self.key_letters = self._letters(self.cc.get_skill_key())
        self._record(t, rnd)
    def input(self):
        return Key(**{c: c in self.key_letters for c in LETTERS})
    def round_end(self, round_result):
        self.cc.skill_cancel()
        self.records.append({"round_end": round_result.to_dict()})
    def game_end(self): pass
    def close(self): pass


def wait_ready(log_path, proc, timeout=30):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-20:])
            raise RuntimeError(f"Java exited during startup ({proc.returncode})\n{tail}")
        try:
            if "Waiting to launch a game" in log_path.read_text(errors="replace"):
                return True
        except OSError:
            pass
        time.sleep(.2)
    return False


async def play(args, agents):
    gateway = Gateway("127.0.0.1", args.port)
    gateway.register_ai("ScriptP1", agents[0])
    gateway.register_ai("ScriptP2", agents[1])
    try:
        timeout = 60 + args.rounds * args.frames / 50
        await asyncio.wait_for(
            gateway.run_game([args.c1, args.c2], ["ScriptP1", "ScriptP2"], 1), timeout=timeout
        )
    finally:
        await gateway.close_game()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--c1", default="ZEN"); p.add_argument("--c2", default="ZEN")
    p.add_argument("--seed", type=int, default=1); p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--frames", type=int, default=600); p.add_argument("--port", type=int, default=31415)
    scripts = ("random", "idle", "macro", "special", "guard", "jump", "rush", "air", "airguard", "ground623",
               "projectile", "flee", "crouchguard", "low")
    p.add_argument("--script1", choices=scripts, default="random")
    p.add_argument("--script2", choices=scripts, default="random")
    p.add_argument("--hp1", type=int, default=400); p.add_argument("--hp2", type=int, default=400)
    args = p.parse_args()
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()): p.error(f"output directory is not empty: {out}")
    replay_dir = ROOT / "third_party/FightingICE7.1/log/replay"
    log_dir = ROOT / "third_party/FightingICE7.1/log"
    lock_path = log_dir / ".fixture_gen.lock"
    if args.hp1 < 1 or args.hp2 < 1:
        p.error("--hp1 and --hp2 must be positive")
    cmd = [str(ROOT / "tools/run_java.sh"), "--port", str(args.port), "--rounds", str(args.rounds), "--frames", str(args.frames),
           "--hp1", str(args.hp1), "--hp2", str(args.hp2)]
    agents = [ScriptAgent("ScriptP1", args.seed, "P1", args.script1, args.c1),
              ScriptAgent("ScriptP2", args.seed, "P2", args.script2, args.c2)]
    proc = None
    forced_kill = False
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        before = set(replay_dir.glob("*.json")) if replay_dir.exists() else set()
        try:
            with (out / "java.log").open("wb") as log:
                proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                wait_ready(out / "java.log", proc)
                play_started = time.monotonic()
                asyncio.run(play(args, agents))
                wall_seconds = time.monotonic() - play_started
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    forced_kill = True
                    proc.kill(); proc.wait()
        finally:
            if proc is not None and proc.poll() is None:
                forced_kill = True
                proc.kill(); proc.wait()
        new = list(set(replay_dir.glob("*.json")) - before)
        if len(new) != 1:
            raise RuntimeError(f"expected one new replay JSON, found {len(new)}")
        shutil.move(str(new[0]), out / "java_log.json")
        dat = new[0].with_suffix(".dat")
        if dat.exists(): dat.unlink()
        fcntl.flock(lock_file, fcntl.LOCK_UN)
    java_log_lines = (out / "java.log").read_text(errors="replace").splitlines()
    running = next((line for line in java_log_lines if line.startswith("Running:")), "")
    if not running:
        raise RuntimeError("java.log did not contain the command line")
    java_cmdline = shlex.split(running[len("Running:"):].strip())
    java_version = subprocess.run(["java", "-version"], capture_output=True, text=True).stderr.splitlines()[0]
    def checksum(name):
        for line in (ROOT / "third_party/checksums.sha256").read_text().splitlines():
            digest, filename = line.split(None, 1)
            if filename == name: return digest
        raise RuntimeError(f"missing checksum for {name}")
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    log_data = json.loads((out / "java_log.json").read_text())
    coverage_actions = sorted({fighter["action"] for frames in log_data["rounds"] for frame in frames
                               for fighter in (frame["P1"], frame["P2"])})
    meta = {"c1": args.c1, "c2": args.c2, "seed": args.seed, "rounds": args.rounds,
            "frames": args.frames, "pyftg": "2.3", "engine": "7.1", "cmdline": java_cmdline,
            "java_exit": proc.returncode, "java_killed": forced_kill, "java_version": java_version,
            "jar_sha256": hashlib.sha256((ROOT / "third_party/FightingICE7.1/FightingICE.jar").read_bytes()).hexdigest(),
            "engine_zip_sha256": checksum("DareFightingICE-7.1.zip"),
            "resource_zip_sha256": checksum("resource-7.1.zip"),
            "git_head": git_head + ("-dirty" if status else ""),
            "script": "sha256-block8-v1",
            "script1": args.script1, "script2": args.script2,
            "max_hp": [args.hp1, args.hp2], "wall_seconds": wall_seconds,
            "coverage_actions": coverage_actions}
    if proc.returncode != 0 and not forced_kill:
        raise RuntimeError(f"Java exited with status {proc.returncode}")
    for label, agent in zip(("P1", "P2"), agents):
        with (out / f"agent_{label}.jsonl").open("w") as f:
            for rec in agent.records: f.write(json.dumps(rec, sort_keys=True) + "\n")
    (out / "meta.json").write_text(json.dumps(meta, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
