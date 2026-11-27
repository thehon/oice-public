"""18.2a. Observation spec v9 (752 floats): the layout, and bit identity of the rows the trainer env (env_eval steps
engine/fice.h) and bridge/agent.py build, on every frame of a 3-round cc match, with use_live_control on and off.

The env side is `env_eval --step-log-rows 1`: before each step it writes the row the policy is about to read and the
delayed frame as the bridge would pack it. The agent side is a PufferAgent handed those same delayed frames and the live
isControl, and a policy that records what it was shown."""
import json
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import pad_obs  # noqa: E402
from bridge.agent import PufferAgent  # noqa: E402
from bridge.fice import Engine  # noqa: E402
from bridge.policy import Policy  # noqa: E402
from tools.test_cc_parity import ENV_EVAL, LD, CHARS, CKPT, run_env_eval  # noqa: E402
import tools.run_manifest as run_manifest  # noqa: E402

WIDTH = 752
KEYS, MACROS, LEVER, SNAP, LIVE, QUEUE = 264, 404, 614, 654, 750, 751


def padded_v9(directory, name, cadence="cc", live=True):
    """s41c's weights padded to spec 9 (zeros past column 264), with the cadence fields written."""
    base = Path(directory) / name
    pad_obs.pad(str(CKPT.with_suffix(".bin")), str(CKPT.with_suffix(".json")), str(base.with_suffix(".bin")),
                str(base.with_suffix(".json")), 9)
    side = json.loads(base.with_suffix(".json").read_text())
    side["cadence_mode"] = cadence
    side["use_live_control"] = live
    base.with_suffix(".json").write_text(json.dumps(side))
    return str(base.with_suffix(".bin"))


def f32(value):
    return struct.pack("<f", value)


class Recorder(Policy):
    """Plays the env's recorded actions and keeps every row it was shown."""

    def __init__(self, live):
        self.cadence_mode = "cc"
        self.hold_actions = False
        self.obs_spec = 9
        self.use_live_control = live
        self.script = []
        self.rows = []
        self.asked = False

    def reset(self):
        pass

    def act(self, obs, mask):
        self.asked = True
        self.rows.append(list(obs)[:WIDTH])
        return self.script.pop(0)

    def observe(self, obs, mask):
        self.rows.append(list(obs)[:WIDTH])


def load_log(tmp, args):
    steps, out = run_env_eval(tmp, args + ["--step-log-rows", "1"])
    return steps, out


def split_log(path_lines):
    steps = [row for row in path_lines if "step" in row]
    rows = {row["rows"]: row for row in path_lines if "rows" in row}
    return steps, rows


def run_rows(tmp, args):
    log = Path(tmp) / "steps.jsonl"
    cmd = [str(ENV_EVAL), "--rounds", "3", "--round-frames", "240", "--delay", "14", "--episodes", "1", "--seed", "7",
           "--chars", str(CHARS), "--step-log", str(log), "--step-log-rows", "1"] + args
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT,
                          env={"LD_LIBRARY_PATH": LD, "PATH": "/usr/bin:/bin"})
    assert proc.returncode == 0, proc.stderr
    return split_log([json.loads(line) for line in log.read_text().splitlines()])


class Spec(unittest.TestCase):
    def test_widths_and_version(self):
        header = (ROOT / "engine/fice.h").read_text()
        self.assertEqual(int(re.search(r"#define FICE_OBS_SPEC_VERSION (\d+)", header).group(1)), 9)
        self.assertEqual(pad_obs.obs_width(9), WIDTH)
        self.assertEqual(run_manifest.run_obs({"env": {"obs_spec": "9"}}), (9, WIDTH))
        for spec, width in ((2, 210), (3, 264), (4, 516), (5, 728), (6, 784), (7, 572), (8, 280)):
            self.assertEqual(pad_obs.obs_width(spec), width)
        self.assertEqual((KEYS, MACROS, LEVER, SNAP, LIVE, QUEUE), (264, 404, 614, 654, 750, 751))

    def test_only_v2_and_v3_pad_to_v9(self):
        with tempfile.TemporaryDirectory() as tmp:
            padded_v9(tmp, "ok")
            with self.assertRaises(SystemExit):
                pad_obs.pad(str(Path(tmp) / "ok.bin"), str(Path(tmp) / "ok.json"), str(Path(tmp) / "b.bin"),
                            str(Path(tmp) / "b.json"), 9)   # a spec 9 file is not below 9


class RowIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def agent_rows(self, steps, rows, seat, live):
        """Every row a PufferAgent builds from the env's delayed frames, one per step."""
        policy = Recorder(live)
        engine = Engine()
        current = [b""]
        engine.pack = lambda frame, round_frames: current[0]
        agent = PufferAgent(policy, engine, policy_cadence="decision")
        agent.initialize(SimpleNamespace(character_names=["ZEN", "ZEN"], max_hps=[400, 400]), seat == 0)
        out = []
        for row in steps:
            wire = bytes.fromhex(rows[row["step"]]["wire"][seat])
            current[0] = wire
            front = bool(row["front"][seat]) if row["dec"][seat] else True
            fighters = [SimpleNamespace(front=front), SimpleNamespace(front=front)]
            frame = SimpleNamespace(empty_flag=bool(wire[0]), current_frame_number=int.from_bytes(wire[1:5], "little"),
                                    character_data=fighters)
            if row["dec"][seat]:
                policy.script = [row["act"][seat]]
            agent.get_information(frame, bool(row["ctl"][seat]))
            before = len(policy.rows)
            agent.processing()
            assert len(policy.rows) == before + 1, "the agent built no row on this step"
            out.append(policy.rows[-1])
            if row["round_end"]:
                agent.round_end(None)
        return out

    def check(self, args, seats, live):
        with tempfile.TemporaryDirectory() as tmp:
            steps, rows = run_rows(tmp, args)
            self.assertEqual(sum(row["round_end"] for row in steps), 3)
            for seat in seats:
                got = self.agent_rows(steps, rows, seat, live)
                self.assertEqual(len(got), len(steps))
                for row, mine in zip(steps, got):
                    want = rows[row["step"]]["obs"][seat]
                    self.assertEqual(len(want), WIDTH)
                    for col in range(WIDTH):
                        if f32(want[col]) != f32(mine[col]):
                            self.fail(f"seat {seat} step {row['step']} column {col}: env {want[col]} agent {mine[col]}")
            return steps, rows

    def test_cc_against_cc_with_live_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = padded_v9(tmp, "a", live=True)
            b = padded_v9(tmp, "b", live=True)
            steps, rows = self.check(["--policy", "checkpoint", "--weights", a, "--opponent-weights", b], [0, 1], True)
        for seat in (0, 1):
            self.assertTrue(any(rows[row["step"]]["obs"][seat][LIVE] == 1.0 for row in steps))
            for row in steps:   # the live entry is the isControl the agent is handed, and nothing else moves with it
                self.assertEqual(rows[row["step"]]["obs"][seat][LIVE], float(row["ctl"][seat]))

    def test_cc_against_cc_without_live_control(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = padded_v9(tmp, "a", live=False)
            b = padded_v9(tmp, "b", live=False)
            steps, rows = self.check(["--policy", "checkpoint", "--weights", a, "--opponent-weights", b], [0, 1], False)
        for seat in (0, 1):
            self.assertTrue(all(rows[row["step"]]["obs"][seat][LIVE] == 0.0 for row in steps))

    def test_cc_seat_against_a_repeat_bot(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = padded_v9(tmp, "a", live=True)
            self.check(["--policy", "checkpoint", "--weights", a, "--bot", "5"], [0], True)


class Meaning(unittest.TestCase):
    """The env's rows against the step log: keys, macros, queue and live control, rebuilt independently."""

    def test_history_blocks_follow_what_the_seat_sent(self):
        engine = Engine()
        with tempfile.TemporaryDirectory() as tmp:
            a = padded_v9(tmp, "a", live=True)
            steps, rows = run_rows(tmp, ["--policy", "checkpoint", "--weights", a, "--bot", "5"])
        seat = 0
        bits = (1, 2, 4, 8, 16, 32, 64)   # A B C U D L R
        keys, macros, queue = [], [], 0
        checked_macro = checked_queue = 0
        for row in steps:
            obs = rows[row["step"]]["obs"][seat]
            # entries 264..403: the last 20 keys sent before this step, right-aligned, oldest first.
            window = keys[-20:]
            want = [0.0] * (20 - len(window)) * 7
            for key in window:
                want += [1.0 if key & bit else 0.0 for bit in bits]
            self.assertEqual(obs[KEYS:MACROS], want, f"step {row['step']}: keys")
            # entries 404..613: the last 5 issued macros.
            slots = macros[-5:]
            hot = [0.0] * ((5 - len(slots)) * 42)
            for macro in slots:
                hot += [1.0 if i == macro else 0.0 for i in range(42)]
            self.assertEqual(obs[MACROS:LEVER], hot, f"step {row['step']}: macros")
            checked_macro += bool(slots)
            self.assertEqual(f32(obs[QUEUE]), f32(queue / 3.0), f"step {row['step']}: queue")
            checked_queue += queue > 0
            # Now this step happens: the seat sends a key, maybe issues a macro.
            if row["dec"][seat]:
                macros.append(row["act"][seat])
                length = len(engine.cc_keys(row["act"][seat], bool(row["front"][seat])))
                queue = length - 1
            elif queue > 0:
                queue -= 1
            keys.append(row["key"][seat])
            if row["round_end"]:
                keys, macros, queue = [], [], 0
        self.assertGreater(checked_macro, 100)
        self.assertGreater(checked_queue, 10)

    def test_snapshots_are_the_delayed_frames_four_eight_twelve_back(self):
        engine = Engine()

        def features(wire, seat):
            """The 32 floats of one delayed frame, by the tracker's own code: feed it, then ask from 4 frames on."""
            tracker = engine.snap_new()
            engine.obs(wire, seat, spec=9, snap=tracker)
            later = bytearray(wire)
            later[1:5] = (int.from_bytes(wire[1:5], "little", signed=True) + 4).to_bytes(4, "little", signed=True)
            row = engine.obs(bytes(later), seat, spec=9, snap=tracker)
            return [float(x) for x in row[SNAP + 2 * 32:SNAP + 3 * 32]]

        with tempfile.TemporaryDirectory() as tmp:
            a = padded_v9(tmp, "a", live=False)
            steps, rows = run_rows(tmp, ["--policy", "checkpoint", "--weights", a, "--bot", "5"])
        seat = 0
        wires = {}      # delayed frame number -> its wire, this round
        present = absent = 0
        for index, row in enumerate(steps):
            if index == 0 or steps[index - 1]["round_end"]:
                wires = {}
            wire = bytes.fromhex(rows[row["step"]]["wire"][seat])
            obs = rows[row["step"]]["obs"][seat]
            if wire[0]:
                for k in range(3):
                    self.assertEqual(obs[SNAP + k * 32:SNAP + (k + 1) * 32], [0.0] * 32, f"step {row['step']}: empty")
                continue
            frame = int.from_bytes(wire[1:5], "little", signed=True)
            wires[frame] = wire
            for k in range(3):
                older = frame - (3 - k) * 4
                got = obs[SNAP + k * 32:SNAP + (k + 1) * 32]
                if older in wires:
                    want = features(wires[older], seat)
                    self.assertEqual([f32(x) for x in got], [f32(x) for x in want], f"step {row['step']}: snapshot {k}")
                    self.assertEqual(got[31], 1.0)
                    present += 1
                else:
                    self.assertEqual(got, [0.0] * 32, f"step {row['step']}: snapshot {k} should be absent")
                    absent += 1
        self.assertGreater(present, 300)
        self.assertGreater(absent, 20)   # the first twelve frames of every round


if __name__ == "__main__":
    unittest.main()
