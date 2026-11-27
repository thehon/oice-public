"""18.1c. Native CommandCenter cadence: the sidecar contract, and frame-for-frame parity between the env
(env_eval --step-log, which steps engine/fice.h) and bridge/agent.py's PufferAgent.

The agent is fed what Java hands it: a delayed frame (empty for the first frames, a full frame after, carrying the
facing the env used) and the live isControl. A replay policy returns the action the env issued, and fails the test
if the agent acts on a different frame than the env did. The compared values, on every frame of every round, are
the emitted key, is_decision, ctrl_phase and is_control."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from bridge.agent import PufferAgent  # noqa: E402
from bridge.fice import Engine  # noqa: E402
from bridge.policy import CheckpointPolicy, Policy  # noqa: E402
from bridge.test_fice import _wire_attack  # noqa: E402

CKPT = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720"
CHARS = ROOT / "third_party/FightingICE7.1/data/characters"
ENV_EVAL = ROOT / "engine/build/env_eval"
LD = str(ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib")


def write_checkpoint(directory, name, **sidecar):
    """s41c's weights under a sidecar with the given extra fields (None removes a field)."""
    base = json.loads(CKPT.with_suffix(".json").read_text())
    for key, value in sidecar.items():
        if value is None:
            base.pop(key, None)
        else:
            base[key] = value
    path = Path(directory) / name
    shutil.copyfile(CKPT.with_suffix(".bin"), path.with_suffix(".bin"))
    path.with_suffix(".json").write_text(json.dumps(base))
    return str(path.with_suffix(".bin"))


def raw_sidecar(directory, name, extra_text):
    """A sidecar with a hand-written extra line, for values json.dumps would not produce."""
    base = json.loads(CKPT.with_suffix(".json").read_text())
    text = json.dumps(base)[:-1] + ", " + extra_text + "}"
    path = Path(directory) / name
    shutil.copyfile(CKPT.with_suffix(".bin"), path.with_suffix(".bin"))
    path.with_suffix(".json").write_text(text)
    return str(path.with_suffix(".bin"))


class ReplayPolicy(Policy):
    """Plays the env's recorded actions and records when the agent asked."""

    def __init__(self, cadence_mode="cc"):
        self.cadence_mode = cadence_mode
        self.hold_actions = False
        self.obs_spec = 3
        self.script = []
        self.asked = False

    def reset(self):
        pass

    def act(self, obs, mask):
        self.asked = True
        return self.script.pop(0)

    def observe(self, obs, mask):
        pass


def sample_frame_factory():
    proc = subprocess.run([str(ROOT / "engine/build/test_state"), str(CHARS), "--wire-sample"],
                          check=True, capture_output=True, text=True, cwd=ROOT)
    sample = json.loads(proc.stdout)

    def make(front, empty):
        if empty:
            return SimpleNamespace(empty_flag=True, current_frame_number=0)
        fighters = []
        for fighter in sample["fighters"]:
            fighters.append(SimpleNamespace(
                hp=fighter["hp"], energy=fighter["energy"], left=fighter["left"], right=fighter["right"],
                top=fighter["top"], bottom=fighter["bottom"], speed_x=fighter["speed_x"],
                speed_y=fighter["speed_y"], remaining_frame=fighter["remaining_frame"],
                hit_count=fighter["hit_count"], state=fighter["state"], action=fighter["action"],
                front=bool(front), control=fighter["control"], hit_confirm=fighter["hit_confirm"],
                attack_data=_wire_attack(fighter["attack"]),
                projectile_attack=[_wire_attack(slot) for slot in fighter["proj"]]))
        return SimpleNamespace(empty_flag=False, current_frame_number=sample["frame"], character_data=fighters)
    return make


def run_env_eval(tmp, args):
    log = Path(tmp) / "steps.jsonl"
    cmd = [str(ENV_EVAL), "--rounds", "3", "--round-frames", "240", "--delay", "14", "--episodes", "1",
           "--seed", "7", "--chars", str(CHARS), "--step-log", str(log)] + args
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT,
                          env={**os.environ, "LD_LIBRARY_PATH": LD})
    assert proc.returncode == 0, proc.stderr + proc.stdout
    return [json.loads(line) for line in log.read_text().splitlines()], proc.stdout


class SidecarContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def test_legacy_checkpoint_is_repeat_and_off(self):
        policy = CheckpointPolicy(str(CKPT.with_suffix(".bin")), self.engine)
        self.assertEqual((policy.cadence_mode, policy.use_live_control), ("repeat", False))

    def test_fields_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode, live in (("repeat", False), ("cc", False), ("cc", True), ("repeat", True)):
                path = write_checkpoint(tmp, "x", cadence_mode=mode, use_live_control=live)
                policy = CheckpointPolicy(path, self.engine)
                self.assertEqual((policy.cadence_mode, policy.use_live_control), (mode, live))

    def test_bad_values_are_load_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, path in (
                    ("unknown cadence", write_checkpoint(tmp, "a", cadence_mode="frame")),
                    ("non-string cadence", write_checkpoint(tmp, "b", cadence_mode=4)),
                    ("non-boolean live", write_checkpoint(tmp, "c", use_live_control="yes")),
                    ("numeric live", write_checkpoint(tmp, "d", use_live_control=1)),
                    ("cc with holds", write_checkpoint(tmp, "e", cadence_mode="cc", hold_actions=True, act_sizes=[46]))):
                with self.assertRaises(RuntimeError, msg=name):
                    CheckpointPolicy(path, self.engine)

    def test_agent_reads_the_cadence_from_the_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            cc = CheckpointPolicy(write_checkpoint(tmp, "cc", cadence_mode="cc"), self.engine)
            self.assertTrue(PufferAgent(cc, self.engine)._cc)
            self.assertFalse(PufferAgent(CheckpointPolicy(str(CKPT.with_suffix(".bin")), self.engine),
                                         self.engine)._cc)
            with self.assertRaises(ValueError):
                PufferAgent(cc, self.engine, search="1,1,1")
            with self.assertRaises(ValueError):
                PufferAgent(cc, self.engine, guard_wrapper="G1", guard_log="/dev/null")
            with self.assertRaises(ValueError):
                PufferAgent(ReplayPolicy("weird"), self.engine)
            self.assertTrue(PufferAgent(ReplayPolicy("repeat"), self.engine, cadence_mode="cc")._cc)


class Reports(unittest.TestCase):
    def test_the_bridge_report_names_a_non_default_cadence_only(self):
        from tools import eval_bridge as eb
        with tempfile.TemporaryDirectory() as tmp:
            legacy = eb._policy_block(write_checkpoint(tmp, "l"), 1, latest_root=None)
            cc = eb._policy_block(write_checkpoint(tmp, "c", cadence_mode="cc", use_live_control=True), 1,
                                  latest_root=None)
            self.assertNotIn("cadence_mode", legacy)
            self.assertNotIn("use_live_control", legacy)
            self.assertEqual((cc["cadence_mode"], cc["use_live_control"]), ("cc", True))
            for bad in ({"cadence_mode": "frame"}, {"use_live_control": 1}):
                path = Path(write_checkpoint(tmp, "bad", **bad)).with_suffix(".json")
                with self.assertRaises(ValueError):
                    eb._read_validated_sidecar(path)

    def test_eval_cell_reads_the_cadence_line_and_skips_it(self):
        from tools import eval_cell as ec
        text = "HEADER 3 200 14 4 ZEN ZEN 7 0 frame search off\ncadence_mode seat0 cc seat1 repeat use_live_control 1\n"
        self.assertEqual(ec.parse_cadence(text), {"cadence_mode": {"seat0": "cc", "seat1": "repeat",
                                                                   "use_live_control": 1}})
        self.assertEqual(ec.parse_cadence("HEADER 3 200 14 4 ZEN ZEN 7 0 frame search off\n"), {})
        with self.assertRaises(SystemExit):
            ec.parse_cadence("cadence_mode seat0 cc\n")


class Controller(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def agent(self, actions):
        policy = ReplayPolicy()
        policy.script = list(actions)
        agent = PufferAgent(policy, self.engine, policy_cadence="decision")
        agent.initialize(SimpleNamespace(character_names=["ZEN", "ZEN"], max_hps=[400, 400]), True)
        return agent, policy

    def test_phases_and_queue_for_one_and_three_key_actions(self):
        walk = 1
        dash = 2
        stand_a = 13
        agent, policy = self.agent([walk, walk, dash, stand_a])
        agent._delayed = SimpleNamespace(empty_flag=True, current_frame_number=0)
        rows = []
        for _ in range(6):
            policy.asked = False
            agent.processing()
            rows.append((policy.asked, agent._ctrl["phase"], agent._current))
        keys = {name: self.engine.cc_keys(i, True) for name, i in (("walk", walk), ("dash", dash), ("a", stand_a))}
        self.assertEqual(rows, [(True, 0, keys["walk"][0]), (True, 0, keys["walk"][0]),
                                (True, 0, keys["dash"][0]), (False, 1, keys["dash"][1]),
                                (False, 2, keys["dash"][2]), (True, 0, keys["a"][0])])
        self.assertEqual(len(keys["dash"]), 3)

    def test_the_queue_is_cleared_by_a_round_end(self):
        agent, policy = self.agent([2, 13])
        agent._delayed = SimpleNamespace(empty_flag=True, current_frame_number=0)
        agent.processing()
        self.assertEqual((agent._cc_pos, agent._cc_len), (1, 3))
        agent.round_end(None)
        self.assertEqual((agent._cc_pos, agent._cc_len, agent._cc_keys), (0, 0, [0, 0, 0]))
        policy.asked = False
        agent.processing()
        self.assertTrue(policy.asked)
        self.assertEqual(agent._ctrl["phase"], 0)

    def test_get_information_keeps_is_control_and_ignores_the_non_delayed_frame(self):
        agent, _ = self.agent([0])
        frame = SimpleNamespace(empty_flag=True, current_frame_number=3)
        agent.get_information(frame, True)
        self.assertTrue(agent._is_control)
        agent.get_information(frame, False)
        self.assertFalse(agent._is_control)
        before = agent._delayed
        agent.get_non_delay_frame_data(SimpleNamespace(empty_flag=False))
        self.assertIs(agent._delayed, before)


class Parity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()
        cls.make_frame = staticmethod(sample_frame_factory())

    def replay_seat(self, steps, seat, mode):
        """Drive one agent over the env's whole logged match and compare every frame."""
        policy = ReplayPolicy(mode)
        agent = PufferAgent(policy, self.engine, policy_cadence="decision", cadence_mode=mode)
        agent.initialize(SimpleNamespace(character_names=["ZEN", "ZEN"], max_hps=[400, 400]), seat == 0)
        frame = self.make_frame(True, True)
        compared = 0
        phases_seen = set()
        for row in steps:
            if row["dec"][seat]:
                frame = self.make_frame(row["front"][seat], row["empty"][seat])
                policy.script = [row["act"][seat]]
            agent.get_information(frame, bool(row["ctl"][seat]))
            policy.asked = False
            agent.processing()
            self.assertEqual(policy.asked, bool(row["dec"][seat]), f"step {row['step']}: decision")
            self.assertEqual(agent._current, row["key"][seat], f"step {row['step']}: key")
            self.assertEqual(agent._ctrl["phase"], row["phase"][seat], f"step {row['step']}: phase")
            self.assertEqual(agent._is_control, bool(row["ctl"][seat]), f"step {row['step']}: is_control")
            self.assertEqual(row["live"][seat], row["ctl"][seat], f"step {row['step']}: env live control")
            # env.is_decision is the step's record, cleared at episode reset: the match's last step reads 0 there
            # while step_act (dec here) still says the seat decided.
            if row is not steps[-1]:
                self.assertEqual(row["isdec"][seat], row["dec"][seat], f"step {row['step']}: is_decision")
            phases_seen.add(row["phase"][seat])
            compared += 1
            if row["round_end"]:
                agent.round_end(None)
        return compared, phases_seen

    def check(self, args, seats):
        with tempfile.TemporaryDirectory() as tmp:
            steps, out = run_env_eval(tmp, args)
            rounds = sum(row["round_end"] for row in steps)
            self.assertEqual(rounds, 3, "three rounds")
            for seat, mode in seats:
                compared, phases = self.replay_seat(steps, seat, mode)
                self.assertGreater(compared, 3 * 200)
                if mode == "cc":
                    self.assertTrue({0, 1, 2} <= phases, f"seat {seat}: a three-key action never ran ({phases})")
            return steps, out

    def test_cc_against_cc(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write_checkpoint(tmp, "a", cadence_mode="cc", use_live_control=True)
            b = write_checkpoint(tmp, "b", cadence_mode="cc", use_live_control=True)
            steps, out = self.check(["--policy", "checkpoint", "--weights", a, "--opponent-weights", b],
                                    [(0, "cc"), (1, "cc")])
        self.assertIn("seat0 cc seat1 cc", out)
        self.assertTrue(any(row["dec"] == [1, 0] or row["dec"] == [0, 1] for row in steps), "seats drift apart")

    def test_cc_against_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write_checkpoint(tmp, "a", cadence_mode="cc", use_live_control=True)
            steps, out = self.check(["--policy", "checkpoint", "--weights", a, "--bot", "5"],
                                    [(0, "cc")])
        self.assertIn("seat0 cc seat1 repeat", out)
        # The repeat seat keeps the 4-frame clock: its decisions are every fourth step of each round.
        tick, starts = 0, []
        for row in steps:
            if row["dec"][1]:
                starts.append(tick)
            tick = 0 if row["round_end"] else tick + 1
        self.assertTrue(all(t % 4 == 0 for t in starts))
        self.assertGreater(len(starts), 100)

    def test_repeat_against_repeat_is_the_old_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write_checkpoint(tmp, "a")
            steps, out = run_env_eval(tmp, ["--policy", "checkpoint", "--weights", a, "--bot", "5"])
        self.assertNotIn("cadence_mode", out)
        tick = 0
        for row in steps:
            self.assertEqual(row["dec"], [int(tick % 4 == 0)] * 2)
            self.assertEqual(row["phase"], [tick % 4] * 2)
            tick = 0 if row["round_end"] else tick + 1

    def test_bot_seat_flags(self):
        with tempfile.TemporaryDirectory() as tmp:
            steps, out = run_env_eval(tmp, ["--policy", "bot:3", "--bot", "5", "--cadence-mode", "cc",
                                            "--use-live-control", "1"])
        self.assertIn("seat0 cc seat1 cc use_live_control 1", out)
        self.assertTrue(any(row["dec"] != [1, 1] for row in steps), "seats never drifted apart")
        self.assertTrue(all(row["live"] == row["ctl"] for row in steps))

    def test_cc_is_refused_with_search_guard_and_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write_checkpoint(tmp, "a", cadence_mode="cc")
            for extra in (["--search", "1,1,0"], ["--guard-wrapper", "G1", "--guard-log", str(Path(tmp) / "g")],
                          ["--trace", str(Path(tmp) / "t")]):
                proc = subprocess.run([str(ENV_EVAL), "--policy", "checkpoint", "--weights", a, "--bot", "5",
                                       "--episodes", "1", "--rounds", "1", "--round-frames", "40",
                                       "--chars", str(CHARS)] + extra,
                                      capture_output=True, text=True, cwd=ROOT,
                                      env={**os.environ, "LD_LIBRARY_PATH": LD})
                self.assertEqual(proc.returncode, 2, extra)
                self.assertIn("cc seat is refused", proc.stderr)


if __name__ == "__main__":
    unittest.main()
