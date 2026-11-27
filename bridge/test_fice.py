"""Offline production-packer checks against the frozen observation vectors."""
import gzip
import json
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace
import unittest

from bridge.agent import CHARS_DIR, PufferAgent
from bridge.fice import Engine, WIRE_SIZE
from bridge.policy import Policy, RandomPolicy


ROOT = Path(__file__).resolve().parents[1]


def object_from_dict(value):
    if isinstance(value, dict):
        return SimpleNamespace(**{key: object_from_dict(item) for key, item in value.items()})
    if isinstance(value, list):
        return [object_from_dict(item) for item in value]
    return value


def delayed_frame(record):
    delayed = object_from_dict(record["delayed"])
    return SimpleNamespace(
        empty_flag=delayed.empty_flag,
        current_frame_number=delayed.current_frame_number,
        character_data=delayed.character_data,
    )


class BridgeFiceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()
        with gzip.open(ROOT / "fixtures/smoke/agent_P1.jsonl.gz", "rt", encoding="utf-8") as stream:
            cls.calls = [json.loads(line) for line in stream if '"delayed"' in line]
        with gzip.open(ROOT / "fixtures/obs_golden.json.gz", "rt", encoding="utf-8") as stream:
            cls.golden = json.load(stream)["vectors"]["smoke"]

    def test_packer_matches_frozen_vectors(self):
        for call, self_index, expected in self.golden:
            wire = self.engine.pack(delayed_frame(self.calls[call]), 600)
            self.assertEqual(len(wire), WIRE_SIZE)
            actual = list(self.engine.obs(wire, self_index))
            self.assertEqual(len(actual), 784)
            self.assertGreaterEqual(len(expected), 516)
            # The wire builder cannot project. Entries 0-515 match the
            # golden prefix; the v5 tail stays zero.
            self.assertEqual(actual[516:], [0.0] * (len(actual) - 516))
            for element, (left, right) in enumerate(zip(actual[:516], expected[:516])):
                self.assertEqual(
                    struct.pack("<f", left), struct.pack("<f", right),
                    f"call {call}, player {self_index}, element {element}",
                )

    def test_spec5_empty_tail_and_search_refusal(self):
        self.engine.proj_load(CHARS_DIR, "ZEN", "ZEN")
        wire = self.engine.pack(None, 600)
        actual = list(self.engine.obs(wire, 0, spec=5, own_keys=[], delay=14))
        self.assertEqual(actual[516:726], [0.0] * 210)
        self.assertEqual(actual[726], 0.0)
        self.assertEqual(struct.pack("<f", actual[727]), struct.pack("<f", 14.0 / 16.0))
        policy = SimpleNamespace(obs_spec=5, weights_path="checkpoint.bin")
        with self.assertRaises(RuntimeError):
            PufferAgent(policy, self.engine, search="3,4,16")
        # 16.1b: spec 6 is the v5 row plus the hold block (784); search on it is refused like spec 5.
        # 16.1c: spec 7 (v4 plus the block, 572) is accepted and may search; 8 is unknown.
        with self.assertRaises(RuntimeError):
            PufferAgent(SimpleNamespace(obs_spec=6, weights_path="checkpoint.bin"), self.engine, search="3,4,16")
        # 16.10a: spec 8 (v3 plus the opponent-reading block, 280) is accepted and may search; 9 is unknown.
        # 18.2a: spec 9 (v3 plus the delay-complete block, 752) is accepted, search on it is refused until 18.5b; 10 is unknown.
        with self.assertRaises(RuntimeError):
            PufferAgent(SimpleNamespace(obs_spec=10), self.engine)
        with self.assertRaises(RuntimeError):
            PufferAgent(SimpleNamespace(obs_spec=9, weights_path="checkpoint.bin"), self.engine, search="3,4,16")
        PufferAgent(SimpleNamespace(obs_spec=9), self.engine)
        PufferAgent(SimpleNamespace(obs_spec=7, weights_path="checkpoint.bin"), self.engine, search="3,4,16")
        PufferAgent(SimpleNamespace(obs_spec=8, weights_path="checkpoint.bin"), self.engine, search="3,4,16")

    def test_empty_frame_and_mask(self):
        wire = self.engine.pack(None, 600)
        self.assertEqual(len(wire), WIRE_SIZE)
        plain = list(self.engine.obs(wire, 0))
        self.assertEqual(plain[209], 1.0)
        # Stage, controller, and pending inputs stay zero. The legality
        # tail is the empty-frame mask, the same mask the sampler sees.
        self.assertEqual(plain[210:474], [0.0] * 264)
        mask = list(self.engine.mask(wire, 0))
        self.assertEqual(len(mask), self.engine.num_issuable)
        self.assertEqual(plain[474:516], [float(bit) for bit in mask])
        self.assertEqual(plain[516:], [0.0] * (len(plain) - 516))
        self.assertEqual(mask[0], 1)
        self.assertEqual(mask[-1], 0)

    def test_keys_and_random_policy(self):
        self.assertEqual(self.engine.keys(0, True), [])
        self.assertTrue(self.engine.keys(1, True))
        mask = [1, 0, 1, 1]
        first = RandomPolicy(7)
        second = RandomPolicy(7)
        self.assertEqual([first.act((), mask) for _ in range(10)],
                         [second.act((), mask) for _ in range(10)])
        with self.assertRaises(ValueError):
            first.act((), [0, 0])

    def test_policy_observe_exported(self):
        self.assertTrue(callable(self.engine.policy_observe))

    def test_frame_cadence_observes_between_decisions(self):
        frame = SimpleNamespace(empty_flag=True, current_frame_number=0)
        policy = _CountingPolicy()
        agent = PufferAgent(policy, self.engine, policy_cadence="frame")
        agent._delayed = frame
        for _ in range(8):
            agent.processing()
        kinds = [kind for kind, _, _ in policy.calls]
        self.assertEqual(kinds, ["act", "observe", "observe", "observe",
                                 "act", "observe", "observe", "observe"])
        lengths = policy.calls[0][1:]
        for call in policy.calls:
            self.assertEqual(call[1:], lengths)
            self.assertGreater(call[1], 0)
            self.assertGreater(call[2], 0)

    def test_decision_cadence_never_observes(self):
        frame = SimpleNamespace(empty_flag=True, current_frame_number=0)
        policy = _CountingPolicy()
        agent = PufferAgent(policy, self.engine, policy_cadence="decision")
        agent._delayed = frame
        for _ in range(8):
            agent.processing()
        self.assertEqual([kind for kind, _, _ in policy.calls], ["act", "act"])

    def test_round_end_resets_and_next_call_acts(self):
        frame = SimpleNamespace(empty_flag=True, current_frame_number=0)
        policy = _CountingPolicy()
        agent = PufferAgent(policy, self.engine, policy_cadence="frame")
        agent._delayed = frame
        agent.processing()
        agent.processing()
        self.assertEqual([kind for kind, _, _ in policy.calls], ["act", "observe"])
        agent._call = 7
        agent._records.append({"kept": True})
        agent._latency_ns.append(1)
        records = list(agent._records)
        latency = list(agent._latency_ns)
        agent.round_end(None)
        self.assertEqual(policy.resets, 1)
        self.assertEqual(agent._keys, [0, 0, 0])
        self.assertEqual(agent._current, 0)
        self.assertEqual(agent._macro, 0)
        self.assertFalse(agent._ctrl["valid"])
        self.assertEqual(agent._tick, 0)
        self.assertIsNone(agent._delayed)
        self.assertEqual(agent._call, 7)
        self.assertEqual(agent._records, records)
        self.assertEqual(agent._latency_ns, latency)
        self.assertIn({"kept": True}, agent._records)
        agent.processing()
        self.assertEqual(policy.calls[-1][0], "act")

    def test_reused_initialize_drops_keys_and_phase(self):
        policy = _CountingPolicy()
        agent = PufferAgent(policy, self.engine, policy_cadence="frame")
        agent._keys = [1, 2, 3]
        agent._current = 9
        agent._tick = 2
        agent._delayed = SimpleNamespace(empty_flag=False, current_frame_number=4)
        agent.initialize(SimpleNamespace(), True)
        self.assertEqual(policy.resets, 1)
        self.assertEqual(agent.reset_count, 1)
        self.assertEqual(agent._keys, [0, 0, 0])
        self.assertEqual(agent._current, 0)
        self.assertEqual(agent._macro, 0)
        self.assertFalse(agent._ctrl["valid"])
        self.assertEqual(agent._tick, 0)
        self.assertIsNone(agent._delayed)
        agent.processing()
        self.assertEqual(policy.calls[-1][0], "act")

    def test_emitted_macro_arrives_on_the_next_observation(self):
        frame = SimpleNamespace(empty_flag=True, current_frame_number=0)
        policy = _ObsPolicy()
        agent = PufferAgent(policy, self.engine, policy_cadence="frame")
        agent._delayed = frame
        keys = self.engine.keys(2, True)
        self.assertEqual(len(keys), 3)
        agent.processing()
        self.assertEqual(policy.seen[0][213], 0.0)
        self.assertEqual(policy.seen[0][217], 0.0)
        self.assertTrue(agent._ctrl["valid"])
        self.assertEqual(agent._ctrl["action"], 2)
        self.assertEqual(agent._ctrl["phase"], 0)
        self.assertEqual(agent._ctrl["key"], keys[0])
        # The observation of call n describes the key emitted on call n-1.
        expected = [(0, keys[0]), (1, keys[1]), (2, keys[2]), (3, 0)]
        for phase, key in expected:
            agent.processing()
            obs = policy.seen[-1]
            self.assertEqual(obs[209], 1.0)
            self.assertEqual(obs[210:213], [0.0, 0.0, 0.0])
            self.assertEqual(obs[213], 1.0)
            self.assertEqual(struct.pack("<f", obs[214]), struct.pack("<f", phase / 3))
            self.assertEqual(obs[217], 1.0)
            self._assert_key_bits(obs, key)
            hist = 264 + 11 * 7
            for index, bit in enumerate((1, 2, 4, 8, 16, 32, 64)):
                self.assertEqual(obs[hist + index], 1.0 if key & bit else 0.0)
            self.assertEqual(obs[348 + 2 * 42 + 2], 1.0)
        agent.round_end(None)
        agent._delayed = frame
        agent.processing()
        self.assertEqual(policy.seen[-1][213], 0.0)

    def _assert_key_bits(self, obs, key):
        for index, bit in enumerate((1, 2, 4, 8, 16, 32, 64)):
            self.assertEqual(obs[257 + index], 1.0 if key & bit else 0.0)

    def test_controller_context_is_checked_on_every_call(self):
        tools = str(ROOT / "tools")
        if tools not in sys.path:
            sys.path.insert(0, tools)
        import bridge_golden
        from obs_lib import controller_vector

        calls = []
        keys = (1, 2, 4)
        for tick, key in enumerate((*keys, 0, keys[0])):
            calls.append({
                "call": tick, "tick": tick, "key": key,
                "action": 2 if tick % 4 == 0 else None,
                "observation": None, "delayed": {},
            })
        for call, ctx in zip(calls, bridge_golden.reconstruct_ctrl(calls, 4)):
            call["ctrl"] = dict(ctx)
            if call["observation"] is None and call["action"] is not None:
                obs = [0.0] * 213
                obs.extend(controller_vector(
                    ctx["valid"], ctx["action"], ctx["key"], ctx["phase"], 4))
                call["observation"] = obs
        phase1 = next(call for call in calls if call["ctrl"]["phase"] == 1)
        self.assertNotEqual(phase1["ctrl"]["key"], 0)
        self.assertEqual(bridge_golden.check_controllers(calls, 4), len(calls))
        phase1["ctrl"]["key"] ^= 1
        with self.assertRaises(SystemExit) as caught:
            bridge_golden.check_controllers(calls, 4)
        self.assertIn("recorded ctrl", str(caught.exception))

    def test_wire_from_frame_matches_bridge_packer(self):
        """runs/bridge_golden is not in the tree. Pack the same fields the
        C encoder printed and compare bytes to Engine.pack."""
        binary = ROOT / "engine/build/test_state"
        chars = ROOT / "third_party/FightingICE7.1/data/characters"
        proc = subprocess.run(
            [str(binary), str(chars), "--wire-sample"],
            check=True, capture_output=True, text=True, cwd=ROOT,
        )
        sample = json.loads(proc.stdout)
        fighters = []
        for fighter in sample["fighters"]:
            fighters.append(SimpleNamespace(
                hp=fighter["hp"], energy=fighter["energy"],
                left=fighter["left"], right=fighter["right"],
                top=fighter["top"], bottom=fighter["bottom"],
                speed_x=fighter["speed_x"], speed_y=fighter["speed_y"],
                remaining_frame=fighter["remaining_frame"], hit_count=fighter["hit_count"],
                state=fighter["state"], action=fighter["action"],
                front=fighter["front"], control=fighter["control"],
                hit_confirm=fighter["hit_confirm"],
                attack_data=_wire_attack(fighter["attack"]),
                projectile_attack=[_wire_attack(slot) for slot in fighter["proj"]],
            ))
        frame = SimpleNamespace(
            empty_flag=bool(sample["empty"]),
            current_frame_number=sample["frame"],
            character_data=fighters,
        )
        packed = self.engine.pack(frame, sample["round_frames"])
        self.assertEqual(packed, bytes.fromhex(sample["wire"]))


def _wire_attack(values):
    """An absent attack matches the C encoder: current_frame -1, other fields 0."""
    if values is None:
        area = SimpleNamespace(left=0, right=0, top=0, bottom=0)
        return SimpleNamespace(
            empty_flag=True, current_hit_area=area, speed_x=0, speed_y=0, active=0,
            current_frame=-1, hit_damage=0, attack_type=0,
        )
    left, right, top, bottom, speed_x, speed_y, active, frame, damage, attack_type = values
    area = SimpleNamespace(left=left, right=right, top=top, bottom=bottom)
    return SimpleNamespace(
        empty_flag=False, current_hit_area=area, speed_x=speed_x, speed_y=speed_y,
        active=active, current_frame=frame, hit_damage=damage, attack_type=attack_type,
    )


class _CountingPolicy(Policy):
    def __init__(self):
        self.calls = []
        self.resets = 0

    def reset(self):
        self.resets += 1

    def act(self, obs, mask):
        self.calls.append(("act", len(obs), len(mask)))
        return 0

    def observe(self, obs, mask):
        self.calls.append(("observe", len(obs), len(mask)))


class _ObsPolicy(Policy):
    def __init__(self):
        self.seen = []

    def reset(self):
        return None

    def act(self, obs, mask):
        self.seen.append(list(obs))
        return 2

    def observe(self, obs, mask):
        self.seen.append(list(obs))


class WatchSearchFlagsTest(unittest.TestCase):
    """Task 9.4a. Parser cases do not launch Java."""

    def test_each_search_flag_parses(self):
        from bridge.watch import parse_args, validate_search

        args = parse_args([
            "--policy", "checkpoint", "--weights", "unused.bin",
            "--search", "3,4,16", "--honest", "4", "--search-threads", "4",
            "--search-lead", "1", "--opponent-weights", "opp.bin",
            "--opponent-search", "1,1,0",
        ])
        self.assertEqual(args.search, "3,4,16")
        self.assertEqual(args.honest, 4)
        self.assertEqual(args.search_threads, 4)
        self.assertEqual(args.search_lead, 1)
        self.assertEqual(args.opponent_search, "1,1,0")
        # A sidecar that names no search key accepts the command line.
        validate_search(args, sidecar={}, opponent_sidecar={})

    def test_search_flag_refused_unless_checkpoint(self):
        from bridge.watch import parse_args, validate_search

        for argv in (
            ["--search", "3,4,16"],
            ["--honest", "4"],
            ["--search-threads", "2"],
            ["--search-lead", "1"],
            ["--opponent-search", "1,1,0", "--opponent-weights", "opp.bin"],
        ):
            args = parse_args(argv)
            with self.assertRaises(SystemExit) as caught:
                validate_search(args, sidecar={}, opponent_sidecar={})
            self.assertIn("search flags require --policy checkpoint", str(caught.exception))

    def test_search_flag_refused_when_sidecar_does_not_name_it(self):
        from bridge.watch import parse_args, validate_search

        args = parse_args([
            "--policy", "checkpoint", "--weights", "unused.bin",
            "--search", "3,4,16", "--search-lead", "1",
        ])
        named = {"search": "3,4,16", "honest": 1}
        with self.assertRaises(SystemExit) as caught:
            validate_search(args, sidecar=named)
        self.assertIn("search_lead", str(caught.exception))
        self.assertIn("not named", str(caught.exception))
        mismatched = parse_args([
            "--policy", "checkpoint", "--weights", "unused.bin",
            "--search", "1,1,0",
        ])
        with self.assertRaises(SystemExit) as caught:
            validate_search(mismatched, sidecar={"search": "3,4,16"})
        self.assertIn("does not match", str(caught.exception))

    def test_opponent_search_requires_opponent_weights(self):
        from bridge.watch import parse_args, validate_search

        args = parse_args(["--policy", "checkpoint", "--weights", "unused.bin",
                           "--opponent-search", "1,1,0"])
        with self.assertRaises(SystemExit) as caught:
            validate_search(args, sidecar={})
        self.assertIn("--opponent-search requires --opponent-weights", str(caught.exception))


class SearchExtendWiringTest(unittest.TestCase):
    """14.4c. The bridge reaches the extension; off adds nothing."""

    def test_parse_search_extend(self):
        from tools.eval_bridge import parse_search_extend
        self.assertIsNone(parse_search_extend(None))
        self.assertEqual(parse_search_extend("4,64"), (4, 64))
        self.assertEqual(parse_search_extend("4,48"), (4, 48))
        self.assertEqual(parse_search_extend("4,32"), (4, 32))
        for bad in ("4", "4,64,1", "0,64", "4,0", "a,b", "-4,64", ""):
            with self.assertRaises(ValueError, msg=bad):
                parse_search_extend(bad)

    def test_agent_refuses_extend_without_search(self):
        engine = Engine()
        policy = SimpleNamespace(obs_spec=5, weights_path="checkpoint.bin")
        with self.assertRaises(ValueError):
            PufferAgent(policy, engine, search_extend=(4, 64))

    def test_engine_extend_and_counters(self):
        fixture = ROOT / "eval/research/tal-probe-v1/fixture-10.1e"
        manifest = json.loads((fixture / "manifest.json").read_text(encoding="utf-8"))
        weights = ROOT / manifest["checkpoint"]["path"]
        if not weights.is_file():
            self.skipTest("fixture checkpoint absent")
        engine = Engine()
        chars = manifest["characters"]
        search = engine.search_create(str(weights), str(CHARS_DIR), chars[0], chars[1],
                                      int(manifest["seat"]), 3, 4, 16, 1, 1, 1)
        try:
            work = engine.search_work(search)
            self.assertEqual(work["frames"], 0)
            self.assertEqual(work["decisions"], 0)
            self.assertEqual(engine.search_lead_stats(search)["collects"], 0)
            for step, cap in ((4, 16), (4, 15), (5, 64), (4, 300)):
                with self.assertRaises(ValueError, msg=f"{step},{cap}"):
                    engine.search_set_extend(search, step, cap)
            for step, cap in ((4, 64), (4, 48), (4, 32)):
                engine.search_set_extend(search, step, cap)
            engine.search_set_extend(search, 0, 0)
        finally:
            engine.search_free(search)


class GuardWrapperWiringTest(unittest.TestCase):
    """16.0b. Off by default; on, the held key is the key of record."""

    @classmethod
    def setUpClass(cls):
        with gzip.open(ROOT / "fixtures/smoke/agent_P1.jsonl.gz", "rt", encoding="utf-8") as stream:
            cls.calls = [json.loads(line) for line in stream if '"delayed"' in line]

    def test_argument_checks(self):
        engine = Engine()
        policy = _CountingPolicy()
        with self.assertRaises(ValueError):
            PufferAgent(policy, engine, guard_wrapper="G3", guard_log="x.jsonl")
        with self.assertRaises(ValueError):
            PufferAgent(policy, engine, guard_wrapper="G1")  # the mismatch log is required
        with self.assertRaises(ValueError):
            PufferAgent(policy, engine, guard_log="x.jsonl")
        with self.assertRaises(ValueError):
            PufferAgent(policy, engine, guard_wrapper="G1", guard_margin=401, guard_log="x.jsonl")
        with self.assertRaises(ValueError):
            PufferAgent(policy, engine, guard_margin=40)
        off = PufferAgent(policy, engine)
        self.assertEqual(off._guard_mode, 0)

    def test_guard_decide_reads_the_projected_present(self):
        engine = Engine()
        engine.proj_load(CHARS_DIR, "ZEN", "ZEN")
        wire = engine.pack(delayed_frame(self.calls[40]), 600)
        info, key = engine.guard_decide(wire, 0, [0] * 44, 1, 400, 0, 14)
        self.assertTrue(info & 1, "margin 400 is always in range")
        self.assertTrue(info & 8)
        self.assertIn(key, (16 | 32, 16 | 64, 32, 64))
        info, key = engine.guard_decide(wire, 0, [0] * 44, 0, 400, 0, 14)
        self.assertEqual((info, key), (0, 0))
        # an attack passes through G1
        info, key = engine.guard_decide(wire, 0, [0] * 44, 1, 400, 14, 14)
        self.assertFalse(info & 8)
        info, key = engine.guard_decide(wire, 0, [0] * 44, 2, 400, 14, 14)
        self.assertTrue(info & 8 or info & 2)

    def test_the_held_key_is_the_key_of_record(self):
        import tempfile
        engine = Engine()
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "guard.jsonl"
            policy = _CountingPolicy()
            agent = PufferAgent(policy, engine, policy_cadence="frame",
                                guard_wrapper="G1", guard_margin=400, guard_log=str(log))
            agent.initialize(SimpleNamespace(character_names=["ZEN", "ZEN"], max_hps=[400, 400]), True)
            sent = []
            for record in self.calls[:48]:
                agent._delayed = delayed_frame(record)
                agent.processing()
                sent.append(agent._current)
            holds = [row for row in agent._guard_rows if row["override"]]
            self.assertTrue(holds, "an idle policy in range is always replaced")
            by_tick = {row["tick"]: row for row in agent._guard_rows}
            for tick, row in by_tick.items():
                if tick + 3 >= len(sent):
                    continue
                if row["override"]:
                    # the held key is sent on all four frames of the decision
                    self.assertEqual(sent[tick:tick + 4], [row["hold"]] * 4, tick)
            # the history the observation and the search read is the keys sent
            self.assertEqual(agent._proj_keys, sent[-len(agent._proj_keys):])
            agent.round_end(None)
            lines = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(lines), len(by_tick))
            self.assertEqual({"game", "round", "tick", "intended", "info", "override", "hold",
                              "resolved", "control"}, set(lines[0]))
            self.assertEqual(len(lines[0]["resolved"]), 6)

    def test_off_sends_the_policys_own_keys(self):
        engine = Engine()
        policy = _CountingPolicy()
        agent = PufferAgent(policy, engine, policy_cadence="frame")
        agent.initialize(SimpleNamespace(character_names=["ZEN", "ZEN"], max_hps=[400, 400]), True)
        for record in self.calls[:24]:
            agent._delayed = delayed_frame(record)
            agent.processing()
            self.assertEqual(agent._current, 0)  # action 0 is neutral
        self.assertEqual(agent._guard_rows, [])


class _HoldPolicy(Policy):
    """Plays hold actions in turn on the ground, a plain tap otherwise. Wants the 46-wide mask."""
    hold_actions = True

    def __init__(self):
        self.seen_masks = []
        self.count = 0

    def reset(self):
        return None

    def act(self, obs, mask):
        self.seen_masks.append(len(mask))
        self.count += 1
        want = 42 + (self.count % 4)
        return want if mask[want] else (42 if mask[42] else 0)

    def observe(self, obs, mask):
        return None


class HoldActionsTest(unittest.TestCase):
    """16.1b. The agent plays holds on four frames, shows the 46-wide mask, and an old net is unchanged."""

    @classmethod
    def setUpClass(cls):
        with gzip.open(ROOT / "fixtures/smoke/agent_P1.jsonl.gz", "rt", encoding="utf-8") as stream:
            cls.calls = [json.loads(line) for line in stream if '"delayed"' in line]

    def _run(self, agent, player, n=120):
        agent.initialize(SimpleNamespace(character_names=["ZEN", "ZEN"], max_hps=[400, 400]), player)
        sent = []
        for record in self.calls[:n]:
            agent._delayed = delayed_frame(record)
            agent.processing()
            sent.append(agent._current)
        return sent

    def test_a_hold_is_sent_on_all_four_frames_on_either_seat(self):
        for player in (True, False):
            engine = Engine()
            policy = _HoldPolicy()
            agent = PufferAgent(policy, engine, policy_cadence="frame", record="/dev/null", record_diag=True)
            sent = self._run(agent, player)
            self.assertEqual(set(policy.seen_masks), {46})
            decisions = [r for r in agent._records if r.get("action") is not None]
            holds = [r for r in decisions if r["action"] >= 42]
            self.assertGreaterEqual(len(holds), 8)
            for row in holds:
                tick = row["tick"]
                seat = 0 if player else 1
                keys = {sent[tick + k] for k in range(4) if tick + k < len(sent)}
                self.assertEqual(len(keys), 1, (tick, row["action"], keys))
                self.assertNotEqual(keys.pop(), 0)

    def test_a_policy_without_holds_sees_them_masked_and_sends_nothing_new(self):
        engine = Engine()
        agent = PufferAgent(_CountingPolicy(), engine, policy_cadence="frame")
        self.assertFalse(agent._holds)
        wire = engine.pack(delayed_frame(self.calls[40]), 600)
        self.assertEqual(list(engine.mask_macros(wire, 0, 150, False))[42:], [0, 0, 0, 0])
        self.assertEqual(list(engine.mask_macros(wire, 0, 150, True))[42:], [1, 1, 1, 1])

    def test_a_v6_net_gets_a_784_row_with_the_lever_list_and_hold_legality(self):
        import tempfile
        from tools import test_pad_actions as tp
        from tools import pad_actions as pa
        engine = Engine()
        with tempfile.TemporaryDirectory() as tmp:
            hidden, layers, obs = 8, 1, 784
            count = pa.layout(obs, hidden, layers, 46, False)["total"]
            import random
            import array
            rng = random.Random(4)
            weights = array.array("f", [rng.uniform(-0.3, 0.3) for _ in range(count)])
            base = Path(tmp) / "v6"
            base.with_suffix(".bin").write_bytes(weights.tobytes())
            base.with_suffix(".json").write_text(json.dumps({
                "obs_size": 784, "hidden_size": hidden, "num_layers": layers, "act_sizes": [46],
                "obs_spec": 6, "abi": 4, "hold_actions": True, "sampling": "sample"}))
            from bridge.policy import CheckpointPolicy
            policy = CheckpointPolicy(str(base.with_suffix(".bin")), engine, seed=3)
            self.assertEqual((policy.obs_spec, policy.hold_actions), (6, True))
            seen_obs = []
            real_act = policy.act

            def spy(obs, mask):
                seen_obs.append(list(obs))
                return real_act(obs, mask)
            policy.act = spy
            agent = PufferAgent(policy, engine, policy_cadence="frame", record="/dev/null", record_diag=True)
            sent = self._run(agent, True, n=140)
            rows = [{"observation": o} for o in seen_obs]
            self.assertTrue(rows)
            seen_hold = False
            for row in rows:
                vec = row["observation"]
                self.assertEqual(len(vec), 784)
                lever = vec[728:768]
                for k in range(4):
                    self.assertAlmostEqual(sum(lever[k * 9:(k + 1) * 9]), 1.0, places=6)
                    self.assertTrue(0.0 <= lever[36 + k] <= 1.0)
                legal = vec[780:784]
                self.assertEqual(legal[0], 1.0)                       # hold back is legal on the ground and in the air
                macro_ext = vec[768:780]
                if any(macro_ext):
                    seen_hold = True
                    self.assertEqual(sum(macro_ext), sum(1 for x in macro_ext if x == 1.0))
            self.assertTrue(seen_hold, "no hold reached the macro history in 140 calls")

    def _v7_policy(self, tmp, engine, seed=4):
        import array
        import random
        from bridge.policy import CheckpointPolicy
        from tools import pad_actions as pa
        hidden, layers, obs = 8, 1, 572
        count = pa.layout(obs, hidden, layers, 46, False)["total"]
        rng = random.Random(seed)
        weights = array.array("f", [rng.uniform(-0.3, 0.3) for _ in range(count)])
        base = Path(tmp) / "v7"
        base.with_suffix(".bin").write_bytes(weights.tobytes())
        base.with_suffix(".json").write_text(json.dumps({
            "obs_size": 572, "hidden_size": hidden, "num_layers": layers, "act_sizes": [46],
            "obs_spec": 7, "abi": 4, "hold_actions": True, "sampling": "sample"}))
        return CheckpointPolicy(str(base.with_suffix(".bin")), engine, seed=3)

    def test_a_v7_net_gets_a_572_row_whose_block_is_the_v6_block_at_516(self):
        """Task 16.1c. v7 is v4 plus the hold block at 516. The same inputs through the v6 and v7 builders give
        the same 516 first entries (v4) and the same 56-float block."""
        import tempfile
        engine = Engine()
        engine.proj_load(CHARS_DIR, "ZEN", "ZEN")           # the v6 side of the comparison projects
        wire = engine.pack(delayed_frame(self.calls[40]), 600)
        pending = engine.pending([8, 8, 0, 4, 4, 4, 0, 1, 0, 0, 0, 0], [3, 43, 44])
        ctrl = engine.ctrl(43, 4, 1, 4, True)
        keys = [0, 0, 8, 8, 8, 8, 0, 4, 4, 4, 4, 1, 1, 0, 2, 2, 2, 2, 8, 8]
        v6 = list(engine.obs(wire, 0, ctrl, pending, 150, spec=6, own_keys=keys))
        v7 = list(engine.obs(wire, 0, ctrl, pending, 150, spec=7, own_keys=keys))
        v4 = list(engine.obs(wire, 0, ctrl, pending, 150, spec=4, own_keys=keys))
        self.assertEqual(v7[:516], v4[:516])
        self.assertEqual(v7[516:572], v6[728:784])
        self.assertTrue(any(v7[556:568]))                       # the holds in the macro history are in the block
        self.assertEqual(v7[572:], [0.0] * (len(v7) - 572))     # nothing beyond the 572 entries
        with tempfile.TemporaryDirectory() as tmp:
            policy = self._v7_policy(tmp, engine)
            self.assertEqual((policy.obs_spec, policy.hold_actions), (7, True))
            seen = []
            real_act = policy.act

            def spy(obs, mask):
                seen.append(list(obs))
                return real_act(obs, mask)
            policy.act = spy
            agent = PufferAgent(policy, engine, policy_cadence="frame", record="/dev/null", record_diag=True)
            self._run(agent, True, n=140)
            self.assertTrue(seen)
            holds = False
            for vec in seen:
                block = vec[516:572]
                for k in range(4):
                    self.assertAlmostEqual(sum(block[k * 9:(k + 1) * 9]), 1.0, places=6)
                self.assertEqual(block[52], 1.0)                # hold back is legal on the ground and in the air
                holds = holds or any(block[40:52])
                self.assertEqual(vec[572:], [0.0] * (len(vec) - 572))
            self.assertTrue(holds, "no hold reached the macro history in 140 calls")

    def test_a_searched_v7_net_runs_through_the_bridge_and_plays_holds(self):
        """Task 16.1c. Search is supported on v7: the live net, the rollout models and the honest catch-up read v7
        rows. A v7 hold net, searched, plays a game of frames without error and sends holds."""
        import tempfile
        engine = Engine()
        with tempfile.TemporaryDirectory() as tmp:
            policy = self._v7_policy(tmp, engine, seed=9)
            agent = PufferAgent(policy, engine, policy_cadence="frame", record="/dev/null", record_diag=True,
                                search="1,2,4", honest=1, search_seed=3)
            sent = self._run(agent, True, n=120)
            agent.close()
            actions = [r["action"] for r in agent._records if r.get("action") is not None]
            self.assertGreater(len(actions), 15)
            self.assertTrue(any(a is not None and a < 46 for a in actions))
            self.assertTrue(any(k != 0 for k in sent))

    def test_a_padded_old_checkpoint_plays_exactly_like_its_original_on_both_seats(self):
        import tempfile
        from bridge.policy import CheckpointPolicy
        from tools import pad_actions as pa
        from tools.test_pad_actions import write_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            src_bin, src_json, _w = write_checkpoint(tmp, seed=11)
            side = json.loads(Path(src_json).read_text())
            side["sampling"] = "sample"
            Path(src_json).write_text(json.dumps(side))
            pa.pad(str(src_bin), str(src_json), str(Path(tmp) / "m.bin"), str(Path(tmp) / "m.json"), "masked")
            for player in (True, False):
                outcomes = []
                for path in (src_bin, Path(tmp) / "m.bin"):
                    engine = Engine()
                    agent = PufferAgent(CheckpointPolicy(str(path), engine, seed=5), engine,
                                        policy_cadence="frame", record="/dev/null", record_diag=True)
                    sent = self._run(agent, player, n=140)
                    actions = [r["action"] for r in agent._records if r.get("action") is not None]
                    outcomes.append((sent, actions))
                self.assertEqual(outcomes[0], outcomes[1])
                self.assertTrue(all(a < 42 for a in outcomes[1][1]))
                self.assertGreater(len(outcomes[1][1]), 20)

    @unittest.skipUnless((ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin").is_file(),
                         "needs the ship checkpoint")
    def test_a_padded_ship_plays_exactly_like_the_ship_with_search_on_and_off(self):
        import tempfile
        from bridge.policy import CheckpointPolicy
        from tools import pad_actions as pa
        ship = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
        with tempfile.TemporaryDirectory() as tmp:
            padded = Path(tmp) / "ship46.bin"
            pa.pad(str(ship), str(ship.with_suffix(".json")), str(padded), str(padded.with_suffix(".json")), "masked")
            for search in (None, "1,2,4"):
                for player in (True, False):
                    outcomes = []
                    for path in (ship, padded):
                        engine = Engine()
                        extra = {} if search is None else {"search": search, "honest": 1, "search_seed": 3}
                        agent = PufferAgent(CheckpointPolicy(str(path), engine, seed=7), engine,
                                            policy_cadence="frame", record="/dev/null",
                                            record_diag=True, **extra)
                        sent = self._run(agent, player, n=100)
                        actions = [r["action"] for r in agent._records if r.get("action") is not None]
                        agent.close()
                        outcomes.append((sent, actions))
                    self.assertEqual(outcomes[0], outcomes[1], f"search {search} player {player}")
                    self.assertGreater(len(outcomes[1][1]), 15)
                    self.assertTrue(all(a < 42 for a in outcomes[1][1]))


    @unittest.skipUnless((ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin").is_file(),
                         "needs the ship checkpoint")
    def test_a_v3_to_v7_padded_ship_plays_exactly_like_the_ship_with_search_on_and_off(self):
        """Task 16.1c acceptance 3, bridge: the ship padded v3 to v7 (zero columns) and then masked to 46 wide
        plays the ship's game, searched or not, in both seats."""
        import tempfile
        from bridge.policy import CheckpointPolicy
        from tools import pad_actions as pa
        from tools import pad_obs
        ship = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
        with tempfile.TemporaryDirectory() as tmp:
            wide = Path(tmp) / "ship7.bin"
            pad_obs.pad(str(ship), str(ship.with_suffix(".json")), str(wide), str(wide.with_suffix(".json")), 7)
            padded = Path(tmp) / "ship7_46.bin"
            pa.pad(str(wide), str(wide.with_suffix(".json")), str(padded), str(padded.with_suffix(".json")), "masked")
            self.assertEqual(json.loads(padded.with_suffix(".json").read_text())["obs_spec"], 7)
            for search in (None, "1,2,4"):
                for player in (True, False):
                    outcomes = []
                    for path in (ship, padded):
                        engine = Engine()
                        extra = {} if search is None else {"search": search, "honest": 1, "search_seed": 3}
                        agent = PufferAgent(CheckpointPolicy(str(path), engine, seed=7), engine,
                                            policy_cadence="frame", record="/dev/null",
                                            record_diag=True, **extra)
                        sent = self._run(agent, player, n=100)
                        actions = [r["action"] for r in agent._records if r.get("action") is not None]
                        agent.close()
                        outcomes.append((sent, actions))
                    self.assertEqual(outcomes[0], outcomes[1], f"search {search} player {player}")
                    self.assertGreater(len(outcomes[1][1]), 15)


class EvalBridgeOpponentJarTest(unittest.TestCase):
    def test_missing_jar_is_refused_before_java(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("eval_bridge", ROOT / "tools/eval_bridge.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with self.assertRaises(SystemExit) as caught:
            mod.require_opponent_jar("NoSuchCompAi")
        self.assertIn("NoSuchCompAi.jar", str(caught.exception))

    def test_learned_state_is_removed_and_recorded(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("eval_bridge_state", ROOT / "tools/eval_bridge.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        target = mod.AI_DATA / "ERHEA_PI"
        target.mkdir(parents=True, exist_ok=True)
        marker = target / "pi-oppModel.zip"
        marker.write_bytes(b"x")
        mod.clear_learned_state("ERHEA_PI")
        self.assertFalse(target.exists())
        report = mod.build_report("ERHEA_PI", 1, "ZEN", "ZEN", 3, 3600, [], opponent_state="fresh")
        self.assertEqual(report["opponent"]["state"], "fresh")
        other = mod.build_report("ReiwaThunder", 1, "ZEN", "ZEN", 3, 3600, [])
        self.assertIsNone(other["opponent"]["state"])


if __name__ == "__main__":
    unittest.main()
