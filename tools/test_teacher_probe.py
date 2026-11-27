"""Tal-probe capture, replay, and dry-run. No Java, no collected corpus."""
import base64
import ctypes
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from tools.bridge_record import (
    build_manifest, capture_simulator, checkpoint_identity, env_eval_command,
    gzip_deterministic, record_one, run_env_eval, sample_draw_seeds, validate_manifest,
)
from tools.fabricate_checkpoint import fabricate
from tools.teacher_probe import (
    BRIDGE_OPPONENT_ID, CORPUS_VERSION, DISCOVERY_SEEDS, S30C_FINAL_STEP, S30C_RUN,
    VALIDATION_SEEDS, assert_no_split_leak, check_forbidden, dry_run, iter_games,
    replay, require_unique, rows_for_game, select_natural,
    _frame_from_delayed, _key_byte,
)


ROOT = Path(__file__).resolve().parents[1]

# Reviewer (s32 launch): these tests replay real checkpoints from
# eval/bridge_checkpoints/, which is gitignored. A fresh clone (a rental box)
# has none, so they skip there instead of failing `make gate`.
_LOCAL_CHECKPOINTS = [
    ROOT / "eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin",
    ROOT / "eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.json",
    ROOT / "eval/bridge_checkpoints/s3-obsv3-d8-s75/0000000099614720.bin",
    ROOT / "eval/bridge_checkpoints/s3-obsv3-d8-s75/0000000099614720.json",
]
needs_local_checkpoints = unittest.skipUnless(
    all(path.is_file() for path in _LOCAL_CHECKPOINTS),
    "needs the gitignored bridge checkpoints in eval/bridge_checkpoints/")

CHARS = ROOT / "third_party/FightingICE7.1/data/characters"


def _sha() -> str:
    return "ab" * 32


def _identity(**overrides):
    document = {
        "path": "weights.bin", "sha256": _sha(), "sidecar_sha256": "cd" * 32,
        "obs_spec": 3, "decoding": "sample", "abi": 2,
    }
    document.update(overrides)
    return document


def _manifest(**overrides):
    document = dict(
        producer="env_eval", game_id="g", commit="abc", seed=41, seat=0, rounds=1,
        round_frames=8, delay=0, action_repeat=4, input_sync=None,
        characters=["ZEN", "ZEN"], max_hp=[400, 400], checkpoint=_identity(),
        opponent={"kind": "bot", "level": 0}, search=None,
        files={"sim_trace": "sim_trace.json"}, captures=["simulator_keys"],
        behavior_decoding="sample",
    )
    document.update(overrides)
    return build_manifest(**document)


class SchemaTest(unittest.TestCase):
    def test_simulator_and_bridge_envelopes(self):
        sim = _manifest()
        self.assertEqual(sim["format"], "tal-probe-v1")
        self.assertEqual(sim["rebuild"], "pinned_init_and_issued_keys")
        self.assertIsNone(sim["input_sync"])
        self.assertEqual(sim["captures"], ["simulator_keys"])
        bridge = _manifest(
            producer="bridge_record", input_sync=True, search=None,
            files={"meta": "meta.json", "agent": "agent.json.gz", "java_log": "java_log.json.gz"},
            captures=["bridge_diag", "simulator_keys"],
            opponent=_identity() | {"kind": "checkpoint"},
        )
        self.assertIs(bridge["input_sync"], True)

    def test_schema_rejects_unknown_keys_and_the_wrong_producer_shape(self):
        sim = _manifest()
        sim["policy_rng"] = 1
        with self.assertRaises(ValueError):
            validate_manifest(sim)
        broken = _manifest()
        broken["input_sync"] = True
        broken["captures"] = ["bridge_diag"]
        with self.assertRaises(ValueError):
            validate_manifest(broken)
        bridge = _manifest(
            producer="bridge_record", input_sync=True,
            files={"meta": "meta.json", "agent": "agent.json.gz", "java_log": "java_log.json.gz"},
            captures=["bridge_diag", "simulator_keys"],
            opponent=_identity() | {"kind": "checkpoint"},
        )
        bridge["input_sync"] = None
        with self.assertRaises(ValueError):
            validate_manifest(bridge)


class SelectionTest(unittest.TestCase):
    def test_cell_count_split_and_selection(self):
        games = iter_games()
        self.assertEqual(sum(game["kind"] == "sim" for game in games), 120)
        self.assertEqual(sum(game["kind"] == "bridge" for game in games), 12)
        assert_no_split_leak(games)
        discovery = {game["game_id"] for game in games if game["split"] == "discovery"}
        validation = {game["game_id"] for game in games if game["split"] == "validation"}
        self.assertFalse(discovery & validation)
        self.assertTrue(all(game["seed"] in DISCOVERY_SEEDS for game in games if game["kind"] == "bridge"))
        self.assertEqual(CORPUS_VERSION, "tal-probe-v1")
        frames = list(range(0, 160, 4))
        game_id = games[0]["game_id"]
        self.assertEqual(select_natural(game_id, frames), select_natural(game_id, frames))
        self.assertEqual(len(select_natural(game_id, frames)), 32)
        other = select_natural(games[1]["game_id"], frames)
        self.assertEqual(len(other), 32)
        rows = rows_for_game(game_id, 41, frames, event_frames=[4, 8])
        self.assertTrue(all(row["tag"] == "natural" for row in rows["natural"]))
        self.assertEqual([row["tag"] for row in rows["event"]], ["event", "event"])
        self.assertTrue(all(row["split"] == "discovery" for row in rows["natural"]))
        held = rows_for_game("validation-game", 44, [0, 4])
        self.assertEqual(held["natural"][0]["split"], "validation")
        self.assertNotEqual(held["natural"][0]["game_id"], rows["natural"][0]["game_id"])

    def test_duplicate_game_id_and_forbidden_opponents(self):
        with self.assertRaises(ValueError):
            require_unique([{"game_id": "same"}, {"game_id": "same"}])
        with self.assertRaises(ValueError):
            check_forbidden("BlackMamba")
        with self.assertRaises(ValueError):
            check_forbidden("Thunder2021")
        with self.assertRaises(ValueError):
            check_forbidden("ERHEA_PI")
        with self.assertRaises(ValueError):
            check_forbidden("exp-s93")
        with self.assertRaises(ValueError):
            check_forbidden("s6-exp-s75-s93")
        check_forbidden("bot8")
        check_forbidden("bot9")
        check_forbidden(BRIDGE_OPPONENT_ID)
        check_forbidden("s6-exp-s75-s91")
        self.assertIn(41, DISCOVERY_SEEDS)
        self.assertIn(45, VALIDATION_SEEDS)
        ids = [game["game_id"] for game in iter_games()]
        self.assertTrue(any(game_id.startswith("sim-plain-") for game_id in ids))
        self.assertFalse(any("student" in game_id for game_id in ids))


class DryRunTest(unittest.TestCase):
    def _tree(self, root: Path, sums_text: dict[str, str] | None = None):
        runs = {
            "s23-gen2-d8-s77": 299892736,
            "s30b-warm-distil-h32e8o-100m-d8-s75": 99614720,
            S30C_RUN: S30C_FINAL_STEP,
            "s3-obsv3-d8-s75": 99614720,
            "s6-exp-s75-s91": 99614720,
        }
        texts = {}
        for run, step in runs.items():
            directory = root / run
            directory.mkdir(parents=True)
            blob = directory / f"{step:016d}.bin"
            side = directory / f"{step:016d}.json"
            blob.write_bytes(run.encode() + b"\n")
            side.write_text("{}\n", encoding="utf-8")
            lines = [f"{hashlib.sha256(blob.read_bytes()).hexdigest()}  {blob.name}"]
            if run == S30C_RUN:
                lines.insert(0, "11" * 32 + "  0000000094371840.bin")
            texts[run] = "\n".join(lines) + "\n"
        if sums_text:
            texts.update(sums_text)
        return texts

    def test_dry_run_counts_hashes_and_does_not_subprocess(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            texts = self._tree(root)
            with patch("subprocess.run", side_effect=AssertionError("subprocess.run")), \
                 patch("subprocess.Popen", side_effect=AssertionError("subprocess.Popen")):
                plan = dry_run(checkpoints=root, sums_by_run=texts, commit="DRY-RUN")
                from tools.teacher_probe import main
                sums_dir = root / "sums"
                sums_dir.mkdir()
                for run, text in texts.items():
                    (sums_dir / f"{run}.sha256").write_text(text, encoding="utf-8")
                printed = io.StringIO()
                with redirect_stdout(printed):
                    main(["dry-run", "--checkpoints", str(root), "--sums", str(sums_dir), "--commit", "DRY-RUN"])
            self.assertIn("commands are not launched", printed.getvalue())
            self.assertIn("simulator cells 120", printed.getvalue())
            self.assertEqual(plan["simulator_cells"], 120)
            self.assertEqual(plan["bridge_cells"], 12)
            self.assertEqual(len(plan["commands"]), 132)
            self.assertEqual(plan["event_rows"], [])
            self.assertIsNone(plan["event_count"])
            self.assertEqual(plan["s30c_final_step"], S30C_FINAL_STEP)
            self.assertGreaterEqual(plan["disk_free_bytes"], 0)
            sim = [line for line in plan["commands"] if "--capture-sim" in line]
            bridge = [line for line in plan["commands"] if "--capture-sim" not in line]
            self.assertEqual(len(sim), 120)
            self.assertEqual(len(bridge), 12)
            self.assertTrue(all("--behavior-decoding sample" in line and "--no-search" in line
                                for line in plan["commands"]))
            self.assertNotIn(subprocess, plan["commands"])

    def test_missing_checkpoint_bad_hash_and_s30c_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            texts = self._tree(root)
            with self.assertRaises(ValueError) as missing:
                dry_run(checkpoints=root / "absent", sums_by_run=texts)
            self.assertIn("missing checkpoint", str(missing.exception))
            wrong = dict(texts)
            wrong[S30C_RUN] = "22" * 32 + "  0000000099614720.bin\n" + "33" * 32 + "  0000000100000000.bin\n"
            with self.assertRaises(ValueError) as final:
                dry_run(checkpoints=root, sums_by_run=wrong)
            self.assertIn("s30c final step", str(final.exception))
            mismatch = dict(texts)
            mismatch["s23-gen2-d8-s77"] = "44" * 32 + "  0000000299892736.bin\n"
            with self.assertRaises(ValueError) as hashed:
                dry_run(checkpoints=root, sums_by_run=mismatch)
            self.assertIn("sha256 mismatch", str(hashed.exception))


class CaptureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.weights = Path(cls.tmp.name) / "tiny.bin"
        fabricate(cls.weights, hidden=16, layers=2, sampling="sample")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_invalid_metadata_refuses_before_launch(self):
        dest = Path(self.tmp.name) / "bad"
        args = SimpleNamespace(
            weights=str(self.weights) + ".missing", opponent_weights=str(self.weights),
            rounds=1, round_frames=8, max_frames=None, max_games=1, behavior_decoding="sample",
        )
        with patch("tools.bridge_record.subprocess.Popen", side_effect=AssertionError("launched")):
            with self.assertRaises(ValueError):
                record_one(dest, args, 1)
        side = Path(self.tmp.name) / "bad-side.bin"
        side.write_bytes(b"xyz")
        side.with_suffix(".json").write_text('{"sampling": "nope", "obs_spec": 5, "abi": 2}\n', encoding="utf-8")
        with self.assertRaises(ValueError):
            checkpoint_identity(side)
        with patch("tools.bridge_record.run_env_eval", side_effect=AssertionError("launched")):
            with self.assertRaises(ValueError):
                capture_simulator(
                    dest, weights=self.weights, seed=41, seat=0, commit="abc", rounds=1,
                    round_frames=8, delay=0, action_repeat=4, c1="ZEN", c2="ZEN",
                    behavior_decoding="argmax", bot=0, game_id="g", max_frames=8)
            with self.assertRaises(ValueError):
                capture_simulator(
                    dest, weights=self.weights, seed=41, seat=0, commit="abc", rounds=2,
                    round_frames=8, delay=0, action_repeat=4, c1="ZEN", c2="ZEN",
                    behavior_decoding="sample", bot=0, game_id="g", max_frames=8)

    def test_capture_on_off_and_repeated_sample_traces(self):
        source = (ROOT / "engine/tests/env_eval.c").read_text(encoding="utf-8")
        self.assertIn("0x9E3779B9", source)
        self.assertIn("0x85EBCA77", source)
        common = dict(
            weights=self.weights, seed=41, seat=0, commit="abc", rounds=1, round_frames=8,
            delay=0, action_repeat=4, c1="ZEN", c2="ZEN", behavior_decoding="sample",
            bot=0, max_frames=8,
        )
        first = capture_simulator(Path(self.tmp.name) / "on-a", game_id="tiny-a", **common)
        second = capture_simulator(Path(self.tmp.name) / "on-b", game_id="tiny-b", **common)
        off_command = env_eval_command(
            binary=ROOT / "engine/build/env_eval", weights=self.weights, seed=41, seat=0,
            rounds=1, round_frames=8, delay=0, action_repeat=4, c1="ZEN", c2="ZEN",
            bot=0, opponent_weights=None, trace=None)
        off_stdout, off_seconds = run_env_eval(off_command)
        self.assertEqual(first["stdout"], off_stdout)
        self.assertEqual(second["stdout"], off_stdout)
        raw_a = first["trace_path"].read_bytes()
        raw_b = second["trace_path"].read_bytes()
        self.assertTrue(first["trace_path"].name.endswith(".gz"))
        self.assertFalse((Path(self.tmp.name) / "on-a" / "sim_trace.json").exists())
        self.assertEqual(raw_a, raw_b)
        self.assertEqual(first["trace_sha256"], hashlib.sha256(raw_a).hexdigest())
        self.assertEqual(first["draws"], sample_draw_seeds(41))
        draw = json.loads((Path(self.tmp.name) / "on-a" / "draw.json").read_text(encoding="utf-8"))
        self.assertEqual(draw["policy_rng"], sample_draw_seeds(41)["policy_rng"])
        self.assertEqual(draw["opponent_rng"], sample_draw_seeds(41)["opponent_rng"])
        self.assertTrue(draw["privileged"])
        self.assertIsNone(first["manifest"]["input_sync"])
        self.assertEqual(first["manifest"]["checkpoint"]["sha256"], checkpoint_identity(self.weights)["sha256"])
        print(
            f"tiny_trace_bytes={first['trace_bytes']} on_s={first['seconds']:.6f} "
            f"off_s={off_seconds:.6f} overhead_s={first['seconds'] - off_seconds:.6f}",
            file=sys.stderr)

    def test_hashes_are_ready_before_env_eval(self):
        seen = {}

        def spy(command):
            seen["command"] = command
            seen["sha"] = checkpoint_identity(self.weights)["sha256"]
            raise RuntimeError("stop")

        with patch("tools.bridge_record.run_env_eval", side_effect=spy):
            with self.assertRaises(RuntimeError):
                capture_simulator(
                    Path(self.tmp.name) / "spy", weights=self.weights, seed=7, seat=1, commit="abc",
                    rounds=1, round_frames=8, delay=0, action_repeat=4, c1="ZEN", c2="ZEN",
                    behavior_decoding="sample", bot=0, game_id="spy", max_frames=8)
        self.assertEqual(seen["sha"], checkpoint_identity(self.weights)["sha256"])
        self.assertFalse((Path(self.tmp.name) / "spy" / "manifest.json").exists())
        self.assertIn("--trace", seen["command"])

    def test_simulator_trace_replays_twice(self):
        dest = Path(self.tmp.name) / "replay-sim"
        capture_simulator(
            dest, weights=self.weights, seed=41, seat=0, commit="abc", rounds=1,
            round_frames=16, delay=14, action_repeat=4, c1="ZEN", c2="ZEN",
            behavior_decoding="sample", bot=0, game_id="replay-sim", max_frames=16)
        from bridge.fice import Engine
        engine = Engine()
        ids = ["0:0", "0:1", "0:4"]
        first = replay(dest, ids, engine)
        second = replay(dest, ids, engine)
        self.assertEqual(first["frames"], second["frames"])
        self.assertEqual(first["rng_before"], first["rng_after"])
        self.assertEqual([row["frame_id"] for row in first["frames"]], ids)

    def test_repeated_capture_gz_and_manifest_match(self):
        common = dict(
            weights=self.weights, seed=41, seat=0, commit="abc", rounds=2, round_frames=5,
            delay=14, action_repeat=4, c1="ZEN", c2="ZEN", behavior_decoding="sample",
            bot=0, game_id="repeat", max_frames=10,
        )
        left = Path(self.tmp.name) / "repeat-a"
        right = Path(self.tmp.name) / "repeat-b"
        capture_simulator(left, **common)
        capture_simulator(right, **common)
        self.assertEqual((left / "sim_trace.json.gz").read_bytes(), (right / "sim_trace.json.gz").read_bytes())
        self.assertEqual((left / "manifest.json").read_bytes(), (right / "manifest.json").read_bytes())
        self.assertFalse((left / "sim_trace.json").exists())
        self.assertLess((left / "sim_trace.json.gz").stat().st_size, 200 * 1024)

    def test_decision_field_is_only_on_decision_ticks(self):
        dest = Path(self.tmp.name) / "decisions"
        capture_simulator(
            dest, weights=self.weights, seed=41, seat=0, commit="abc", rounds=2,
            round_frames=5, delay=14, action_repeat=4, c1="ZEN", c2="ZEN",
            behavior_decoding="sample", bot=0, game_id="decisions", max_frames=10)
        other = Path(self.tmp.name) / "decisions-seat1"
        capture_simulator(
            other, weights=self.weights, seed=41, seat=1, commit="abc", rounds=1,
            round_frames=5, delay=14, action_repeat=4, c1="ZEN", c2="ZEN",
            behavior_decoding="sample", bot=0, game_id="decisions-seat1", max_frames=5)
        with gzip.open(dest / "sim_trace.json.gz", "rt", encoding="utf-8") as handle:
            trace = json.load(handle)
        self.assertGreaterEqual(len(trace["rounds"]), 2)
        saw_round_end = False
        for frames in trace["rounds"]:
            self.assertGreaterEqual(len(frames), 1)
            for tick, frame in enumerate(frames):
                if tick % 4 == 0:
                    self.assertIsInstance(frame["_decision"]["P1"], int)
                    self.assertIsNone(frame["_decision"]["P2"])
                else:
                    self.assertNotIn("_decision", frame)
            if (len(frames) - 1) % 4 == 0 and "_decision" in frames[-1]:
                saw_round_end = True
        self.assertTrue(saw_round_end)
        with gzip.open(other / "sim_trace.json.gz", "rt", encoding="utf-8") as handle:
            seat1 = json.load(handle)
        self.assertIsNone(seat1["rounds"][0][0]["_decision"]["P1"])
        self.assertIsInstance(seat1["rounds"][0][0]["_decision"]["P2"], int)

    def _doctor(self, dest: Path, edit) -> Path:
        copy = Path(self.tmp.name) / f"doctor-{dest.name}-{len(list(Path(self.tmp.name).iterdir()))}"
        shutil.copytree(dest, copy)
        raw = copy / "sim_trace.json"
        with gzip.open(copy / "sim_trace.json.gz", "rb") as handle:
            raw.write_bytes(handle.read())
        (copy / "sim_trace.json.gz").unlink()
        trace = json.loads(raw.read_text(encoding="utf-8"))
        edit(trace)
        raw.write_text(json.dumps(trace, separators=(",", ":")), encoding="utf-8")
        gzip_deterministic(raw, copy / "sim_trace.json.gz")
        return copy

    def test_doctored_decision_names_round_and_tick(self):
        dest = Path(self.tmp.name) / "doctor-src"
        capture_simulator(
            dest, weights=self.weights, seed=41, seat=0, commit="abc", rounds=2,
            round_frames=5, delay=14, action_repeat=4, c1="ZEN", c2="ZEN",
            behavior_decoding="sample", bot=0, game_id="doctor", max_frames=10)

        def illegal(trace):
            trace["rounds"][0][0]["_decision"]["P1"] = 999

        def disagree(trace):
            frame = trace["rounds"][0][1]["P1"]
            frame["key_a"] = not frame.get("key_a", False)

        def missing(trace):
            del trace["rounds"][0][4]["_decision"]

        with self.assertRaises(ValueError) as bad:
            replay(self._doctor(dest, illegal), ["0:0"])
        self.assertIn("round 0", str(bad.exception))
        self.assertIn("tick 0", str(bad.exception))
        with self.assertRaises(ValueError) as keys:
            replay(self._doctor(dest, disagree), ["0:0"])
        self.assertIn("round 0", str(keys.exception))
        self.assertIn("tick 0", str(keys.exception))
        self.assertIn("disagree", str(keys.exception))
        with self.assertRaises(ValueError) as gone:
            replay(self._doctor(dest, missing), ["0:4"])
        self.assertIn("round 0", str(gone.exception))
        self.assertIn("tick 4", str(gone.exception))

        plain = dest / "sim_trace.json"
        plain.write_text("{}", encoding="utf-8")
        manifest = json.loads((dest / "manifest.json").read_text(encoding="utf-8"))
        manifest["files"]["sim_trace"] = "sim_trace.json"
        (dest / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(ValueError) as unpacked:
            replay(dest, ["0:0"])
        self.assertIn(".gz", str(unpacked.exception))


class _FixedPolicy:
    def reset(self):
        return None

    def act(self, obs, mask):
        del obs, mask
        return 1

    def observe(self, obs, mask):
        del obs, mask


class AgentRecordTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bridge.fice import Engine
        cls.engine = Engine()

    def _agent(self, path, **kwargs):
        from bridge.agent import PufferAgent
        agent = PufferAgent(
            _FixedPolicy(), self.engine, round_frames=32, record=str(path), record_diag=True,
            search_lead=2, opponent={"kind": "bot", "level": 8}, delay=14, **kwargs)
        agent.initialize(SimpleNamespace(character_names=("ZEN", "ZEN"), max_hps=(400, 400)), True)
        return agent

    def _play(self, agent, frames):
        issued = []
        blank = SimpleNamespace(empty_flag=True, current_frame_number=0)
        for _ in range(frames):
            agent._delayed = blank
            agent.processing()
            issued.append(agent._current)
        return issued

    def test_round_index_wire_and_diag_fields(self):
        path = Path(tempfile.mkdtemp()) / "agent.json"
        agent = self._agent(path)
        self._play(agent, 2)
        agent.round_end(None)
        agent._delayed = SimpleNamespace(empty_flag=True, current_frame_number=0)
        agent.processing()
        agent.game_end()
        payload = json.loads(path.read_text(encoding="utf-8"))
        frames = [row for row in payload["calls"] if not row.get("round_end")]
        ends = [row for row in payload["calls"] if row.get("round_end")]
        self.assertEqual([row["round_index"] for row in frames], [0, 0, 1])
        self.assertEqual(ends[0]["round_index"], 0)
        self.assertEqual([row["tick"] for row in frames], [0, 1, 0])
        self.assertTrue(all(row["observation"] is None for row in frames))
        self.assertTrue(all(row["wire"] for row in frames))
        diag = payload["diag"]
        self.assertEqual(diag["search_lead"], 2)
        self.assertEqual(diag["delay"], 14)
        self.assertEqual(diag["opponent"], {"kind": "bot", "level": 8})
        self.assertFalse(diag["privileged"])
        self.assertFalse(diag["interrupted"])
        self.assertEqual(diag["super_cost"], self.engine.super_cost(str(CHARS), "ZEN"))

    def test_frame_cap_does_not_change_issued_keys(self):
        root = Path(tempfile.mkdtemp())
        capped = self._agent(root / "cap.json", record_max_frames=2, record_max_games=1)
        free = self._agent(root / "free.json")
        capped_keys = self._play(capped, 5)
        free_keys = self._play(free, 5)
        self.assertEqual(capped_keys, free_keys)
        capped.game_end()
        payload = json.loads((root / "cap.json").read_text(encoding="utf-8"))
        self.assertEqual(sum(1 for row in payload["calls"] if not row.get("round_end")), 2)
        self.assertTrue(payload["diag"]["interrupted"])
        again = self._agent(root / "games.json", record_max_games=1)
        self._play(again, 1)
        again.initialize(SimpleNamespace(character_names=("ZEN", "ZEN"), max_hps=(400, 400)), True)
        self._play(again, 1)
        again.game_end()
        second = json.loads((root / "games.json").read_text(encoding="utf-8"))
        self.assertEqual(len(second["calls"]), 1)
        self.assertTrue(second["diag"]["interrupted"])


class ReplayTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from bridge.fice import Engine
        cls.engine = Engine()
        cls.tmp = tempfile.TemporaryDirectory()
        cls.weights = Path(cls.tmp.name) / "replay.bin"
        fabricate(cls.weights, hidden=16, layers=2, sampling="sample")
        cls.engine.proj_load(str(CHARS), "ZEN", "ZEN")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _policy(self):
        from bridge.policy import CheckpointPolicy
        return CheckpointPolicy(str(self.weights), self.engine, seed=41)

    def _write(self, calls, obs_spec=None):
        identity = checkpoint_identity(self.weights)
        if obs_spec is not None:
            identity = dict(identity)
            identity["obs_spec"] = obs_spec
        capture = Path(self.tmp.name) / f"cap-{len(list(Path(self.tmp.name).iterdir()))}"
        capture.mkdir()
        payload = {
            "policy_cadence": "frame", "action_repeat": 4, "calls": calls,
            "diag": {
                "super_cost": 150, "delay": 0, "privileged": False, "interrupted": False,
                "search_lead": 0, "opponent": None,
            },
        }
        (capture / "agent.json").write_text(json.dumps(payload), encoding="utf-8")
        manifest = build_manifest(
            producer="bridge_record", game_id="replay", commit="abc", seed=41, seat=0,
            rounds=2, round_frames=32, delay=0, action_repeat=4, input_sync=True,
            characters=["ZEN", "ZEN"], max_hp=[400, 400], checkpoint=identity,
            opponent={"kind": "bot", "level": 0}, search=None,
            files={"meta": "meta.json", "agent": "agent.json", "java_log": "java_log.json"},
            captures=["bridge_diag", "simulator_keys"], behavior_decoding="sample",
        )
        (capture / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        return capture

    def _drive(self, rounds):
        policy = self._policy()
        policy.reset()
        spec = policy.obs_spec
        calls = []
        online = {}
        ctrl_state = {"action": 0, "key": 0, "phase": 0, "valid": False}
        hist_keys, hist_macros, proj = [], [], []
        for round_index, n_frames in enumerate(rounds):
            if round_index:
                calls.append({"round_end": True, "call": len(calls), "round_index": round_index - 1})
                policy.reset()
                ctrl_state = {"action": 0, "key": 0, "phase": 0, "valid": False}
                hist_keys, hist_macros, proj = [], [], []
            for tick in range(n_frames):
                wire = self.engine.pack(SimpleNamespace(empty_flag=True, current_frame_number=-1), 32)
                seen = dict(ctrl_state)
                seen["action_repeat"] = 4
                ctrl = self.engine.ctrl(seen["action"], seen["key"], seen["phase"], 4, seen["valid"])
                pending = self.engine.pending(hist_keys, hist_macros)
                obs = self.engine.obs(
                    wire, 0, ctrl, pending, 150, spec=spec, own_keys=list(proj), delay=0)
                mask = [int(bit) for bit in self.engine.mask(wire, 0, 150)]
                before = int(policy._rng.value)
                policy.observe(list(obs), mask)
                policy.store_probs(mask)
                self.assertEqual(int(policy._rng.value), before)
                decision = tick % 4 == 0
                calls.append({
                    "call": tick, "tick": tick, "round_index": round_index, "key": 0,
                    "action": 0 if decision else None, "ctrl": seen,
                    "wire": base64.b64encode(wire).decode("ascii"),
                })
                online[f"{round_index}:{tick}"] = {
                    "probabilities": policy.last_probs(),
                    "mask": "".join("1" if bit else "0" for bit in mask),
                    "state_id": hashlib.sha256(policy.state_bytes()).hexdigest(),
                }
                hist_keys.append(0)
                proj.append(0)
                if decision:
                    hist_macros.append(0)
                ctrl_state = {"action": 0, "key": 0, "phase": tick % 4, "valid": True}
        return calls, online

    def test_replay_matches_online_and_resets_rounds(self):
        calls, online = self._drive((4, 2))
        capture = self._write(calls)
        ids = ["0:0", "0:1", "0:3", "1:0"]
        first = replay(capture, ids, self.engine)
        second = replay(capture, ids, self.engine)
        self.assertEqual(first["frames"], second["frames"])
        self.assertEqual(first["rng_before"], first["rng_after"])
        by_id = {row["frame_id"]: row for row in first["frames"]}
        self.assertEqual(set(by_id), set(ids))
        for frame_id, row in by_id.items():
            self.assertEqual(row["probabilities"], online[frame_id]["probabilities"])
            self.assertEqual(row["mask"], online[frame_id]["mask"])
            self.assertEqual(row["state_id"], online[frame_id]["state_id"])
        self.assertNotEqual(by_id["0:3"]["state_id"], by_id["1:0"]["state_id"])
        fresh = self._policy()
        fresh.reset()
        wire = base64.b64decode(calls[-2]["wire"])
        ctrl = self.engine.ctrl(0, 0, 0, 4, False)
        obs = self.engine.obs(
            wire, 0, ctrl, self.engine.pending([], []), 150, spec=fresh.obs_spec, own_keys=[], delay=0)
        mask = [int(bit) for bit in self.engine.mask(wire, 0, 150)]
        before = int(fresh._rng.value)
        fresh.observe(list(obs), mask)
        fresh.store_probs(mask)
        self.assertEqual(int(fresh._rng.value), before)
        self.assertEqual(hashlib.sha256(fresh.state_bytes()).hexdigest(), by_id["1:0"]["state_id"])
        self.assertEqual(fresh.last_probs(), by_id["1:0"]["probabilities"])

    def test_truncated_history_and_spec_mismatch(self):
        calls, _online = self._drive((4,))
        gapped = [row for row in calls if row.get("tick") != 1]
        with self.assertRaises(ValueError) as missing:
            replay(self._write(gapped), ["0:3"], self.engine)
        self.assertIn("missing history", str(missing.exception))
        blanked = json.loads(json.dumps(calls))
        blanked[1]["wire"] = None
        with self.assertRaises(ValueError) as nowire:
            replay(self._write(blanked), ["0:2"], self.engine)
        self.assertIn("missing history", str(nowire.exception))
        capture = self._write(calls, obs_spec=2)
        with self.assertRaises(ValueError) as spec:
            replay(capture, ["0:0"], self.engine)
        self.assertIn("spec mismatch", str(spec.exception))


FIXTURE = ROOT / "eval/research/tal-probe-v1/fixture-10.1e"


@needs_local_checkpoints
class FixtureTest(unittest.TestCase):
    def test_ship_bot8_fixture_replays_every_decision(self):
        packed = FIXTURE / "sim_trace.json.gz"
        self.assertLess(packed.stat().st_size, 200 * 1024)
        self.assertFalse((FIXTURE / "sim_trace.json").exists())
        with gzip.open(packed, "rt", encoding="utf-8") as handle:
            trace = json.load(handle)
        self.assertGreaterEqual(len(trace["rounds"]), 2)
        ids = []
        for round_index, frames in enumerate(trace["rounds"]):
            self.assertGreaterEqual(len(frames), 1)
            self.assertIn("_decision", frames[-1])
            for tick, frame in enumerate(frames):
                if tick % 4 == 0:
                    ids.append(f"{round_index}:{tick}")
                    self.assertIsInstance(frame["_decision"]["P1"], int)
                    self.assertIsNone(frame["_decision"]["P2"])
                else:
                    self.assertNotIn("_decision", frame)
        manifest = json.loads((FIXTURE / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["files"]["sim_trace"], "sim_trace.json.gz")
        self.assertEqual(manifest["opponent"], {"kind": "bot", "level": 8})
        self.assertEqual(manifest["seed"], 41)
        self.assertEqual(manifest["seat"], 0)
        self.assertEqual(manifest["rounds"], 2)
        self.assertEqual(manifest["checkpoint"]["path"],
                         "eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin")
        first = replay(FIXTURE, ids)
        second = replay(FIXTURE, ids)
        self.assertEqual([row["frame_id"] for row in first["frames"]], ids)
        self.assertEqual(first["frames"], second["frames"])
        self.assertEqual(first["rng_before"], first["rng_after"])


@needs_local_checkpoints
class SearchDiagnosticFixtureTest(unittest.TestCase):
    """Task 10.2b. The committed fixture-10.1e trace and checkpoint drive the
    deployed search through the ctypes record. Two independent runs are the
    twin: same issued keys, same evaluated candidates and returns."""

    @classmethod
    def setUpClass(cls):
        from bridge.fice import Engine
        cls.engine = Engine()

    def _run(self, lead=0):
        from bridge.fice import FiceSearchDiag
        manifest = json.loads((FIXTURE / "manifest.json").read_text(encoding="utf-8"))
        with gzip.open(FIXTURE / "sim_trace.json.gz", "rt", encoding="utf-8") as handle:
            trace = json.load(handle)
        weights = ROOT / manifest["checkpoint"]["path"]
        self.assertTrue(weights.is_file())
        seat = int(manifest["seat"])
        repeat = int(manifest["action_repeat"])
        super_cost = self.engine.super_cost(str(CHARS), manifest["characters"][seat])
        search = self.engine.search_create(
            str(weights), str(CHARS), manifest["characters"][0], manifest["characters"][1],
            seat, 3, 4, 16, 1, 1, int(manifest["seed"]))
        self.engine.search_set_match(search, 1, int(manifest["round_frames"]))
        self.engine.search_diag_enable(search, True)
        if lead:
            self.engine.search_set_lead(search, lead)
        actions = []
        records = []
        try:
            for frames in trace["rounds"]:
                self.engine.search_round_reset(search)
                ctrl_state = {"action": 0, "key": 0, "phase": 0, "valid": False}
                for tick, frame in enumerate(frames):
                    delayed = frame.get("_delayed") or {"empty": True, "frame": -1}
                    wire = self.engine.pack(_frame_from_delayed(delayed), int(manifest["round_frames"]))
                    ctrl = self.engine.ctrl(
                        ctrl_state["action"], ctrl_state["key"], ctrl_state["phase"],
                        repeat, ctrl_state["valid"])
                    own_key = ctrl_state["key"] if ctrl_state["valid"] else 0
                    self.engine.search_observe(search, wire, own_key, ctrl)
                    if lead and tick % repeat != 0 and tick % repeat == (repeat - lead) % repeat:
                        self.engine.search_begin(search)
                    if tick % repeat == 0:
                        mask = self.engine.mask(wire, seat, super_cost)
                        action = self.engine.search_decide(search, mask)
                        record = self.engine.search_diag(search)
                        self.assertEqual(record.core.version, 1)
                        self.assertEqual(record.core.size, ctypes.sizeof(FiceSearchDiag))
                        self.assertEqual(record.core.seed, int(manifest["seed"]))
                        self.assertEqual(record.core.lead, lead)
                        self.assertEqual(record.core.particles, 1)
                        self.assertEqual(record.core.initial_memory, 0)
                        self.assertEqual(record.core.has_bonus, 0)
                        self.assertEqual(record.core.qbar, 0.0)
                        self.assertEqual(record.core.q_scale, 0.0)
                        self.assertEqual(record.core.chosen_action, action)
                        if record.core.k:
                            self.assertGreaterEqual(record.core.chosen_index, 0)
                            self.assertEqual(record.candidate[record.core.chosen_index], action)
                        else:
                            self.assertEqual(record.core.chosen_index, -1)
                            self.assertEqual(record.core.starts, 0)
                        self.assertLessEqual(record.core.k, 3)
                        self.assertEqual(record.core.n, 4)
                        self.assertEqual(record.core.horizon, 16)
                        for k in range(record.core.k):
                            self.assertTrue(0 <= record.candidate[k] < 42)
                            for j in range(record.core.n):
                                self.assertTrue(0 <= record.start[k][j] < record.core.starts)
                        actions.append(action)
                        records.append((
                            record.core.k, record.core.informative,
                            tuple(record.candidate[i] for i in range(record.core.k)),
                            tuple(record.q[i] for i in range(record.core.k)),
                            tuple(tuple(record.returns[i][j] for j in range(record.core.n))
                                  for i in range(record.core.k)),
                        ))
                    key = _key_byte(frames[tick + 1]["P1"]) if tick + 1 < len(frames) else 0
                    if tick % repeat == 0:
                        ctrl_state["action"] = action
                    ctrl_state["valid"] = True
                    ctrl_state["key"] = key
                    ctrl_state["phase"] = tick % repeat
        finally:
            self.engine.search_free(search)
        return actions, records

    def test_fixture_search_diagnostics_are_the_twin(self):
        first = self._run(0)
        second = self._run(0)
        self.assertEqual(first, second)
        self.assertGreater(len(first[0]), 0)



class ProbeArmsTest(unittest.TestCase):
    def test_each_child_changes_exactly_its_delta(self):
        from tools.teacher_probe import probe_arms
        arms = {arm["id"]: arm for arm in probe_arms()}
        for arm in arms.values():
            if arm["parent"] is None:
                continue
            parent = arms[arm["parent"]]
            diff = {key: value for key, value in arm["config"].items()
                    if parent["config"].get(key) != value}
            self.assertEqual(diff, arm["delta"], arm["id"])

    def test_seed_streams_are_independent(self):
        from tools.teacher_probe import arm_seed
        names = ["cheap", "reference", "repeat1", "repeat2", "repeat3", "repeat4"]
        seeds = [arm_seed(name, 7) for name in names]
        self.assertEqual(len(seeds), len(set(seeds)))


class ExpensiveSelectionTest(unittest.TestCase):
    def _rows(self):
        rows = []
        for behaviour in ("ship", "distilled"):
            for seat in (0, 1):
                for seed in (44, 45, 41):
                    split = "validation" if seed in (44, 45) else "discovery"
                    for frame in range(40):
                        rows.append({
                            "game_id": f"sim-{behaviour}-bot8-seat{seat}-seed{seed}",
                            "frame_id": f"0:{frame}", "seat": seat,
                            "split": split, "producer": "env_eval",
                        })
        return rows

    def test_balanced_deterministic_and_validation_first(self):
        from tools.teacher_probe import select_expensive
        rows = self._rows()
        first = select_expensive(rows)
        second = select_expensive(list(reversed(rows)))
        self.assertEqual(first, second)
        self.assertEqual(first["count"], 256)
        self.assertEqual({key: len(value) for key, value in first["cells"].items()},
                         {"0:distilled": 64, "0:ship": 64,
                          "1:distilled": 64, "1:ship": 64})
        for key, picked in first["cells"].items():
            split = "validation" if key.endswith("ship") else None
            for item in picked:
                match = next(row for row in rows
                             if row["game_id"] == item["game_id"]
                             and row["frame_id"] == item["frame_id"])
                if match["split"] != "validation":
                    break
                self.assertEqual(match["split"], "validation")

    def test_refuses_overwrite(self):
        from tools.teacher_probe import select_expensive, write_expensive
        import tempfile
        path = Path(tempfile.mkdtemp()) / "expensive.json"
        selection = select_expensive(self._rows())
        write_expensive(path, selection)
        with self.assertRaises(ValueError):
            write_expensive(path, selection)


class OrchestratorTest(unittest.TestCase):
    def _rows(self):
        return [{"game_id": "g1", "frame_id": "0:0", "seat": 0, "producer": "env_eval"},
                {"game_id": "g2", "frame_id": "0:1", "seat": 1, "producer": "env_eval"}]

    def test_cap_partial_label_and_determinism(self):
        from tools.teacher_probe import run_probe_matrix
        import tempfile
        root = Path(tempfile.mkdtemp())
        arms = [{"id": "exact", "parent": None,
                 "config": {"seed": "cheap"}, "delta": {}},
                {"id": "honest", "parent": "exact",
                 "config": {"seed": "cheap", "state": "honest"}, "delta": {"state": "honest"}}]

        def runner(row, arm, *, row_index=0):
            from tools.teacher_probe import ProbeUnavailable
            if arm["id"] == "honest":
                raise ProbeUnavailable("no honest state")
            return {"row": row["game_id"], "seed": row_index,
                    "candidates": [1, 2, 3]}

        first = run_probe_matrix(self._rows() * 3, output_dir=root / "a", label="a",
                                 arms=arms, runner=runner, max_rows=4)
        second = run_probe_matrix(self._rows() * 3, output_dir=root / "b", label="a",
                                  arms=arms, runner=runner, max_rows=4)
        self.assertEqual(first["rows"], 4)
        self.assertFalse(first["complete"])
        self.assertEqual((root / "a/rows.jsonl").read_text(),
                         (root / "b/rows.jsonl").read_text())
        self.assertEqual(len((root / "a/rows.jsonl").read_text().splitlines()), 8)
        lines = [json.loads(line) for line in (root / "a/rows.jsonl").read_text().splitlines()]
        honest = [line for line in lines if line["arm"] == "honest"][0]
        self.assertEqual(honest["explicit_candidates"], [1, 2, 3])
        config = json.loads((root / "a/config.json").read_text())
        self.assertFalse(config["complete"])
        with self.assertRaises(ValueError):
            run_probe_matrix(self._rows(), output_dir=root / "a", label="a",
                             arms=arms, runner=runner)


@needs_local_checkpoints
class ProbeFixtureSmokeTest(unittest.TestCase):
    def test_fixture_arms_and_unavailable_modes(self):
        from tools.teacher_probe import (
            ProbeUnavailable, _probe_fixture_row, probe_arms, run_probe_matrix)
        import tempfile
        arms = {arm["id"]: arm for arm in probe_arms()}
        selected = [arms[name] for name in ("exact", "union", "h64", "honest", "frozen", "prefix")]
        rows = [{"game_id": "fixture-ship-bot8-seat0-seed41", "frame_id": "0:0",
                 "seat": 0, "producer": "env_eval"},
                {"game_id": "fixture-ship-bot8-seat0-seed41", "frame_id": "1:0",
                 "seat": 0, "producer": "env_eval"}]
        root = Path(tempfile.mkdtemp()) / "probe"
        summary = run_probe_matrix(rows, output_dir=root, label="smoke",
                                   arms=selected, runner=_probe_fixture_row, max_rows=4)
        self.assertEqual(summary["rows"], 2)
        self.assertFalse(summary["complete"])
        lines = [json.loads(line) for line in (root / "rows.jsonl").read_text().splitlines()]
        exact = [line for line in lines if line["arm"] == "exact"]
        self.assertEqual(len(exact), 2)
        self.assertEqual(exact[0]["record"]["core"]["k"], 3)
        for name in ("honest", "frozen", "prefix"):
            self.assertTrue(all(line["unavailable"] for line in lines if line["arm"] == name))
        with self.assertRaises(ProbeUnavailable):
            _probe_fixture_row(rows[0], arms["honest"])


@needs_local_checkpoints
class ProbeBindingTest(unittest.TestCase):
    def _frame(self, engine, index):
        def attack():
            return SimpleNamespace(
                empty_flag=True,
                current_hit_area=SimpleNamespace(left=0, right=0, top=0, bottom=0),
                speed_x=0, speed_y=0, active=0, current_frame=-1,
                hit_damage=0, attack_type=0)
        def fighter():
            return SimpleNamespace(
                hp=400, energy=300, left=40, right=80, top=160, bottom=200,
                speed_x=0, speed_y=0, remaining_frame=0, hit_count=0, state=0,
                action=0, front=True, control=True, hit_confirm=False,
                attack_data=attack(), projectile_attack=[attack(), attack(), attack()])
        return SimpleNamespace(empty_flag=False, current_frame_number=index,
                               character_data=[fighter(), fighter()])

    def test_true_honest_frozen_scripted_and_state_load(self):
        from bridge.fice import (
            Engine, PROBE_OPP_FROZEN, PROBE_OPP_LIVE, PROBE_OPP_SCRIPTED,
            PROBE_STATE_HONEST, PROBE_STATE_TRUE)
        from tools.teacher_probe import CHARS_DIR
        weights = ROOT / "eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin"
        frozen = ROOT / "eval/bridge_checkpoints/s3-obsv3-d8-s75/0000000099614720.bin"
        self.assertTrue(weights.is_file() and frozen.is_file())
        engine = Engine()
        state_handle = engine.policy_load(str(weights))
        before = engine.policy_last_probs(state_handle)
        state = engine.policy_state_save(state_handle)
        engine.policy_state_load(state_handle, state)
        self.assertEqual(before, engine.policy_last_probs(state_handle))
        engine.policy_free(state_handle)
        probe = engine.probe_create(str(weights), str(frozen), str(CHARS_DIR),
                                    "ZEN", "ZEN", 0, 41, 2, 1, 8)
        try:
            engine.probe_set_match(probe, 1, 40)
            engine.probe_round_start(probe, 0)
            ctrl = engine.ctrl(0, 0, 0, 4, False)
            for index in range(20):
                wire = engine.pack(self._frame(engine, index), 40)
                engine.probe_observe(probe, wire, ctrl.key if ctrl.valid else 0, ctrl)
                engine.probe_step_keys(probe, 0, 0)
                engine.probe_set_action(probe, 0)
                ctrl = engine.ctrl(0, 0, index % 4, 4, True)
            true = engine.probe_run(probe, 3, 4, 16, 1, PROBE_STATE_TRUE,
                                    PROBE_OPP_LIVE, None, None, None, 41)
            self.assertEqual(true.state_mode, PROBE_STATE_TRUE)
            self.assertGreaterEqual(true.core.k, 1)
            plain = engine.probe_run(probe, 3, 4, 16, 1, PROBE_STATE_TRUE,
                                     PROBE_OPP_LIVE, None, None, None, 41)
            explicit_zero = engine.probe_run(probe, 3, 4, 16, 1, PROBE_STATE_TRUE,
                                             PROBE_OPP_LIVE, None, None, None, 41,
                                             crn=0)
            self.assertEqual(plain.crn, 0)
            self.assertEqual(explicit_zero.crn, 0)
            self.assertEqual(
                [[plain.returns[i][j] for j in range(plain.core.n)]
                 for i in range(plain.core.k)],
                [[explicit_zero.returns[i][j] for j in range(explicit_zero.core.n)]
                 for i in range(explicit_zero.core.k)])
            crn = engine.probe_run(probe, 3, 4, 16, 1, PROBE_STATE_TRUE,
                                   PROBE_OPP_LIVE, None, None, None, 41, crn=1)
            crn_again = engine.probe_run(probe, 3, 4, 16, 1, PROBE_STATE_TRUE,
                                         PROBE_OPP_LIVE, None, None, None, 41, crn=1)
            self.assertEqual(crn.crn, 1)
            self.assertEqual(crn_again.crn, 1)
            for j in range(crn.core.n):
                self.assertEqual(crn.start[0][j], crn.start[1][j])
            self.assertEqual(
                [[crn.returns[i][j] for j in range(crn.core.n)]
                 for i in range(crn.core.k)],
                [[crn_again.returns[i][j] for j in range(crn_again.core.n)]
                 for i in range(crn_again.core.k)])
            honest = engine.probe_run(probe, 3, 4, 16, 1, PROBE_STATE_HONEST,
                                      PROBE_OPP_LIVE, None, None, None, 41)
            self.assertEqual(honest.state_mode, PROBE_STATE_HONEST)
            self.assertEqual(honest.core.particles, 2)
            self.assertEqual(honest.core.starts, 2)
            union = engine.probe_run(probe, 3, 4, 16, 1, PROBE_STATE_TRUE,
                                     PROBE_OPP_LIVE, None, None, None, 41)
            candidates = [union.candidate[i] for i in range(union.core.k)]
            same_true = engine.probe_run_list(
                probe, 3, 4, 16, 1, PROBE_STATE_TRUE, PROBE_OPP_LIVE,
                candidates, None, None, 41)
            same_honest = engine.probe_run_list(
                probe, 3, 4, 16, 1, PROBE_STATE_HONEST, PROBE_OPP_LIVE,
                candidates, None, None, 41)
            self.assertEqual([same_true.candidate[i] for i in range(same_true.core.k)],
                             candidates)
            self.assertEqual([same_honest.candidate[i] for i in range(same_honest.core.k)],
                             candidates)
            frozen_run = engine.probe_run(probe, 3, 4, 16, 1, PROBE_STATE_HONEST,
                                          PROBE_OPP_FROZEN, None, None, None, 41)
            self.assertEqual(frozen_run.opponent_mode, PROBE_OPP_FROZEN)
            scripted = engine.probe_run(probe, 3, 4, 16, 1, PROBE_STATE_HONEST,
                                        PROBE_OPP_SCRIPTED, None, None, None, 41)
            self.assertEqual(scripted.opponent_mode, PROBE_OPP_SCRIPTED)
        finally:
            engine.probe_free(probe)



class BridgeProbeReplayTest(unittest.TestCase):
    def test_all_prior_calls_are_observed(self):
        from tools.teacher_probe import _probe_replay_bridge
        import tempfile
        root = Path(tempfile.mkdtemp())
        ctrl = {"action": 0, "key": 0, "phase": 0, "valid": False}
        calls = [
            {"round_index": 0, "tick": 0, "wire": base64.b64encode(b"w0").decode(),
             "ctrl": ctrl, "own_key": 0, "decision": True, "action": 3},
            {"round_index": 0, "tick": 1, "wire": base64.b64encode(b"w1").decode(),
             "ctrl": ctrl, "own_key": 1, "decision": False, "action": None},
            {"round_index": 0, "tick": 2, "wire": base64.b64encode(b"w2").decode(),
             "ctrl": ctrl, "own_key": 2, "decision": True, "action": 4},
        ]
        payload = {"calls": calls}
        with gzip.open(root / "agent.json.gz", "wt", encoding="utf-8") as handle:
            json.dump(payload, handle)
        manifest = {"files": {"agent": "agent.json.gz"}, "action_repeat": 4}
        seen = []

        class FakeEngine:
            def probe_round_start(self, handle, round_index):
                seen.append(("round", round_index))
            def ctrl(self, action, key, phase, repeat, valid):
                return object()
            def probe_observe(self, handle, wire, own_key, ctrl):
                seen.append(("observe", wire))
            def probe_set_action(self, handle, action):
                seen.append(("action", action))

        _probe_replay_bridge(FakeEngine(), None, manifest, root, {"frame_id": "0:2"})
        self.assertEqual([item for item in seen if item[0] == "round"], [("round", 0)])
        self.assertEqual([item[1] for item in seen if item[0] == "observe"],
                         [b"w0", b"w1", b"w2"])
        self.assertEqual([item[1] for item in seen if item[0] == "action"], [3, 4])


@needs_local_checkpoints
class FrozenControlTest(unittest.TestCase):
    def test_same_weights_live_and_frozen_match(self):
        from bridge.fice import (
            Engine, PROBE_OPP_FROZEN, PROBE_OPP_LIVE, PROBE_STATE_HONEST)
        from tools.teacher_probe import CHARS_DIR, _record_dict
        weights = ROOT / "eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin"
        other = ROOT / "eval/bridge_checkpoints/s3-obsv3-d8-s75/0000000099614720.bin"
        self.assertTrue(weights.is_file() and other.is_file())

        def drive(engine, handle):
            engine.probe_set_match(handle, 1, 40)
            engine.probe_round_start(handle, 0)
            ctrl = engine.ctrl(0, 0, 0, 4, False)
            for index in range(18):
                from types import SimpleNamespace
                attack = SimpleNamespace(
                    empty_flag=True,
                    current_hit_area=SimpleNamespace(left=0, right=0, top=0, bottom=0),
                    speed_x=0, speed_y=0, active=0, current_frame=-1,
                    hit_damage=0, attack_type=0)
                fighter = SimpleNamespace(
                    hp=400, energy=300, left=40, right=80, top=160, bottom=200,
                    speed_x=0, speed_y=0, remaining_frame=0, hit_count=0, state=0,
                    action=0, front=True, control=True, hit_confirm=False,
                    attack_data=attack, projectile_attack=[attack, attack, attack])
                wire = engine.pack(SimpleNamespace(
                    empty_flag=False, current_frame_number=index,
                    character_data=[fighter, fighter]), 40)
                engine.probe_observe(handle, wire, ctrl.key if ctrl.valid else 0, ctrl)
                engine.probe_step_keys(handle, 0, 0)
                engine.probe_set_action(handle, 0)
                ctrl = engine.ctrl(0, 0, index % 4, 4, True)

        engine = Engine()
        control = engine.probe_create(str(weights), str(weights), str(CHARS_DIR),
                                      "ZEN", "ZEN", 0, 41, 2, 1, 8)
        try:
            drive(engine, control)
            live = _record_dict(engine.probe_run(
                control, 3, 4, 16, 1, PROBE_STATE_HONEST, PROBE_OPP_LIVE,
                None, None, None, 41))
            frozen = _record_dict(engine.probe_run(
                control, 3, 4, 16, 1, PROBE_STATE_HONEST, PROBE_OPP_FROZEN,
                None, None, None, 41))
            live.pop("opponent_mode")
            frozen.pop("opponent_mode")
            self.assertEqual(live, frozen)
        finally:
            engine.probe_free(control)
        distinct = engine.probe_create(str(weights), str(other), str(CHARS_DIR),
                                       "ZEN", "ZEN", 0, 41, 2, 1, 8)
        try:
            drive(engine, distinct)
            live = _record_dict(engine.probe_run(
                distinct, 3, 4, 16, 1, PROBE_STATE_HONEST, PROBE_OPP_LIVE,
                None, None, None, 41))
            frozen = _record_dict(engine.probe_run(
                distinct, 3, 4, 16, 1, PROBE_STATE_HONEST, PROBE_OPP_FROZEN,
                None, None, None, 41))
            self.assertNotEqual(live["returns"], frozen["returns"])
        finally:
            engine.probe_free(distinct)



@needs_local_checkpoints
class PrefixRowTest(unittest.TestCase):
    def test_fixture_prefix_state_and_mismatch(self):
        from tools.bridge_record import sha256_file
        from tools.teacher_probe import (
            FIXTURE, ProbeUnavailable, _find_capture, probe_arms, probe_row,
            replay_state)
        state = replay_state(FIXTURE, "0:0")
        row = {"game_id": "fixture-10.1e", "frame_id": "0:0", "seat": 0,
               "producer": "env_eval", "state_id": state["state_id"]}
        arms = {arm["id"]: arm for arm in probe_arms()}
        record = probe_row(row, arms["prefix"], capture_root=FIXTURE.parent)
        self.assertEqual(record["core"]["initial_memory"], 2)
        bad = dict(row)
        bad["state_id"] = "0" * 64
        with self.assertRaises(ProbeUnavailable):
            probe_row(bad, arms["prefix"], capture_root=FIXTURE.parent)
        other = ROOT / "eval/bridge_checkpoints/s3-obsv3-d8-s75/0000000099614720.bin"
        self.assertTrue(other.is_file())
        overridden = replay_state(FIXTURE, "0:0", weights=other, obs_spec=3)
        self.assertEqual(overridden["checkpoint"]["sha256"], sha256_file(other))
        self.assertNotEqual(overridden["checkpoint"]["sha256"],
                            state["checkpoint"]["sha256"])



class ProbeCliTest(unittest.TestCase):
    def test_select_and_dry_run(self):
        from contextlib import redirect_stdout
        from tools.teacher_probe import main
        import tempfile
        root = Path(tempfile.mkdtemp())
        rows = root / "rows.jsonl"
        rows.write_text("\n".join(json.dumps({
            "game_id": f"sim-ship-bot8-seat{seat}-seed44", "frame_id": f"0:{i}",
            "seat": seat, "split": "validation", "producer": "env_eval"})
            for seat in (0, 1) for i in range(4)) + "\n", encoding="utf-8")
        out = root / "expensive.json"
        with redirect_stdout(io.StringIO()) as buffer:
            main(["probe-select", "--rows", str(rows), "--out", str(out),
                  "--limit", "4", "--per-cell", "2"])
        self.assertEqual(json.loads(buffer.getvalue())["count"], 4)
        self.assertTrue(out.is_file())
        with redirect_stdout(io.StringIO()) as buffer:
            main(["probe-run", "--rows", str(out), "--output-dir", str(root / "run"),
                  "--label", "smoke", "--arm", "exact", "--dry-run"])
        plan = json.loads(buffer.getvalue())
        self.assertEqual(plan["arms"], ["exact"])
        self.assertFalse((root / "run").exists())



class BridgeOracleRefusalTest(unittest.TestCase):
    def test_bridge_row_refuses_true_mode(self):
        from tools.teacher_probe import ProbeUnavailable, probe_arms, probe_row
        import tempfile
        root = Path(tempfile.mkdtemp())
        capture = root / "g1"
        capture.mkdir()
        manifest = {
            "producer": "bridge_record", "seat": 0, "seed": 41,
            "rounds": 1, "round_frames": 8, "action_repeat": 4,
            "characters": ["ZEN", "ZEN"],
            "checkpoint": {"path": "w.bin", "sha256": "a" * 64, "obs_spec": 3},
            "opponent": {"kind": "bot", "level": 0},
            "files": {"agent": "agent.json.gz", "meta": "meta.json",
                      "java_log": "java_log.json.gz"},
        }
        (capture / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        arm = [item for item in probe_arms() if item["id"] == "exact"][0]
        row = {"game_id": "g1", "frame_id": "0:8", "seat": 0,
               "producer": "bridge_record"}
        with self.assertRaises(ProbeUnavailable) as caught:
            probe_row(row, arm, capture_root=root)
        self.assertIn("oracle", str(caught.exception))



class UnavailableParentTest(unittest.TestCase):
    def test_child_is_skipped_when_parent_unavailable(self):
        from tools.teacher_probe import ProbeUnavailable, run_probe_matrix
        import tempfile
        root = Path(tempfile.mkdtemp())
        arms = [
            {"id": "exact", "parent": None, "config": {"seed": "cheap"}, "delta": {}},
            {"id": "prefix", "parent": "exact",
             "config": {"seed": "cheap"}, "delta": {"memory": "prefix"}},
            {"id": "frozen", "parent": "prefix",
             "config": {"seed": "cheap"}, "delta": {"opponent": "frozen"}},
        ]

        def runner(row, arm, *, row_index=0):
            if arm["id"] == "prefix":
                raise ProbeUnavailable("no prefix state")
            return {"candidates": [1, 2, 3]}

        run_probe_matrix([{"game_id": "g", "frame_id": "0:1", "seat": 0}],
                         output_dir=root / "out", label="x", arms=arms,
                         runner=runner, max_rows=1)
        lines = [json.loads(line) for line in (root / "out/rows.jsonl").read_text().splitlines()]
        frozen = [line for line in lines if line["arm"] == "frozen"][0]
        self.assertIsNone(frozen["record"])
        self.assertIn("parent prefix unavailable", frozen["unavailable"])
        self.assertFalse(json.loads((root / "out/config.json").read_text())["complete"])



class FrozenValidationTest(unittest.TestCase):
    def _corpus(self):
        import tempfile
        from tools.bridge_record import sha256_file
        root = Path(tempfile.mkdtemp())
        capture = root / "captures" / "g1"
        capture.mkdir(parents=True)
        payload = capture / "sim_trace.json.gz"
        payload.write_bytes(b"trace")
        sums = root / "SHA256SUMS"
        sums.write_text(f"{sha256_file(payload)}  captures/g1/sim_trace.json.gz\n",
                        encoding="utf-8")
        rows = root / "rows.jsonl"
        rows.write_text(json.dumps({
            "game_id": "g1", "frame_id": "0:0", "seat": 0,
            "state_id": "a" * 64}) + "\n", encoding="utf-8")
        expensive = root / "expensive_rows.json"
        expensive.write_text(json.dumps({"rows": [{
            "game_id": "g1", "frame_id": "0:0", "seat": 0,
            "state_id": "a" * 64}], "count": 1}), encoding="utf-8")
        return root, rows, expensive, payload

    def test_capture_and_row_mismatches(self):
        from tools.teacher_probe import validate_probe_inputs
        root, rows, expensive, payload = self._corpus()
        _, _, hashes = validate_probe_inputs(
            rows_path=rows, expensive_path=expensive, corpus_root=root)
        self.assertEqual(hashes["capture_files"], 1)
        self.assertIn("rows_sha256", hashes)
        payload.write_bytes(b"tampered")
        with self.assertRaises(ValueError):
            validate_probe_inputs(rows_path=rows, expensive_path=expensive, corpus_root=root)
        payload.write_bytes(b"trace")
        data = json.loads(expensive.read_text())
        data["rows"][0]["state_id"] = "b" * 64
        expensive.write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(ValueError):
            validate_probe_inputs(rows_path=rows, expensive_path=expensive, corpus_root=root)
        with self.assertRaises(ValueError):
            validate_probe_inputs(rows_path=rows, expensive_path=expensive,
                                  corpus_root=root, expect_rows="0" * 64)
        (root / "probe_hashes.json").write_text(json.dumps({
            "rows_sha256": "0" * 64}), encoding="utf-8")
        with self.assertRaises(ValueError):
            validate_probe_inputs(rows_path=rows, expensive_path=expensive,
                                  corpus_root=root)
        (root / "probe_hashes.json").unlink()

    def test_missing_checksum_refused(self):
        from tools.teacher_probe import validate_probe_inputs
        root, rows, expensive, _ = self._corpus()
        extra = root / "captures" / "g1" / "missing.json"
        extra.write_bytes(b"x")
        with self.assertRaises(ValueError):
            validate_probe_inputs(rows_path=rows, expensive_path=expensive, corpus_root=root)



class ProbeJobsTest(unittest.TestCase):
    def test_jobs_preserve_order_and_records(self):
        from tools.teacher_probe import (
            _probe_fixture_row, probe_arms, run_probe_matrix)
        import tempfile
        arms = [arm for arm in probe_arms() if arm["id"] in ("exact", "union")]
        rows = [{"game_id": "fixture-ship-bot8-seat0-seed41", "frame_id": "0:0",
                 "seat": 0, "producer": "env_eval"},
                {"game_id": "fixture-ship-bot8-seat0-seed41", "frame_id": "1:0",
                 "seat": 0, "producer": "env_eval"}]
        root = Path(tempfile.mkdtemp())
        run_probe_matrix(rows, output_dir=root / "one", label="x", arms=arms,
                         runner=_probe_fixture_row, max_rows=2, jobs=1)
        run_probe_matrix(rows, output_dir=root / "two", label="x", arms=arms,
                         runner=_probe_fixture_row, max_rows=2, jobs=2)

        def strip(directory):
            lines = [json.loads(line) for line in
                     (directory / "rows.jsonl").read_text().splitlines()]
            for line in lines:
                line.pop("elapsed_s", None)
                line.pop("cpu_s", None)
                if line.get("record"):
                    line["record"].pop("replay_s", None)
            return lines

        self.assertEqual(strip(root / "one"), strip(root / "two"))
        self.assertEqual([(line["game_id"], line["frame_id"]) for line in strip(root / "two")],
                         [("fixture-ship-bot8-seat0-seed41", "0:0")] * 2
                         + [("fixture-ship-bot8-seat0-seed41", "1:0")] * 2)


class ProbeArmsV2Test(unittest.TestCase):
    """Task 10.2f. v2 changes only the CRN and the seed stream; the v1
    arm table stays byte-identical for existing corpora."""

    def test_v1_default_is_unchanged(self):
        from tools.teacher_probe import probe_arms
        self.assertEqual(probe_arms(), probe_arms(1))
        self.assertTrue(all(arm["config"]["crn"] == 0 for arm in probe_arms(1)))

    def test_v2_has_one_factor_arms_and_seed2_control(self):
        from tools.teacher_probe import probe_arms
        arms = {arm["id"]: arm for arm in probe_arms(2)}
        self.assertEqual(list(arms), ["exact", "union", "k8", "exact-seed2",
                                      "n32-reference"])
        self.assertTrue(all(arm["config"]["crn"] == 1 for arm in arms.values()))
        self.assertEqual(arms["union"]["delta"], {"candidates": "union"})
        self.assertEqual(arms["k8"]["delta"], {"k": 8})
        self.assertEqual(arms["exact-seed2"]["parent"], "exact")
        self.assertEqual(arms["exact-seed2"]["delta"], {"seed": "cheap2"})
        self.assertEqual(arms["n32-reference"]["config"]["n"], 32)
        self.assertEqual(arms["n32-reference"]["config"]["seed"], "reference")


class ProbeVersionGuardTest(unittest.TestCase):
    def test_mixed_corpus_paths_refuse(self):
        from tools.teacher_probe import main, ROOT
        v2_rows = ROOT / "eval/research/tal-probe-v2/rows.jsonl"
        with self.assertRaises(SystemExit):
            main(["probe-select", "--corpus-version", "tal-probe-v1",
                  "--rows", str(v2_rows), "--out", "/tmp/nope.json"])
        v1_rows = ROOT / "eval/research/tal-probe-v1/rows.jsonl"
        with self.assertRaises(SystemExit):
            main(["probe-select", "--corpus-version", "tal-probe-v2",
                  "--rows", str(v1_rows), "--out", "/tmp/nope.json"])


class ProbeStatsV2Test(unittest.TestCase):
    """Task 10.2f. v2 screens compare each coverage arm with the seed-only
    control and use shared-seed paired differences when crn=1."""

    def _record(self, chosen, returns, *, prior=(0.7, 0.3), q=(10.0, 0.0)):
        return {
            "core": {"chosen_action": chosen, "chosen_index": 0,
                     "informative": True, "k": 2, "n": 4,
                     "qbar": 0.0, "q_scale": 1.0},
            "crn": 1,
            "candidates": [3, 8],
            "prior": list(prior), "q": list(q),
            "returns": [list(returns[0]), list(returns[1])],
            "bonus": [0.0] * 42,
        }

    def _lines(self):
        ref = self._record(3, ([1.0] * 4, [0.0] * 4))
        exact = self._record(8, ([1.0] * 4, [0.0] * 4))
        union = self._record(3, ([1.0] * 4, [0.0] * 4))
        lines = []
        for arm, record in (("exact", exact), ("union", union),
                            ("k8", union), ("exact-seed2", exact),
                            ("n32-reference", ref)):
            lines.append({"game_id": "sim-ship-x", "frame_id": "0:0", "seat": 0,
                          "producer": "env_eval", "split": "validation",
                          "tag": "natural", "behavior": "ship",
                          "opponent_kind": "bot", "matched": True,
                          "arm": arm, "record": record})
        return lines

    def test_noise_control_and_coverage_screens(self):
        from tools import teacher_probe_stats as stats
        result = stats.analyze(self._lines(), {"version": 2},
                               replicates=50)
        control = result["branches"]["noise_control"]
        self.assertIsNotNone(control)
        self.assertEqual(control["reduction"], 0.0)
        self.assertTrue(control["low"] <= 0.0 <= control["high"])
        screens = result["branches"]["v2_coverage"]
        self.assertEqual(set(screens), {"union", "k8"})
        self.assertTrue(screens["union"]["ci_excludes_zero"])
        self.assertTrue(screens["union"]["noise_control_contains_zero"])
        self.assertTrue(screens["union"]["separated_from_noise"])

    def test_paired_difference_uses_shared_rollouts(self):
        from tools.teacher_probe_stats import paired_difference
        record = self._record(3, ([1.0, 2.0, 3.0, 4.0], [0.0] * 4))
        got = paired_difference(record, 3, 8)
        self.assertEqual(got["n"], 4)
        self.assertEqual(got["mean"], 2.5)
        self.assertAlmostEqual(got["se"], 0.6454972243679028)


if __name__ == "__main__":
    unittest.main()



@needs_local_checkpoints
class TruthContextTest(unittest.TestCase):
    """Reviewer R2-prep. The truth replay must carry each seat's recorded
    controller context; its observation is checked against the bridge path."""

    def _fixture(self):
        from tools.teacher_probe import CHARS_DIR, FIXTURE, _read_json
        manifest = json.loads((FIXTURE / "manifest.json").read_text(encoding="utf-8"))
        trace = _read_json(FIXTURE / manifest["files"]["sim_trace"])
        return CHARS_DIR, manifest, trace

    def _handle(self, engine, chars, manifest):
        handle = engine.probe_create(str(ROOT / manifest["checkpoint"]["path"]), None, str(chars),
                                     manifest["characters"][0], manifest["characters"][1],
                                     0, int(manifest["seed"]), 1, 1, 0)
        engine.probe_set_match(handle, int(manifest["rounds"]), int(manifest["round_frames"]))
        return handle

    def test_truth_obs_matches_bridge_path(self):
        from bridge.fice import Engine
        from tools.teacher_probe import _probe_replay_sim
        chars, manifest, trace = self._fixture()
        engine = Engine()
        for frame_id in ("0:0", "0:4", "1:4"):
            handle = self._handle(engine, chars, manifest)
            try:
                got = _probe_replay_sim(engine, handle, manifest, trace,
                                        {"game_id": "fixture", "frame_id": frame_id, "seat": 0})
                self.assertIn(0, got["truth_obs_checked"])
            finally:
                engine.probe_free(handle)

    def test_mismatch_raises(self):
        from bridge.fice import Engine
        from tools.teacher_probe import ProbeTruthMismatch, _probe_replay_sim
        chars, manifest, trace = self._fixture()
        engine = Engine()
        real = engine.probe_truth_obs

        def skewed(handle, player):
            obs = real(handle, player)
            obs[214] += 0.5
            return obs

        engine.probe_truth_obs = skewed
        handle = self._handle(engine, chars, manifest)
        try:
            with self.assertRaises(ProbeTruthMismatch):
                _probe_replay_sim(engine, handle, manifest, trace,
                                  {"game_id": "fixture", "frame_id": "0:4", "seat": 0})
        finally:
            engine.probe_free(handle)

    def test_seed_is_row_identity_not_position(self):
        from tools.teacher_probe import arm_seed, row_ident
        row = {"game_id": "g", "frame_id": "0:4"}
        self.assertEqual(arm_seed("cheap", row_ident(row)), arm_seed("cheap", "g:0:4"))
        self.assertNotEqual(arm_seed("cheap", "g:0:4"), arm_seed("reference", "g:0:4"))
        with self.assertRaises(ValueError):
            arm_seed("other", "g:0:4")

    def test_reference_covers_k8_union(self):
        from tools.teacher_probe import probe_arms
        arms = {arm["id"]: arm for arm in probe_arms()}
        self.assertEqual(arms["n32-reference"]["config"]["k"], 8)
        self.assertEqual(arms["n32-reference"]["config"]["candidates"], "union")


class CorpusRootTest(unittest.TestCase):
    """Reviewer 10.2f: probe-run validates against its own corpus root."""

    def test_v2_dry_run_checks_v2_hashes(self):
        from contextlib import redirect_stdout
        from tools.teacher_probe import CORPUS_ROOTS, main
        root = CORPUS_ROOTS["tal-probe-v2"]
        if not (root / "probe_hashes.json").is_file():
            self.skipTest("v2 corpus not frozen in this checkout")
        with redirect_stdout(io.StringIO()) as buffer:
            main(["probe-run", "--corpus-version", "tal-probe-v2", "--matrix",
                  "--label", "dry", "--dry-run", "--no-verify"])
        plan = json.loads(buffer.getvalue())
        expected = json.loads((root / "probe_hashes.json").read_text())
        self.assertEqual(plan["input_hashes"]["rows_sha256"], expected["rows_sha256"])
        self.assertEqual(plan["rows"], 480)
