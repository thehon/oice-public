"""Task 16.1b. Padding a 42-wide checkpoint to the 46-wide head, and the loader's own padding."""
import array
import ctypes
import json
import random
import tempfile
import unittest
from pathlib import Path

from tools import pad_actions as pa

ROOT = Path(__file__).resolve().parent.parent


def write_checkpoint(directory, obs=264, spec=3, hidden=16, layers=2, mlp=False, seed=1):
    """A 42-wide checkpoint with random weights, sidecar and all."""
    count = pa.layout(obs, hidden, layers, 42, mlp)["total"]
    rng = random.Random(seed)
    weights = array.array("f", [rng.uniform(-0.4, 0.4) for _ in range(count)])
    base = Path(directory) / f"c{seed}"
    base.with_suffix(".bin").write_bytes(weights.tobytes())
    side = {"obs_size": obs, "hidden_size": hidden, "num_layers": layers, "act_sizes": [42],
            "obs_spec": spec, "abi": 3 if mlp else 2, "sampling": "argmax"}
    if mlp:
        side["encoder"] = "mlp"
    base.with_suffix(".json").write_text(json.dumps(side))
    return base.with_suffix(".bin"), base.with_suffix(".json"), weights


class LayoutTest(unittest.TestCase):
    def test_the_value_row_moves_behind_the_new_rows_and_everything_after_moves_with_it(self):
        for mlp in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                src_bin, src_json, src = write_checkpoint(tmp, mlp=mlp)
                hidden, layers, obs = 16, 2, 264
                out_bin, out_json = Path(tmp) / "m.bin", Path(tmp) / "m.json"
                pa.pad(str(src_bin), str(src_json), str(out_bin), str(out_json), "masked")
                dst = array.array("f")
                dst.frombytes(out_bin.read_bytes())
                old, new = pa.layout(obs, hidden, layers, 42, mlp), pa.layout(obs, hidden, layers, 46, mlp)
                self.assertEqual(len(dst), new["total"])
                self.assertEqual(list(dst[:old["decoder"]]), list(src[:old["decoder"]]))
                d = old["decoder"]
                self.assertEqual(list(dst[d:d + 42 * hidden]), list(src[d:d + 42 * hidden]))       # logit rows
                self.assertEqual(set(dst[d + 42 * hidden:d + 46 * hidden]), {0.0})                 # new rows
                self.assertEqual(list(dst[d + 46 * hidden:d + 47 * hidden]),                       # value row
                                 list(src[d + 42 * hidden:d + 43 * hidden]))
                self.assertEqual(list(dst[new["tail"]:]), list(src[old["tail"]:]))                 # the layers
                side = json.loads(out_json.read_text())
                self.assertEqual((side["act_sizes"], side["hold_actions"]), ([46], False))
                self.assertEqual(side["abi"], 5 if mlp else 4)

    def test_warm_rows_copy_the_nearest_tap(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_bin, src_json, src = write_checkpoint(tmp)
            out_bin, out_json = Path(tmp) / "w.bin", Path(tmp) / "w.json"
            pa.pad(str(src_bin), str(src_json), str(out_bin), str(out_json), "warm")
            dst = array.array("f")
            dst.frombytes(out_bin.read_bytes())
            d, h = pa.layout(264, 16, 2, 42, False)["decoder"], 16
            for row, tap in zip(range(42, 46), (8, 9, 1, 4)):
                self.assertEqual(list(dst[d + row * h:d + (row + 1) * h]), list(src[d + tap * h:d + (tap + 1) * h]))
            self.assertTrue(json.loads(out_json.read_text())["hold_actions"])

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_bin, src_json, _src = write_checkpoint(tmp)
            with self.assertRaises(SystemExit):
                pa.pad(str(src_bin), str(src_json), str(src_bin), str(Path(tmp) / "x.json"), "masked")
            with self.assertRaises(SystemExit):
                pa.pad(str(src_bin), str(src_json), str(Path(tmp) / "x.bin"), str(Path(tmp) / "x.json"), "loose")
            side = json.loads(Path(src_json).read_text())
            side["act_sizes"] = [46]
            Path(src_json).write_text(json.dumps(side))
            with self.assertRaises(SystemExit):
                pa.pad(str(src_bin), str(src_json), str(Path(tmp) / "x.bin"), str(Path(tmp) / "x.json"), "masked")


class PolicyTest(unittest.TestCase):
    """The C policy: a 42-wide file loads as-is (padded in memory), a padded file with the mask on
    is the same net, and an old net can never draw a hold whatever mask it is given."""

    @classmethod
    def setUpClass(cls):
        from bridge.fice import Engine
        cls.engine = Engine()

    def _obs(self, n, size, seed=5):
        rng = random.Random(seed)
        return [[rng.uniform(-1, 1) for _ in range(size)] for _ in range(n)]

    def test_padded_masked_checkpoint_equals_the_original_on_actions_logits_and_value(self):
        for mlp in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                src_bin, src_json, _ = write_checkpoint(tmp, mlp=mlp)
                out_bin, out_json = Path(tmp) / "m.bin", Path(tmp) / "m.json"
                pa.pad(str(src_bin), str(src_json), str(out_bin), str(out_json), "masked")
                result = pa.check(str(src_bin), str(out_bin), self._obs(40, 264))
                self.assertEqual(result["different"], 0, result)
                self.assertEqual(result["identical"], 40)
                self.assertEqual(result["worst_abs_diff"], 0.0)

    def test_an_old_net_never_draws_a_hold_even_with_every_bit_set(self):
        import ctypes
        with tempfile.TemporaryDirectory() as tmp:
            src_bin, src_json, _ = write_checkpoint(tmp)
            sampling = json.loads(Path(src_json).read_text())
            sampling["sampling"] = "sample"
            Path(src_json).write_text(json.dumps(sampling))
            handle = self.engine.policy_load(str(src_bin))
            self.assertFalse(self.engine.policy_hold_actions(handle))
            rng = ctypes.c_uint(7)
            for obs in self._obs(300, 264, seed=9):
                self.assertLess(self.engine.policy_act(handle, obs, [1] * 46, rng), 42)
            self.engine.policy_free(handle)

    def test_a_warm_net_does_draw_holds_and_its_probabilities_sum_to_one(self):
        import ctypes
        with tempfile.TemporaryDirectory() as tmp:
            src_bin, src_json, _ = write_checkpoint(tmp)
            out_bin, out_json = Path(tmp) / "w.bin", Path(tmp) / "w.json"
            pa.pad(str(src_bin), str(src_json), str(out_bin), str(out_json), "warm")
            side = json.loads(out_json.read_text())
            side["sampling"] = "sample"
            out_json.write_text(json.dumps(side))
            handle = self.engine.policy_load(str(out_bin))
            self.assertTrue(self.engine.policy_hold_actions(handle))
            rng = ctypes.c_uint(3)
            drawn = [self.engine.policy_act(handle, obs, [1] * 46, rng) for obs in self._obs(600, 264, seed=2)]
            self.assertTrue(any(a >= 42 for a in drawn))
            probs = self.engine.policy_last_probs(handle, macros=True)
            self.assertAlmostEqual(sum(probs), 1.0, places=5)
            self.engine.policy_free(handle)

    def test_the_loader_refuses_what_it_should(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_bin, src_json, _ = write_checkpoint(tmp)
            out_bin, out_json = Path(tmp) / "m.bin", Path(tmp) / "m.json"
            pa.pad(str(src_bin), str(src_json), str(out_bin), str(out_json), "masked")
            side = json.loads(out_json.read_text())
            for edit, why in ((lambda s: s.update(abi=2), "old abi on a 46-wide head"),
                              (lambda s: s.update(hold_actions="yes"), "hold_actions not a boolean"),
                              (lambda s: s.update(act_sizes=[44]), "a head that is neither")):
                bad = dict(side)
                edit(bad)
                (Path(tmp) / "b.json").write_text(json.dumps(bad))
                (Path(tmp) / "b.bin").write_bytes(out_bin.read_bytes())
                with self.assertRaises(RuntimeError, msg=why):
                    self.engine.policy_load(str(Path(tmp) / "b.bin"))
            # a 42-wide file cannot claim holds
            side42 = json.loads(Path(src_json).read_text())
            side42["hold_actions"] = True
            (Path(tmp) / "c.json").write_text(json.dumps(side42))
            (Path(tmp) / "c.bin").write_bytes(Path(src_bin).read_bytes())
            with self.assertRaises(RuntimeError):
                self.engine.policy_load(str(Path(tmp) / "c.bin"))

    @unittest.skipUnless((ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin").is_file(),
                         "needs the ship checkpoint")
    def test_the_ship_padded_equals_the_ship_on_recorded_states(self):
        import gzip
        from bridge.test_fice import delayed_frame
        ship = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
        observations = []
        with gzip.open(ROOT / "fixtures/smoke/agent_P1.jsonl.gz", "rt", encoding="utf-8") as stream:
            calls = [json.loads(line) for line in stream if '"delayed"' in line]
        for record in calls[:300]:
            frame = delayed_frame(record)
            if frame.empty_flag:
                continue
            wire = self.engine.pack(frame, 600)
            for seat in (0, 1):
                observations.append(list(self.engine.obs(wire, seat)))
        with tempfile.TemporaryDirectory() as tmp:
            out_bin, out_json = Path(tmp) / "m.bin", Path(tmp) / "m.json"
            pa.pad(str(ship), str(ship.with_suffix(".json")), str(out_bin), str(out_json), "masked")
            result = pa.check(str(ship), str(out_bin), observations)
        self.assertGreater(result["states"], 100)
        self.assertEqual((result["different"], result["worst_abs_diff"]), (0, 0.0), result)


    @unittest.skipUnless((ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin").is_file(),
                         "needs the ship checkpoint")
    def test_the_ship_padded_to_v8_equals_the_ship_whatever_the_block_holds(self):
        """Task 16.10a acceptance 3, the C policy leg: s41c padded v3 to v8 on recorded states with a random
        nonzero block at 264 to 279. Every action must match; the largest logit difference is reported (a last-bit
        difference with identical actions is accepted)."""
        import gzip
        from bridge.fice import Engine
        from bridge.test_fice import delayed_frame
        from tools import pad_obs
        ship = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
        eng = Engine()
        rows = []
        with gzip.open(ROOT / "fixtures/smoke/agent_P1.jsonl.gz", "rt", encoding="utf-8") as stream:
            calls = [json.loads(line) for line in stream if '"delayed"' in line]
        rng = random.Random(16)
        for record in calls[:400]:
            frame = delayed_frame(record)
            if frame.empty_flag:
                continue
            wire = eng.pack(frame, 600)
            for seat in (0, 1):
                rows.append(list(eng.obs(wire, seat))[:264])
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ship8.bin"
            pad_obs.pad(str(ship), str(ship.with_suffix(".json")), str(out), str(out.with_suffix(".json")), 8)
            a, b = eng.policy_load(str(ship)), eng.policy_load(str(out))
            for handle in (a, b):
                eng.policy_force_argmax(handle)
            ra, rb = ctypes.c_uint(1), ctypes.c_uint(1)
            worst = 0.0
            for row in rows:
                wide = row + [rng.uniform(0.0, 1.0) for _ in range(16)]
                x, y = eng.policy_act(a, row, [1] * 42, ra), eng.policy_act(b, wide, [1] * 42, rb)
                self.assertEqual(x, y)
                la, lb = eng.policy_last_logits(a), eng.policy_last_logits(b)
                worst = max(worst, max(abs(p - q) for p, q in zip(la, lb)))
            eng.policy_free(a)
            eng.policy_free(b)
        self.assertGreater(len(rows), 100)
        print(f"\nship padded to v8: {len(rows)} states, largest logit difference {worst}")
        self.assertLessEqual(worst, 1e-6)


class ObsPadTest(unittest.TestCase):
    """Warm start: a v3 checkpoint padded to v6 (obs_size 784) reads the same function on its prefix, and the
    two paddings (observation, then actions) compose."""

    def test_v3_to_v6_then_actions_equals_the_original_on_the_prefix(self):
        self._compose(6, 784)

    def test_v3_to_v7_then_actions_equals_the_original_on_the_prefix(self):
        """Task 16.1c: the same composition to the 572-wide v7 row."""
        self._compose(7, 572)

    def test_v3_to_v8_then_actions_equals_the_original_on_the_prefix(self):
        """Task 16.10a: the same composition to the 280-wide v8 row (v3 plus the opponent-reading block)."""
        self._compose(8, 280)

    def test_only_v2_and_v3_pad_to_v8(self):
        from tools import pad_obs
        for spec, width in ((4, 516), (5, 728), (6, 784), (7, 572)):
            with tempfile.TemporaryDirectory() as tmp:
                src_bin, src_json, _ = write_checkpoint(tmp, obs=width, spec=spec)
                with self.assertRaises(SystemExit):
                    pad_obs.pad(str(src_bin), str(src_json), str(Path(tmp) / "x.bin"), str(Path(tmp) / "x.json"), 8)

    def test_v5_and_v6_do_not_pad_to_v7(self):
        from tools import pad_obs
        for spec, width in ((5, 728), (6, 784)):
            with tempfile.TemporaryDirectory() as tmp:
                src_bin, src_json, _ = write_checkpoint(tmp, obs=width, spec=spec)
                with self.assertRaises(SystemExit):
                    pad_obs.pad(str(src_bin), str(src_json), str(Path(tmp) / "x.bin"), str(Path(tmp) / "x.json"), 7)

    def _compose(self, to_spec, to_width):
        from bridge.fice import Engine
        from tools import pad_obs
        eng = Engine()
        for mlp in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                src_bin, src_json, _ = write_checkpoint(tmp, mlp=mlp)
                wide_bin, wide_json = Path(tmp) / "v6.bin", Path(tmp) / "v6.json"
                pad_obs.pad(str(src_bin), str(src_json), str(wide_bin), str(wide_json), to_spec)
                self.assertEqual(json.loads(wide_json.read_text())["obs_size"], to_width)
                both_bin, both_json = Path(tmp) / "both.bin", Path(tmp) / "both.json"
                # observation padding keeps the 42-wide head, then the action padding re-lays the decoder
                pa.pad(str(wide_bin), str(wide_json), str(both_bin), str(both_json), "masked")
                a, b = eng.policy_load(str(src_bin)), eng.policy_load(str(both_bin))
                rng_a, rng_b = ctypes.c_uint(1), ctypes.c_uint(1)
                for handle in (a, b):
                    eng.policy_force_argmax(handle)
                rng = random.Random(8)
                for _ in range(20):
                    obs264 = [rng.uniform(-1, 1) for _ in range(264)]
                    obs784 = obs264 + [rng.uniform(-1, 1) for _ in range(to_width - 264)]   # the tail is multiplied by 0
                    ra, rb = eng.policy_act(a, obs264, [1] * 46, rng_a), eng.policy_act(b, obs784, [1] * 46, rng_b)
                    self.assertEqual(ra, rb)
                    self.assertEqual(eng.policy_last_logits(a, macros=True)[:42], eng.policy_last_logits(b, macros=True)[:42])
                    self.assertEqual(eng.policy_last_value(a), eng.policy_last_value(b))
                eng.policy_free(a)
                eng.policy_free(b)


SHIP = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
OPP = ROOT / "eval/bridge_checkpoints/s32-exp-ship-s94/0000000099614720.bin"
ENV_EVAL = ROOT / "engine/build/env_eval"


@unittest.skipUnless(SHIP.is_file() and OPP.is_file() and ENV_EVAL.is_file(), "needs env_eval and the checkpoints")
class EnvEvalAgreementTest(unittest.TestCase):
    """The simulator cell: a padded ship (and a padded opponent) in either seat, search on and off, prints
    the same game lines as the originals. Timing columns differ run to run and are dropped."""

    def _play(self, weights, opponent, seat, search):
        import os
        import subprocess
        argv = [str(ENV_EVAL), "--policy", "checkpoint", "--weights", str(weights),
                "--opponent-weights", str(opponent), "--episodes", "2", "--seed", "9", "--seat", str(seat),
                "--rounds", "1", "--round-frames", "420", "--delay", "14", "--print-rounds"]
        if search:
            argv += ["--search", "2,2,8", "--honest", "2", "--search-threads", "1", "--search-lead", "1"]
        env = os.environ | {"LD_LIBRARY_PATH": str(ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib")}
        out = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True, env=env, check=True).stdout
        lines = []
        for line in out.splitlines():
            if line.startswith(("LEAD ", "THREAT ")):
                continue
            if line[:1].isdigit():
                line = " ".join(line.split()[:-1])
            lines.append(line)
        return lines

    def test_padded_ship_and_opponent_play_the_originals_games(self):
        with tempfile.TemporaryDirectory() as tmp:
            padded = {}
            for name, path in (("ship", SHIP), ("opp", OPP)):
                out = Path(tmp) / f"{name}.bin"
                pa.pad(str(path), str(path.with_suffix(".json")), str(out), str(out.with_suffix(".json")), "masked")
                padded[name] = out
            for seat in (0, 1):
                for search in (False, True):
                    want = self._play(SHIP, OPP, seat, search)
                    got = self._play(padded["ship"], padded["opp"], seat, search)
                    self.assertEqual(want, got, f"seat {seat} search {search}")
                    self.assertGreater(len(want), 2)


    def test_v3_to_v7_padded_ship_and_opponent_play_the_originals_games(self):
        """Task 16.1c acceptance 3, simulator: padded v3 to v7 (zero columns) then masked to 46 wide, both seats,
        search off and on (search on v7 is supported). The v7 row is shared; the games are the originals'."""
        from tools import pad_obs
        with tempfile.TemporaryDirectory() as tmp:
            padded = {}
            for name, path in (("ship", SHIP), ("opp", OPP)):
                wide = Path(tmp) / f"{name}7.bin"
                pad_obs.pad(str(path), str(path.with_suffix(".json")), str(wide), str(wide.with_suffix(".json")), 7)
                out = Path(tmp) / f"{name}7_46.bin"
                pa.pad(str(wide), str(wide.with_suffix(".json")), str(out), str(out.with_suffix(".json")), "masked")
                padded[name] = out
            for seat in (0, 1):
                for search in (False, True):
                    want = self._play(SHIP, OPP, seat, search)
                    got = self._play(padded["ship"], padded["opp"], seat, search)
                    self.assertEqual(want, got, f"seat {seat} search {search}")
                    self.assertGreater(len(want), 2)

    def test_v3_to_v8_padded_ship_and_opponent_play_the_originals_games(self):
        """Task 16.10a acceptance 3, simulator, a short version (the 20-game version is
        eval/research/16.10/padded_ship.py): padded v3 to v8 then masked to 46 wide, both seats, search off and on.
        The v8 row is shared; the games are the originals'."""
        from tools import pad_obs
        with tempfile.TemporaryDirectory() as tmp:
            padded = {}
            for name, path in (("ship", SHIP), ("opp", OPP)):
                wide = Path(tmp) / f"{name}8.bin"
                pad_obs.pad(str(path), str(path.with_suffix(".json")), str(wide), str(wide.with_suffix(".json")), 8)
                out = Path(tmp) / f"{name}8_46.bin"
                pa.pad(str(wide), str(wide.with_suffix(".json")), str(out), str(out.with_suffix(".json")), "masked")
                padded[name] = out
            for seat in (0, 1):
                for search in (False, True):
                    want = self._play(SHIP, OPP, seat, search)
                    got = self._play(padded["ship"], padded["opp"], seat, search)
                    self.assertEqual(want, got, f"seat {seat} search {search}")
                    self.assertGreater(len(want), 2)


if __name__ == "__main__":
    unittest.main()
