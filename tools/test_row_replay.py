"""Task 16.1d. The trainer's env captures both seats' rows (FICE_ROWS) and env_eval replays them, bit for bit.

engine/build/row_capture is the CPU stand-in for the trainer: puf_init from the s47 attacker's kwargs, seeded
random legal actions for both seats. engine/build/env_eval_replay is env_eval.c built with the same flags as the
env-test self-test binary. `make row-replay-test` builds both; the GPU box takes the capture from a real trainer
run (eval/research/16.1d/box.sh) and replays it with the same command.
"""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAPTURE = ROOT / "engine/build/row_capture"
REPLAY = ROOT / "engine/build/env_eval_replay"
LIB = str(ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib")


def run(cmd):
    env = dict(os.environ, LD_LIBRARY_PATH=LIB)
    return subprocess.run([str(c) for c in cmd], cwd=ROOT, env=env, capture_output=True, text=True)


def capture(path, spec, hold0, hold1, decisions=400, delay=14, rounds=1, seed=1, round_frames=600, toggle=0):
    out = run([CAPTURE, path, spec, hold0, hold1, decisions, rounds, delay, seed, round_frames, toggle])
    assert out.returncode == 0, out.stderr + out.stdout


class RowReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (CAPTURE.exists() and REPLAY.exists()):
            raise unittest.SkipTest("run make row-replay-test (it builds row_capture and env_eval_replay)")
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        for spec, hold0 in ((3, 0), (4, 0), (7, 1)):
            capture(cls.dir / f"c{spec}.jsonl", spec, hold0, 0)
        # Task 16.10a. Three rounds, so the block's state is carried across a round boundary.
        capture(cls.dir / "c8.jsonl", 8, 0, 0, decisions=1500, rounds=3, round_frames=900, seed=3)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_each_spec_replays_identically_in_the_captures_env_and_with_the_evaluators_defaults(self):
        # --as-eval is the evaluator's 784-wide row for v3 and v4 and its three-round match; v7 is shown at
        # rounds 1 here and at rounds 3 in the test below, which finds the one difference there is.
        for spec in (3, 4, 7):
            for flags in ([], ["--as-eval", "--round-frames", "600", "--rounds", "1" if spec == 7 else "3"]):
                out = run([REPLAY, "--replay-rows", self.dir / f"c{spec}.jsonl", *flags])
                self.assertEqual(out.returncode, 0, f"spec {spec} {flags}: {out.stdout}{out.stderr}")
                self.assertIn("replay-rows: identical", out.stdout)
                self.assertIn("rows differing: seat 0 0, seat 1 0; wire-built rows differing: 0", out.stdout)

    def test_spec_8_rows_replay_identically_and_the_block_fills(self):
        out = run([REPLAY, "--replay-rows", self.dir / "c8.jsonl"])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("replay-rows: identical", out.stdout)
        self.assertIn("rows differing: seat 0 0, seat 1 0; wire-built rows differing: 0", out.stdout)
        rows = [json.loads(line) for line in (self.dir / "c8.jsonl").read_text().splitlines()[1:]]
        self.assertEqual(len(rows[0]["o0"]), 280)
        for seat in ("o0", "o1"):
            blocks = [r[seat][264:280] for r in rows]
            self.assertGreater(sum(1 for b in blocks if b[15] == 1.0), 100, "starts in flight")
            for cls in range(3):
                self.assertTrue(any(b[cls * 5] > 0 for b in blocks), f"class {cls} never resolved")
            # Blocked needs a held guard; the capture's guards are one-frame taps, so blocked is left to the
            # unit test and the log test.
            for k in (1, 2, 4):
                self.assertTrue(any(b[c * 5 + k] > 0 for b in blocks for c in range(3)), f"outcome {k} never seen")
        # Game-scoped: within an episode the starts counted never fall (a round boundary keeps them); the two
        # fall in the capture is the game boundary, where they are cleared.
        falls = 0
        last = [0, 0, 0]
        for r in rows:
            now = [r["o0"][264], r["o0"][269], r["o0"][274]]
            if any(a < b for a, b in zip(now, last)):
                falls += 1
            last = now
        self.assertEqual(falls, 2, "reset at the two game boundaries (2700 frames each), not at the round ones")

    def test_the_captures_exercise_the_history_and_the_hold_block(self):
        rows = [json.loads(line) for line in (self.dir / "c7.jsonl").read_text().splitlines()[1:]]
        self.assertGreater(len(rows), 1500)
        self.assertGreater(sum(1 for r in rows if r["d"]), 350)
        history = sum(1 for r in rows if any(r["o0"][264:516]))
        lever = sum(1 for r in rows if any(v for j, v in enumerate(r["o0"][516:552]) if j % 9 != 4))
        hold_hist = sum(1 for r in rows if any(r["o0"][556:568]))
        self.assertGreater(history, 1000)
        self.assertGreater(lever, 500)
        self.assertGreater(hold_hist, 100)
        self.assertTrue(any(any(r["o0"][568:572]) for r in rows))

    def test_a_different_delay_is_found_and_the_block_named(self):
        out = run([REPLAY, "--replay-rows", self.dir / "c4.jsonl", "--delay", "8"])
        self.assertEqual(out.returncode, 1)
        self.assertIn("ROW DIFFERS", out.stdout)
        self.assertIn("replay-rows: DIFFERENT", out.stdout)

    def test_one_altered_column_is_named_by_frame_seat_column_and_block(self):
        lines = (self.dir / "c7.jsonl").read_text().splitlines()
        record = json.loads(lines[300])
        record["o1"][530] += 0.25
        lines[300] = json.dumps(record, separators=(",", ":"))
        bad = self.dir / "bad.jsonl"
        bad.write_text("\n".join(lines) + "\n")
        out = run([REPLAY, "--replay-rows", bad])
        self.assertEqual(out.returncode, 1)
        self.assertIn("record 300", out.stdout)
        self.assertIn("seat 1: first column 530 [v7 lever one-hots and ages (516-555)]", out.stdout)

    def test_a_shorter_round_than_the_capture_stops_with_a_structural_message(self):
        out = run([REPLAY, "--replay-rows", self.dir / "c3.jsonl", "--round-frames", "400"])
        self.assertEqual(out.returncode, 1)
        self.assertTrue("diverged" in out.stdout or "ROW DIFFERS" in out.stdout)

    def test_a_three_round_match_and_a_different_seed_also_replay_identically(self):
        capture(self.dir / "m.jsonl", 7, 1, 1, decisions=500, rounds=3, seed=9)
        out = run([REPLAY, "--replay-rows", self.dir / "m.jsonl"])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("replay-rows: identical", out.stdout)

    def test_a_later_round_start_differs_only_in_the_v7_lever_block_for_a_few_rows(self):
        # The trainer trains at rounds 1, so its episode starts have an empty applied-key ring. In a
        # three-round match the first frame of rounds 2 and 3 is stepped with the key the last call of
        # the round before sent (Java's own order), so the ring holds it and the v7 lever list shows it
        # until it ages out. v3 and v4 rows are unaffected (the loop above), and so is every row of round 1.
        capture(self.dir / "r.jsonl", 7, 1, 0, decisions=1500, seed=1)
        out = run([REPLAY, "--replay-rows", self.dir / "r.jsonl", "--as-eval", "--round-frames", "600",
                   "--max-report", "500"])
        self.assertEqual(out.returncode, 1, out.stdout)
        found = [line for line in out.stdout.splitlines() if line.startswith("ROW DIFFERS")]
        self.assertTrue(found)
        for line in found:
            self.assertIn("seat 0", line)
            self.assertIn("[v7 lever one-hots and ages (516-555)]", line)
            decision_tick = int(line.split("decision_tick ")[1].split(")")[0])
            self.assertLess(decision_tick, 31, line)
            tick = int(line.split("(tick ")[1].split(",")[0])
            self.assertGreaterEqual(tick, 600, line)

    def test_a_hold_flag_that_changes_mid_run_replays_identically_and_holds_were_played(self):
        capture(self.dir / "t.jsonl", 7, 1, 0, decisions=500, seed=5, toggle=1)
        records = [json.loads(line) for line in (self.dir / "t.jsonl").read_text().splitlines()[1:]]
        played = [r["a"][1] for r in records if r["d"] and r["a"][1] >= 42]
        self.assertGreater(len(played), 3, "seat 1 never played a hold while its flag was on")
        self.assertTrue(any(r["d"] and r["hm"][1] == 0 for r in records))
        self.assertTrue(any(r["d"] and r["hm"][1] != 0 for r in records))
        out = run([REPLAY, "--replay-rows", self.dir / "t.jsonl"])
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        self.assertIn("replay-rows: identical", out.stdout)


if __name__ == "__main__":
    unittest.main()
