"""18.4c. env_eval --parallel-games N: many plain games share one forward pass per network. Real checkpoints, short matches.
The tests skip without engine/build/env_eval (tools/eval_cell.ensure_binary builds it) or the two checkpoints."""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import eval_cell  # noqa: E402

BIN = ROOT / "engine/build/env_eval"
S57 = ROOT / "eval/bridge_checkpoints/s57c-V2Ctrl-s2003/0000000499875840.bin"   # resmlp, cc, obs 9, sampling
S41 = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"    # mingru, repeat, sampling
SHORT = ["--rounds", "2", "--round-frames", "500", "--delay", "14", "--action-repeat", "4", "--policy-cadence", "frame",
         "--print-rounds"]


def play(weights, opponent=None, bot=None, episodes=7, seed=77, seat=0, extra=(), short=SHORT):
    argv = [str(BIN), "--policy", "checkpoint", "--weights", str(weights), "--episodes", str(episodes), "--seed", str(seed),
            "--seat", str(seat), "--c1", "ZEN", "--c2", "ZEN", *short, *extra]
    argv += ["--opponent-weights", str(opponent)] if opponent else ["--bot", str(bot)]
    return subprocess.run(argv, cwd=ROOT, capture_output=True, text=True)


def need():
    if not (BIN.is_file() and S57.is_file() and S41.is_file()):
        raise unittest.SkipTest("needs engine/build/env_eval and the s57c and s41c checkpoints")


class Identical(unittest.TestCase):
    """Seven episodes at N = 1, 3 and 8: stdout is the same bytes, both seats, for each mix."""

    def check(self, a, b):
        need()
        for seat in (0, 1):
            outs = {}
            for n in (1, 3, 8):
                res = play(a, b, seat=seat, extra=["--parallel-games", str(n)])
                self.assertEqual(res.returncode, 0, res.stderr)
                outs[n] = res.stdout
            self.assertEqual(outs[1].count("\nROUNDS"), 7, "seven episodes, each with its ROUNDS line")
            self.assertEqual(outs[1], outs[3], f"seat {seat}: N=3 differs from N=1")
            self.assertEqual(outs[1], outs[8], f"seat {seat}: N=8 differs from N=1")
            lines = [ln.split()[0] for ln in outs[1].splitlines() if ln[:1].isdigit()]
            self.assertEqual(lines, [str(i) for i in range(7)], "episode order")

    def test_resmlp_cc_against_resmlp_cc(self):
        self.check(S57, S57)

    def test_resmlp_cc_against_mingru_repeat(self):
        self.check(S57, S41)

    def test_mingru_against_mingru(self):
        self.check(S41, S41)

    def test_against_a_c_bot(self):
        need()
        outs = [play(S57, bot=3, seat=1, extra=["--parallel-games", str(n)]).stdout for n in (1, 4, 7)]
        self.assertTrue(outs[0].count("ROUNDS") == 7 and outs[0] == outs[1] == outs[2])

    def test_episode_zero_is_the_sequential_game(self):
        need()
        for a, b in ((S57, S41), (S41, S41)):
            seq = play(a, b, episodes=1, seat=1).stdout
            par = play(a, b, episodes=1, seat=1, extra=["--parallel-games", "4"]).stdout
            self.assertEqual(seq, par)

    def test_a_game_depends_on_its_seed_and_index_only(self):
        need()
        one = play(S57, S57, episodes=3, seed=11, extra=["--parallel-games", "2"]).stdout
        other = play(S57, S57, episodes=3, seed=12, extra=["--parallel-games", "2"]).stdout
        self.assertNotEqual(one, other)
        ep = [ln for ln in one.splitlines() if ln[:1].isdigit()]
        self.assertEqual(len(set(ep)), 3, "three different games")


class Logits(unittest.TestCase):
    def test_a_batched_forward_is_bitwise_the_single_row_forward(self):
        need()
        for path in (S57, S41):
            res = subprocess.run([str(BIN), "--parallel-logit-self-test", str(path)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("parallel logit self-test ok", res.stdout)
            print(res.stdout.strip())


class Refusals(unittest.TestCase):
    def refused(self, *extra):
        need()
        res = play(S57, S57, episodes=1, extra=["--parallel-games", "2", *extra])
        self.assertEqual(res.returncode, 2, res.stdout + res.stderr)
        self.assertIn("--parallel-games", res.stderr)
        self.assertEqual(res.stdout.count("\n0 "), 0)

    def test_search_is_refused(self):
        self.refused("--search", "2,2,4", "--honest", "2")

    def test_guard_wrapper_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.refused("--guard-wrapper", "G1", "--guard-log", f"{tmp}/g.jsonl")

    def test_trace_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.refused("--trace", f"{tmp}/t.json")

    def test_step_log_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.refused("--step-log", f"{tmp}/s.jsonl")

    def test_zero_and_a_non_checkpoint_policy_are_refused(self):
        need()
        res = play(S57, S57, episodes=1, extra=["--parallel-games", "0"])
        self.assertEqual(res.returncode, 2)
        res = subprocess.run([str(BIN), "--policy", "bot:3", "--bot", "4", "--episodes", "1", "--seed", "1", "--parallel-games", "2"] + SHORT,
                             cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(res.returncode, 2)
        self.assertIn("--parallel-games", res.stderr)

    def test_the_sequential_path_is_untouched_without_the_flag(self):
        need()
        a = play(S57, S57, episodes=3)
        b = play(S57, S57, episodes=3)
        self.assertEqual(a.returncode, 0)
        self.assertEqual(a.stdout, b.stdout)
        self.assertNotIn("parallel", a.stdout)


class Wiring(unittest.TestCase):
    def test_eval_cell_passes_the_flag_and_records_it(self):
        argv = eval_cell.command(BIN, S57, S57, 4, 1, 0, None, None, None, None, parallel_games=8)
        self.assertEqual(argv[argv.index("--parallel-games") + 1], "8")
        self.assertNotIn("--parallel-games", eval_cell.command(BIN, S57, S57, 4, 1, 0, None, None, None, None))

    def test_eval_cell_plays_and_the_cell_is_the_same_for_every_n(self):
        need()
        rows = {}
        for n in (2, 5):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "c"
                header = eval_cell.play(BIN, S57, S57, 5, 31, 1, None, None, None, None, out, parallel_games=n)
                self.assertEqual(header["parallel_games"], n)
                rows[n] = (out / "checkpoint.jsonl").read_text()
        self.assertEqual(rows[2], rows[5])

    def test_run_gen_passes_it_to_sim_cells_only(self):
        text = (ROOT / "eval/research/18.4/run_gen.sh").read_text()
        self.assertIn("PARALLEL_GAMES=${PARALLEL_GAMES:-1}", text)
        self.assertEqual(text.count("$PG_ARGS"), 1)
        self.assertIn("tools/eval_cell.py --binary \"$BIN\" --out \"$dest\" $PG_ARGS", text)
        res = subprocess.run(["bash", str(ROOT / "eval/research/18.4/run_gen.sh")], cwd=ROOT, capture_output=True, text=True,
                             env=dict(os.environ, STEP="exp", GEN="1", PARALLEL_GAMES="0"))
        self.assertNotEqual(res.returncode, 0)


class Timing(unittest.TestCase):
    def test_report_the_speedup(self):
        """Reported, never asserted: s57c against s57c, 32 games, N = 1 against N = 16. Minutes long, so PARALLEL_TIMING=1 only."""
        need()
        if os.environ.get("PARALLEL_TIMING") != "1":
            self.skipTest("set PARALLEL_TIMING=1 to run the 32-game timing")
        wall = {}
        for n in (1, 16):
            t0 = time.perf_counter()
            res = play(S57, S57, episodes=32, seed=5, extra=["--parallel-games", str(n)],
                       short=["--rounds", "3", "--delay", "14", "--policy-cadence", "frame", "--print-rounds"])
            wall[n] = time.perf_counter() - t0
            self.assertEqual(res.returncode, 0, res.stderr)
        print(f"\n18.4c timing, s57c vs s57c, 32 games, 3 rounds: N=1 {wall[1]:.1f} s, N=16 {wall[16]:.1f} s "
              f"({wall[1] / wall[16]:.2f}x) on {os.cpu_count()} cpus")


if __name__ == "__main__":
    unittest.main()
