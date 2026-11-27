"""14.3c prep. The canary sweep matches the frozen budget and does not launch."""
import shutil
import tempfile
import unittest
from pathlib import Path

from tools.reset_canary import (
    ARCHIVE, BATCH, FREE_HI, FREE_LO, ORDINARY_TIMESTEPS, REPLICATION_SEEDS,
    ROOT, SEED, SHARE_ALLOWANCE, SHIP, SMOKE_AGENT_STEPS, SMOKE_FORCED_ENV_FRAMES,
    SMOKE_LOG, SWEEP_PATH, WINDOW_NOTE, check_table, forced_share, in_band,
    measure, ordinary_free_frames, reset_timesteps, smoke_window_sums, validate,
)
from tools.sweep import (
    collect_after_exit, run_sweep, scheduled_checkpoint_step, train_command,
)


class CanaryBudgetTest(unittest.TestCase):
    def test_smoke_sums_are_the_frozen_ones(self):
        sums = smoke_window_sums()
        self.assertEqual(round(sums["reset_forced_frames"]), SMOKE_FORCED_ENV_FRAMES)
        self.assertEqual(sums["reset_forced_frames_windows"], 86)

    def test_one_epoch_less_falls_short_at_twice_the_share(self):
        share = SHARE_ALLOWANCE * forced_share()
        free = ordinary_free_frames()
        self.assertEqual(free, FREE_LO)
        self.assertEqual(FREE_HI, round(FREE_LO * 1.025))
        short = reset_timesteps() - BATCH
        self.assertLess(short * (1.0 - share), free)
        self.assertGreaterEqual(reset_timesteps() * (1.0 - share), free)
        self.assertEqual(ORDINARY_TIMESTEPS // BATCH, 190)
        self.assertEqual(reset_timesteps() // BATCH, 197)
        self.assertEqual(reset_timesteps(), 103_284_736)
        self.assertTrue(in_band(FREE_LO))
        self.assertTrue(in_band(FREE_HI))
        self.assertFalse(in_band(FREE_LO - 1))
        self.assertFalse(in_band(FREE_HI + 1))

    def test_sweep_is_the_frozen_canary(self):
        sweep = validate()
        self.assertIs(sweep["launch_allowed"], False)
        self.assertEqual([arm["id"] for arm in sweep["arms"]], [
            "s44a-ord-d14-s121", "s44b-tgt-d14-s121", "s44c-brd-d14-s121"])
        ordinary, targeted, broad = (arm["overrides"] for arm in sweep["arms"])
        self.assertNotIn("env.reset_share", ordinary)
        self.assertEqual(targeted["env.reset_mode"], "0")
        self.assertEqual(broad["env.reset_mode"], "1")
        for overrides in (targeted, broad):
            self.assertEqual(overrides["env.reset_share"], "0.3")
            self.assertEqual(overrides["env.reset_burnin"], "32")
            self.assertEqual(overrides["env.reset_archive"], ARCHIVE)
            self.assertEqual(overrides["train.total_timesteps"], str(reset_timesteps()))
        for overrides in (ordinary, targeted, broad):
            self.assertEqual(overrides["base.seed"], str(SEED))
            self.assertEqual(overrides["train.init_run"], SHIP)
            self.assertEqual(overrides["selfplay.frozen_runs"].count("s39d"), 1)
        raw = SWEEP_PATH.read_text(encoding="utf-8")
        for seed in REPLICATION_SEEDS:
            self.assertNotIn(f'"base.seed": "{seed}"', raw)
        command = train_command("s44b", targeted)
        absolute = str((ROOT / ARCHIVE).resolve())
        self.assertIn(f"--env.reset_archive={absolute}", command)
        self.assertTrue(absolute.startswith("/"))

    def test_run_sweep_stops_before_a_build(self):
        with self.assertRaises(SystemExit) as caught:
            run_sweep(SWEEP_PATH)
        self.assertIn("launch_allowed is false", str(caught.exception))

    def test_tampered_table_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            copy = directory / "reset_table.txt"
            shutil.copy(ROOT / ARCHIVE, copy)
            shutil.copy(ROOT / (ARCHIVE + ".json"), directory / "reset_table.txt.json")
            data = bytearray(copy.read_bytes())
            data[0] ^= 0x01
            copy.write_bytes(data)
            with self.assertRaises(SystemExit) as caught:
                check_table(copy)
            self.assertIn("sha256", str(caught.exception))

    def test_smoke_measure_is_outside_the_band(self):
        report = measure(
            SMOKE_LOG, step=SMOKE_AGENT_STEPS, scheduled_step=SMOKE_AGENT_STEPS)
        self.assertEqual(report["final_step"], 200_278_016)
        self.assertEqual(report["free_agent_frames"], 197_093_192)
        self.assertEqual(report["replay_frames"], 3_117_500)
        self.assertEqual(report["wall_s"], 62.45)
        self.assertIs(report["matched"], False)
        self.assertIn("at most one window", report["window_note"])

    def test_final_step_is_the_checkpoint_not_the_swap_line(self):
        scheduled = reset_timesteps()
        self.assertEqual(scheduled, 103_284_736)
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            checkpoints = directory / "checkpoints"
            checkpoints.mkdir()
            (checkpoints / "0000000100000000.bin").write_bytes(b"early")
            (checkpoints / f"{scheduled:016d}.bin").write_bytes(b"final")
            console = directory / "console.log"
            console.write_text(
                "selfplay slot 0 step 100000000 checkpoints/fice/s44b/0000000100000000.bin\n"
                "reset_n 1.000 reset_ordinary_n 1.000 reset_replay_frames 0.000 "
                "reset_forced_frames 0.000 reset_free_frames 0.000\n"
                "│ Uptime            1s 000ms\n",
                encoding="utf-8")
            report = measure(console, checkpoint_dir=checkpoints)
            self.assertEqual(report["final_step"], scheduled)
            self.assertEqual(report["free_agent_frames"], scheduled)
            self.assertEqual(report["window_note"], WINDOW_NOTE)
            early = directory / "early"
            early.mkdir()
            (early / "0000000100000000.bin").write_bytes(b"early")
            with self.assertRaises(SystemExit) as caught:
                measure(console, checkpoint_dir=early)
            self.assertIn("not the scheduled final step", str(caught.exception))

    def test_nonzero_exit_collects_a_finished_checkpoint(self):
        ordinary = scheduled_checkpoint_step({
            "train.total_timesteps": "100000000",
            "vec.total_agents": "8192", "train.horizon": "64",
        })
        reset = scheduled_checkpoint_step({
            "train.total_timesteps": "103284736",
            "vec.total_agents": "8192", "train.horizon": "64",
        })
        self.assertEqual(ordinary, 99_614_720)
        self.assertEqual(reset, 103_284_736)
        status, code = collect_after_exit("failed: trainer exit 143", True)
        self.assertEqual(status, "ok")
        self.assertEqual(code, "143")
        status, code = collect_after_exit("failed: trainer exit 143", False)
        self.assertEqual(status, "failed: trainer exit 143")
        self.assertIsNone(code)
        status, code = collect_after_exit("ok", True)
        self.assertEqual(status, "ok")
        self.assertIsNone(code)


if __name__ == "__main__":
    unittest.main()
