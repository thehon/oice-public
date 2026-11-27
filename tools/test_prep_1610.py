"""16.10b prep: sweeps/s49.json is the pre-registered pairing, run.sh lists the frozen cells and refuses a C arm whose
block columns are not zero, and the 16.10a leak sweep s50 pairs v3 with v8."""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "eval/research/16.10/run.sh"


def dry(env_extra, *flags):
    env = dict(os.environ, DRY="1", **env_extra)
    return subprocess.run(["bash", str(RUN)], cwd=ROOT, env=env, capture_output=True, text=True)


class S49(unittest.TestCase):
    def test_pairing_and_the_one_difference(self):
        spec = json.loads((ROOT / "sweeps/s49.json").read_text())
        self.assertIs(spec["launch_allowed"], False)
        arms = spec["arms"]
        self.assertEqual(len(arms), 10)
        ctrl, block = arms[:5], arms[5:]
        for c, b in zip(ctrl, block):
            co, bo = dict(c["overrides"]), dict(b["overrides"])
            self.assertEqual((co.pop("env.read_block_off"), bo.pop("env.read_block_off")), ("1", "0"))
            self.assertEqual(co, bo, "B differs from C in the block flag and nothing else")
            self.assertEqual(c["overrides"]["base.seed"], b["overrides"]["base.seed"])
            self.assertEqual(c["proposal"]["overrides"], c["overrides"])
        self.assertEqual([a["overrides"]["base.seed"] for a in ctrl], ["181", "182", "183", "184", "185"])
        o = arms[0]["overrides"]
        self.assertEqual((o["env.obs_spec"], o["env.delay"], o["train.total_timesteps"], o["selfplay.pfsp_p"]),
                         ("8", "14", "100000000", "2"))
        self.assertEqual(o["train.init_run"], "s41c-ctl-d14-s101@99614720")
        self.assertEqual(o["selfplay.population_runs"], "s34a2-exp-shipsearch-s95@99614720")
        # 208 of 1024 envs: the nearest count the trainer's both-seats-per-anchor rule accepts to 20%.
        self.assertEqual(int(float(o["selfplay.population_share"]) * 1024 + 0.5), 208)
        self.assertNotIn("env.hold_actions", o)

    def test_the_sweep_validator_accepts_it_and_refuses_a_calibration_member_without_the_allowance(self):
        import sys
        sys.path.insert(0, str(ROOT / "tools"))
        import sweep
        spec = json.loads((ROOT / "sweeps/s49.json").read_text())
        sweep.refuse_before_build(spec["arms"], False, spec["base_commit"])
        arm = dict(spec["arms"][0])
        arm.pop("population_allow")
        with self.assertRaises(SystemExit):
            sweep.refuse_before_build([arm], False, spec["base_commit"])
        self.assertIn("reserved", sweep.population_override_problem(
            {**spec["arms"][0]["overrides"], "selfplay.population_runs": "s43a-atk-ship_plain-L1-s111@99614720"},
            ("s43a-atk-ship_plain-L1-s111",)) or "")

    def test_leak_sweep_pairs_v3_with_v8(self):
        spec = json.loads((ROOT / "sweeps/s50.json").read_text())
        self.assertIs(spec["launch_allowed"], False)
        by_seed = {}
        for a in spec["arms"]:
            by_seed.setdefault(a["overrides"]["base.seed"], set()).add(a["overrides"]["env.obs_spec"])
        self.assertEqual(by_seed, {"191": {"3", "8"}, "192": {"3", "8"}, "193": {"3", "8"}})


class RunSh(unittest.TestCase):
    def test_stage1_lists_every_cell(self):
        out = dry({"STAGE": "1"})
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("cells 198 ", out.stdout)        # (10 arms + the ship) x 2 seats x (EXP1 + 8 families)
        self.assertIn("--seed 1610", out.stdout)
        self.assertIn("--seed 1611", out.stdout)
        self.assertNotIn("BlackMamba", out.stdout)

    def test_stage2_parts_and_their_seeds(self):
        want = {"sim": ("cells 4 ", "--seed 1612"), "rt": ("cells 4 ", "--seed 13165"),
                "h2h": ("cells 2 ", "--seed 1613"), "mech": ("cells 1 ", "--seed 1614")}
        for part, (cells, seed) in want.items():
            out = dry({"STAGE": "2", "PART": part, "CAND": "s49f-B-d14-s181"})
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn(cells, out.stdout)
            self.assertIn(seed, out.stdout)
        rt = dry({"STAGE": "2", "PART": "rt", "CAND": "s49f-B-d14-s181"}).stdout
        self.assertIn("--seed 14165", rt)
        self.assertIn("--no-input-sync", rt)

    def test_stage2_refuses_a_missing_or_control_candidate(self):
        self.assertNotEqual(dry({"STAGE": "2", "PART": "sim"}).returncode, 0)
        self.assertNotEqual(dry({"STAGE": "2", "PART": "sim", "CAND": "s49a-C-d14-s181"}).returncode, 0)

    def test_a_c_arm_with_a_nonzero_block_column_is_voided_and_its_cells_dropped(self):
        from tools import check_zero_block as czb
        from tools import pad_obs
        from tools.test_pad_actions import write_checkpoint
        import array
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src_bin, src_json, _ = write_checkpoint(tmp, hidden=16, layers=2)
            for arm, bad in (("s49a-C-d14-s181", False), ("s49b-C-d14-s182", True)):
                d = tmp / "ck" / arm
                d.mkdir(parents=True)
                out = d / "0000000099614720.bin"
                pad_obs.pad(str(src_bin), str(src_json), str(out), str(out.with_suffix(".json")), 8)
                if bad:
                    w = array.array("f")
                    w.frombytes(out.read_bytes())
                    w[5 * 280 + 270] = 0.25
                    out.write_bytes(w.tobytes())
            out = dry({"STAGE": "1", "CK": str(tmp / "ck"), "ARMS": "s49a-C-d14-s181 s49b-C-d14-s182",
                       "FAMS": "s43a-atk-ship_plain-L1-s111"})
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("voided C arms: s49b-C-d14-s182", out.stdout)
            self.assertNotIn("E1-s49b-C-d14-s182", out.stdout)
            self.assertIn("E1-s49a-C-d14-s181-p1", out.stdout)
            self.assertEqual(czb.block_columns_max(tmp / "ck/s49a-C-d14-s181/0000000099614720.bin"), 0.0)


class PopulationLog(unittest.TestCase):
    def test_the_trainers_line_is_read(self):
        from tools import check_population_log as cpl
        with tempfile.TemporaryDirectory() as tmp:
            good, bad, none = (Path(tmp) / n for n in ("good.log", "bad.log", "none.log"))
            good.write_text("x\npopulation on 832 envs members s34a2-exp-shipsearch-s95:832 share 0.203 buffer0 208/1024\n")
            bad.write_text("population on 820 envs members s34a2-exp-shipsearch-s95:820 share 0.200 buffer0 205/1024\n")
            none.write_text("nothing here\n")
            self.assertTrue(cpl.check(good, "s34a2-exp-shipsearch-s95", 832)[0])
            self.assertFalse(cpl.check(bad, "s34a2-exp-shipsearch-s95", 832)[0])
            self.assertFalse(cpl.check(none, "s34a2-exp-shipsearch-s95", 832)[0])
            self.assertEqual(cpl.main([str(good)]), 0)
            self.assertEqual(cpl.main([str(bad)]), 1)


if __name__ == "__main__":
    unittest.main()
