"""17.7b prep: sweeps/s56.json is each s52 D arm field for field except the three anchor keys and the id, the cell lists and seeds
are 16.12's, the candidate gate takes an A arm, and the scorer applies the frozen 16.12 stage 1 rule to fabricated cells."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.test_prep_1612 import guard_rows
from tools.test_score_1610 import arm_cells

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "eval/research/17.7/run.sh"


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


score = load("score177b", "eval/research/17.7/score.py")


def sh(env_extra, script=RUN):
    return subprocess.run(["bash", str(script)], cwd=ROOT, env=dict(os.environ, **env_extra), capture_output=True, text=True)


class S56(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s56 = json.loads((ROOT / "sweeps/s56.json").read_text())
        cls.s52 = json.loads((ROOT / "sweeps/s52.json").read_text())

    def test_ids_and_no_launch(self):
        self.assertIs(self.s56["launch_allowed"], False)
        self.assertEqual([a["id"] for a in self.s56["arms"]], score.A_ARMS)
        self.assertEqual(self.s56["base_commit"], self.s52["base_commit"])

    def test_each_arm_is_its_d_arm_except_the_anchor_keys(self):
        d_arms = [a for a in self.s52["arms"] if "-D-" in a["id"]]
        self.assertEqual(len(d_arms), 5)
        for a, d in zip(self.s56["arms"], d_arms):
            o = dict(a["overrides"])
            self.assertEqual(o.pop("train.anchor_run"), "s41c-ctl-d14-s101@99614720")
            self.assertEqual(o.pop("train.anchor_coef"), "1.0")
            self.assertEqual(o.pop("train.anchor_coef_end"), "1.0")           # constant: no decay
            self.assertEqual(o, d["overrides"])
            self.assertEqual(a["overrides"]["base.seed"], d["overrides"]["base.seed"])
            self.assertEqual(a["proposal"]["overrides"], a["overrides"])
            self.assertEqual({k: v for k, v in a.items() if k not in ("id", "overrides", "proposal")},
                             {k: v for k, v in d.items() if k not in ("id", "overrides", "proposal")})
            self.assertEqual(a["id"].split("-", 1)[1], d["id"].split("-", 1)[1].replace("D", "A", 1))
            self.assertEqual(a["overrides"]["train.total_timesteps"], "100000000")
            self.assertEqual(a["overrides"]["selfplay.population_share"], "0.40625")

    def test_the_sweep_validator_accepts_it(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import sweep
        sweep.refuse_before_build(json.loads(json.dumps(self.s56["arms"])), False, self.s56["base_commit"])


class Cells(unittest.TestCase):
    def test_sim_cells_use_the_16_12_seeds_and_only_the_a_arms(self):
        out = sh({"STAGE": "1", "PART": "sim", "DRY": "1"})
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("cells 90 ", out.stdout)                     # 5 arms x 2 seats x (EXP1 + 8 families)
        self.assertIn("--seed 1610", out.stdout)
        self.assertIn("--seed 1611", out.stdout)
        self.assertNotIn("E1-s41c", out.stdout)                    # the ship's cells are reused
        self.assertNotIn("-D-", out.stdout)
        self.assertNotIn("BlackMamba", out.stdout)
        self.assertEqual(sum(1 for l in out.stdout.splitlines() if l.startswith("E1-")), 10)

    def test_guard_cells(self):
        out = sh({"STAGE": "1", "PART": "guard", "DRY": "1", "DRY_LINES": "1000"})
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("jobs 400 ", out.stdout)                     # 5 arms x 2 opponents x 2 seats x 20 games
        lines = [l.split() for l in out.stdout.splitlines() if l.startswith("s56")]
        self.assertEqual({l[3] for l in lines}, {str(160000 + 1000 * g) for g in range(20)})
        self.assertEqual({l[0] for l in lines}, set(score.A_ARMS))
        self.assertEqual({l[1] for l in lines}, {"s42b", "s42c"})

    def test_stage_2_takes_an_a_arm_candidate_and_refuses_others(self):
        ok = sh({"STAGE": "2", "PART": "sim", "CAND": "s56c-A-d14-s183", "DRY": "1"})
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("--seed 1612", ok.stdout)
        self.assertIn("s56c-A-d14-s183", ok.stdout)
        self.assertNotEqual(sh({"STAGE": "2", "PART": "sim", "CAND": "s52c-D-d14-s183", "DRY": "1"}).returncode, 0)
        self.assertNotEqual(sh({"STAGE": "2", "PART": "sim", "DRY": "1"}).returncode, 0)
        self.assertNotEqual(sh({"STAGE": "1", "PART": "x", "DRY": "1"}).returncode, 0)

    def test_the_old_front_ends_are_unchanged(self):
        out = sh({"STAGE": "1", "PART": "sim", "DRY": "1"}, ROOT / "eval/research/16.12/run.sh")
        self.assertIn("--seed 1610", out.stdout)
        self.assertNotIn("s56", out.stdout)
        bad = sh({"STAGE": "2", "PART": "sim", "CAND": "s49a-C-d14-s181", "DRY": "1"}, ROOT / "eval/research/16.12/run.sh")
        self.assertNotEqual(bad.returncode, 0)


class Score(unittest.TestCase):
    def build(self, tmp, s43=(0,) * 5, exp1=(0,) * 5, a_starts=(20,) * 5, drop=None, no_d=False, ship_starts=20):
        a_dir, d_dir, c_dir, ga, gd = (tmp / n for n in ("a", "d", "c", "ga", "gd"))
        arm_cells(c_dir, score.g12.SHIP, -250, -300)
        guard_rows(gd, score.g12.SHIP, ship_starts)
        for i, (a, d) in enumerate(zip(score.A_ARMS, score.D_ARMS)):
            jit = (0, 7, -7, 3, -3)[i]
            if a != drop:
                arm_cells(a_dir, a, -250 + exp1[i] + jit, -300 + s43[i] + jit)
            guard_rows(ga, a, a_starts[i])
            if not no_d:
                arm_cells(d_dir, d, -250 + 100 + jit, -300 + jit)
                guard_rows(gd, d, 20)
        return a_dir, d_dir, c_dir, ga, gd

    def run_case(self, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            return score.stage1(*self.build(Path(tmp), **kw))

    def test_lead_picks_the_highest_exp1_among_the_eligible(self):
        out = self.run_case(s43=(-20, -10, -30, -40, 0), exp1=(100, 300, 200, 150, 50), a_starts=(20, 20, 20, 20, 10))
        self.assertEqual(out["candidate"], "s56b-A-d14-s182")
        self.assertEqual(out["eligible"], score.A_ARMS[:4])         # e keeps only half the starts
        self.assertEqual(len(out["A_minus_D_pairs"]), 5)
        self.assertTrue(out["verdict"].startswith("LEAD"))

    def test_a_tie_goes_to_the_lower_seed(self):
        out = self.run_case(exp1=(200, 193, 207, 197, 203))             # the fixture jitter (0, 7, -7, 3, -3) cancels: all exactly equal
        self.assertEqual(out["candidate"], "s56a-A-d14-s181")

    def test_no_lead_when_s43_is_below_minus_50_or_starts_below_0_8(self):
        out = self.run_case(s43=(-60,) * 5)
        self.assertTrue(out["verdict"].startswith("NO LEAD"), out["verdict"])
        out = self.run_case(a_starts=(15,) * 5)                     # 15 < 0.8 x 20
        self.assertTrue(out["verdict"].startswith("NO LEAD"), out["verdict"])
        out = self.run_case(s43=(-50,) * 5, a_starts=(16,) * 5)    # both at the line: eligible
        self.assertTrue(out["verdict"].startswith("LEAD"), out["verdict"])

    def test_a_missing_a_cell_is_partial_and_a_missing_d_cell_only_blanks_the_report(self):
        out = self.run_case(drop="s56c-A-d14-s183")
        self.assertTrue(out["verdict"].startswith("PARTIAL"), out["verdict"])
        out = self.run_case(no_d=True)
        self.assertTrue(out["verdict"].startswith("LEAD"), out["verdict"])
        self.assertNotIn("A_minus_D", out)
        self.assertTrue(out["reported_missing"])

    def test_the_ship_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, d, c, ga, gd = self.build(Path(tmp))
            out = score.stage1(a, d, Path(tmp) / "nothing", ga, gd)
        self.assertTrue(out["verdict"].startswith("PARTIAL"), out["verdict"])

    def test_the_reported_anchor_kl_is_the_last_counted_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = self.build(Path(tmp))
            con = Path(tmp) / "con" / score.A_ARMS[0]
            con.mkdir(parents=True)
            (con / "console").write_text(
                "Epoch 3\nanchor_kl 0.01 anchor_coef 1.0 anchor_rows 9 anchor_ent 2.0 anchor_ent_uniform 3.0\n"
                "Epoch 6\nanchor_kl 0.03 anchor_coef 1.0 anchor_rows 9 anchor_ent 2.0 anchor_ent_uniform 3.0\n"
                "anchor_kl 0.00 anchor_coef 1.0 anchor_rows 0 anchor_ent 0 anchor_ent_uniform 0\n")
            out = score.stage1(*args, consoles=Path(tmp) / "con")
        self.assertAlmostEqual(out["arms"][score.A_ARMS[0]]["last_anchor_kl"], 0.03)
        self.assertIsNone(out["arms"][score.A_ARMS[1]]["last_anchor_kl"])

    def test_the_stage_2_wrapper_reports_the_s52a_reference(self):
        out = score.stage2("s56a-A-d14-s181", "/nonexistent", "/nonexistent", "/nonexistent", "/nonexistent", "/nonexistent", "/nonexistent")
        self.assertTrue(out["verdict"].startswith("PARTIAL"))
        self.assertEqual(out["reported_vs_s52a"]["Thunder2021"]["s52a_minus_ship"], -220.0)
        self.assertEqual(out["reported_vs_s52a"]["ERHEA_PI"]["s52a_minus_ship"], -107.0)


if __name__ == "__main__":
    unittest.main()
