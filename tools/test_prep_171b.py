"""17.1b prep: sweeps/s54.json is the s41c recipe field for field except seed and the flag, the cell lists and seeds are exact (and
the 16.10 / 16.12 defaults are unchanged), and the scorer applies the frozen rule to fabricated cells."""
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
RUN = ROOT / "eval/research/17.1/run.sh"


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


score = load("score171b", "eval/research/17.1/score.py")


def sh(script, env_extra):
    return subprocess.run(["bash", str(script)], cwd=ROOT, env=dict(os.environ, **env_extra), capture_output=True, text=True)


class S54(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s54 = json.loads((ROOT / "sweeps/s54.json").read_text())
        cls.s41c = next(a for a in json.loads((ROOT / "sweeps/s41.json").read_text())["arms"] if a["id"] == "s41c-ctl-d14-s101")

    def test_ids_pairs_and_no_launch(self):
        self.assertIs(self.s54["launch_allowed"], False)
        ids = [a["id"] for a in self.s54["arms"]]
        self.assertEqual(ids, [f"s54{c}-K-d14-s{1301 + i}" for i, c in enumerate("abcde")] +
                         [f"s54{c}-L-d14-s{1301 + i}" for i, c in enumerate("fghij")])
        self.assertEqual(ids[:5], score.K_ARMS)
        self.assertEqual(ids[5:], score.L_ARMS)

    def test_each_arm_is_s41c_except_seed_and_flag(self):
        for a in self.s54["arms"]:
            o = dict(a["overrides"])
            kind = a["id"].split("-")[1]
            self.assertEqual(o.pop("train.learner_rows_only", None), "1" if kind == "L" else None)
            self.assertNotIn("train.learner_rows_value", o)
            self.assertEqual(o.pop("base.seed"), a["id"].rsplit("-s", 1)[1])
            want = dict(self.s41c["overrides"])
            want.pop("base.seed")
            self.assertEqual(o, want)
            self.assertEqual(a["proposal"]["overrides"], a["overrides"])
            self.assertEqual({k: v for k, v in a.items() if k not in ("id", "overrides", "proposal")},
                             {k: v for k, v in self.s41c.items() if k not in ("id", "overrides", "proposal")})
            self.assertEqual(a["overrides"]["train.total_timesteps"], "100000000")
            self.assertNotIn("selfplay.population_runs", a["overrides"])

    def test_seeds_are_paired_and_new(self):
        k = [a["overrides"]["base.seed"] for a in self.s54["arms"][:5]]
        self.assertEqual(k, [a["overrides"]["base.seed"] for a in self.s54["arms"][5:]])
        used = set()
        for f in (ROOT / "sweeps").glob("s*.json"):
            if f.name == "s54.json":
                continue
            try:
                used |= {int(a["overrides"]["base.seed"]) for a in json.loads(f.read_text()).get("arms", [])
                         if str(a.get("overrides", {}).get("base.seed", "")).isdigit()}
            except (ValueError, AttributeError):
                pass
        self.assertFalse({int(s) for s in k} & used)

    def test_the_sweep_validator_accepts_it(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import sweep
        sweep.refuse_before_build(json.loads(json.dumps(self.s54["arms"])), False, self.s54["base_commit"])


class Cells(unittest.TestCase):
    def test_sim_cells_seeds_and_arms(self):
        out = sh(RUN, {"PART": "sim", "DRY": "1"})
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("cells 180 ", out.stdout)                   # 10 arms x 2 seats x (EXP1 + 8 families)
        self.assertIn("--seed 1710", out.stdout)
        self.assertIn("--seed 1711", out.stdout)
        self.assertNotIn("--seed 1610", out.stdout)
        self.assertNotIn("--seed 1611", out.stdout)
        self.assertNotIn("E1-s41c", out.stdout)
        self.assertNotIn("BlackMamba", out.stdout)
        self.assertEqual(sum(1 for l in out.stdout.splitlines() if l.startswith("E1-")), 20)

    def test_guard_cells(self):
        out = sh(RUN, {"PART": "guard", "DRY": "1", "DRY_LINES": "1000"})
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("jobs 800 ", out.stdout)                    # 10 arms x 2 opponents x 2 seats x 20 games
        lines = [l.split() for l in out.stdout.splitlines() if l.startswith("s54")]
        self.assertEqual({l[3] for l in lines}, {str(171200 + 1000 * g) for g in range(20)})
        self.assertEqual({l[0] for l in lines}, set(score.K_ARMS + score.L_ARMS))
        self.assertEqual({l[1] for l in lines}, {"s42b", "s42c"})

    def test_the_old_seeds_are_the_defaults(self):
        out = sh(ROOT / "eval/research/16.12/run.sh", {"STAGE": "1", "PART": "sim", "DRY": "1"})
        self.assertIn("--seed 1610", out.stdout)
        self.assertIn("--seed 1611", out.stdout)
        out = sh(ROOT / "eval/research/16.12/guard.sh", {"DRY": "1", "DRY_LINES": "1000"})
        self.assertIn("160000", out.stdout)
        self.assertNotIn("171200", out.stdout)

    def test_bad_part(self):
        self.assertNotEqual(sh(RUN, {"PART": "x", "DRY": "1"}).returncode, 0)


class Score(unittest.TestCase):
    def build(self, tmp, s43=(0, 0, 0, 0, 0), exp1=(0, 0, 0, 0, 0), l_starts=20, k_starts=20, drop=None, short_guard=None):
        cells, g = tmp / "cells", tmp / "guard"
        for i, (k, l) in enumerate(zip(score.K_ARMS, score.L_ARMS)):
            jitter = (0, 7, -7, 3, -3)[i]
            for arm, d43, d1, st in ((k, 0, 0, k_starts), (l, s43[i], exp1[i], l_starts)):
                if arm != drop:
                    arm_cells(cells, arm, -250 + d1 + jitter, -300 + d43 + jitter)
                guard_rows(g, arm, st)
        if short_guard:
            next((g / "rows" / short_guard).glob("s42c-p2-*.json")).unlink()
        return cells, g

    def run_case(self, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            cells, g = self.build(Path(tmp), **kw)
            return score.score(cells, g)

    def test_lead_when_all_three_hold(self):
        out = self.run_case(s43=(150, 120, 180, 140, 160))
        self.assertTrue(out["verdict"].startswith("LEAD"), out["verdict"])
        self.assertEqual(len(out["pairs"]), 5)
        self.assertAlmostEqual(out["L_minus_K"]["s43_M"][0], 150, delta=2)

    def test_each_gate_fails_alone(self):
        out = self.run_case(s43=(50, -80, 120, 10, -40))            # mean ~12, lower bound far below 0
        self.assertIn("1 s43", out["verdict"])
        self.assertTrue(out["verdict"].startswith("NO LEAD"))
        out = self.run_case(s43=(150,) * 5, exp1=(-60,) * 5)        # EXP1 60 worse
        self.assertTrue(out["verdict"].startswith("NO LEAD") and "2 EXP1" in out["verdict"], out["verdict"])
        out = self.run_case(s43=(150,) * 5, exp1=(-49,) * 5)        # within 50 passes (cell noise makes exactly -50 unreachable)
        self.assertTrue(out["verdict"].startswith("LEAD"), out["verdict"])
        out = self.run_case(s43=(150,) * 5, l_starts=15)            # 0.75 of K
        self.assertTrue(out["verdict"].startswith("NO LEAD") and "3 starts" in out["verdict"], out["verdict"])
        out = self.run_case(s43=(150,) * 5, l_starts=16)            # 0.8 of K passes
        self.assertTrue(out["verdict"].startswith("LEAD"), out["verdict"])

    def test_a_lower_bound_of_exactly_the_t_interval(self):
        out = self.run_case(s43=(10, 10, 10, 10, 10))               # no spread in the deltas beyond K's jitter: lower bound > 0
        self.assertTrue(out["verdict"].startswith("LEAD"), out["verdict"])

    def test_partial_on_a_missing_cell_or_short_guard(self):
        for kw in ({"drop": score.L_ARMS[2]}, {"drop": score.K_ARMS[0]}, {"short_guard": score.L_ARMS[4]}):
            out = self.run_case(s43=(150,) * 5, **kw)
            self.assertTrue(out["verdict"].startswith("PARTIAL"), (kw, out["verdict"]))
            self.assertNotIn("gates", out)

    def test_curves_are_reported_and_never_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            cells, g = self.build(tmp, s43=(150,) * 5)
            for i, arm in enumerate(score.K_ARMS + score.L_ARMS):
                d = tmp / "curves" / arm
                d.mkdir(parents=True)
                v = 0.002 if arm in score.K_ARMS else 0.001
                (d / "train_curve.jsonl").write_text("".join(
                    json.dumps({"step": 1000000 * (j + 1), "value": v, "ret_std": 0.2}) + "\n" for j in range(10)))
            out = score.score(cells, g, tmp / "curves")
        self.assertTrue(out["verdict"].startswith("LEAD"))
        self.assertAlmostEqual(out["curves_mean"]["K"]["value_over_ret_var"], 0.002 / 0.04)
        self.assertAlmostEqual(out["curves_mean"]["L"]["value_over_ret_var"], 0.001 / 0.04)
        self.assertEqual(out["curves"][score.L_ARMS[0]]["rows"], 3)  # steps 8M..10M of 10M (last 20%)

    def test_a_missing_curve_is_reported_blank(self):
        with tempfile.TemporaryDirectory() as tmp:
            cells, g = self.build(Path(tmp), s43=(150,) * 5)
            out = score.score(cells, g, Path(tmp) / "nocurves")
        self.assertIsNone(out["curves"][score.K_ARMS[0]])
        self.assertEqual(out["curves_mean"], {})


if __name__ == "__main__":
    unittest.main()
