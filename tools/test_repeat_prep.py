"""16.3 repeatability plan and scorer, and the 16.2 plan's v7 rule."""
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import hold_prep  # noqa: E402
import repeat_prep  # noqa: E402


class PlanTest(unittest.TestCase):
    def test_plans_validate(self):
        self.assertEqual(len(repeat_prep.validate()["arms"]), 6)
        self.assertEqual(len(hold_prep.validate()["arms"]), 20)

    def test_every_s46_arm_is_v7_and_validate_refuses_otherwise(self):
        for arm in hold_prep.sweep_document()["arms"]:
            self.assertEqual(arm["overrides"]["env.obs_spec"], "7")
        real = hold_prep.SWEEP_PATH
        with tempfile.TemporaryDirectory() as tmp:
            doc = hold_prep.sweep_document()
            del doc["arms"][3]["overrides"]["env.obs_spec"]
            hold_prep.SWEEP_PATH = Path(tmp) / "s46.json"
            hold_prep.SWEEP_PATH.write_text(json.dumps(doc))
            try:
                with self.assertRaises(SystemExit):
                    hold_prep.validate()
            finally:
                hold_prep.SWEEP_PATH = real


class ExploitPlanTest(unittest.TestCase):
    """16.2 stage 2: the exploitability sweep generated from a candidate's id."""

    def test_arms_target_the_candidate_with_fresh_seeds(self):
        doc = repeat_prep.exploit_document("s46f-hold-warm-d14-s141")
        self.assertEqual([a["id"] for a in doc["arms"]],
                         ["s48a-atk-s46f-s171", "s48b-atk-s46f-s172", "s48c-atk-s46f-s173"])
        for arm in doc["arms"]:
            o = arm["overrides"]
            self.assertEqual(o["selfplay.frozen_run"], "s46f-hold-warm-d14-s141@99614720")
            self.assertEqual(o["train.init_run"], o["selfplay.frozen_run"])
            self.assertEqual((o["env.hold_actions"], o["env.obs_spec"], o["train.total_timesteps"]),
                             ("1", "7", "100000000"))
            self.assertEqual(o, arm["proposal"]["overrides"])
        self.assertIs(doc["launch_allowed"], False)
        seeds = {int(a["overrides"]["base.seed"]) for a in doc["arms"]}
        used = set()
        for path in (ROOT / "sweeps").glob("s*.json"):
            try:
                for arm in json.loads(path.read_text()).get("arms", []):
                    seed = (arm.get("overrides") or {}).get("base.seed")
                    if seed:
                        used.add(int(seed))
            except json.JSONDecodeError:
                pass
        self.assertFalse(seeds & used)

    def test_scratch_candidate_uses_its_own_step_and_a_second_block_of_seeds(self):
        doc = repeat_prep.exploit_document("s46q-hold-scratch-d14-s152", 299892736, (174, 175, 176))
        self.assertEqual(doc["arms"][0]["overrides"]["selfplay.frozen_run"], "s46q-hold-scratch-d14-s152@299892736")
        self.assertEqual(doc["arms"][0]["id"], "s48d-atk-s46q-s174")
        with self.assertRaises(SystemExit):
            repeat_prep.exploit_document("s46f-hold-warm-d14-s141", seeds=(141,))


class ScoreTest(unittest.TestCase):
    def test_scorer_reports_margins_and_sds(self):
        spec = importlib.util.spec_from_file_location("score163", ROOT / "eval/research/16.3/score.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            level = {"s47a": 100, "s47b": 200, "s47c": 300, "s47d": 150, "s47e": 250, "s47f": 350}
            for short, m in level.items():
                for seat in ("p1", "p2"):
                    cell = base / "ck" / f"{short}-{seat}"
                    cell.mkdir(parents=True)
                    (cell / "checkpoint.jsonl").write_text(
                        "".join(json.dumps({"hp_diff_sum": m + d}) + "\n" for d in (-10, 10, -20, 20)))
            self.assertEqual(mod.main(["score", str(base)]), 0)
            rec = json.loads((base / "repeatability.json").read_text())
        self.assertEqual(rec["sets"]["set1"]["mean"], 200.0)
        self.assertEqual(rec["sets"]["set2"]["mean"], 250.0)
        self.assertEqual(rec["sets"]["set1"]["sd"], 100.0)
        self.assertEqual(rec["pooled_attacker_sd"], 100.0)
        self.assertEqual(rec["set_mean_difference"], -50.0)
        self.assertEqual(rec["attackers"]["s47a"]["n"], 8)


if __name__ == "__main__":
    unittest.main()
