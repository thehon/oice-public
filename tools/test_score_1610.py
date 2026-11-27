"""16.10b. The scorer applies the frozen rule to fabricated cells: stage 1 (LEAD, NO LEAD, a voided C arm, a short
cell, the tie-break, no candidate within -50) and stage 2 (each item failing alone, PARTIAL)."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("score1610", ROOT / "eval/research/16.10/score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)

ARMS = [f"{p}-{k}-d14-s{181 + i}" for k, group in (("C", score.CTRL), ("B", score.BLOCK)) for i, p in enumerate(group)]


def sim_cell(root: Path, name, level, n):
    cell = root / "ck" / name
    cell.mkdir(parents=True)
    (cell / "checkpoint.jsonl").write_text("".join(json.dumps({"hp_diff_sum": level + (i % 9) - 4}) + "\n"
                                                   for i in range(n)))


def arm_cells(root, arm, exp1, s43, short=False):
    for k in (1, 2):
        sim_cell(root, f"E1-{arm}-p{k}", exp1, 150 if short else 200)
        for fam in score.FAM:
            sim_cell(root, f"A-{arm}-{fam}-p{k}", s43, 100)


def rounds(margin, self_index):
    out = []
    for k in range(3):
        hp = [0, 0]
        hp[self_index], hp[1 - self_index] = 200 + margin // 3, 200
        out.append({"round_index": k, "remaining_hps": hp, "elapsed_frames": 900})
    return out


def jar(path: Path, margin, n, self_index=0):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"round_results": rounds(margin + (i % 5) * 3, self_index)}) + "\n"
                            for i in range(n)))


class Stage1(unittest.TestCase):
    def build(self, tmp, gain=150, s43_b=0, jitter=(0, 5, -5, 10, -10), voided=(), short=None, b_exp1=None):
        for i, (c, b) in enumerate(zip(ARMS[:5], ARMS[5:])):
            arm_cells(tmp, c, -300 + jitter[i], 100)
            level = -300 + gain + jitter[i] + (b_exp1[i] if b_exp1 else 0)
            arm_cells(tmp, b, level, 100 + s43_b, short=(short == b))
        arm_cells(tmp, score.SHIP, -250, 100)
        if voided:
            (tmp / "c_voided.txt").write_text("\n".join(voided) + "\n")

    def run_case(self, **kw):
        with tempfile.TemporaryDirectory() as d:
            self.build(Path(d), **kw)
            return score.stage1(d)

    def test_lead_and_the_candidate(self):
        out = self.run_case(b_exp1=(0, 30, 10, 0, 20))
        self.assertTrue(out["lead"], out)
        self.assertEqual(out["candidate"], "s49g-B-d14-s182")
        self.assertGreaterEqual(out["exp1_B-C"][1], 0)
        self.assertEqual(len(out["C_minus_ship"]), 5)

    def test_tie_goes_to_the_lower_seed(self):
        out = self.run_case(b_exp1=(0, 0, 0, 0, 0), jitter=(0, 0, 0, 0, 0))
        self.assertEqual(out["candidate"], "s49f-B-d14-s181")

    def test_no_lead_when_the_gain_is_small_or_s43_drops(self):
        self.assertTrue(self.run_case(gain=60)["verdict"].startswith("NO LEAD"))
        self.assertTrue(self.run_case(s43_b=-80)["verdict"].startswith("NO LEAD"))

    def test_lead_without_a_b_arm_within_50_of_the_ship(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            self.build(d)
            for k in (1, 2):                     # the ship scores 100 above every arm on pooled s43
                for fam in score.FAM:
                    cell = d / "ck" / f"A-{score.SHIP}-{fam}-p{k}"
                    (cell / "checkpoint.jsonl").write_text("".join(
                        json.dumps({"hp_diff_sum": 200 + (i % 9) - 4}) + "\n" for i in range(100)))
            res = score.stage1(d)
        self.assertTrue(res["lead"])
        self.assertNotIn("candidate", res)
        self.assertIn("no candidate", res["verdict"])

    def test_partial_on_a_voided_c_arm_and_on_a_short_cell(self):
        out = self.run_case(voided=("s49c-C-d14-s183",))
        self.assertTrue(out["verdict"].startswith("PARTIAL"))
        self.assertIn("s49c-C-d14-s183: voided", " ".join(out["partial"]))
        out = self.run_case(short="s49h-B-d14-s183")
        self.assertTrue(out["verdict"].startswith("PARTIAL"))


class Stage2(unittest.TestCase):
    def build(self, tmp, e1=150, s43=0, bot=0, late=0.002, h2h=10, drop=False):
        s1, sim, rt, h2 = tmp / "s1", tmp / "sim", tmp / "rt", tmp / "h2h"
        cand = "s49f-B-d14-s181"
        arm_cells(s1, cand, -250 + s43, -300 + s43)
        arm_cells(s1, score.SHIP, -250, -300)
        for k in (1, 2):
            sim_cell(sim, f"E1-{cand}-p{k}", -250 + e1, 200)
            sim_cell(sim, f"E1-{score.SHIP}-p{k}", -250, 200)
        for bot_name in ("Thunder2021", "ERHEA_PI"):
            for arm in ("K", "S"):
                name = f"R-{arm}-{bot_name}"
                jar(rt / "ck" / name / f"{bot_name}.jsonl", 100 + (bot if arm == "K" else 0), 100)
                (rt / "reports").mkdir(exist_ok=True)
                if not (drop and name == "R-K-ERHEA_PI"):
                    (rt / "reports" / f"{name}.json").write_text(json.dumps({"latency": {
                        "n": 10000, "over_16_67_ms": int(10000 * (late if arm == "K" else 0.001))}}))
        for name, idx in (("H-K-p1", 0), ("H-K-p2", 1)):
            cell = h2 / "ck" / name
            cell.mkdir(parents=True)
            (cell / "checkpoint.jsonl").write_text("".join(
                json.dumps({"round_results": rounds(h2h + (i % 5) * 3, idx)}) + "\n" for i in range(200)))
        return cand, s1, sim, rt, h2

    def run_case(self, **kw):
        with tempfile.TemporaryDirectory() as d:
            cand, s1, sim, rt, h2 = self.build(Path(d), **kw)
            return score.stage2(s1, cand, sim, rt, h2)

    def test_confirmed(self):
        self.assertIn("CONFIRMED", self.run_case()["verdict"])
        self.assertNotIn("NOT", self.run_case()["verdict"])

    def test_each_item_fails_alone(self):
        self.assertIn("1 simulator EXP1", self.run_case(e1=60)["verdict"])
        self.assertIn("2 simulator s43", self.run_case(s43=-80, e1=300)["verdict"])
        self.assertIn("3 Java real time", self.run_case(bot=-80)["verdict"])
        self.assertIn("3 Java real time", self.run_case(late=0.02)["verdict"])
        self.assertIn("4 head to head", self.run_case(h2h=-120)["verdict"])

    def test_a_missing_report_is_partial(self):
        self.assertTrue(self.run_case(drop=True)["verdict"].startswith("PARTIAL"))


if __name__ == "__main__":
    unittest.main()
