"""16.9. The scorer applies the frozen rule to fabricated cells: all four items, each failing alone, and PARTIAL."""
from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("score169", ROOT / "eval/research/16.9/score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def sim_cell(root: Path, name, level, n=200, fired=0):
    cell = root / "ck" / name
    cell.mkdir(parents=True)
    (cell / "checkpoint.jsonl").write_text("".join(json.dumps({"hp_diff_sum": level + (i % 9) - 4}) + "\n"
                                                   for i in range(n)))
    header = {"seat": 0}
    if name.split("-")[1] == "F":
        header["search_dfb"] = {"checked": 100, "fired": fired}
    (cell / "header.json").write_text(json.dumps(header))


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


class Score169(unittest.TestCase):
    def build(self, tmp: Path, e1_gain=150, s43_gap=0, bot_gap=0, f_late=0.002, h2h=10, drop=False):
        sim1, sim2, rt, h2 = tmp / "sim1", tmp / "sim2", tmp / "rt", tmp / "h2h"
        for arm in ("S", "F"):
            for k in (1, 2):
                sim_cell(sim1, f"E1-{arm}-p{k}", 100 + (e1_gain if arm == "F" else 0), fired=7)
            for fam in score.FAM:
                for k in (1, 2):
                    sim_cell(sim2, f"A-{arm}-{fam}-p{k}", 100 + (s43_gap if arm == "F" else 0), fired=3)
            for bot in score.BOTS:
                name = f"R-{arm}-{bot}"
                jar(rt / "ck" / name / f"{bot}.jsonl", 100 + (bot_gap if arm == "F" else 0), 100)
                (rt / "reports").mkdir(exist_ok=True)
                if not (drop and name == "R-F-ERHEA_PI"):
                    (rt / "reports" / f"{name}.json").write_text(json.dumps(
                        {"latency": {"n": 10000, "over_16_67_ms": int(10000 * (f_late if arm == "F" else 0.001)),
                                     "p99_ms": 9.0}}))
        for name, idx in (("H-F-p1", 0), ("H-F-p2", 1)):
            cell = h2 / "ck" / name
            cell.mkdir(parents=True)
            (cell / "checkpoint.jsonl").write_text("".join(
                json.dumps({"round_results": rounds(h2h + (i % 5) * 3, idx)}) + "\n" for i in range(200)))
        return sim1, sim2, rt, h2

    def run_case(self, **kw):
        with tempfile.TemporaryDirectory() as d:
            return score.score(*self.build(Path(d), **kw))

    def test_confirmed(self):
        out = self.run_case()
        self.assertEqual(out["verdict"], "F CONFIRMED (Henry decides about shipping)")
        self.assertEqual(out["items"]["1 simulator EXP1"]["dfb"], {"checked": 200, "fired": 14})

    def test_each_item_fails_alone(self):
        self.assertIn("1 simulator EXP1", self.run_case(e1_gain=60)["verdict"])
        self.assertIn("2 simulator s43", self.run_case(s43_gap=-80)["verdict"])
        self.assertIn("3 Java real time", self.run_case(bot_gap=-80)["verdict"])
        self.assertIn("3 Java real time", self.run_case(f_late=0.02)["verdict"])
        self.assertIn("4 head to head", self.run_case(h2h=-120)["verdict"])

    def test_partial(self):
        self.assertTrue(self.run_case(drop=True)["verdict"].startswith("PARTIAL"))


if __name__ == "__main__":
    unittest.main()
