"""16.5. The scorer applies the draft rule to fabricated cells: all four items, each failing alone, and PARTIAL."""
from __future__ import annotations

import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("score165", ROOT / "eval/research/16.5/score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def sim_cell(path: Path, level, n=200):
    path.mkdir(parents=True)
    (path / "checkpoint.jsonl").write_text("".join(json.dumps({"hp_diff_sum": level + (i % 7) - 3}) + "\n" for i in range(n)))
    (path / "detector.json").write_text(json.dumps({"episodes": 10, "decisions": 1000, "hold_decisions": 20,
                                                    "counts": {"blocked": 5, "hit_free": 15, "hp_hit_in_reaction": 50}}))


def rounds(margin, self_index):
    out = []
    for k in range(3):
        hp = [0, 0]
        hp[self_index], hp[1 - self_index] = 200 + margin // 3, 200
        out.append({"round_index": k, "remaining_hps": hp, "elapsed_frames": 900})
    return out


def jar(path: Path, margin, n, self_index=0, name="checkpoint.jsonl"):
    path.mkdir(parents=True)
    (path / name).write_text("".join(json.dumps({"round_results": rounds(margin + (i % 5) * 3, self_index)}) + "\n"
                                     for i in range(n)))


class Score165(unittest.TestCase):
    def build(self, g_gain=150, g_bot=0, g_late=0.002, h2h=10, drop=None):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        for arm, level in (("S", 0), ("C", 20), ("G", g_gain)):
            for fam in score.FAM:
                for seat in ("p1", "p2"):
                    sim_cell(tmp / "sim/ck" / f"{arm}-{fam}-{seat}", level)
        for bot in score.BOTS:
            for arm, margin, late in (("S", 30, 0.001), ("G", 30 + g_bot, g_late)):
                jar(tmp / "rt/ck" / f"{arm}-{bot}", margin, 100, name=f"{bot}.jsonl")
                (tmp / "rt/reports").mkdir(exist_ok=True)
                (tmp / "rt/reports" / f"{arm}-{bot}.json").write_text(json.dumps(
                    {"latency": {"over_16_67_ms": int(late * 1000), "n": 1000, "p99_ms": 9.0}}))
            (tmp / "rt/ck" / f"G-{bot}.log").write_text(
                "BRIDGE GUARD seat0 guard 1 crn 1 {'decisions': 100, 'candidates': 100, 'chosen': 10, "
                "'gap_sum': -500, 'gap_n': 100}\n")
        jar(tmp / "h2h/ck/H2H-p1", h2h, 200)
        jar(tmp / "h2h/ck/H2H-p2", h2h, 200, self_index=1)
        if drop:
            shutil.rmtree(tmp / drop)
        return tmp

    def run_score(self, tmp):
        return score.score(tmp / "sim", tmp / "rt", tmp / "h2h")

    def test_confirmed(self):
        out = self.run_score(self.build())
        self.assertTrue(out["verdict"].startswith("G CONFIRMED"), out["verdict"])
        self.assertAlmostEqual(out["reported_sim"]["G"]["guard_share"], 0.02)
        self.assertEqual(out["items"]["2 bot retention"]["bots"]["Thunder2021"]["guard_counters"]["guard_share"], 0.1)

    def test_each_item_fails_alone(self):
        self.assertEqual(self.run_score(self.build(g_gain=60))["verdict"], "NOT CONFIRMED: 1 simulator s43")
        self.assertEqual(self.run_score(self.build(g_bot=-80))["verdict"], "NOT CONFIRMED: 2 bot retention")
        self.assertEqual(self.run_score(self.build(g_late=0.03))["verdict"], "NOT CONFIRMED: 3 late frames")
        self.assertEqual(self.run_score(self.build(h2h=-90))["verdict"], "NOT CONFIRMED: 4 head to head")

    def test_missing_cell_is_partial(self):
        self.assertTrue(self.run_score(self.build(drop="sim/ck/G-s43a-p1"))["verdict"].startswith("PARTIAL"))
        self.assertTrue(self.run_score(self.build(drop="rt/ck/G-ERHEA_PI"))["verdict"].startswith("PARTIAL"))


if __name__ == "__main__":
    unittest.main()
