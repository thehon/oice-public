"""16.2. The scorer applies the frozen rule to fabricated cells: LEAD and NO LEAD, the candidate choice, the four
stage-2 items, and a missing cell giving PARTIAL with no verdict."""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("score162", ROOT / "eval/research/16.2/score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def write_cell(path: Path, values, detector=None):
    path.mkdir(parents=True)
    (path / "checkpoint.jsonl").write_text("".join(json.dumps({"hp_diff_sum": v}) + "\n" for v in values))
    if detector is not None:
        (path / "detector.json").write_text(json.dumps(detector))


def det(blocked, hit_free, holds=0):
    return {"episodes": 10, "seat": 0, "decisions": 1000, "hold_decisions": holds,
            "counts": {"blocked": blocked, "hit_free": hit_free, "hp_hit_in_reaction": 100}}


def write_arm(ck: Path, arm, plain, search, blocked, games=100):
    for mode, level in (("plain", plain), ("search", search)):
        for fam in score.FAM:
            for seat in ("p1", "p2"):
                values = [level + (i % 5) - 2 for i in range(games)]
                write_cell(ck / f"{arm}-{mode}-{fam}-{seat}", values,
                           det(blocked, 50) if mode == "search" else None)


def jar_rows(margin, n, self_index=0, frames=1000):
    rows = []
    for _ in range(n):
        hp = [400 - margin // 3, 400] if self_index == 0 else [400, 400 - margin // 3]
        # one-seat margin m per round: self hp - opp hp
        a, b = (hp[self_index], hp[1 - self_index])
        rounds = []
        for k in range(3):
            r = [0, 0]
            r[self_index], r[1 - self_index] = 200 + margin // 3, 200
            rounds.append({"round_index": k, "remaining_hps": r, "elapsed_frames": frames})
        rows.append({"round_results": rounds})
    return rows


def write_jar(path: Path, rows, name):
    path.mkdir(parents=True)
    (path / name).write_text("".join(json.dumps(r) + "\n" for r in rows))


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def stage1(self, hold_search_gain, hold_plain_gain=0, hold_blocked=80, drop=None, scratch_gain=0):
        self.n = getattr(self, "n", 0) + 1
        ck = self.tmp / f"s1-{self.n}" / "ck"
        for arm in score.arms_from_sweep():
            ctl = score.kind_of(arm) == "ctl"
            gain = hold_search_gain if score.line_of(arm) == "warm" else scratch_gain
            pgain = hold_plain_gain if score.line_of(arm) == "warm" else 0
            level = 100 + 5 * (score.seed_of(arm) % 10)
            write_arm(ck, arm, level + (0 if ctl else pgain), level + (0 if ctl else gain), 50 if ctl else hold_blocked)
        if drop:
            shutil.rmtree(ck / drop)
        return self.tmp / f"s1-{self.n}"

    def test_lead_and_candidate(self):
        out = score.stage1(self.stage1(150))
        self.assertTrue(out["lines"]["warm"]["lead"], out["lines"]["warm"])
        self.assertFalse(out["lines"]["scratch"]["lead"])
        # highest searched pooled M among the warm H arms: the seed offset 5*(seed%10) is largest at seed 145
        self.assertEqual(out["lines"]["warm"]["candidate"], "s46j-hold-warm-d14-s145")
        self.assertTrue(out["verdict"].startswith("LEAD: warm"))

    def test_no_lead_when_gain_small_or_no_mechanism_or_plain_drops(self):
        self.assertEqual(score.stage1(self.stage1(60))["verdict"], "NO LEAD")
        self.assertEqual(score.stage1(self.stage1(150, hold_blocked=40))["verdict"], "NO LEAD")
        self.assertEqual(score.stage1(self.stage1(150, hold_plain_gain=-80))["verdict"], "NO LEAD")

    def test_candidate_must_hold_plain_within_50(self):
        # a hold arm whose plain M fell more than 50 below its control is not eligible
        base = self.stage1(150)
        ck = base / "ck"
        arm = "s46j-hold-warm-d14-s145"
        for fam in score.FAM:
            for seat in ("p1", "p2"):
                cell = ck / f"{arm}-plain-{fam}-{seat}"
                values = [v - 100 for v in score.games(cell)]
                (cell / "checkpoint.jsonl").write_text("".join(json.dumps({"hp_diff_sum": v}) + "\n" for v in values))
        out = score.stage1(base)
        self.assertEqual(out["lines"]["warm"]["candidate"], "s46i-hold-warm-d14-s144")

    def test_missing_cell_is_partial(self):
        out = score.stage1(self.stage1(150, drop="s46f-hold-warm-d14-s141-search-s43a-p1"))
        self.assertTrue(out["verdict"].startswith("PARTIAL"))

    def test_stage2_items(self):
        cand = "s46f-hold-warm-d14-s141"
        s1 = self.stage1(150)
        ship = self.tmp / "ship"
        write_arm(ship / "ck", "ship", 100, 100, 50)
        # the candidate's searched level is 100 + 5*1 + 150: well past the ship; build the jar side
        bridge = self.tmp / "bridge"
        for who, margin in (("cand", 30), ("ctl", 30), ("ship", 30)):
            for bot in score.BOTS:
                write_jar(bridge / "ck" / f"{who}-{bot}-p1", jar_rows(margin, 100), f"{bot}.jsonl")
        write_jar(bridge / "ck" / "H2H-p1", jar_rows(30, 200), "checkpoint.jsonl")
        write_jar(bridge / "ck" / "H2H-p2", jar_rows(30, 200, self_index=1), "checkpoint.jsonl")
        atk = self.tmp / "atk"
        for letter in "abc":
            for seat in ("p1", "p2"):
                write_cell(atk / "ck" / f"s48{letter}-{seat}", [200] * 200)
        out = score.stage2(cand, s1, ship, bridge, atk)
        self.assertEqual(out["verdict"].split(" (")[0], "CANDIDATE CONFIRMED", out)
        # attackers gaining 250 fails item 3 only
        for letter in "abc":
            for seat in ("p1", "p2"):
                (atk / "ck" / f"s48{letter}-{seat}" / "checkpoint.jsonl").write_text(
                    "".join(json.dumps({"hp_diff_sum": 250}) + "\n" for _ in range(200)))
        out = score.stage2(cand, s1, ship, bridge, atk)
        self.assertEqual(out["verdict"], "NOT CONFIRMED: 3 exploitability")
        # a lost bot cell is partial
        shutil.rmtree(bridge / "ck" / "ship-Thunder2021-p1")
        self.assertTrue(score.stage2(cand, s1, ship, bridge, atk)["verdict"].startswith("PARTIAL"))


if __name__ == "__main__":
    unittest.main()
