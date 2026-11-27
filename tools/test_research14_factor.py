"""Line 14.1b. Synthetic axis fixtures. No capture."""
import unittest

from tools.research14_probe import (
    ORDINARY, ProbeRefused, factor_freeze_constants, factor_report, factor_sample,
    freeze_matches, refuse_factor_collection, refuse_model_set,
)


def _row(game, split, candidates, horizon, model, action, plain, q, candidate,
         frame=10, repeat=0, plain_return=None, ms=1.0, legal=6, oracle=False):
    index = candidate.index(action)
    return {
        "source_game": game, "split": split, "frame": frame, "seat": 0, "repeat": repeat,
        "candidates": candidates, "horizon": horizon, "model": model, "oracle": oracle,
        "action": action, "plain_action": plain, "q": list(q), "candidate": list(candidate),
        "k": len(candidate), "chosen_index": index, "chosen_return": q[index],
        "plain_return": plain_return, "legal": legal, "ms": ms,
    }


class FactorFixtureTest(unittest.TestCase):
    def test_each_failure_and_one_interaction(self):
        rows = []
        # Candidate omission only at horizon 16. At 64 the extra action is worse,
        # so the two axes interact and neither one is the whole story.
        for game in ("g1", "g2"):
            rows.append(_row(game, "calibration", "top3", 16, "self", 0, 0,
                             [1.0, 0.0, 0.0], [0, 1, 2]))
            rows.append(_row(game, "calibration", "all", 16, "self", 5, 0,
                             [1.0, 0.0, 0.0, 4.0], [0, 1, 2, 5], legal=6))
            rows.append(_row(game, "calibration", "top3", 64, "self", 0, 0,
                             [3.0, 1.0, 0.0], [0, 1, 2]))
            rows.append(_row(game, "calibration", "all", 64, "self", 0, 0,
                             [3.0, 1.0, 0.0, 0.5], [0, 1, 2, 5], legal=6))
            # Horizon reversal on the top-3 set: 16 picks 1, 64 picks 0, and 1
            # is worse on the long returns.
            rows.append(_row(game, "calibration", "top3", 16, "self", 1, 1,
                             [0.0, 2.0, 0.0], [0, 1, 2], frame=20))
            rows.append(_row(game, "calibration", "top3", 64, "self", 0, 1,
                             [5.0, 1.0, 0.0], [0, 1, 2], frame=20))
            # Model disagreement. Reserved: the set override is harmful.
            # Calibration: the set override is not.
            rows.append(_row(game, "reserved", "top3", 16, "self", 0, 0,
                             [2.0, 0.0], [0, 1], frame=30, plain_return=2.0))
            rows.append(_row(game, "reserved", "top3", 16, "set", 1, 0,
                             [2.0, 0.2], [0, 1], frame=30, plain_return=2.0))
            rows.append(_row(game, "calibration", "top3", 16, "self", 0, 0,
                             [1.0, 0.0], [0, 1], frame=30, plain_return=1.0))
            rows.append(_row(game, "calibration", "top3", 16, "set", 1, 0,
                             [1.0, 3.0], [0, 1], frame=30, plain_return=1.0))
            # Oracle would flip the reserved override count. It stays out.
            rows.append(_row(game, "reserved", "top3", 16, "oracle", 9, 0,
                             [0.0], [9], frame=30, oracle=True))
        report = factor_report(rows)
        self.assertIsNone(report["verdict"])
        self.assertFalse(report["thresholds_frozen"])
        self.assertEqual(report["collection"], "refused")
        self.assertEqual(report["oracle_excluded"], 2)
        reserved = report["splits"]["reserved"]
        calibration = report["splits"]["calibration"]
        self.assertTrue(all(not cell["oracle"] for cell in reserved["cells"]))
        short = next(item for item in calibration["candidate"]
                     if item["horizon"] == 16 and item["model"] == "self")
        long = next(item for item in calibration["candidate"]
                    if item["horizon"] == 64 and item["model"] == "self")
        # Two states per game (frames 10 and 20). Frame 10 misses, frame 20's
        # all-legal best is action 0, which top3 already holds, so the miss
        # rate is 1/2 at H16 only if frame 20 is paired. Frame 20 has no all
        # row, so H16's only pair is frame 10: every one misses.
        self.assertEqual(short["missed"]["hits"], 2)
        self.assertEqual(short["missed"]["n"], 2)
        self.assertGreater(short["regret"]["mean"], 0)
        self.assertEqual(long["missed"]["hits"], 0)
        both = next(cell for cell in calibration["cells"]
                    if cell["candidates"] == "all" and cell["horizon"] == 64)
        self.assertEqual(both["axes_changed"], ["candidates", "horizon"])
        reversal = next(item for item in calibration["continuation"]
                        if item["candidates"] == "top3" and item["horizon"] == 64)
        self.assertEqual(reversal["reversal"]["hits"], 2)
        self.assertEqual(reversal["short_worse"]["hits"], 2)
        harm = next(item for item in reserved["model_disagreement"]
                    if item["candidates"] == "top3")
        self.assertEqual(harm["disagree"]["hits"], 2)
        self.assertEqual(harm["harm_given_disagree"]["mean"], 1.0)
        calm = next(item for item in calibration["model_disagreement"]
                    if item["candidates"] == "top3")
        self.assertEqual(calm["harm_given_disagree"]["mean"], 0.0)
        self.assertTrue(report["latency"])
        self.assertTrue(all("override" not in row for row in report["latency"]))
        within = next(cell for cell in calibration["cells"]
                      if cell["candidates"] == "top3" and cell["horizon"] == 16
                      and cell["model"] == "self")
        self.assertEqual(within["omission"]["mean"], 0.0)

    def test_reserved_model_set_is_refused(self):
        with self.assertRaises(ProbeRefused):
            refuse_model_set([{
                "id": "s39b2",
                "weights": "eval/bridge_checkpoints/s39b2-gen2-d14-s75/0000000299892736.bin",
                "split": "reserved",
                "lineage": {"run_id": "s39b2-gen2-d14-s75", "parent_run": None,
                            "training_target": None},
            }])
        with self.assertRaises(ProbeRefused):
            refuse_model_set([
                {"id": "s32", "split": "train", "weights": "a.bin",
                 "lineage": {"run_id": "s32", "parent_run": "shared", "training_target": None}},
                {"id": "held", "split": "reserved", "weights": "b.bin",
                 "lineage": {"run_id": "held", "parent_run": "shared", "training_target": None}},
            ])
        kept = refuse_model_set([{
            "id": "s42a", "split": "train", "weights": "c.bin",
            "lineage": {"run_id": "s42a", "parent_run": None, "training_target": None},
        }])
        self.assertEqual(kept[0]["id"], "s42a")

    def test_collection_is_refused(self):
        with self.assertRaises(ProbeRefused):
            refuse_factor_collection()


def _judge(game, split, tag, frame, seed, q, candidate=(0, 1, 2)):
    return {
        "source_game": game, "split": split, "tag": tag, "frame": frame, "seat": 0,
        "judge": True, "judge_seed": seed, "candidate": list(candidate), "q": list(q),
        "repeat": seed,
    }


class FrozenVerdictTest(unittest.TestCase):
    def _pair(self, game, split, tag, frame, action, plain, candidate=(0, 1)):
        """Two judge seeds one unit apart, so the margin stays small."""
        return [
            _judge(game, split, tag, frame, 14108,
                   [value + 0.1 for value in self._level(action, plain)], candidate),
            _judge(game, split, tag, frame, 14109,
                   [value - 0.1 for value in self._level(action, plain)], candidate),
        ]

    @staticmethod
    def _level(action, plain):
        # plain sits well above the search choice. A third action is worse.
        values = [0.0, 0.0, 0.0]
        values[plain] = 5.0
        values[action] = 0.0
        return values

    def _defaults(self, action, plain, tag, frame=10):
        rows = []
        for split in ("calibration", "reserved"):
            for game in ("g1", "g2"):
                rows.append(_row(game, split, "top3", 16, "self", action, plain,
                                 [0.0, 0.0], [0, 1], frame=frame))
                rows[-1]["tag"] = tag
                rows.extend(self._pair(game, split, tag, frame, action, plain))
        return rows

    def test_harmful_override_opens_and_a_submargin_gap_does_not(self):
        from tools.research14_probe import factor_freeze_constants as freeze
        report = factor_report(self._defaults(1, 0, ORDINARY), freeze())
        self.assertTrue(report["thresholds_frozen"])
        self.assertEqual(report["verdict"]["14.2"], "open")
        self.assertLess(report["margin"], 1.0)
        # The same lead, but the two judge seeds disagree by 4, so m is 8
        # and a one-point lead is not harm. Without m every override would count.
        rows = []
        for split in ("calibration", "reserved"):
            for game in ("g1", "g2"):
                rows.append(_row(game, split, "top3", 16, "self", 1, 0,
                                 [0.0, 0.0], [0, 1], frame=10))
                rows[-1]["tag"] = ORDINARY
                rows.append(_judge(game, split, ORDINARY, 10, 14108, [7.0, 6.0]))
                rows.append(_judge(game, split, ORDINARY, 10, 14109, [3.0, 2.0]))
        quiet = factor_report(rows, freeze())
        pooled = quiet["splits"]["calibration"]["frozen"]["pooled"]
        self.assertEqual(pooled["harmful_override"]["mean"], 0.0)
        self.assertEqual(pooled["harmful_override_unmargined"]["mean"], 1.0)
        self.assertGreaterEqual(pooled["harmful_override_unmargined"]["mean"], 0.25)
        self.assertEqual(quiet["verdict"]["14.2"], "inconclusive")

    def test_horizon_reversal_and_shared_neutral_and_model_gap(self):
        from tools.research14_probe import factor_freeze_constants as freeze
        rows = []
        for split in ("calibration", "reserved"):
            for game in ("g1", "g2"):
                # H16 picks 1, H64 picks 0, and 0 is better by more than m.
                for horizon, action in ((16, 1), (64, 0)):
                    rows.append(_row(game, split, "top3", horizon, "self", action, action,
                                     [0.0, 0.0], [0, 1], frame=4))
                    rows[-1]["tag"] = "neutral_close" if horizon == 16 else ORDINARY
                rows.extend(self._pair(game, split, "neutral_close", 4, 1, 1, (0, 1, 2)))
                # The judge values: action 0 leads action 1. Rebuild the pair explicitly.
                rows[-2]["q"] = [5.1, 0.1, 0.0]
                rows[-1]["q"] = [4.9, -0.1, 0.0]
                # Neutral state: plain and search both lose to action 2.
                rows.append(_row(game, split, "top3", 16, "self", 1, 0,
                                 [0.0, 0.0], [0, 1], frame=8))
                rows[-1]["tag"] = "neutral_close"
                rows.append(_judge(game, split, "neutral_close", 8, 14108, [0.1, 0.1, 5.1], (0, 1, 2)))
                rows.append(_judge(game, split, "neutral_close", 8, 14109, [-0.1, -0.1, 4.9], (0, 1, 2)))
                # Ordinary state: the plain action is the judge's best.
                rows.append(_row(game, split, "top3", 16, "self", 0, 0,
                                 [0.0], [0], frame=12))
                rows[-1]["tag"] = ORDINARY
                rows.append(_judge(game, split, ORDINARY, 12, 14108, [5.1, 0.1], (0, 1)))
                rows.append(_judge(game, split, ORDINARY, 12, 14109, [4.9, -0.1], (0, 1)))
                # Set disagrees and its choice is worse than plain.
                rows.append(_row(game, split, "top3", 16, "self", 0, 0,
                                 [0.0], [0], frame=30))
                rows[-1]["tag"] = ORDINARY
                rows.append(_row(game, split, "top3", 16, "set", 1, 0,
                                 [0.0, 0.0], [0, 1], frame=30))
                rows[-1]["tag"] = ORDINARY
                rows.append(_judge(game, split, ORDINARY, 30, 14108, [5.1, 0.1], (0, 1)))
                rows.append(_judge(game, split, ORDINARY, 30, 14109, [4.9, -0.1], (0, 1)))
                # Agreement: the set takes the plain action, which is not harm.
                rows.append(_row(game, split, "top3", 16, "self", 0, 0,
                                 [0.0], [0], frame=31))
                rows[-1]["tag"] = ORDINARY
                rows.append(_row(game, split, "top3", 16, "set", 0, 0,
                                 [0.0], [0], frame=31))
                rows[-1]["tag"] = ORDINARY
                rows.append(_judge(game, split, ORDINARY, 31, 14108, [5.1, 0.1], (0, 1)))
                rows.append(_judge(game, split, ORDINARY, 31, 14109, [4.9, -0.1], (0, 1)))
        report = factor_report(rows, freeze())
        self.assertEqual(report["verdict"]["14.4"], "open")
        self.assertEqual(report["verdict"]["14.3"], "open")
        self.assertTrue(report["verdict"]["model_disagreement_predicts_harm"])
        pooled = report["splits"]["reserved"]["frozen"]["pooled"]
        self.assertGreater(pooled["horizon_reversal"]["mean"], 0)
        self.assertGreater(pooled["horizon_reversal_worse"]["mean"], 0)
        self.assertIn("neutral", report["splits"]["reserved"]["frozen"])
        self.assertIn("ordinary", report["splits"]["reserved"]["frozen"])

    def test_freeze_file_matches_and_a_change_is_refused(self):
        import json
        from pathlib import Path
        freeze = json.loads(Path("eval/research/14.1b/freeze.json").read_text(encoding="utf-8"))
        self.assertTrue(freeze_matches(freeze))
        self.assertEqual(freeze["states"], 480)
        self.assertEqual(len(freeze["cells"]), 12)
        changed = json.loads(json.dumps(freeze))
        changed["thresholds"]["harmful_override"]["rate"] = 0.9
        self.assertFalse(freeze_matches(changed))
        score = {"sample": []}
        with self.assertRaises(ProbeRefused):
            factor_sample(score)

    def test_s41c_sample_count_is_the_freeze(self):
        import json
        from pathlib import Path
        path = Path("eval/research/14.1/score/score.json")
        if not path.is_file():
            self.skipTest("14.1 score is not in this tree")
        sample = factor_sample(json.loads(path.read_text(encoding="utf-8")))
        self.assertEqual(len(sample), 480)
        self.assertTrue(all(row["checkpoint"] == "s41c" for row in sample))


if __name__ == "__main__":
    unittest.main()
