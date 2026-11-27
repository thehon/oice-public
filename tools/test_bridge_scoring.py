"""Offline tests for pure round scoring. No engine and no Java."""
import unittest

from tools.bridge_scoring import aggregate_match_counts, score_rounds


def _round(index, p1_hp, p2_hp, frames):
    return {
        "round_index": index,
        "remaining_hps": [p1_hp, p2_hp],
        "elapsed_frames": frames,
    }


class ScoreRoundsTest(unittest.TestCase):
    def test_win_win_loss(self):
        scored = score_rounds(
            [
                _round(0, 130, 100, 100),
                _round(1, 50, 40, 110),
                _round(2, 20, 100, 90),
            ],
            self_index=0,
            expected_rounds=3,
        )
        self.assertEqual(
            scored,
            {
                "hp_diff_sum": -40,
                "hp_diff_final": -80,
                "episode_length": 300,
                "round_wins": 2,
                "round_losses": 1,
                "round_draws": 0,
                "match_outcome": "win",
                "match_score": 1.0,
                "final_round_score": 0.0,
            },
        )

    def test_loss_loss_win(self):
        scored = score_rounds(
            [
                _round(0, 100, 130, 100),
                _round(1, 40, 50, 110),
                _round(2, 100, 20, 90),
            ],
            self_index=0,
            expected_rounds=3,
        )
        self.assertEqual(scored["round_wins"], 1)
        self.assertEqual(scored["round_losses"], 2)
        self.assertEqual(scored["round_draws"], 0)
        self.assertEqual(scored["match_outcome"], "loss")
        self.assertEqual(scored["match_score"], 0.0)
        self.assertEqual(scored["final_round_score"], 1.0)
        self.assertEqual(scored["hp_diff_sum"], 40)
        self.assertEqual(scored["hp_diff_final"], 80)
        self.assertEqual(scored["episode_length"], 300)

    def test_all_draws(self):
        scored = score_rounds(
            [
                _round(0, 100, 100, 10),
                _round(1, 0, 0, 20),
                _round(2, -4, -4, 30),
            ],
            self_index=0,
            expected_rounds=3,
        )
        self.assertEqual(scored["round_wins"], 0)
        self.assertEqual(scored["round_losses"], 0)
        self.assertEqual(scored["round_draws"], 3)
        self.assertEqual(scored["match_outcome"], "draw")
        self.assertEqual(scored["match_score"], 0.5)
        self.assertEqual(scored["final_round_score"], 0.5)
        self.assertEqual(scored["hp_diff_sum"], 0)
        self.assertEqual(scored["hp_diff_final"], 0)
        self.assertEqual(scored["episode_length"], 60)

    def test_equal_round_wins_and_losses(self):
        scored = score_rounds(
            [
                _round(0, 200, 100, 5),
                _round(1, 10, 50, 6),
                _round(2, 7, 7, 7),
            ],
            self_index=0,
            expected_rounds=3,
        )
        self.assertEqual(scored["round_wins"], 1)
        self.assertEqual(scored["round_losses"], 1)
        self.assertEqual(scored["round_draws"], 1)
        self.assertEqual(scored["hp_diff_sum"], 60)
        self.assertEqual(scored["hp_diff_final"], 0)
        self.assertEqual(scored["match_outcome"], "draw")
        self.assertEqual(scored["match_score"], 0.5)
        self.assertEqual(scored["final_round_score"], 0.5)
        self.assertEqual(scored["episode_length"], 18)

    def test_swapped_seats(self):
        rounds = (
            _round(0, 130, 100, 100),
            _round(1, 50, 40, 110),
            _round(2, 20, 100, 90),
        )
        seat0 = score_rounds(rounds, self_index=0, expected_rounds=3)
        seat1 = score_rounds(rounds, self_index=1, expected_rounds=3)
        self.assertEqual(seat0["match_outcome"], "win")
        self.assertEqual(seat1["match_outcome"], "loss")
        self.assertEqual(seat1["hp_diff_sum"], -seat0["hp_diff_sum"])
        self.assertEqual(seat1["hp_diff_final"], -seat0["hp_diff_final"])
        self.assertEqual(seat1["round_wins"], seat0["round_losses"])
        self.assertEqual(seat1["round_losses"], seat0["round_wins"])
        self.assertEqual(seat1["round_draws"], seat0["round_draws"])
        self.assertEqual(seat1["match_score"], 0.0)
        self.assertEqual(seat1["final_round_score"], 1.0)
        self.assertEqual(seat1["episode_length"], seat0["episode_length"])
        drawn = [_round(0, 3, 3, 4), _round(1, -2, -2, 5)]
        self.assertEqual(
            score_rounds(drawn, self_index=0, expected_rounds=2)["match_outcome"],
            "draw",
        )
        self.assertEqual(
            score_rounds(drawn, self_index=1, expected_rounds=2)["match_outcome"],
            "draw",
        )

    def test_negative_hp(self):
        won = score_rounds(
            [_round(0, -12, -30, 8)],
            self_index=0,
            expected_rounds=1,
        )
        self.assertEqual(won["hp_diff_final"], 18)
        self.assertEqual(won["match_outcome"], "win")
        lost = score_rounds(
            [_round(0, -20, 5, 9)],
            self_index=0,
            expected_rounds=1,
        )
        self.assertEqual(lost["hp_diff_sum"], -25)
        self.assertEqual(lost["hp_diff_final"], -25)
        self.assertEqual(lost["match_outcome"], "loss")
        self.assertEqual(lost["final_round_score"], 0.0)

    def test_one_round_match(self):
        won = score_rounds(
            [_round(0, 15, 4, 42)],
            self_index=0,
            expected_rounds=1,
        )
        self.assertEqual(won["hp_diff_sum"], won["hp_diff_final"])
        self.assertEqual(won["hp_diff_sum"], 11)
        self.assertEqual(won["episode_length"], 42)
        self.assertEqual(won["round_wins"], 1)
        self.assertEqual(won["round_losses"], 0)
        self.assertEqual(won["round_draws"], 0)
        self.assertEqual(won["match_outcome"], "win")
        self.assertEqual(won["match_score"], won["final_round_score"])
        self.assertEqual(won["match_score"], 1.0)
        lost = score_rounds(
            [_round(0, 1, 9, 0)],
            self_index=0,
            expected_rounds=1,
        )
        self.assertEqual(lost["match_outcome"], "loss")
        self.assertEqual(lost["match_score"], 0.0)
        self.assertEqual(lost["final_round_score"], 0.0)
        self.assertEqual(lost["episode_length"], 0)

    def test_recorded_margins_are_a_match_win_with_sum_minus_43(self):
        # Seat-0 margins +225, -317, +49. Two round wins, one round loss.
        rounds = [
            _round(0, 225, 0, 1000),
            _round(1, -317, 0, 1100),
            _round(2, 49, 0, 1200),
        ]
        scored = score_rounds(rounds, self_index=0, expected_rounds=3)
        self.assertEqual(scored["hp_diff_sum"], -43)
        self.assertEqual(scored["hp_diff_final"], 49)
        self.assertEqual(scored["round_wins"], 2)
        self.assertEqual(scored["round_losses"], 1)
        self.assertEqual(scored["round_draws"], 0)
        self.assertEqual(scored["match_outcome"], "win")
        self.assertEqual(scored["match_score"], 1.0)
        self.assertEqual(scored["final_round_score"], 1.0)
        self.assertEqual(scored["episode_length"], 3300)
        mirrored = score_rounds(rounds, self_index=1, expected_rounds=3)
        self.assertEqual(mirrored["hp_diff_sum"], 43)
        self.assertEqual(mirrored["match_outcome"], "loss")
        self.assertEqual(mirrored["final_round_score"], 0.0)

    def test_legacy_perf_is_ignored(self):
        record = _round(0, 10, 0, 3)
        record["perf"] = 0.0
        scored = score_rounds([record], self_index=0, expected_rounds=1)
        self.assertEqual(scored["match_outcome"], "win")
        self.assertEqual(scored["match_score"], 1.0)
        self.assertNotIn("perf", scored)

    def test_empty_partial_and_malformed(self):
        valid = [
            _round(0, 1, 0, 1),
            _round(1, 0, 1, 1),
            _round(2, 1, 1, 1),
        ]
        rejects = {
            "empty": ([], {"self_index": 0, "expected_rounds": 3}),
            "partial": (valid[:2], {"self_index": 0, "expected_rounds": 3}),
            "extra round": (valid, {"self_index": 0, "expected_rounds": 2}),
            "zero expected": ([], {"self_index": 0, "expected_rounds": 0}),
            "bad seat": (valid[:1], {"self_index": 2, "expected_rounds": 1}),
            "negative seat": (valid[:1], {"self_index": -1, "expected_rounds": 1}),
            "bool seat": (valid[:1], {"self_index": True, "expected_rounds": 1}),
            "missing field": (
                [{"round_index": 0, "remaining_hps": [1, 0]}],
                {"self_index": 0, "expected_rounds": 1},
            ),
            "negative frames": (
                [_round(0, 1, 0, -1)],
                {"self_index": 0, "expected_rounds": 1},
            ),
            "float hp": (
                [_round(0, 1.0, 0, 1)],
                {"self_index": 0, "expected_rounds": 1},
            ),
            "short hp": (
                [{"round_index": 0, "remaining_hps": [1], "elapsed_frames": 1}],
                {"self_index": 0, "expected_rounds": 1},
            ),
            "out of order": (
                [_round(1, 1, 0, 1), _round(0, 0, 1, 1)],
                {"self_index": 0, "expected_rounds": 2},
            ),
            "duplicate": (
                [_round(0, 1, 0, 1), _round(0, 0, 1, 1)],
                {"self_index": 0, "expected_rounds": 2},
            ),
            "gap": (
                [_round(0, 1, 0, 1), _round(2, 0, 1, 1)],
                {"self_index": 0, "expected_rounds": 2},
            ),
            "not a record": ([None], {"self_index": 0, "expected_rounds": 1}),
            "not a sequence": (None, {"self_index": 0, "expected_rounds": 1}),
        }
        for name, (rounds, kwargs) in rejects.items():
            with self.subTest(name):
                with self.assertRaises(ValueError):
                    score_rounds(rounds, **kwargs)
        with self.subTest("positional keywords refused"):
            with self.assertRaises(TypeError):
                score_rounds(valid, 0, 3)


def _counted(margins, self_index=0):
    records = []
    for index, margin in enumerate(margins):
        hps = [margin, 0] if self_index == 0 else [0, margin]
        records.append({
            "round_index": index,
            "remaining_hps": hps,
            "elapsed_frames": 10,
        })
    scored = score_rounds(records, self_index=self_index, expected_rounds=len(margins))
    scored["round_results"] = records
    scored["self_index"] = self_index
    scored["perf"] = scored["final_round_score"]
    return scored


class AggregateMatchCountsTest(unittest.TestCase):
    def test_all_draws_differ_from_half_wins_and_half_losses(self):
        draws = aggregate_match_counts(
            [_counted((0, 0, 0)), _counted((0, 0, 0))], expected_rounds=3)
        split = aggregate_match_counts(
            [_counted((10,)), _counted((-10,))], expected_rounds=1)
        self.assertEqual(draws["match_wins"], 0)
        self.assertEqual(draws["match_losses"], 0)
        self.assertEqual(draws["match_draws"], 2)
        self.assertEqual(draws["hp_ahead"], 0)
        self.assertEqual(draws["match_scores"], [0.5, 0.5])
        self.assertEqual(split["n"], 2)
        self.assertEqual(split["match_wins"], 1)
        self.assertEqual(split["match_losses"], 1)
        self.assertEqual(split["match_draws"], 0)
        self.assertEqual(split["hp_ahead"], 1)
        self.assertEqual(split["match_scores"], [1.0, 0.0])
        self.assertEqual(sum(draws["match_scores"]) / 2, sum(split["match_scores"]) / 2)

    def test_legacy_and_incomplete_rows_are_rejected(self):
        legacy = {"perf": 1.0, "hp_diff_sum": 10.0}
        with self.assertRaises(ValueError):
            aggregate_match_counts([legacy], expected_rounds=1)
        partial = {"match_outcome": "win"}
        with self.assertRaises(ValueError):
            aggregate_match_counts([partial, _counted((10,))], expected_rounds=1)
        disagree = _counted((10, 10, -1))
        disagree["match_outcome"] = "loss"
        with self.assertRaises(ValueError):
            aggregate_match_counts([disagree], expected_rounds=3)


if __name__ == "__main__":
    unittest.main()
