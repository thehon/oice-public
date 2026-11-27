"""Task 10.2d. Pure probe statistics tests; synthetic rows only."""
import json
import math
import unittest

from tools.teacher_probe_stats import (
    analyze, analyze_row, cluster_bootstrap, index_rows, mean, welch_se)


def _record(candidates, q, chosen, *, n=4, prior=None, bonus=None,
            informative=None):
    if prior is None:
        prior = [1.0 / len(candidates)] * len(candidates)
    if bonus is None:
        bonus = [0.0] * len(candidates)
    returns = [[float(value)] * n for value in q]
    return {
        "candidates": list(candidates), "q": list(q), "prior": list(prior),
        "bonus": list(bonus), "returns": returns,
        "core": {"chosen_action": chosen, "chosen_index": candidates.index(chosen),
                 "n": n, "informative": any(value != 0.0 for value in bonus)},
    }


def _line(game, frame, seat, arm, record, *, split="validation", tag="natural",
          behaviour="ship", opponent="bot", producer="env_eval", matched=True,
          cpu=1.0, elapsed=2.0):
    return {
        "game_id": game, "frame_id": f"0:{frame}", "seat": seat,
        "arm": arm, "record": record, "matched": matched,
        "split": split, "tag": tag, "behavior": behaviour,
        "opponent_kind": opponent, "producer": producer,
        "cpu_s": cpu, "elapsed_s": elapsed, "unavailable": None,
    }


def _full_row(game="g1", frame=0, seat=0, *, ref_q=(10, 5, 0, 0), exact_q=(10, 5, 0),
              exact_choice=0, repeat_winners=(0, 0, 0, 0), split="validation",
              exact_returns=None, ref_returns=None, ref_prior=None,
              exact_candidates=(0, 1, 2), exact_bonus=None, exact_prior=None):
    lines = []
    ref = _record([0, 1, 2, 3], ref_q, min(range(4), key=lambda i: (-ref_q[i], i)),
                  prior=ref_prior)
    if ref_returns is not None:
        ref["returns"] = [list(values) for values in ref_returns]
    lines.append(_line(game, frame, seat, "n32-reference", ref, split=split))
    exact = _record(list(exact_candidates), exact_q, exact_choice,
                    prior=exact_prior, bonus=exact_bonus)
    if exact_returns is not None:
        exact["returns"] = [list(values) for values in exact_returns]
    lines.append(_line(game, frame, seat, "exact", exact, split=split))
    union = _record([0, 1, 2, 3], ref_q, exact_choice)
    lines.append(_line(game, frame, seat, "union", union, split=split))
    for index, winner in enumerate(repeat_winners, 1):
        repeat = _record([0, 1], [10, 0], winner)
        lines.append(_line(game, frame, seat, f"repeat{index}", repeat, split=split))
    return lines


class BootstrapTest(unittest.TestCase):
    def test_constant_cluster_sample(self):
        interval = cluster_bootstrap({"g1": [1.0, 1.0], "g2": [1.0]}, replicates=100)
        self.assertEqual(interval["low"], 1.0)
        self.assertEqual(interval["high"], 1.0)
        self.assertEqual(interval["n"], 3)

    def test_whole_game_clusters_and_determinism(self):
        groups = {f"g{i}": [float(i)] * (i + 1) for i in range(6)}
        first = cluster_bootstrap(groups, seed=7, replicates=200)
        second = cluster_bootstrap(groups, seed=7, replicates=200)
        self.assertEqual(first, second)
        self.assertEqual(first["n"], sum(len(value) for value in groups.values()))
        other = cluster_bootstrap(groups, seed=8, replicates=200)
        self.assertNotEqual(first, other)


class RowAnalysisTest(unittest.TestCase):
    def test_equal_q_is_uninformative(self):
        lines = _full_row(ref_q=(3, 3, 3, 3), exact_q=(3, 3, 3), repeat_winners=(0, 0, 0, 0))
        rows = index_rows(lines)
        analysis = analyze_row(next(iter(rows.values())))
        self.assertTrue(analysis["uninformative"])
        self.assertFalse(analysis["stable"])

    def test_omitted_action_and_regret(self):
        lines = _full_row(ref_q=(10, 5, 0, 0), exact_q=(5, 0, 0), exact_choice=1,
                          exact_candidates=(1, 2, 3))
        analysis = analyze_row(next(iter(index_rows(lines).values())))
        exact = analysis["arms"]["exact"]
        self.assertEqual(exact["regret"], 5.0)
        self.assertEqual(exact["omitted_advantage"], 5.0)
        self.assertFalse(exact["agreement"])
        self.assertEqual(exact["unscored"], False)

    def test_choice_outside_reference_is_unscored(self):
        lines = _full_row(ref_q=(10, 5, 0, 0), exact_q=(10, 5, 0), exact_choice=2)
        lines = [line for line in lines if line["arm"] != "exact"]
        lines.append(_line("g1", 0, 0, "exact", _record([0, 1, 4], [10, 5, 1], 4)))
        analysis = analyze_row(next(iter(index_rows(lines).values())))
        self.assertTrue(analysis["arms"]["exact"]["unscored"])
        self.assertIsNone(analysis["arms"]["exact"]["regret"])

    def test_stable_rule_boundary_and_ties(self):
        lines = _full_row(ref_q=(10, 0, 0, 0), exact_q=(10, 0, 0), exact_choice=0,
                          repeat_winners=(0, 0, 0, 1),
                          ref_prior=(0.1, 0.6, 0.1, 0.2),
                          ref_returns=([10, 10, 10, 10], [0, 0, 0, 0], [0] * 4, [0] * 4))
        analysis = analyze_row(next(iter(index_rows(lines).values())))
        self.assertTrue(analysis["stable"])
        self.assertEqual(analysis["stable_winner"], 0)
        # Tied repeat winner sets count if they contain the action.
        lines = _full_row(ref_q=(10, 0, 0, 0), exact_q=(10, 0, 0), exact_choice=0,
                          repeat_winners=(0, 0, 0, 0), ref_prior=(0.1, 0.6, 0.1, 0.2),
                          ref_returns=([10] * 4, [0] * 4, [0] * 4, [0] * 4))
        for line in lines:
            if line["arm"].startswith("repeat"):
                line["record"]["q"] = [10, 10]
                line["record"]["candidates"] = [0, 1]
        analysis = analyze_row(next(iter(index_rows(lines).values())))
        self.assertTrue(analysis["stable"])
        # Under 5 HP is not stable.
        lines = _full_row(ref_q=(4, 0, 0, 0), exact_q=(4, 0, 0), exact_choice=0,
                          repeat_winners=(0, 0, 0, 0), ref_prior=(0.1, 0.6, 0.1, 0.2),
                          ref_returns=([4] * 4, [0] * 4, [0] * 4, [0] * 4))
        analysis = analyze_row(next(iter(index_rows(lines).values())))
        self.assertFalse(analysis["stable"])

    def test_target_probability_and_conditional_bonus(self):
        lines = _full_row()
        for line in lines:
            if line["arm"] == "exact":
                line["record"]["prior"] = [0.5, 0.3, 0.2]
                line["record"]["bonus"] = [0.0, 0.1, 0.0]
        analysis = analyze_row(next(iter(index_rows(lines).values())))
        exact = analysis["arms"]["exact"]
        mass = 0.5 / (0.5 + 0.3 * math.exp(0.1) + 0.2)
        self.assertAlmostEqual(exact["target_probability"], mass)
        self.assertAlmostEqual(exact["conditional_bonus"], 0.1)


class SummaryTest(unittest.TestCase):
    def test_validation_never_joins_discovery(self):
        lines = _full_row("vg", 0, 0, split="validation",
                          ref_prior=(0.1, 0.6, 0.1, 0.2))
        lines += _full_row("dg", 0, 0, split="discovery",
                           ref_prior=(0.1, 0.6, 0.1, 0.2))
        summary = analyze(lines)
        splits = {stratum["split"] for stratum in summary["strata"]}
        self.assertEqual(splits, {"validation", "discovery"})
        self.assertEqual(summary["branches"]["underlearning"]["stable_rows"], 1)
        self.assertEqual(summary["branches"]["underlearning"]["stable_games"], 1)

    def test_empty_zero_regret_screen(self):
        lines = _full_row(ref_q=(10, 5, 0, 0), exact_q=(10, 5, 0), exact_choice=0)
        lines = [line for line in lines if line["arm"] != "union"]
        lines.append(_line("g1", 0, 0, "union", _record([0, 1, 2], [10, 5, 0], 0)))
        summary = analyze(lines)
        # Reviewer R2: zero-regret rows count (n = 1); with no exact regret
        # in total the reduction is undefined, not a pass.
        self.assertIsNone(summary["branches"]["coverage"]["union"]["reduction"])
        self.assertEqual(summary["branches"]["coverage"]["union"]["n"], 1)
        self.assertFalse(summary["branches"]["coverage"]["union"]["ge_20pct"])

    def test_cpu_summary_and_determinism(self):
        lines = _full_row()
        for index, line in enumerate(lines):
            line["cpu_s"] = 0.5 + index
            line["elapsed_s"] = 1.0 + index
        first = analyze(lines, seed=11, replicates=50)
        second = analyze(list(reversed(lines)), seed=11, replicates=50)
        self.assertEqual(first, second)
        self.assertIn("exact", first["cpu"])
        self.assertGreater(first["cpu"]["exact"]["cpu_s_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()


class ReviewerR2Test(unittest.TestCase):
    """Reviewer R2 fixes: unbiased reduction, reference-scored omitted
    advantage, full-softmax target mass, positive_share."""

    def test_reduction_keeps_rows_where_exact_is_already_right(self):
        # Row 1: exact wrong (regret 10), union right. Row 2: exact right,
        # union wrong (regret 10). Net reduction is 0, not +100%.
        lines = _full_row("g1", 0, ref_q=(10, 0, 0, 0), exact_q=(0, 10, 0), exact_choice=1)
        lines += _full_row("g2", 1, ref_q=(10, 0, 0, 0), exact_q=(10, 0, 0), exact_choice=0)
        for line in lines:
            if line["arm"] == "union":
                line["record"]["core"]["chosen_action"] = 0 if line["game_id"] == "g1" else 1
        result = analyze(lines, replicates=50)
        coverage = result["branches"]["coverage"]["union"]
        self.assertAlmostEqual(coverage["reduction"], 0.0)
        self.assertFalse(coverage["ge_20pct"])

    def test_omitted_advantage_uses_reference_q(self):
        lines = _full_row(ref_q=(10, 2, 0, 0), exact_q=(9, 0, 0), exact_choice=1,
                          exact_candidates=(1, 2, 3))
        exact = analyze_row(next(iter(index_rows(lines).values())))["arms"]["exact"]
        self.assertEqual(exact["omitted_advantage"], 8.0)

    def test_target_mass_counts_outside_candidates(self):
        lines = _full_row()
        for line in lines:
            if line["arm"] == "exact":
                line["record"]["prior"] = [0.4, 0.2, 0.1]
                line["record"]["bonus"] = [0.0, 0.0, 0.0]
        exact = analyze_row(next(iter(index_rows(lines).values())))["arms"]["exact"]
        self.assertAlmostEqual(exact["target_probability"], 0.4)

    def test_positive_share_reported(self):
        lines = _full_row(ref_q=(10, 0, 0, 0), exact_q=(10, 0, 0), exact_choice=0,
                          ref_prior=(0.1, 0.6, 0.1, 0.2),
                          ref_returns=([10] * 4, [0] * 4, [0] * 4, [0] * 4))
        under = analyze(lines, replicates=20)["branches"]["underlearning"]
        self.assertEqual(under["winner_rows"], 1)
        self.assertEqual(under["positive_share"], 1.0)
