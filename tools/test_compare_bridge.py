"""Descriptive bridge comparisons. No Java match and no change to compare.py."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools.bridge_scoring import SCORING_CONTRACT
from tools.compare_bridge import METRICS, compare_paths, main


def _report(results, **overrides):
    report = {
        "schema": 1,
        "harness": "eval_bridge",
        "source": "bridge",
        "scoring_contract": dict(SCORING_CONTRACT),
        "policy": {"kind": "checkpoint", "weights": "/weights/a.bin", "decoding": "argmax", "obs_spec": 3},
        "opponent": {"jar_ai": "BlackMamba", "weights": None, "jar_sha256": "ab"},
        "setup": {
            "episodes": 4,
            "rounds": 3,
            "round_frames": 3600,
            "delay": 14,
            "action_repeat": 4,
            "char_p1": "ZEN",
            "char_p2": "ZEN",
            "search": None,
            "honest": None,
            "search_threads": None,
        },
        "run": {"seat": 0, "opponent_search": None, "input_sync": True, "seed": 1, "search": None},
        "results": copy.deepcopy(results),
    }
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(report.get(key), dict):
            report[key].update(value)
        else:
            report[key] = value
    return report


def _block(point, low, high, n, key):
    return {key: point, "low": low, "high": high, "n": n}


def _pair(directory, left_results, right_results, left_over=None, right_over=None):
    left = directory / "a.json"
    right = directory / "b.json"
    left.write_text(json.dumps(_report(left_results, **(left_over or {}))), encoding="utf-8")
    right.write_text(json.dumps(_report(right_results, **(right_over or {}))), encoding="utf-8")
    return left, right


_WIN = {
    "match_win_rate": _block(0.25, 0.04, 0.70, 4, "value"),
    "match_loss_rate": _block(0.75, 0.30, 0.95, 4, "value"),
    "match_draw_rate": _block(0.0, 0.0, 0.49, 4, "value"),
    "hp_ahead_rate": _block(0.25, 0.04, 0.70, 4, "value"),
    "match_mean_score": _block(0.25, 0.0, 0.50, 4, "mean"),
    "final_round_mean_score": _block(0.50, 0.20, 0.80, 4, "mean"),
    "hp_differential": _block(-40.0, -80.0, 0.0, 4, "mean"),
    "win_rate": _block(0.50, 0.15, 0.85, 4, "value"),
}

_DRAW = {
    "match_win_rate": _block(0.0, 0.0, 0.49, 4, "value"),
    "match_loss_rate": _block(0.0, 0.0, 0.49, 4, "value"),
    "match_draw_rate": _block(1.0, 0.51, 1.0, 4, "value"),
    "hp_ahead_rate": _block(0.0, 0.0, 0.49, 4, "value"),
    "match_mean_score": _block(0.5, 0.5, 0.5, 4, "mean"),
    "final_round_mean_score": _block(0.5, 0.5, 0.5, 4, "mean"),
    "hp_differential": _block(-10.0, -12.0, -8.0, 4, "mean"),
    "win_rate": _block(0.5, 0.15, 0.85, 4, "value"),
}

_SPLIT = {
    "match_win_rate": _block(0.5, 0.15, 0.85, 4, "value"),
    "match_loss_rate": _block(0.5, 0.15, 0.85, 4, "value"),
    "match_draw_rate": _block(0.0, 0.0, 0.49, 4, "value"),
    "hp_ahead_rate": _block(0.5, 0.15, 0.85, 4, "value"),
    "match_mean_score": _block(0.5, 0.0, 1.0, 4, "mean"),
    "final_round_mean_score": _block(0.5, 0.0, 1.0, 4, "mean"),
    "hp_differential": _block(15.0, 5.0, 25.0, 4, "mean"),
    "win_rate": _block(0.5, 0.15, 0.85, 4, "value"),
}


class CompareBridgeTest(unittest.TestCase):
    def test_valid_new_pair_prints_estimates_without_a_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right = _pair(
                Path(tmp), _WIN, _SPLIT,
                {"policy": {"weights": "/weights/ship.bin"}},
                {"setup": {"search": "3,4,16"}, "policy": {"weights": "/weights/student.bin"}},
            )
            text = compare_paths(left, right, "match_win_rate")
        self.assertIn("descriptive comparison", text)
        self.assertIn("no significance test and no shipping verdict", text)
        self.assertIn("metric: match_win_rate", text)
        self.assertIn("Wilson", text)
        self.assertIn("Draws count as non-wins", text)
        self.assertIn("value: 0.250000", text)
        self.assertIn("value: 0.500000", text)
        self.assertIn("n: 4", text)
        self.assertIn("difference of reported estimates (A minus B): -0.250000", text)
        self.assertIn("setup.search:", text)
        self.assertIn("3,4,16", text)
        self.assertNotIn("p-value", text)
        self.assertNotIn("better", text)
        self.assertNotIn("worse", text)
        self.assertNotIn("significant", text)

    def test_setup_mismatch_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right = _pair(Path(tmp), _WIN, _WIN, right_over={"setup": {"rounds": 1}})
            with self.assertRaises(ValueError) as caught:
                compare_paths(left, right, "match_win_rate")
        self.assertIn("setup mismatch", str(caught.exception))
        self.assertIn("setup.rounds", str(caught.exception))

    def test_unsupported_metric_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right = _pair(Path(tmp), _WIN, _WIN)
            with self.assertRaises(ValueError) as caught:
                compare_paths(left, right, "win_rate")
        message = str(caught.exception)
        self.assertIn("unsupported metric", message)
        for name in METRICS:
            self.assertIn(name, message)
        self.assertNotIn("value: 0.500000", message)

    def test_missing_metric_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = dict(_WIN)
            del results["match_loss_rate"]
            left, right = _pair(Path(tmp), results, _WIN)
            with self.assertRaises(ValueError) as caught:
                compare_paths(left, right, "match_loss_rate")
        self.assertIn("missing metric", str(caught.exception))

    def test_legacy_versus_new_match_metric_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = root / "new.json"
            right = root / "old.json"
            left.write_text(json.dumps(_report(_WIN)), encoding="utf-8")
            old = _report(_WIN)
            del old["scoring_contract"]
            del old["results"]["match_win_rate"]
            right.write_text(json.dumps(old), encoding="utf-8")
            with self.assertRaises(ValueError) as caught:
                compare_paths(left, right, "match_win_rate")
        message = str(caught.exception)
        self.assertIn("scoring contract", message)
        self.assertIn("legacy", message)
        self.assertNotIn("difference of reported estimates", message)

    def test_draw_heavy_mean_is_not_the_win_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right = _pair(Path(tmp), _DRAW, _SPLIT)
            mean = compare_paths(left, right, "match_mean_score")
            wins = compare_paths(left, right, "match_win_rate")
            draws = compare_paths(left, right, "match_draw_rate")
        self.assertIn("not a Wilson win rate", mean)
        self.assertIn("mean: 0.500000", mean)
        self.assertIn("difference of reported estimates (A minus B): 0.000000", mean)
        self.assertIn("value: 0.000000", wins)
        self.assertIn("value: 0.500000", wins)
        self.assertIn("value: 1.000000", draws)
        self.assertIn("value: 0.000000", draws)

    def test_hp_comparison_prints_the_stored_means(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right = _pair(Path(tmp), _DRAW, _SPLIT)
            text = compare_paths(left, right, "hp_differential")
        self.assertIn("summed HP", text)
        self.assertIn("mean interval", text)
        self.assertIn("mean: -10.000000", text)
        self.assertIn("mean: 15.000000", text)
        self.assertIn("low: -12.000000", text)
        self.assertIn("high: 25.000000", text)
        self.assertIn("n: 4", text)
        self.assertIn("difference of reported estimates (A minus B): -25.000000", text)
        self.assertNotIn("p-value", text)
        self.assertNotIn("better", text)
        self.assertNotIn("worse", text)
        self.assertNotIn("significant", text)

    def test_legacy_final_round_mode_is_explicit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left = root / "a.json"
            right = root / "b.json"
            old = {
                "harness": "eval_bridge",
                "opponent": {"jar_ai": "BlackMamba"},
                "setup": {
                    "rounds": 3, "round_frames": 3600, "delay": 14, "action_repeat": 4,
                    "char_p1": "ZEN", "char_p2": "ZEN",
                },
                "run": {"seat": 0},
                "results": {"win_rate": _block(0.0667, 0.01, 0.20, 30, "value"),
                            "hp_differential": _block(-616.0, -700.0, -500.0, 30, "mean")},
            }
            other = json.loads(json.dumps(old))
            other["results"]["win_rate"] = _block(0.3333, 0.18, 0.53, 30, "value")
            left.write_text(json.dumps(old), encoding="utf-8")
            right.write_text(json.dumps(other), encoding="utf-8")
            text = compare_paths(left, right, "legacy_final_round_score")
            with self.assertRaises(ValueError):
                compare_paths(left, right, "final_round_mean_score")
        self.assertIn("Explicit legacy mode", text)
        self.assertIn("results.win_rate", text)
        self.assertIn("value: 0.066700", text)
        self.assertIn("value: 0.333300", text)
        self.assertIn("not a round-majority match win rate", text)

    def test_cli_writes_the_comparison(self):
        with tempfile.TemporaryDirectory() as tmp:
            left, right = _pair(Path(tmp), _WIN, _SPLIT)
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                main(["--a", str(left), "--vs", str(right), "--metric", "hp_ahead_rate"])
        text = stdout.getvalue()
        self.assertIn("metric: hp_ahead_rate", text)
        self.assertIn("Wilson", text)
        self.assertIn("no shipping verdict", text)


if __name__ == "__main__":
    unittest.main()
