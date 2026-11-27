"""Task 15.3a.5. Fitting the legal baselines and scoring the decision probe (tools/threat_score.py)."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from tools import threat_probe as tp
from tools import threat_score as ts
from tools.research14_manifest import ManifestRefused

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "eval/research/15.3a/manifest.example.json"
CONTACT = ROOT / "eval/research/15.3a/fixtures/contact_seat0"
ENGINE = ROOT / "engine/build/libfice.so"
SHIP = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
needs_engine = unittest.skipUnless(ENGINE.is_file() and SHIP.is_file(), "needs libfice and the ship checkpoint")

STRATA = list(ts.FIXTURE_STRATA)
CANDS = list(ts.FIXTURE_CANDIDATES)


def run(rows=None, **kwargs):
    rows = ts.synthetic_table(**kwargs) if rows is None else rows
    return ts.run(rows, ts.FIXTURE_FAMILIES, STRATA, ts.FIXTURE_SCORING, ts.FIXTURE_THRESHOLDS, CANDS), rows


def example():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


class ScoringSectionTests(unittest.TestCase):
    def test_the_example_manifests_scoring_section_and_the_fixtures_are_accepted(self):
        macros = [c["macro"] for c in example()["candidates"]]
        ts.check_scoring(example()["scoring"], macros)
        ts.check_scoring(ts.FIXTURE_SCORING, macros)

    def test_unknown_missing_and_inconsistent_fields_are_refused(self):
        macros = [c["macro"] for c in example()["candidates"]]
        cases = {
            "unknown feature": lambda s: s["features"]["base"].append("future_hp"),
            "label as a feature": lambda s: s["features"]["history"].append("judge_gain"),
            "missing key": lambda s: s.pop("estimator"),
            "extra key": lambda s: s.update(tuned=1),
            "rule action not a candidate": lambda s: s["spacing_rule"].update(action=9),
            "rule bounds": lambda s: s["spacing_rule"].update(distance_lo=200.0),
            "estimator": lambda s: s["estimator"].update(kind="forest"),
            "margins unsorted": lambda s: s["calibration"].update(margins=[10, 0]),
            "too few resamples": lambda s: s["bootstrap"].update(resamples=10),
            "no shuffles": lambda s: s["controls"].update(shuffles=0),
            "bad fraction": lambda s: s["evidence"].update(max_refused_fraction=2),
        }
        for name, edit in cases.items():
            scoring = copy.deepcopy(example()["scoring"])
            edit(scoring)
            with self.subTest(name), self.assertRaises(ManifestRefused):
                ts.check_scoring(scoring, macros)

    def test_the_manifest_validator_requires_the_section(self):
        document = example()
        del document["scoring"]
        with self.assertRaises(ManifestRefused):
            tp.validate(document)


class TableChecks(unittest.TestCase):
    def check(self, rows):
        ts.check_table(rows, ts.FIXTURE_FAMILIES, STRATA)

    def test_a_valid_table_passes_and_split_leakage_is_refused(self):
        rows = ts.synthetic_table()
        self.check(rows)
        leak = copy.deepcopy(rows)
        leak[0]["split"] = "evaluation"
        two_families = copy.deepcopy(rows)
        two_families[0]["game_id"] = rows[-1]["game_id"]
        for name, bad in (("split", leak), ("game in two families", two_families)):
            with self.subTest(name), self.assertRaises(ManifestRefused):
                self.check(bad)

    def test_reserved_and_blackmamba_families_and_malformed_rows_are_refused(self):
        rows = ts.synthetic_table()
        reserved = copy.deepcopy(ts.FIXTURE_FAMILIES)
        reserved["exp1"]["line14_reserved"] = True
        with self.assertRaises(ManifestRefused):
            ts.check_table(rows, reserved, STRATA)
        blackmamba = dict(ts.FIXTURE_FAMILIES, BlackMamba={"split": "evaluation", "role": "pressure",
                                                           "line14_reserved": False})
        with self.assertRaises(ManifestRefused):
            ts.check_table(rows, blackmamba, STRATA)
        cases = {
            "duplicate": rows + [copy.deepcopy(rows[0])],
            "unknown stratum": [dict(rows[0], stratum="late")] + rows[1:],
            "extra key": [dict(rows[0], label=1)] + rows[1:],
            "executed has a gain": [dict(rows[0], sel_gain=dict(rows[0]["sel_gain"], **{"15": 0.0}))] + rows[1:],
            "gain/tested mismatch": [dict(rows[0], judge_gain={})] + rows[1:],
            "missing feature": [dict(rows[0], features={"distance": 1.0})] + rows[1:],
        }
        for name, bad in cases.items():
            with self.subTest(name), self.assertRaises(ManifestRefused):
                self.check(bad)


class FitAndScoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result, cls.rows = run()
        cls.report = cls.result["report"]

    def cell(self, family, rule):
        return self.report["families"][family]["rules"][rule]

    def test_a_known_legal_history_gain_is_found_and_reported_per_family(self):
        self.assertEqual(self.report["verdict"], "SIGNAL")
        for family in ("s43a", "contrast"):
            gain = self.cell(family, "history")["realized_gain"]
            self.assertGreater(gain["lo"], ts.FIXTURE_THRESHOLDS["min_gain_hp"])
            self.assertLess(self.cell(family, "ship")["realized_gain"]["hi"] + 1e-9, 1e-6)
        self.assertEqual(self.report["earliest_usable_stratum"]["history"]["stratum"], "early_spacing")
        for family in self.report["families"].values():
            self.assertEqual(sum(family["strata"].values()), family["decisions"])
            self.assertAlmostEqual(sum(family["candidate_coverage"].values()), 1.0)

    def test_the_best_tested_action_bounds_every_rule(self):
        for family in self.report["families"].values():
            bound = family["best_tested_gain"]["point"]
            for rule, cell in family["rules"].items():
                self.assertLessEqual(cell["realized_gain"]["point"], bound + 1e-6, rule)

    def test_the_shuffled_and_constant_controls_are_well_below_the_history_predictor(self):
        for family in ("s43a", "contrast"):
            history = self.cell(family, "history")["realized_gain"]
            self.assertLess(self.cell(family, "shuffled")["realized_gain"]["hi"], history["lo"])
            self.assertEqual(self.cell(family, "constant")["realized_gain"]["point"], 0.0)
        self.assertEqual(len(self.result["fitted"]["models"]["shuffled"]), ts.FIXTURE_SCORING["controls"]["shuffles"])
        for stratum in ("approach", "contact"):
            self.assertFalse(self.report["earliest_usable_stratum"]["history"]["by_stratum"][stratum]["usable"])

    def test_a_false_switch_on_the_contrasting_style_blocks_a_usable_signal(self):
        # v8 learns the pressure family's wake-up preference for the special, which the contrasting style punishes.
        info = self.report["earliest_usable_stratum"]["v8"]
        self.assertIsNone(info["stratum"])
        wake = info["by_stratum"]["wakeup"]
        self.assertGreater(wake["gain"]["lo"], ts.FIXTURE_THRESHOLDS["min_gain_hp"])
        self.assertGreater(wake["false_switch"]["point"], ts.FIXTURE_THRESHOLDS["false_switch_tolerance"])
        self.assertFalse(wake["usable"])
        self.assertGreater(self.cell("contrast", "v8")["false_switch"]["point"], 0.05)

    def test_the_continuation_fidelity_is_reported_by_family_and_stratum(self):
        for fam in self.report["families"].values():
            self.assertEqual(fam["fidelity"]["decisions"], fam["decisions"])
            self.assertIsNotNone(fam["fidelity"]["mean_difference"]["lo"])
            self.assertEqual(set(fam["fidelity_by_stratum"]), set(STRATA))

    def test_repeat_runs_are_identical(self):
        again, _ = run()
        self.assertEqual(json.dumps(again, sort_keys=True), json.dumps(self.result, sort_keys=True))

    def test_calibration_picks_the_smallest_margin_within_tolerance(self):
        for name in ("v8", "history", "constant"):
            cal = self.report["calibration"][name]
            rates = cal["rates"]
            if cal["calibrated"]:
                self.assertLessEqual(rates[str(cal["margin"])], ts.FIXTURE_THRESHOLDS["false_switch_tolerance"])
                for margin in ts.FIXTURE_SCORING["calibration"]["margins"]:
                    if margin < cal["margin"]:
                        self.assertGreater(rates[str(margin)], ts.FIXTURE_THRESHOLDS["false_switch_tolerance"])
        self.assertGreater(self.report["calibration"]["v8"]["margin"], 0)  # v8 cannot see the poke signal


class SeparationTests(unittest.TestCase):
    """The fit uses selection gains on the fitting split, the margin uses selection gains on the calibration split,
    and judge gains only score."""

    def test_changing_judge_values_changes_the_scores_and_nothing_fitted_or_selected(self):
        base, rows = run()
        changed = copy.deepcopy(rows)
        for row in changed:
            row["judge_gain"] = {k: -v - 7.0 for k, v in row["judge_gain"].items()}
        other, _ = run(changed)
        self.assertEqual(other["fitted"], base["fitted"])
        self.assertEqual(other["selections"], base["selections"])
        self.assertEqual(other["report"]["calibration"], base["report"]["calibration"])
        self.assertNotEqual(other["report"]["families"], base["report"]["families"])
        self.assertLess(other["report"]["families"]["s43a"]["rules"]["history"]["realized_gain"]["point"],
                        base["report"]["families"]["s43a"]["rules"]["history"]["realized_gain"]["point"])

    def test_evaluation_and_calibration_labels_do_not_change_the_fit_and_fitting_labels_do(self):
        base, rows = run()
        moved = copy.deepcopy(rows)
        for row in moved:
            if row["split"] != "fitting":
                row["sel_gain"] = {k: v + 50.0 for k, v in row["sel_gain"].items()}
        self.assertEqual(run(moved)[0]["fitted"], base["fitted"])
        refit = copy.deepcopy(rows)
        for row in refit:
            if row["split"] == "fitting":
                row["sel_gain"] = {k: v + 50.0 for k, v in row["sel_gain"].items()}
        self.assertNotEqual(run(refit)[0]["fitted"], base["fitted"])

    def test_action_selection_reads_no_gain_field(self):
        class Forbidden(dict):
            def _no(self, *a, **k):
                raise AssertionError("a gain field was read while selecting actions")
            __getitem__ = get = items = values = keys = __iter__ = __contains__ = _no

        base, rows = run()
        evaluation = copy.deepcopy([r for r in rows if r["split"] == "evaluation"])
        for row in evaluation:
            row["sel_gain"], row["judge_gain"] = Forbidden(), Forbidden()
        picks = ts.select_actions(evaluation, base["fitted"], base["report"]["calibration"], ts.FIXTURE_SCORING, CANDS)
        self.assertEqual(len(picks["history"]), len(evaluation))

    def test_a_predictor_with_a_masked_action_never_picks_it(self):
        base, rows = run()
        evaluation = copy.deepcopy([r for r in rows if r["split"] == "evaluation"])
        for row in evaluation:
            row["mask"] = "".join("0" if i in (14, 34) else "1" for i in range(46))
        picks = ts.select_actions(evaluation, base["fitted"], base["report"]["calibration"], ts.FIXTURE_SCORING, CANDS)
        for rule in ("spacing", "v8", "history", "constant"):
            self.assertFalse({14, 34} & set(picks[rule]), rule)


class IncompleteEvidenceTests(unittest.TestCase):
    def test_a_missing_required_stratum_is_not_evaluable_never_a_positive(self):
        result, _ = run(drop_stratum="early_spacing")
        report = result["report"]
        self.assertEqual(report["verdict"], "NOT_EVALUABLE")
        self.assertTrue(any("early_spacing" in reason for reason in report["incomplete"]))
        self.assertIn("Not evaluable", ts.render(report))

    def test_too_few_decisions_a_missing_split_and_no_contrast_family_are_not_evaluable(self):
        small, _ = run(games_per_family=2, per_game=4)
        self.assertEqual(small["report"]["verdict"], "NOT_EVALUABLE")
        rows = ts.synthetic_table()
        no_cal = [r for r in rows if r["split"] != "calibration"]
        result = ts.run(no_cal, ts.FIXTURE_FAMILIES, STRATA, ts.FIXTURE_SCORING, ts.FIXTURE_THRESHOLDS, CANDS)
        self.assertEqual(result["report"]["verdict"], "NOT_EVALUABLE")
        self.assertIn("no calibration decisions", result["report"]["incomplete"])
        no_contrast = [r for r in rows if r["family"] != "contrast"]
        result = ts.run(no_contrast, ts.FIXTURE_FAMILIES, STRATA, ts.FIXTURE_SCORING, ts.FIXTURE_THRESHOLDS, CANDS)
        self.assertEqual(result["report"]["verdict"], "NOT_EVALUABLE")  # the family is declared and has no decisions
        self.assertIn("family contrast has 0 decisions, fewer than 20", result["report"]["incomplete"])
        undeclared = {k: v for k, v in ts.FIXTURE_FAMILIES.items() if k != "contrast"}
        result = ts.run(no_contrast, undeclared, STRATA, ts.FIXTURE_SCORING, ts.FIXTURE_THRESHOLDS, CANDS)
        self.assertEqual(result["report"]["verdict"], "NOT_EVALUABLE")
        self.assertIn("no contrasting evaluation family", result["report"]["incomplete"])

    def test_too_many_refusals_make_the_run_not_evaluable(self):
        rows = ts.synthetic_table()
        result = ts.run(rows, ts.FIXTURE_FAMILIES, STRATA, ts.FIXTURE_SCORING, ts.FIXTURE_THRESHOLDS, CANDS,
                        refused_fraction=0.5)
        self.assertEqual(result["report"]["verdict"], "NOT_EVALUABLE")

    def test_a_stratum_missing_for_one_role_is_not_assessable(self):
        rows = [r for r in ts.synthetic_table() if not (r["family"] == "contrast" and r["stratum"] == "contact")]
        result = ts.run(rows, ts.FIXTURE_FAMILIES, STRATA, ts.FIXTURE_SCORING, ts.FIXTURE_THRESHOLDS, CANDS)
        self.assertEqual(result["report"]["verdict"], "NOT_EVALUABLE")
        self.assertFalse(result["report"]["earliest_usable_stratum"]["history"]["by_stratum"]["contact"]["assessable"])

    def test_no_signal_when_the_predictors_have_nothing_to_find(self):
        rows = ts.synthetic_table()
        for row in rows:  # every alternative loses everywhere: the ship's choice is already the best tested
            row["sel_gain"] = {k: -20.0 for k in row["sel_gain"]}
            row["judge_gain"] = {k: -20.0 for k in row["judge_gain"]}
            row["best_action"] = row["executed_action"]
        result, _ = run(rows)
        self.assertEqual(result["report"]["verdict"], "NO_SIGNAL")


class UsableStratumTests(unittest.TestCase):
    """Reviewer amendments to 15.3a.5: a stratum is usable only if the gain lower bound, the false-switch UPPER
    bound, the paired lead over the shuffled control and the paired lead over the spacing rule all hold."""

    STRATA1 = ["approach"]

    def build(self, *, shuffled_ties=False, spacing_ties=False, false_decisions=0):
        rows, picks = [], {"history": [], "shuffled": [[], [], []], "spacing": []}
        for family in ("s43a", "contrast"):
            for g in range(6):
                for d in range(8):
                    bad = family == "contrast" and g == 0 and d < false_decisions
                    rows.append({"game_id": f"{family}-{g}", "family": family, "split": "evaluation",
                                 "stratum": "approach", "executed_action": 15, "tested": [15, 14],
                                 "judge_gain": {"14": -10.0 if bad else 30.0}})
                    picks["history"].append(14)
                    for lst in picks["shuffled"]:
                        lst.append(14 if shuffled_ties else 15)
                    picks["spacing"].append(14 if spacing_ties else 15)
        return rows, picks

    def usable(self, **kwargs):
        rows, picks = self.build(**kwargs)
        out = ts.earliest_usable(rows, picks, ts.FIXTURE_FAMILIES, self.STRATA1, ts.FIXTURE_THRESHOLDS,
                                 ts.FIXTURE_SCORING, "history")
        return out["by_stratum"]["approach"], out

    def test_a_predictor_that_clears_all_four_is_usable(self):
        cell, out = self.usable()
        self.assertEqual(cell["passes"], {"gain_lower_bound": True, "false_switch_upper_bound": True,
                                          "beats_shuffled": True, "beats_spacing": True})
        self.assertTrue(cell["usable"])
        self.assertEqual(out["stratum"], "approach")

    def test_clearing_the_gain_bound_but_tying_the_shuffled_control_is_not_usable(self):
        cell, out = self.usable(shuffled_ties=True)
        self.assertTrue(cell["passes"]["gain_lower_bound"])
        self.assertTrue(cell["passes"]["false_switch_upper_bound"])
        self.assertFalse(cell["passes"]["beats_shuffled"])
        self.assertEqual((cell["minus_shuffled"]["point"], cell["minus_shuffled"]["lo"]), (0.0, 0.0))
        self.assertFalse(cell["usable"])
        self.assertIsNone(out["stratum"])

    def test_clearing_the_gain_bound_but_tying_the_spacing_rule_is_not_usable(self):
        cell, _ = self.usable(spacing_ties=True)
        self.assertTrue(cell["passes"]["gain_lower_bound"] and cell["passes"]["beats_shuffled"])
        self.assertFalse(cell["passes"]["beats_spacing"])
        self.assertFalse(cell["usable"])

    def test_a_false_switch_point_estimate_in_tolerance_with_an_upper_bound_outside_is_not_usable(self):
        cell, _ = self.usable(false_decisions=2)  # 2 of 48 contrast decisions: 0.042 <= 0.05
        tolerance = ts.FIXTURE_THRESHOLDS["false_switch_tolerance"]
        self.assertLessEqual(cell["false_switch"]["point"], tolerance)
        self.assertGreater(cell["false_switch"]["hi"], tolerance)
        self.assertTrue(cell["passes"]["gain_lower_bound"])
        self.assertFalse(cell["passes"]["false_switch_upper_bound"])
        self.assertFalse(cell["usable"])

    def test_the_pairing_is_by_decision_not_by_pooled_means(self):
        # Same pooled means, opposite per-decision structure: the paired difference keeps the games' agreement.
        rows, picks = self.build()
        # Half the decisions switch to the good action under history, the other half under the control.
        for i in range(len(rows)):
            picks["history"][i] = 14 if i % 2 == 0 else 15
            for lst in picks["shuffled"]:
                lst[i] = 15 if i % 2 == 0 else 14
        out = ts.earliest_usable(rows, picks, ts.FIXTURE_FAMILIES, self.STRATA1, ts.FIXTURE_THRESHOLDS,
                                 ts.FIXTURE_SCORING, "history")["by_stratum"]["approach"]
        self.assertAlmostEqual(out["gain"]["point"], 15.0, places=6)
        self.assertAlmostEqual(out["minus_shuffled"]["point"], 0.0, places=6)
        self.assertFalse(out["usable"])

    def test_the_report_shows_all_four_for_every_stratum(self):
        result, _ = run()
        for rule in ("v8", "history"):
            for cell in result["report"]["earliest_usable_stratum"][rule]["by_stratum"].values():
                self.assertEqual(set(cell["passes"]), {"gain_lower_bound", "false_switch_upper_bound",
                                                       "beats_shuffled", "beats_spacing"})
                for key in ("gain", "false_switch", "minus_shuffled", "minus_spacing"):
                    self.assertIn("lo", cell[key])
        text = ts.render(result["report"])
        self.assertIn("vs shuffled", text)
        self.assertIn("| early_spacing |", text)

    def test_only_the_legal_predictors_can_produce_a_signal(self):
        result, _ = run()
        self.assertEqual(set(result["report"]["earliest_usable_stratum"]), set(ts.LEGAL_PREDICTORS))


class StatisticsTests(unittest.TestCase):
    def test_the_bootstrap_resamples_whole_games_not_decisions(self):
        groups = [{"g1": [1.0, 1.0], "g2": [3.0, 3.0, 3.0]}]
        cell = ts.bootstrap(groups, len, ts.FIXTURE_SCORING, "x")
        self.assertEqual(cell["point"], 5)
        self.assertGreaterEqual(cell["lo"], 4)
        self.assertLessEqual(cell["hi"], 6)
        self.assertLess(cell["lo"], cell["hi"])  # resampling decisions would keep 5 every time
        self.assertEqual(cell["games"], 2)

    def test_the_bootstrap_is_deterministic_and_labelled(self):
        groups = [{"a": [1.0, 2.0], "b": [5.0], "c": [9.0, 9.0]}]
        one = ts.bootstrap(groups, ts._mean, ts.FIXTURE_SCORING, "x")
        self.assertEqual(one, ts.bootstrap(groups, ts._mean, ts.FIXTURE_SCORING, "x"))
        self.assertNotEqual(one, ts.bootstrap(groups, ts._mean, ts.FIXTURE_SCORING, "y"))

    def test_fidelity_is_exact_when_the_branch_equals_the_realised_net(self):
        rows = ts.synthetic_table()
        for i, row in enumerate(rows):
            row["realized_net"] = row["branch_net"] = 10.0 + (i % 7)
        cell = ts.fidelity_cell([r for r in rows if r["family"] == "s43a"], ts.FIXTURE_SCORING, "t")
        self.assertEqual(cell["mean_difference"]["point"], 0.0)
        self.assertAlmostEqual(cell["correlation"]["point"], 1.0)
        rows[0]["realized_net"] = None  # an undefined realised interval is left out, not zeroed
        cell = ts.fidelity_cell([r for r in rows if r["family"] == rows[0]["family"]], ts.FIXTURE_SCORING, "t")
        self.assertEqual(cell["decisions"], sum(1 for r in rows if r["family"] == rows[0]["family"]) - 1)

    def test_ridge_recovers_a_linear_relation_and_the_constant_model_is_the_mean(self):
        rows = [{"a": float(i), "b": float(i % 3)} for i in range(30)]
        y = [2.0 * r["a"] + 1.0 for r in rows]
        model = ts.fit_ridge(rows, y, ["a", "b"], 1e-6)
        for r, t in zip(rows, y):
            self.assertAlmostEqual(ts.predict(model, r), t, places=2)
        flat = ts.fit_ridge(rows, y, [], 1.0)
        self.assertAlmostEqual(ts.predict(flat, rows[0]), sum(y) / len(y))
        self.assertIsNone(ts.fit_ridge(rows[:2], y[:2], ["a"], 1.0))


class DriverTests(unittest.TestCase):
    def test_the_fixture_driver_writes_every_deliverable_into_a_fresh_directory_and_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            one, two = Path(tmp) / "one", Path(tmp) / "two"
            ts.fixture_run(one)
            ts.fixture_run(two)
            names = {"report.json", "report.md", "fitted_models.json", "selections.jsonl", "decision_table.jsonl"}
            self.assertEqual({p.name for p in one.iterdir()}, names)
            for name in names:
                self.assertEqual((one / name).read_bytes(), (two / name).read_bytes(), name)
            with self.assertRaises(ManifestRefused):
                ts.fixture_run(one)
            report = json.loads((one / "report.json").read_text())
            self.assertEqual(report["verdict"], "SIGNAL")
            self.assertIn("## Family contrast", (one / "report.md").read_text())

    def test_the_cli_refuses_a_fabricated_manifest_and_runs_the_fixture(self):
        with tempfile.TemporaryDirectory() as tmp:
            table = Path(tmp) / "table.jsonl"
            table.write_text("".join(json.dumps(r) + "\n" for r in ts.synthetic_table()))
            self.assertEqual(ts.main(["score", str(EXAMPLE), str(table), "--out", str(Path(tmp) / "o")]), 1)
            self.assertEqual(ts.main(["fixture", "--out", str(Path(tmp) / "f")]), 0)


@needs_engine
class RealCaptureTableTests(unittest.TestCase):
    def test_a_real_capture_gives_table_rows_the_scorer_accepts(self):
        seeds = {"selection": [9101, 9102], "judge": [9201, 9202]}
        built = tp.build_table(CONTACT, family="exp1", split="fitting", candidates=[14, 15, 3, 34, 41], seeds=seeds,
                               keep=lambda r: r["legal_input"]["decision_tick"] in (116, 184))
        self.assertEqual((built["eligible"], built["refused"], len(built["rows"])), (2, 0, 2))
        ts.check_table(built["rows"], {"exp1": ts.FIXTURE_FAMILIES["exp1"]}, STRATA)
        first = built["rows"][0]
        self.assertEqual(set(first), set(ts.ROW_KEYS))
        self.assertEqual(set(first["features"]), set(ts.ALL_FEATURES))
        self.assertIn(first["executed_action"], first["tested"])
        self.assertEqual(set(first["sel_gain"]), {str(a) for a in first["tested"] if a != first["executed_action"]})
        self.assertGreater(first["sel_gain"]["14"], 0)  # tick 116: STAND_B beats the executed CROUCH_A
        self.assertIsNotNone(first["realized_net"])
        self.assertEqual(first["branch_net"], first["realized_net"])  # 45 HP both ways at this decision


if __name__ == "__main__":
    unittest.main()
