"""Line 14.0b. Rank agreement, units, the four-checkpoint limit, variance labels.

Historical files are rescored. No game is launched.
"""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools.research14_transfer import (
    AUDIT_ORDER, MATCHED_BOTS, MATCHED_LEARNED, MATCHED_ORDER, MATCHED_VARIANCE,
    MEANINGFUL_HP_EFFECT, METRICS, PUBLISHED_AUDIT, ROOT, TransferRefused,
    _score_cell, build_phase1, build_phase2, checkpoint_context_sd, choose_seed_count,
    compare_to_audit, context_checkpoint_sd, diagnose, dry_run, half_width, render_report,
    independent_difference, kendall_tau_b, matched_play_status, matched_plan,
    matched_rank_report, outside_bot_difference, paired_effect_sd, score_recorded_games,
    score_to, select_promotion_metric, sensitivity_table, summarize_margins,
    validate_phase, verify_published_audit,
)
from tools.local_data import needs_local_data


def _audit_values():
    return {name: PUBLISHED_AUDIT[name]["M"] for name in AUDIT_ORDER}


class RankingTest(unittest.TestCase):
    def test_reversed_ranking(self):
        values = {name: -PUBLISHED_AUDIT[name]["M"] for name in AUDIT_ORDER}
        report = compare_to_audit(values)
        self.assertEqual(report["tau"]["status"], "tau_b")
        self.assertEqual(report["tau"]["discordant"], 6)
        self.assertEqual(report["tau"]["concordant"], 0)
        self.assertAlmostEqual(report["tau"]["tau_b"], -1.0)
        self.assertFalse(report["validates_transfer"])
        self.assertFalse(report["tau"]["validates_transfer"])
        self.assertEqual(
            [pair["development"] for pair in report["pairs"]],
            ["reverses"] * 6,
        )

    def test_exact_tie(self):
        values = _audit_values()
        values["s42a"] = values["old_ship"]
        report = compare_to_audit(values)
        self.assertGreaterEqual(report["tau"]["ties_x"], 1)
        self.assertEqual(report["tau"]["tie_rule"], "exact_equality")
        tied = [
            pair for pair in report["pairs"]
            if pair["better_on_audit"] == "old_ship" and pair["worse_on_audit"] == "s42a"
        ]
        self.assertEqual(tied[0]["development"], "tie")
        self.assertFalse(report["validates_transfer"])

    def test_interval_tie_is_separate_from_the_point_estimate(self):
        values = _audit_values()
        differences = {}
        for pair in compare_to_audit(values)["pairs"]:
            better, worse = pair["better_on_audit"], pair["worse_on_audit"]
            differences[(better, worse)] = {
                "mean": values[better] - values[worse],
                "low": -1.0, "high": 1.0,
                "interval": "normal_z_1.96", "unit": "HP",
            }
        report = compare_to_audit(values, differences)
        self.assertEqual(report["tau"]["tau_b"], 1.0)
        self.assertEqual(report["tau_b_interval_ties"]["tie_rule"], "difference_interval_contains_0")
        self.assertEqual(report["tau_b_interval_ties"]["ties_on_development"], 6)
        self.assertEqual(report["tau_b_interval_ties"]["status"], "undefined_all_tied")
        self.assertFalse(report["tau_b_interval_ties"]["validates_transfer"])

    def test_four_checkpoints_do_not_validate_transfer(self):
        report = compare_to_audit(_audit_values())
        self.assertEqual(report["tau"]["checkpoint_count"], 4)
        self.assertEqual(report["tau"]["concordant"], 6)
        self.assertEqual(report["tau"]["tau_b"], 1.0)
        self.assertFalse(report["validates_transfer"])
        self.assertIn("cannot validate", report["tau"]["reason"])

    def test_incomplete_ranking_has_no_tau(self):
        values = _audit_values()
        values["s42a"] = None
        report = compare_to_audit(values)
        self.assertIsNone(report["tau"]["tau_b"])
        self.assertEqual(report["tau"]["status"], "undefined_incomplete")
        self.assertEqual(report["checkpoint_count"], 3)
        self.assertFalse(report["validates_transfer"])
        absent = [
            pair for pair in report["pairs"]
            if "s42a" in (pair["better_on_audit"], pair["worse_on_audit"])
        ]
        self.assertTrue(all(pair["development"] == "absent" for pair in absent))

    def test_kendall_tie_counts(self):
        scored = kendall_tau_b([1, 1, 0], [3, 2, 1])
        self.assertEqual(scored["ties_x"], 1)
        self.assertEqual(scored["concordant"], 2)
        self.assertFalse(scored["validates_transfer"])


class UncertaintyTest(unittest.TestCase):
    def test_units_are_refused_when_mixed(self):
        hp = {"mean": 10.0, "se": 1.0, "unit": "HP", "interval": "normal_z_1.96"}
        rate = {"mean": 0.4, "se": 0.1, "unit": "match_win_rate", "interval": "wilson"}
        with self.assertRaises(TransferRefused) as caught:
            independent_difference(hp, rate)
        self.assertIn("units", str(caught.exception))

    def test_n_below_two_has_an_undefined_interval(self):
        summary = summarize_margins([12], wins=1, losses=0, draws=0)
        self.assertEqual(summary["M"]["interval"], "undefined")
        self.assertIsNone(summary["M"]["low"])
        self.assertEqual(summary["M"]["unit"], "HP")
        self.assertEqual(summary["match_win_rate"]["unit"], "match_win_rate")
        self.assertEqual(summary["match_win_rate"]["procedure"], "wilson")

    def test_a_drawn_match_is_not_a_win(self):
        summary = summarize_margins([5, 0], wins=1, losses=0, draws=1)
        self.assertEqual(summary["match_win_rate"]["mean"], 0.5)
        self.assertEqual(summary["match_draws"], 1)

    def test_half_width_matches_the_reference(self):
        low = half_width(18, 3)
        high = half_width(20, 3)
        self.assertAlmostEqual(low, 44.7148, places=3)
        self.assertAlmostEqual(high, 49.6831, places=3)
        self.assertLess(high, 60)
        self.assertGreater(low, 44)
        row = next(
            item for item in sensitivity_table()
            if item["paired_effect_sd_hp"] == 20 and item["n_seeds"] == 3
        )
        self.assertFalse(row["power_guarantee"])
        self.assertFalse(row["measured_sd"])
        self.assertEqual(row["unit"], "HP")
        self.assertEqual(row["procedure"], "student_t_two_sided_95")

    def test_seed_count_stays_exploratory_without_a_measured_sd(self):
        decision = choose_seed_count(paired_sd_known=False)
        self.assertEqual(decision["choice"], "exploratory")
        self.assertIsNone(decision["n_seeds"])
        self.assertEqual(decision["meaningful_hp_effect"], MEANINGFUL_HP_EFFECT)
        self.assertFalse(decision["reviewer_signed"])
        self.assertFalse(decision["launch_allowed"])
        self.assertFalse(decision["post_result_seed_topup"])
        with self.assertRaises(TransferRefused):
            choose_seed_count(paired_sd_known=True)

    def test_metric_selection_is_refused(self):
        with self.assertRaises(TransferRefused):
            select_promotion_metric([{"id": "M", "tau_b": 1.0}])


class VarianceLabelTest(unittest.TestCase):
    def test_context_samples_are_not_a_paired_effect(self):
        rows = [
            {"design": "context_continuation", "paired": False, "two_seat_mean": 1000.0},
            {"design": "context_continuation", "paired": False, "two_seat_mean": 980.0},
            {"design": "context_continuation", "paired": False, "two_seat_mean": 960.0},
            {"design": "context_continuation", "paired": False, "two_seat_mean": 990.0},
        ]
        report = checkpoint_context_sd(rows)
        self.assertEqual(report["label"], "context_continuation")
        self.assertIsNone(report["paired_effect_sd"])
        self.assertEqual(report["unit"], "HP")
        with self.assertRaises(TransferRefused):
            paired_effect_sd(rows)

    def test_paired_rows_are_labelled_separately(self):
        rows = [
            {"design": "paired_candidate_control", "paired": True, "difference": 10.0, "unit": "HP"},
            {"design": "paired_candidate_control", "paired": True, "difference": 30.0, "unit": "HP"},
        ]
        report = paired_effect_sd(rows)
        self.assertEqual(report["label"], "paired_candidate_control")
        self.assertAlmostEqual(report["paired_effect_sd"], 14.1421356, places=5)
        with self.assertRaises(TransferRefused):
            checkpoint_context_sd(rows)

    def test_outside_bots_stay_inside_one_block(self):
        left = {
            "family_kind": "outside_bot", "family": "ERHEA_PI", "block": "12.7-seed5-bots",
            "host_session": "12.7-seed5", "seat": 0,
            "summary": {"mean": 50.0, "se": 5.0, "unit": "HP", "interval": "normal_z_1.96"},
        }
        right = dict(left)
        right["block"] = "12.11-seed11-bots"
        right["host_session"] = "12.11-box-59012168"
        with self.assertRaises(TransferRefused) as caught:
            outside_bot_difference(left, right)
        self.assertIn("host/session", str(caught.exception))
        same = dict(left)
        same["summary"] = {"mean": 40.0, "se": 5.0, "unit": "HP", "interval": "normal_z_1.96"}
        difference = outside_bot_difference(left, same)
        self.assertEqual(difference["unit"], "HP")
        self.assertAlmostEqual(difference["mean"], 10.0)


def _round(own, opp):
    return {"round_index": 0, "remaining_hps": [own, opp], "elapsed_frames": 10}


def _game(own, opp):
    margin = 3 * (own - opp)
    outcome = "win" if margin > 0 else "loss" if margin < 0 else "draw"
    return {
        "hp_diff_sum": margin,
        "self_index": 0,
        "round_results": [
            _round(own, opp),
            {"round_index": 1, "remaining_hps": [own, opp], "elapsed_frames": 10},
            {"round_index": 2, "remaining_hps": [own, opp], "elapsed_frames": 10},
        ],
        "match_outcome": outcome,
    }


class RecordedCellTest(unittest.TestCase):
    def test_opponent_side_rows_flip_to_the_candidate(self):
        games = [_game(100, 400), _game(250, 250)]
        fingerprint = {
            "checkpoint": {"weights_sha256": "family"},
            "opponent": {
                "checkpoint": {"weights_sha256": "candidate"},
                "identity": "checkpoint",
            },
            "setup": {
                "delay": 14, "rounds": 3, "round_frames": 3600, "action_repeat": 4,
                "c1": "ZEN", "c2": "ZEN", "honest": 4, "search_lead": 1,
                "search_threads": 2, "seed": 6, "input_sync": True, "seat": 0,
                "search": None, "opponent_search": "3,4,16",
            },
        }
        summary = score_recorded_games(
            fingerprint, games, candidate_sha="candidate",
            family={"kind": "checkpoint", "sha": "family", "name": "EXP1"},
            threads=2, seed=6, expected_n=2,
        )
        self.assertEqual(summary["candidate_seat"], 1)
        # Three rounds of (100, 400) and (250, 250), scored from the other seat.
        self.assertAlmostEqual(summary["M"]["mean"], 450.0)
        self.assertEqual(summary["match_wins"], 1)
        self.assertEqual(summary["match_draws"], 1)
        self.assertTrue(summary["audit_thread_match"])

    def test_phase2_is_not_scored(self):
        with self.assertRaises(TransferRefused) as caught:
            diagnose(build_phase2())
        self.assertIn("no qualified attackers", str(caught.exception))

    def test_overwrite_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            report = root / "report.md"
            diagnostic = root / "diagnostic.json"
            report.write_text("already\n", encoding="utf-8")
            with self.assertRaises(TransferRefused):
                score_to(Path("eval/research/14.0b/phase1.json"), report, diagnostic)


@needs_local_data
class HistoricalTest(unittest.TestCase):
    def test_published_audit_uses_the_hundred_game_sample(self):
        audit = verify_published_audit()
        self.assertEqual(audit["records"]["s41c"]["n"], 100)
        self.assertEqual(round(audit["records"]["s41c"]["M"]), -114)
        self.assertTrue(audit["records"]["s41c"]["wins_recomputed"])
        self.assertFalse(audit["records"]["old_ship"]["wins_recomputed"])
        self.assertEqual(audit["records"]["old_ship"]["wins"], 8)
        self.assertEqual(audit["excluded"]["n"], 30)
        self.assertEqual(round(audit["excluded"]["recomputed_M"]), -74)
        self.assertFalse(audit["excluded"]["used_as_reference"])
        self.assertFalse(audit["validates_transfer"])
        self.assertEqual(tuple(audit["order"]), AUDIT_ORDER)

    def test_historical_matrix_does_not_rank_four_checkpoints(self):
        phase = validate_phase(build_phase1())
        self.assertEqual([metric["id"] for metric in phase["metrics"]], [metric["id"] for metric in METRICS])
        self.assertTrue(all(family["reserved"] is False for family in phase["families"]))
        diagnosis = diagnose(phase)
        self.assertEqual(diagnosis["audit"]["records"]["s41c"]["n"], 100)
        self.assertFalse(diagnosis["validates_transfer"])
        self.assertEqual(diagnosis["seed_count_decision"]["choice"], "exploratory")
        self.assertFalse(diagnosis["seed_count_decision"]["reviewer_signed"])
        self.assertIsNone(diagnosis["variance"]["paired_effect_sd"])
        self.assertEqual(diagnosis["variance"]["context"]["label"], "context_continuation")
        self.assertIsNone(diagnosis["variance"]["context"]["paired_effect_sd"])
        taus = []
        exp1_pooled = None
        exp2_pooled = None
        for block in diagnosis["blocks"]:
            for family in block["families"]:
                taus.append(family["pooled"]["comparison"]["tau"]["status"])
                for seat in family["seats"]:
                    taus.append(seat["comparison"]["tau"]["status"])
                    self.assertFalse(seat["comparison"]["validates_transfer"])
                if block["id"] == "12.8-seed6" and family["family"] == "EXP1":
                    exp1_pooled = family["pooled"]
                if block["id"] == "12.11-seed10-exp2" and family["family"] == "EXP2":
                    exp2_pooled = family["pooled"]
        self.assertTrue(all(status == "undefined_incomplete" for status in taus))
        self.assertAlmostEqual(exp1_pooled["means"]["pick"], -142, delta=1.5)
        self.assertAlmostEqual(exp1_pooled["means"]["old_ship"], -1065, delta=1.5)
        self.assertIsNone(exp1_pooled["means"]["s42a"])
        self.assertIsNone(exp1_pooled["means"]["s41c"])
        pair = next(
            item for item in exp1_pooled["comparison"]["pairs"]
            if item["better_on_audit"] == "old_ship" and item["worse_on_audit"] == "pick"
        )
        self.assertEqual(pair["development"], "reverses")
        self.assertAlmostEqual(exp2_pooled["means"]["s41c"], -805, delta=1.5)
        self.assertAlmostEqual(exp2_pooled["means"]["pick"], -975, delta=1.5)
        agree = next(
            item for item in exp2_pooled["comparison"]["pairs"]
            if item["better_on_audit"] == "s41c" and item["worse_on_audit"] == "pick"
        )
        self.assertEqual(agree["development"], "agrees")
        self.assertEqual(agree["difference"]["unit"], "HP")
        panel = {row["checkpoint"]: row for row in diagnosis["variance"]["context"]["checkpoints"]}
        self.assertEqual(round(panel["s41c"]["seat0"]), 994)
        self.assertEqual(round(panel["s41c"]["seat1"]), 993)
        self.assertTrue(panel["s42b"]["weights_present"])
        with tempfile.TemporaryDirectory() as tmp:
            root = _context_root(tmp)
            held = diagnose(build_phase1(root), root)
        self.assertEqual(held["matched_block"]["status"], "not_played")
        self.assertIsNone(held["matched_block"]["families"])
        self.assertEqual(diagnosis["matched_block"]["status"], "played")
        self.assertGreater(diagnosis["variance"]["context"]["checkpoint_sd"], 1)
        self.assertLess(diagnosis["variance"]["context"]["checkpoint_sd"], 40)
        self.assertTrue(any(row["checkpoint"] == "s41c" for row in diagnosis["variance"]["match_level"]))
        self.assertFalse(any(row["checkpoint"] == "s42a" for row in diagnosis["variance"]["match_level"]))

    def test_committed_artifacts_keep_the_exploratory_decision(self):
        diagnostic = json.loads(Path("eval/research/14.0b/diagnostic.json").read_text(encoding="utf-8"))
        self.assertEqual(diagnostic["seed_count_decision"]["choice"], "exploratory")
        self.assertFalse(diagnostic["seed_count_decision"]["reviewer_signed"])
        self.assertEqual(diagnostic["audit"]["records"]["s41c"]["n"], 100)
        self.assertFalse(diagnostic["validates_transfer"])
        report = Path("eval/research/14.0b/report.md").read_text(encoding="utf-8")
        self.assertIn("**exploratory**", report)
        self.assertIn("undefined_incomplete", report)
        phase2 = json.loads(Path("eval/research/14.0b/phase2.json").read_text(encoding="utf-8"))
        validate_phase(phase2)


def _margin(mean, unit="HP"):
    return {
        "mean": mean, "se": 1.0, "low": mean - 1.0, "high": mean + 1.0,
        "interval": "normal_z_1.96", "unit": unit, "n": 100,
    }


@needs_local_data
class MatchedBlockTest(unittest.TestCase):
    def test_plan_is_the_frozen_cell_count(self):
        plan = matched_plan()
        self.assertEqual(plan["learned_cells"], 48)
        self.assertEqual(plan["bot_cells"], 12)
        self.assertEqual(plan["physical_cores"], 120)
        self.assertEqual(plan["minimum_host_cores"], 128)
        self.assertFalse(plan["launched"])
        self.assertEqual(plan["learned_seed"], 14)
        self.assertEqual(plan["bot_seed"], 15)
        self.assertTrue(all(cell["threads"] == 2 and cell["n"] == 100 for cell in plan["cells"]))

    def test_status_follows_the_manifest_list(self):
        self.assertEqual(
            matched_play_status([{"jsonl": "missing-a"}, {"jsonl": "missing-b"}]),
            "not_played",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(TransferRefused) as caught:
                matched_play_status([{"jsonl": "a.jsonl"}, {"jsonl": "b.jsonl"}], root)
            self.assertIn("partial", str(caught.exception))

    def test_tau_uses_the_rank_set_and_sd_is_context(self):
        rows = []
        means = {
            "s41c": 10.0, "old_ship": 0.0, "s42a": -10.0, "pick": -20.0,
            "s42b": 1000.0, "s42c": -5.0,
        }
        for checkpoint, mean in means.items():
            rows.append({
                "checkpoint": checkpoint, "family": "EXP1", "seat": 0,
                "M": _margin(mean),
                "match_win_rate": _margin(0.5, "match_win_rate"),
            })
        report = matched_rank_report(rows)
        comparison = report[0]["seats"][0]["metrics"][0]["comparison"]
        self.assertEqual(comparison["tau"]["checkpoint_count"], 4)
        self.assertEqual(comparison["tau"]["tau_b"], 1.0)
        self.assertFalse(comparison["validates_transfer"])
        spread = report[0]["seats"][0]["context_sd"]
        self.assertEqual(spread["label"], "context_continuation")
        self.assertIsNone(spread["paired_effect_sd"])
        self.assertEqual(spread["n_checkpoints"], 4)

    def test_dry_run_validates_hashes_and_does_not_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = _context_root(tmp)
            summary = dry_run(build_phase1(root), root)
        self.assertEqual(summary["checkpoints"], 6)
        self.assertEqual(summary["families"], 4)
        self.assertEqual(summary["learned_cells"], 48)
        self.assertEqual(summary["bot_cells"], 12)
        self.assertFalse(summary["launched"])

    def test_driver_dry_run_does_not_create_output(self):
        env = dict(os.environ)
        env["DRY"] = "1"
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "matched"
            env["MATCHED_OUT"] = str(out)
            proc = subprocess.run(
                ["bash", "eval/research/14.0b/run.sh"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("cells 60", proc.stdout)
            self.assertIn("cores 120", proc.stdout)
            self.assertIn("not launched", proc.stdout)
            self.assertFalse(out.exists())
            script = Path("eval/research/14.0b/run.sh").read_text(encoding="utf-8")
            self.assertNotIn("--opponents BlackMamba", script)
            self.assertIn("comp_ais/BlackMamba.jar", script)
            out.mkdir()
            (out / "sentinel").write_text("x", encoding="utf-8")
            refused = subprocess.run(
                ["bash", "eval/research/14.0b/run.sh"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(refused.returncode, 1)
            self.assertIn("already has output", refused.stdout + refused.stderr)
        self.assertTrue((Path("eval/research/14.0b/matched") / "driver.log").is_file())


# Distinct margins, each divisible by 3. s42b is far above the rank set.
_PLAYED_M = {
    "s41c": 300, "old_ship": 210, "s42a": 120, "pick": 30, "s42b": 900, "s42c": 60,
}


def _rounds(total):
    per = total // 3
    hps = [per, 0] if per >= 0 else [0, -per]
    return [
        {"round_index": index, "remaining_hps": hps, "elapsed_frames": 10}
        for index in range(3)
    ]


def _write_games(path, total, n=100):
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps({
        "hp_diff_sum": total, "self_index": 0, "round_results": _rounds(total),
    })
    path.write_text("\n".join([line] * n) + "\n", encoding="utf-8")


def _fingerprint(weights_sha, opponent_sha, opponent_name, seed, search, opponent_search):
    return {
        "fingerprint": {
            "checkpoint": {"weights_sha256": weights_sha},
            "opponent": {
                "checkpoint": {"weights_sha256": opponent_sha},
                "identity": opponent_name,
            },
            "setup": {
                "delay": 14, "rounds": 3, "round_frames": 3600, "action_repeat": 4,
                "c1": "ZEN", "c2": "ZEN", "honest": 4, "search_lead": 1,
                "search_threads": 2, "seed": seed, "input_sync": True, "seat": 0,
                "search": search, "opponent_search": opponent_search,
            },
        }
    }


# The checkout's real git dir. In a worktree ROOT/.git is a file
# (gitdir: .../worktrees/<name>), so "ROOT/.git" is not a repository.
_GIT_DIR = subprocess.run(
    ["git", "rev-parse", "--absolute-git-dir"], cwd=ROOT,
    capture_output=True, text=True, check=True).stdout.strip()


def _context_root(tmp):
    """Historical files and checkpoints, without the scored matched directory."""
    root = Path(tmp)
    (root / ".git").write_text(f"gitdir: {_GIT_DIR}\n", encoding="utf-8")
    _link(ROOT / "engine" / "fice.h", root / "engine" / "fice.h")
    _link(ROOT / "eval" / "panel", root / "eval" / "panel")
    _link(ROOT / "eval" / "bridge_checkpoints", root / "eval" / "bridge_checkpoints")
    for name in ("9.4c", "12.7", "12.8", "12.9", "12.11", "13.1", "13.2"):
        _link(ROOT / "eval" / "research" / name, root / "eval" / "research" / name)
    return root


def _link(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.symlink_to(src)


@needs_local_data
class PlayedMatchedBlockTest(unittest.TestCase):
    def test_diagnose_scores_all_sixty_cells(self):
        document = build_phase1()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".git").write_text(f"gitdir: {_GIT_DIR}\n", encoding="utf-8")
            _link(ROOT / "engine" / "fice.h", root / "engine" / "fice.h")
            _link(ROOT / "eval" / "panel", root / "eval" / "panel")
            _link(ROOT / "eval" / "bridge_checkpoints", root / "eval" / "bridge_checkpoints")
            for name in ("9.4c", "12.7", "12.8", "12.9", "12.11", "13.1", "13.2"):
                _link(ROOT / "eval" / "research" / name, root / "eval" / "research" / name)
            phase = validate_phase(document, root)
            family_sha = {name: phase["_family"][name]["sha"] for name in MATCHED_LEARNED}
            for cell in document["matched_block"]["cells"]:
                checkpoint = cell["checkpoint"]
                recorded = _PLAYED_M[checkpoint]
                if cell["protocol"] == "lockstep" and cell["seat"] == 1:
                    weights, opponent = family_sha[cell["family"]], phase["_matched_sha"][checkpoint]
                    search, opponent_search = None, "3,4,16"
                    recorded = -recorded
                    opponent_name = "checkpoint"
                elif cell["protocol"] == "lockstep":
                    weights, opponent = phase["_matched_sha"][checkpoint], family_sha[cell["family"]]
                    search, opponent_search = "3,4,16", None
                    opponent_name = "checkpoint"
                else:
                    weights, opponent = phase["_matched_sha"][checkpoint], "unavailable"
                    search, opponent_search = "3,4,16", None
                    opponent_name = cell["family"]
                log = root / cell["jsonl"]
                _write_games(log, recorded)
                manifest = log.with_name(log.name.replace(".jsonl", ".manifest.json"))
                manifest.write_text(json.dumps(_fingerprint(
                    weights, opponent, opponent_name, cell["seed"], search, opponent_search,
                )), encoding="utf-8")
            seat1 = next(
                cell for cell in document["matched_block"]["cells"]
                if cell["protocol"] == "lockstep" and cell["seat"] == 1
            )
            scored = _score_cell(seat1, phase, root)
            self.assertEqual(scored["host_session"], "14.0b-matched")
            self.assertEqual(scored["candidate_seat"], 1)
            self.assertAlmostEqual(scored["M"]["mean"], _PLAYED_M[seat1["checkpoint"]])
            diagnosis = diagnose(document, root)
            self.assertEqual(diagnosis["matched_block"]["status"], "played")
            rendered = render_report(diagnosis)
            self.assertIn("tau 1.000", rendered)
            self.assertNotIn("tau tau_b", rendered)
            families = {family["family"]: family for family in diagnosis["matched_block"]["families"]}
            self.assertEqual(set(families), set(MATCHED_LEARNED) | set(MATCHED_BOTS))
            for family in families.values():
                for seat in family["seats"]:
                    margin = next(item for item in seat["metrics"] if item["metric"] == "M")
                    self.assertEqual(margin["comparison"]["tau"]["checkpoint_count"], 4)
                    self.assertEqual(margin["comparison"]["tau"]["tau_b"], 1.0)
                    self.assertFalse(margin["comparison"]["validates_transfer"])
                    named = {
                        pair["better_on_audit"] for pair in margin["comparison"]["pairs"]
                    } | {
                        pair["worse_on_audit"] for pair in margin["comparison"]["pairs"]
                    }
                    self.assertEqual(named, set(AUDIT_ORDER))
                    self.assertNotIn("s42b", named)
                    self.assertNotIn("s42c", named)
                    pair = next(
                        item for item in margin["comparison"]["pairs"]
                        if item["better_on_audit"] == "s41c" and item["worse_on_audit"] == "pick"
                    )
                    self.assertEqual(pair["development"], "agrees")
                    self.assertAlmostEqual(pair["point_difference"], _PLAYED_M["s41c"] - _PLAYED_M["pick"])
                    spread = seat["context_sd"]
                    expected = context_checkpoint_sd([_PLAYED_M[name] for name in MATCHED_VARIANCE])
                    self.assertEqual(spread["label"], "context_continuation")
                    self.assertIsNone(spread["paired_effect_sd"])
                    self.assertEqual(spread["n_checkpoints"], 4)
                    self.assertAlmostEqual(spread["checkpoint_sd"], expected["checkpoint_sd"])
            log = root / document["matched_block"]["cells"][0]["jsonl"]
            log.unlink()
            with self.assertRaises(TransferRefused) as caught:
                diagnose(document, root)
            self.assertIn("partial", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
