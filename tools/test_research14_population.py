"""Line 14.5a. Lineage, payoffs and family splits. No training."""
import unittest
from copy import deepcopy

from tools.research14_manifest import build_dry_run, validate
from tools.research14_population import (
    PopulationRefused, build_plan, cell_from_games, greedy_coverage, lineage_id,
    normalize_rows, payoff_table, refuse_lineage_overlap, refuse_reserved_in_models,
    reserved_family_summary, row_distances, training_gate, validate_population,
)
from tools.sweep import dry_run_s43, frozen_override_problem, frozen_search_in_share
from tools.local_data import needs_local_data


def _rounds(p1, p2):
    return [{"round_index": 0, "remaining_hps": [p1, p2], "elapsed_frames": 10},
            {"round_index": 1, "remaining_hps": [p1, p2], "elapsed_frames": 10}]


def _game(rounds, seat, self_index):
    return {"round_results": rounds, "seat": seat, "self_index": self_index}


def _cell(member, opponent, seat, margins):
    return {"member": member, "opponent": opponent, "seat": seat, "margins": margins}


@needs_local_data
class PlanTest(unittest.TestCase):
    def test_plan_is_frozen_and_does_not_train(self):
        plan = build_plan()
        self.assertEqual(tuple(plan["target_families"]), (
            "ship_plain", "ship_searched", "checkpoint_mixture", "configuration_mixture",
        ))
        self.assertFalse(plan["training_authorized"])
        self.assertTrue(plan["parents_frozen"])
        self.assertTrue(plan["mixtures_frozen"])
        self.assertTrue(plan["splits_frozen"])
        pick = plan["target_families"]["checkpoint_mixture"]["members"][1]
        self.assertEqual(pick["lineage_id"], pick["run_id"])
        self.assertEqual(pick["recipe"], "s39 gen-2")
        reserved = next(row for row in plan["opponents"] if row["id"] == "s39b2")
        self.assertIsNone(reserved["parent_run"])
        self.assertEqual(reserved["lineage_id"], reserved["run_id"])
        self.assertEqual(reserved["recipe"], "s39 gen-2")
        plain = plan["target_families"]["ship_plain"]["members"][0]
        searched = plan["target_families"]["ship_searched"]["members"][0]
        self.assertEqual(plain["lineage_id"], searched["lineage_id"])
        self.assertEqual(plain["training_seed"], 101)
        self.assertFalse(plain["search_weights_accessible"])
        self.assertTrue(searched["search_weights_accessible"])
        self.assertNotEqual(plain["config_sha256"], searched["config_sha256"])
        self.assertTrue(plan["not_exploitability"])
        known = [row["id"] for row in plan["opponents"] if row["known_development"]]
        self.assertEqual(known, ["EXP1", "EXP2"])
        self.assertTrue(all(row["fresh_held_out"] is False for row in plan["opponents"]))
        with self.assertRaises(PopulationRefused) as training:
            training_gate(plan)
        self.assertIn("does not train", str(training.exception))

    def test_seeds_of_one_parent_are_one_lineage(self):
        self.assertEqual(lineage_id("s41c-ctl-d14-s101", 1), lineage_id("s41c-ctl-d14-s101", 2))
        with self.assertRaises(PopulationRefused):
            lineage_id("", 3)

    def test_reserved_lineage_and_pool_are_refused(self):
        opponents = [
            {"id": "s32", "split": "train", "run_id": "s32-exp-ship-s94", "parent_run": "s23-gen2-d8-s77"},
            {"id": "held", "split": "reserved", "run_id": "s39b2-gen2-d14-s75",
             "parent_run": "s32-exp-ship-s94", "training_target": None},
        ]
        with self.assertRaises(PopulationRefused) as caught:
            refuse_lineage_overlap(opponents)
        self.assertIn("parent_run", str(caught.exception))
        with self.assertRaises(PopulationRefused) as pool:
            refuse_reserved_in_models(["abc"], [{"weights_sha256": "abc"}], [])
        self.assertIn("defender pool", str(pool.exception))
        with self.assertRaises(PopulationRefused) as search:
            refuse_reserved_in_models(["abc"], [], ["abc"])
        self.assertIn("search model", str(search.exception))


class PayoffTest(unittest.TestCase):
    def setUp(self):
        self.members = ["A", "B"]
        self.opponents = ["cal", "held"]
        self.cells = []
        for member, cal, held in (("A", [0, 0], [1, 1]), ("B", [10, -10], [0, 0])):
            self.cells.append(_cell(member, "cal", 0, [cal[0], cal[0]]))
            self.cells.append(_cell(member, "cal", 1, [cal[1], cal[1]]))
            self.cells.append(_cell(member, "held", 0, [held[0], held[0]]))
            self.cells.append(_cell(member, "held", 1, [held[1], held[1]]))

    def test_mirrored_seats_stay_separate(self):
        rounds = _rounds(120, 100)
        seat0 = cell_from_games("A", "cal", [_game(rounds, 0, 0), _game(rounds, 0, 0)], 2)
        seat1 = cell_from_games("A", "cal", [_game(rounds, 1, 1), _game(rounds, 1, 1)], 2)
        self.assertEqual(seat0["seat"], 0)
        self.assertEqual(seat1["seat"], 1)
        self.assertAlmostEqual(seat0["mean"], -seat1["mean"])
        table = payoff_table(self.cells, self.members, self.opponents)
        seats = {(cell["member"], cell["seat"]) for cell in table["cells"]}
        self.assertIn(("A", 0), seats)
        self.assertIn(("A", 1), seats)
        self.assertEqual(table["cells"][0]["margins"], [0.0, 0.0])

    def test_duplicate_and_incomplete_matrices_are_refused(self):
        with self.assertRaises(PopulationRefused) as empty:
            payoff_table([], self.members, self.opponents)
        self.assertIn("empty", str(empty.exception))
        doubled = self.cells + [self.cells[0]]
        with self.assertRaises(PopulationRefused) as duplicate:
            payoff_table(doubled, self.members, self.opponents)
        self.assertIn("duplicate", str(duplicate.exception))
        with self.assertRaises(PopulationRefused) as missing:
            payoff_table(self.cells[:-1], self.members, self.opponents)
        self.assertIn("incomplete", str(missing.exception))

    def test_selection_is_deterministic_and_uses_calibration_only(self):
        opponents = [
            {"id": "cal", "split": "calibration"},
            {"id": "held", "split": "reserved"},
        ]
        table = payoff_table(self.cells, self.members, ["cal", "held"])
        normalized = normalize_rows(table, ["cal"])
        first = greedy_coverage(normalized)
        second = greedy_coverage(normalize_rows(payoff_table(
            list(reversed(self.cells)), self.members, ["cal", "held"]), ["cal"]))
        self.assertEqual(first["selected"], second["selected"])
        self.assertEqual(first["tie_break"], "smaller_member_id")
        distances = row_distances(normalized)
        self.assertEqual(len(distances), 1)
        changed = deepcopy(self.cells)
        for cell in changed:
            if cell["opponent"] == "held":
                cell["margins"] = [50, 50]
        other = greedy_coverage(normalize_rows(
            payoff_table(changed, self.members, ["cal", "held"]), ["cal"]))
        self.assertEqual(other["selected"], first["selected"])
        summary = reserved_family_summary(table, ["held"])
        self.assertEqual(summary["unit"], "family")
        self.assertTrue(summary["small_set"])
        self.assertTrue(summary["not_exploitability"])
        self.assertIn("whole set", summary["limitation"])
        del opponents


@needs_local_data
class ManifestPopulationTest(unittest.TestCase):
    def test_population_block_is_only_a_14_5a_field(self):
        plan = build_dry_run()
        plan["population"] = {"schema": "14.5a"}
        with self.assertRaises(Exception) as refused:
            validate(plan)
        self.assertIn("unknown field", str(refused.exception))
        plan = build_dry_run()
        plan["consumer"] = "14.5a"
        plan["population"] = build_plan()
        validate(plan)
        self.assertTrue(validate_population(plan["population"]))


class ShareTest(unittest.TestCase):
    def test_share_half_and_share_one_match_the_trainer(self):
        import subprocess
        import tempfile
        from pathlib import Path

        self.assertEqual(
            [i for i in range(8) if frozen_search_in_share(i, 8, 0.5)],
            [0, 1, 2, 3])
        self.assertEqual(
            [i for i in range(1024) if frozen_search_in_share(i, 1024, 1.0)],
            list(range(1024)))
        header = Path("tools/puffer_frozen_search.patch").read_text(encoding="utf-8")
        body = header.split("/* FROZEN_SHARE_BEGIN */", 1)[1].split("/* FROZEN_SHARE_END */", 1)[0]
        body = "\n".join(
            line[1:] if line.startswith("+") else line for line in body.splitlines())
        source = body + r"""
#include <stdio.h>
int main(void) {
    int i, n = 8, half = 0;
    for (i = 0; i < n; i++) {
        int on = fice_frozen_search_in_share(i, n, 0.5);
        if (i < 4 && !on) return 1;
        if (i >= 4 && on) return 2;
        half += on;
        if (!fice_frozen_search_in_share(i, n, 1.0)) return 3;
    }
    if (half != 4) return 4;
    for (i = 0; i < 1024; i++)
        if (!fice_frozen_search_in_share(i, 1024, 1.0)) return 5;
    printf("ok\n");
    return 0;
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "share.c"
            binary = Path(tmp) / "share"
            path.write_text(source, encoding="utf-8")
            built = subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Werror", str(path), "-o", str(binary)],
                capture_output=True, text=True, check=False)
            self.assertEqual(built.returncode, 0, built.stderr)
            ran = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
            self.assertEqual(ran.returncode, 0, ran.stdout + ran.stderr)
            self.assertEqual(ran.stdout.strip(), "ok")
        self.assertIn("needs selfplay.frozen_search", frozen_override_problem(
            {"selfplay.frozen_search_share": "0.5"}))
        self.assertIn("not in (0, 1]", frozen_override_problem({
            "selfplay.frozen_search": "3,4,16,4,1",
            "selfplay.frozen_search_share": "0",
            "selfplay.frozen_run": "s41c-ctl-d14-s101@99614720",
            "vec.hist_policy_percent": "1.0",
            "vec.num_threads": "auto",
        }))

    def test_s43_dry_run(self):
        document = dry_run_s43()
        self.assertEqual(len(document["arms"]), 8)
        mixture = document["arms"][4]["overrides"]["selfplay.frozen_runs"]
        self.assertEqual(
            mixture,
            "s41c-ctl-d14-s101@99614720,s39d-gen2-d14-s77@299892736")
        self.assertEqual(
            document["arms"][6]["overrides"]["selfplay.frozen_search_share"], "0.5")
        self.assertEqual(document["arms"][4]["proposal"]["predicts"]["vs"], "s41c+s39d uniform")
        self.assertEqual(document["arms"][5]["proposal"]["predicts"]["vs"], "s41c+s39d uniform")
        self.assertEqual(document["arms"][0]["proposal"]["predicts"]["vs"], "s41c-ctl-d14-s101")


if __name__ == "__main__":
    unittest.main()
