"""Line 14.0. Provenance refusals and round scoring. No games and no Java."""
import json
import unittest
from copy import deepcopy
from pathlib import Path

from tools.eval_bridge import mean_interval, sha256_file, wilson_interval
from tools.research14_manifest import (
    DRY_RUN_PATH, ManifestRefused, build_dry_run, cross_manifests, score_by_seat,
    score_seat, validate,
)
from tools.local_data import needs_local_data


def _round(index, p1_hp, p2_hp, frames):
    return {
        "round_index": index,
        "remaining_hps": [p1_hp, p2_hp],
        "elapsed_frames": frames,
    }


def _known_rounds():
    """The win, win, loss fixture from tools/test_bridge_scoring.py."""
    return [
        _round(0, 130, 100, 100),
        _round(1, 50, 40, 110),
        _round(2, 20, 100, 90),
    ]


def _game(rounds, seat, self_index, **extra):
    game = {"round_results": rounds, "seat": seat, "self_index": self_index}
    game.update(extra)
    return game


@needs_local_data
class ManifestTest(unittest.TestCase):
    def setUp(self):
        self.plan = build_dry_run()

    def test_builder_and_committed_file_use_real_hashes(self):
        validated = validate(self.plan)
        self.assertIs(validated, self.plan)
        self.assertEqual(self.plan["games_played"], False)
        self.assertEqual(self.plan["consumer"], "14.1a")
        self.assertFalse(self.plan["outputs"][0].endswith("/"))
        checkpoint = self.plan["checkpoint"]
        self.assertEqual(
            checkpoint["weights_sha256"],
            sha256_file(Path(checkpoint["weights"])),
        )
        self.assertEqual(
            checkpoint["sidecar_sha256"],
            sha256_file(Path(checkpoint["sidecar"])),
        )
        parent = checkpoint["lineage"]["parent"]
        self.assertEqual(parent["weights_sha256"], sha256_file(Path(parent["weights"])))
        self.assertEqual(parent["sidecar_sha256"], sha256_file(Path(parent["sidecar"])))
        self.assertEqual(
            self.plan["code_pin"]["engine_sha256"],
            sha256_file(Path("engine/fice.h")),
        )
        committed = json.loads(DRY_RUN_PATH.read_text(encoding="utf-8"))
        validate(committed)
        self.assertEqual(committed["checkpoint"]["weights_sha256"], checkpoint["weights_sha256"])
        self.assertEqual(committed["games_played"], False)
        self.assertNotIn("results", committed)

    def test_missing_provenance(self):
        plan = deepcopy(self.plan)
        del plan["code_pin"]["git"]
        with self.assertRaises(ManifestRefused) as caught:
            validate(plan)
        self.assertIn("missing required provenance", str(caught.exception))
        self.assertIn("code_pin.git", str(caught.exception))

    def test_name_alone_is_not_an_identity(self):
        plan = deepcopy(self.plan)
        plan["opponents"][0] = {"name": "s32-exp-ship-s94", "split": "reserved"}
        with self.assertRaises(ManifestRefused) as caught:
            validate(plan)
        self.assertIn("missing required provenance", str(caught.exception))
        self.assertIn("identity", str(caught.exception))

    def test_parent_name_alone_is_refused(self):
        plan = deepcopy(self.plan)
        plan["checkpoint"]["lineage"]["parent"] = "s39d-gen2-d14-s77"
        with self.assertRaises(ManifestRefused) as caught:
            validate(plan)
        self.assertIn("parent name is not approval", str(caught.exception))

    def test_hash_mismatch(self):
        plan = deepcopy(self.plan)
        digest = plan["checkpoint"]["weights_sha256"]
        plan["checkpoint"]["weights_sha256"] = digest[:-1] + ("0" if digest[-1] != "0" else "1")
        with self.assertRaises(ManifestRefused) as caught:
            validate(plan)
        self.assertIn("hash does not match", str(caught.exception))

    def test_duplicate_and_existing_outputs(self):
        plan = deepcopy(self.plan)
        plan["outputs"] = [plan["outputs"][0], plan["outputs"][0]]
        with self.assertRaises(ManifestRefused) as caught:
            validate(plan)
        self.assertIn("duplicate output", str(caught.exception))

        occupied = Path("eval/research/14.0/planned-occupied.json")
        occupied.parent.mkdir(parents=True, exist_ok=True)
        occupied.write_text("{}\n", encoding="utf-8")
        try:
            plan = deepcopy(self.plan)
            plan["outputs"] = [str(occupied)]
            with self.assertRaises(ManifestRefused) as occupied_error:
                validate(plan)
            self.assertIn("output already exists", str(occupied_error.exception))
        finally:
            occupied.unlink()

    def test_train_reserved_source_overlap(self):
        plan = deepcopy(self.plan)
        plan["source_games"][1]["id"] = plan["source_games"][0]["id"]
        with self.assertRaises(ManifestRefused) as caught:
            validate(plan)
        self.assertIn("train/reserved source overlap", str(caught.exception))

    def test_calibration_split_is_distinct(self):
        plan = deepcopy(self.plan)
        plan["opponents"][0]["split"] = "calibration"
        plan["source_games"][0]["split"] = "calibration"
        validate(plan)
        plan["source_games"][1]["id"] = plan["source_games"][0]["id"]
        with self.assertRaises(ManifestRefused) as caught:
            validate(plan)
        self.assertIn("train/reserved source overlap", str(caught.exception))

    def test_blackmamba_name_and_checksum(self):
        plan = deepcopy(self.plan)
        plan["source_games"][0]["id"] = "planned-BlackMamba"
        with self.assertRaises(ManifestRefused) as named:
            validate(plan)
        self.assertIn("BlackMamba", str(named.exception))

        jar = None
        for line in Path("third_party/comp_ais.sha256").read_text(encoding="utf-8").splitlines():
            digest, rel = line.split(None, 1)
            if rel == "comp_ais/BlackMamba.jar":
                jar = digest
        self.assertIsNotNone(jar)
        plan = deepcopy(self.plan)
        plan["checkpoint"]["weights_sha256"] = jar
        with self.assertRaises(ManifestRefused) as hashed:
            validate(plan)
        self.assertIn("checksum identity", str(hashed.exception))

    def test_population_consumer_and_closed_scoring(self):
        plan = deepcopy(self.plan)
        plan["consumer"] = "14.5a"
        validate(plan)
        plan["consumer"] = "14.2a"
        with self.assertRaises(ManifestRefused):
            validate(plan)
        plan = deepcopy(self.plan)
        plan["scoring"]["historical_W"] = "win_rate"
        with self.assertRaises(ManifestRefused) as caught:
            validate(plan)
        self.assertIn("historical W", str(caught.exception))
        plan = deepcopy(self.plan)
        plan["games_played"] = True
        with self.assertRaises(ManifestRefused) as played:
            validate(plan)
        self.assertIn("games_played", str(played.exception))


class ScoreTest(unittest.TestCase):
    def test_known_rounds_seats_and_draws(self):
        rounds = _known_rounds()
        draws = [_round(0, 100, 100, 10), _round(1, 0, 0, 20), _round(2, -4, -4, 30)]
        report = score_by_seat(
            [
                _game(rounds, 0, 0, perf=0.0),
                _game(draws, 0, 0, perf=0.5),
                _game(rounds, 1, 1, perf=1.0),
            ],
            expected_rounds=3,
        )
        self.assertEqual(set(report), {"seats"})
        seat0 = report["seats"]["0"]
        seat1 = report["seats"]["1"]
        self.assertEqual(seat0["M"]["mean"], -20.0)
        self.assertEqual(seat0["M"]["n"], 2)
        mean, low, high = mean_interval([-40.0, 0.0])
        self.assertEqual(seat0["M"], {"mean": mean, "low": low, "high": high, "n": 2})
        self.assertEqual(seat0["match_wins"], 1)
        self.assertEqual(seat0["match_draws"], 1)
        self.assertEqual(seat0["match_losses"], 0)
        win_low, win_high = wilson_interval(0.5, 2)
        self.assertEqual(seat0["match_win_rate"], {"value": 0.5, "low": win_low, "high": win_high, "n": 2})
        self.assertNotEqual(seat0["match_win_rate"]["value"], 0.75)
        self.assertNotIn("W", seat0)
        self.assertNotIn("perf", seat0)
        self.assertEqual(seat1["M"]["mean"], 40.0)
        self.assertEqual(seat1["match_wins"], 0)
        self.assertEqual(seat1["match_losses"], 1)
        self.assertEqual(seat1["match_win_rate"]["value"], 0.0)
        alone = score_seat([_game(rounds, 0, 0)], expected_rounds=3)
        self.assertEqual(alone["M"]["mean"], -40.0)
        self.assertIsNone(alone["M"]["low"])
        self.assertIsNone(alone["M"]["high"])
        self.assertEqual(alone["M"]["interval"], "undefined")
        self.assertEqual(alone["match_wins"], 1)
        self.assertEqual(alone["match_win_rate"]["value"], 1.0)

    def test_historical_w_without_rounds_is_not_a_win(self):
        with self.assertRaises(ValueError) as caught:
            score_seat([{"perf": 1.0, "seat": 0}], expected_rounds=3)
        self.assertIn("historical W", str(caught.exception))
        with self.assertRaises(ValueError):
            score_seat(
                [_game(_known_rounds(), 0, 0), _game(_known_rounds(), 1, 1)],
                expected_rounds=3,
            )


@needs_local_data
class LaunchAndSourcesTest(unittest.TestCase):
    def test_launch_refuses_a_dirty_pin(self):
        plan = build_dry_run()
        self.assertTrue(plan["code_pin"]["git"].endswith("-dirty"))
        with self.assertRaises(ManifestRefused) as caught:
            validate(plan, launch=True)
        self.assertIn("clean commit", str(caught.exception))
        validate(plan, launch=False)

    def test_source_checkpoints_are_proven(self):
        plan = build_dry_run()
        plan["source_checkpoints"] = [deepcopy(plan["checkpoint"])]
        validate(plan)
        plan["source_checkpoints"][0]["weights_sha256"] = "0" * 64
        with self.assertRaises(ManifestRefused):
            validate(plan)

    def test_cross_manifests_share_one_split(self):
        first = build_dry_run()
        second = build_dry_run()
        second["source_games"] = [{
            "id": "other-source",
            "split": second["source_games"][0]["split"],
            "opponent_sha256": second["source_games"][0]["opponent_sha256"],
        }]
        second["outputs"] = ["eval/research/14.0/planned/other-corpus.json"]
        cross_manifests([first, second])
        new_split = "calibration" if second["opponents"][0]["split"] != "calibration" else "train"
        second["opponents"][0]["split"] = new_split
        second["source_games"][0]["split"] = new_split
        with self.assertRaises(ManifestRefused) as caught:
            cross_manifests([first, second])
        self.assertIn("family split", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
