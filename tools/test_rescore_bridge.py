"""Historical stdout rescoring. Synthetic logs only; research files stay untouched."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from tools.bridge_scoring import SCORING_CONTRACT
from tools.rescore_bridge import PARSER_VERSION, main, rescore


def _log(games):
    lines = [
        "Oct 18, 2026 9:53:54 AM gamescene.Play processingRoundEnd",
        "INFO: Round Duration: 12.290 seconds (Expected 16.283)",
        "total step: 963",
        "mean processing time:4.442367601246106",
    ]
    for triples in games:
        for p1_hp, p2_hp, frames in triples:
            lines.append("INFO: noise before a round")
            lines.append(str(p1_hp))
            lines.append(str(p2_hp))
            lines.append(str(frames))
            lines.append("Oct 18, 2026 9:54:07 AM gamescene.Play processingRoundEnd")
    return "\n".join(lines) + "\n"


def _row(triples, self_index=0, perf=True):
    margins = []
    frames = 0
    for p1_hp, p2_hp, elapsed in triples:
        own = p1_hp if self_index == 0 else p2_hp
        other = p2_hp if self_index == 0 else p1_hp
        margins.append(own - other)
        frames += elapsed
    final = margins[-1]
    row = {
        "hp_diff": final,
        "hp_diff_sum": float(sum(margins)),
        "episode_length": float(frames),
    }
    if perf:
        if final > 0:
            row["perf"] = 1.0
        elif final < 0:
            row["perf"] = 0.0
        else:
            row["perf"] = 0.5
    return row


def _write(directory, games, self_index=0):
    log = directory / "stdout.log"
    rows = directory / "games.jsonl"
    log.write_text(_log(games), encoding="utf-8")
    rows.write_text(
        "".join(json.dumps(_row(game, self_index)) + "\n" for game in games),
        encoding="utf-8")
    return log, rows


# Seat 0 margins +10, -4, +3: one match win. Second game is three losses.
_GAMES = [
    [(110, 100, 900), (50, 54, 800), (40, 37, 700)],
    [(0, 20, 500), (0, 30, 600), (0, 40, 700)],
]


class RescoreBridgeTest(unittest.TestCase):
    def test_noise_and_triplets_reconcile_before_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log, rows = _write(root, _GAMES)
            log_sha = hashlib.sha256(log.read_bytes()).hexdigest()
            rows_sha = hashlib.sha256(rows.read_bytes()).hexdigest()
            output = root / "derived.json"
            report = rescore(log, rows, output, 0, 3)
            self.assertIn(str(log.resolve()), output.read_text(encoding="utf-8"))
        self.assertEqual(report["parser_version"], PARSER_VERSION)
        self.assertEqual(report["parser_version"], 1)
        self.assertEqual(report["scoring_contract"], dict(SCORING_CONTRACT))
        self.assertEqual(report["validation"]["games"], 2)
        self.assertEqual(report["validation"]["round_records"], 6)
        self.assertEqual(report["validation"]["integers"], 18)
        self.assertEqual(report["validation"]["hp_diff_sum_matches"], 2)
        self.assertEqual(report["validation"]["hp_diff_matches"], 2)
        self.assertEqual(report["validation"]["episode_length_matches"], 2)
        self.assertEqual(report["counts"]["round_wins"], 2)
        self.assertEqual(report["counts"]["match_wins"], 1)
        self.assertEqual(report["counts"]["match_losses"], 1)
        self.assertEqual(report["self_index"], 0)
        self.assertEqual(report["sources"]["log"]["sha256"], log_sha)
        self.assertEqual(report["sources"]["rows"]["sha256"], rows_sha)
        self.assertEqual(report["results"]["match_win_rate"]["value"], 0.5)
        self.assertEqual(report["results"]["match_win_rate"]["n"], 2)
        self.assertIn("mean", report["results"]["hp_differential"])

    def test_truncated_log_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log, rows = _write(root, _GAMES)
            lines = log.read_text(encoding="utf-8").splitlines()
            for index in range(len(lines) - 1, -1, -1):
                if lines[index].strip().lstrip("-").isdigit():
                    del lines[index]
                    break
            log.write_text("\n".join(lines) + "\n", encoding="utf-8")
            output = root / "derived.json"
            with self.assertRaises(ValueError) as caught:
                rescore(log, rows, output, 0, 3)
            self.assertIn("truncated", str(caught.exception))
            self.assertFalse(output.exists())

    def test_unexpected_integer_line_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log, rows = _write(root, _GAMES)
            log.write_text(log.read_text(encoding="utf-8") + "+15\n", encoding="utf-8")
            output = root / "derived.json"
            with self.assertRaises(ValueError) as caught:
                rescore(log, rows, output, 0, 3)
            self.assertIn("unexpected integer line", str(caught.exception))
            self.assertFalse(output.exists())

    def test_swapped_seat_does_not_match_the_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log, rows = _write(root, _GAMES, self_index=0)
            output = root / "derived.json"
            with self.assertRaises(ValueError) as caught:
                rescore(log, rows, output, 1, 3)
            self.assertIn("hp_diff_sum mismatch", str(caught.exception))
            self.assertFalse(output.exists())
            flipped, flipped_rows = _write(root, _GAMES, self_index=1)
            flipped_out = root / "seat1.json"
            report = rescore(flipped, flipped_rows, flipped_out, 1, 3)
        self.assertEqual(report["self_index"], 1)
        self.assertEqual(report["counts"]["round_wins"], 4)
        self.assertEqual(report["counts"]["match_wins"], 1)
        self.assertEqual(report["counts"]["match_losses"], 1)

    def test_hp_and_duration_mismatches_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log, rows = _write(root, _GAMES)
            games = [json.loads(line) for line in rows.read_text(encoding="utf-8").splitlines()]
            games[0]["hp_diff_sum"] = float(games[0]["hp_diff_sum"]) + 1.0
            rows.write_text("".join(json.dumps(game) + "\n" for game in games), encoding="utf-8")
            output = root / "derived.json"
            with self.assertRaises(ValueError) as caught:
                rescore(log, rows, output, 0, 3)
            self.assertIn("hp_diff_sum mismatch", str(caught.exception))
            games[0]["hp_diff_sum"] = float(games[0]["hp_diff_sum"]) - 1.0
            games[1]["episode_length"] = float(games[1]["episode_length"]) + 5.0
            rows.write_text("".join(json.dumps(game) + "\n" for game in games), encoding="utf-8")
            with self.assertRaises(ValueError) as caught:
                rescore(log, rows, output, 0, 3)
            self.assertIn("episode_length mismatch", str(caught.exception))
            self.assertFalse(output.exists())

    def test_existing_output_and_input_paths_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log, rows = _write(root, _GAMES)
            output = root / "derived.json"
            output.write_text("keep\n", encoding="utf-8")
            with self.assertRaises(ValueError) as caught:
                rescore(log, rows, output, 0, 3)
            self.assertIn("refusing to overwrite existing", str(caught.exception))
            self.assertEqual(output.read_text(encoding="utf-8"), "keep\n")
            with self.assertRaises(ValueError) as caught:
                rescore(log, rows, log, 0, 3)
            self.assertIn("refusing to overwrite input", str(caught.exception))
            with self.assertRaises(ValueError) as caught:
                rescore(log, rows, rows, 0, 3)
            self.assertIn("refusing to overwrite input", str(caught.exception))
            self.assertTrue(log.read_text(encoding="utf-8").startswith("Oct 18"))

    def test_cli_writes_a_new_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log, rows = _write(root, _GAMES)
            output = root / "derived.json"
            main(["--log", str(log), "--rows", str(rows), "--output", str(output),
                  "--self-index", "0", "--rounds", "3"])
            report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["kind"], "eval_bridge_derived_rescore")
        self.assertEqual(report["counts"]["match_wins"], 1)


if __name__ == "__main__":
    unittest.main()
