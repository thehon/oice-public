"""14P.4e Part 3a. One plain cell, one searched cell, and the argv the binary sees."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import eval_cell  # noqa: E402
import eval_match  # noqa: E402

S45 = ROOT / "eval/bridge_checkpoints/s45a-ctl-d14-s131/0000000099614720.bin"
S43 = ROOT / "eval/bridge_checkpoints/s43a-atk-ship_plain-L1-s111/0000000099614720.bin"


def margins(path: Path, self_index: int) -> list[int]:
    sys.path.insert(0, str(ROOT / "eval/research/14.5b"))
    import eval_summary
    return eval_summary.margins(path, self_index)


class CellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not S45.is_file() or not S43.is_file():
            raise unittest.SkipTest("s45a and s43a checkpoints are not on this machine")
        cls.binary = eval_cell.ensure_binary()

    def test_dry_run_lists_the_s45_cells(self):
        script = ROOT / "eval/research/14P.4e/sim-run.sh"
        result = subprocess.run(["bash", str(script)], cwd=ROOT, check=True, text=True,
                                capture_output=True, env={"DRY": "1", "PATH": "/usr/bin:/bin"})
        self.assertIn("cells 320", result.stdout)
        self.assertIn("not launched", result.stdout)
        self.assertIn("s-s45a-s43a-p1|--weights", result.stdout)
        self.assertIn("--seat 1", result.stdout)
        self.assertIn("--search-lead 1", result.stdout)

    def test_refuses_a_nonempty_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "already").write_text("x")
            with self.assertRaises(SystemExit):
                eval_cell.play(self.binary, S45, S43, 1, 14, 0, None, None, None, None, out)

    def test_search_tokens_are_on_the_argv(self):
        argv = eval_cell.command(
            self.binary, S45, S43, 10, 14, 1, "3,4,16", 4, 2, 1)
        text = " ".join(argv)
        self.assertIn("--search 3,4,16", text)
        self.assertIn("--honest 4", text)
        self.assertIn("--search-threads 2", text)
        self.assertIn("--search-lead 1", text)
        self.assertIn("--seat 1", text)
        self.assertIn("--print-rounds", text)

    def test_guard_flags_and_the_guard_line(self):
        """16.5: the flags reach env_eval only when on; the GUARD line is read into the header."""
        off = " ".join(eval_cell.command(self.binary, S45, S43, 1, 14, 0, "3,4,16", 4, 2, 1))
        self.assertNotIn("--search-guard", off)
        on = " ".join(eval_cell.command(self.binary, S45, S43, 1, 14, 0, "3,4,16", 4, 2, 1,
                                        search_guard=1, search_crn=1))
        self.assertIn("--search-guard 1 --search-crn 1", on)
        got = eval_cell.parse_guard("x\nGUARD guard 1 crn 1 decisions 200 candidates 190 chosen 20 gap_sum -900 gap_n 190\n")
        self.assertEqual((got["decisions"], got["chosen"], got["gap_sum"], got["guard_share"]), (200, 20, -900, 0.1))
        self.assertIsNone(eval_cell.parse_guard("WORK frames 1\n"))
        text = "HEADER 3 3600 14 4 ZEN ZEN 1 0 frame search off\nGUARD guard 0 crn 1 decisions 1 candidates 0 chosen 0 gap_sum 0 gap_n 0\n"
        self.assertEqual(eval_cell.rows_from_stdout(text, 0)[1], [])

    def test_plain_matches_eval_match_and_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "plain"
            eval_cell.play(self.binary, S45, S43, 1, 14, 0, None, None, None, None, out)
            got = margins(out / "checkpoint.jsonl", 0)
            _header, records = eval_match.run_match(
                self.binary, str(S45), str(S43), 1, 14, "ZEN", "ZEN")
            self.assertEqual(got, [int(records[0]["hp_diff_sum"])])
            self.assertEqual(len(got), 1)

    def test_detector_leaves_the_scores_alone_and_writes_counts(self):
        """16.2: tracing the first game must not change any score; the 26 MB traces are removed."""
        with tempfile.TemporaryDirectory() as tmp:
            plain, traced = Path(tmp) / "plain", Path(tmp) / "traced"
            eval_cell.play(self.binary, S45, S43, 2, 14, 1, None, None, None, None, plain)
            header = eval_cell.play(self.binary, S45, S43, 2, 14, 1, None, None, None, None, traced, detector=1)
            self.assertEqual((plain / "checkpoint.jsonl").read_text(), (traced / "checkpoint.jsonl").read_text())
            self.assertFalse((traced / "trace").exists())
            data = json.loads((traced / "detector.json").read_text())
            self.assertEqual((data["episodes"], data["seat"], data["hold_decisions"]), (1, 1, 0))
            self.assertGreater(data["decisions"], 0)
            self.assertIn("blocked", data["counts"])
            self.assertEqual(header["detector"]["episodes"], 1)
            with self.assertRaises(SystemExit):
                eval_cell.play(self.binary, S45, S43, 1, 14, 0, None, None, None, None, Path(tmp) / "x", detector=2)

    def test_seat_one_scores_the_arm(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "seat1"
            eval_cell.play(self.binary, S45, S43, 1, 14, 1, None, None, None, None, out)
            row = json.loads((out / "checkpoint.jsonl").read_text().splitlines()[0])
            self.assertEqual(row["self_index"], 1)
            scored = margins(out / "checkpoint.jsonl", 1)
            self.assertEqual(scored, [row["hp_diff_sum"]])
            own = sum(record["remaining_hps"][1] - record["remaining_hps"][0]
                      for record in row["round_results"])
            self.assertEqual(own, row["hp_diff_sum"])

    def test_extend_rules_and_disabled_work(self):
        subprocess.run([str(self.binary), "--search-extend-self-test"], cwd=ROOT, check=True)
        with tempfile.TemporaryDirectory() as tmp:
            plain = Path(tmp) / "off"
            longer = Path(tmp) / "on"
            eval_cell.play(self.binary, S45, S43, 1, 14, 0, "3,1,4", 1, 1, 0, plain)
            off = json.loads((plain / "header.json").read_text())
            self.assertEqual(off["work"]["extended"], 0)
            self.assertEqual(off["work"]["endpoint_sum"], off["work"]["decisions"] * 4)
            self.assertGreater(off["work"]["frames"], 0)
            again = Path(tmp) / "off2"
            eval_cell.play(self.binary, S45, S43, 1, 14, 0, "3,1,4", 1, 1, 0, again)
            self.assertEqual(
                (plain / "checkpoint.jsonl").read_text(),
                (again / "checkpoint.jsonl").read_text())
            eval_cell.play(
                self.binary, S45, S43, 1, 14, 0, "3,1,4", 1, 1, 0, longer, "4,16")
            on = json.loads((longer / "header.json").read_text())
            self.assertEqual(on["extend"], "4,16")
            self.assertIn("--search-extend 4,16", " ".join(on["argv"]))
            self.assertGreater(on["work"]["extended"], 0)
            self.assertGreater(on["work"]["frames"], off["work"]["frames"])
            self.assertGreaterEqual(on["work"]["endpoint_sum"], on["work"]["decisions"] * 4)
            margins(longer / "checkpoint.jsonl", 0)

    def test_searched_header_carries_lead_and_scores(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "search"
            eval_cell.play(
                self.binary, S45, S43, 1, 14, 0, "3,4,16", 4, 2, 1, out)
            header = json.loads((out / "header.json").read_text())
            self.assertEqual(header["search"]["lead"], 1)
            self.assertEqual(header["search"]["honest"], 4)
            self.assertEqual(header["search"]["threads"], 2)
            joined = " ".join(header["argv"])
            self.assertIn("--search-lead 1", joined)
            got = margins(out / "checkpoint.jsonl", 0)
            self.assertEqual(len(got), 1)


if __name__ == "__main__":
    unittest.main()
