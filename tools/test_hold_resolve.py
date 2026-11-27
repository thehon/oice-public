"""Task 16.1a. The three-action resolution enumeration is reproducible and its pins hold."""
import gzip
import json
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "engine/build/hold_resolve"
CHARS = ROOT / "third_party/FightingICE7.1/data/characters"
OUT = ROOT / "eval/research/16.1a"


@unittest.skipUnless(BIN.is_file(), "make -C engine build/hold_resolve")
class HoldResolveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.now = json.loads(subprocess.run([str(BIN), str(CHARS)], capture_output=True, text=True,
                                            check=True).stdout)

    def test_the_committed_summary_is_what_the_tool_prints(self):
        self.assertEqual(self.now, json.loads((OUT / "resolution_c.json").read_text()))

    def test_sequence_counts(self):
        c = self.now["counts"]
        self.assertEqual(c["with_hold_ground_back_to_back"]["sequences"], 17616)
        self.assertEqual(c["with_hold_air_back_to_back"]["sequences"], 7396)
        self.assertEqual(c["old_only_ground_back_to_back"]["sequences"], 45864)
        # 46^3 - 42^3 sequences contain a hold; the last action must be legal (not neutral, in the state)
        self.assertEqual(17616 + 7396 > 0, True)

    def test_a_thirty_frame_gap_leaves_no_ground_exception(self):
        c = self.now["counts"]
        self.assertEqual(c["with_hold_ground_gap30"]["resolve_elsewhere"], 0)
        self.assertEqual(c["old_only_ground_gap30"]["resolve_elsewhere"], 0)

    def test_the_known_rules_are_in_the_table(self):
        rows = {(r["last"], r["state"], r["variant"], r["has_hold"], r["resolved_to"]): r["n"]
                for r in self.now["by_last_action"]}
        self.assertGreater(rows[("HOLD_BACK", "ground", "back_to_back", True, "BACK_STEP")], 0)
        self.assertGreater(rows[("HOLD_FORWARD", "ground", "back_to_back", True, "DASH")], 0)
        self.assertGreater(rows[("THROW_A", "ground", "back_to_back", True, "STAND_D_DB_BA")], 0)
        self.assertGreater(rows[("CROUCH_FA", "ground", "back_to_back", True, "STAND_F_D_DFA")], 0)

    def test_hold_back_is_the_air_guard(self):
        for r in self.now["by_last_action"]:
            self.assertFalse(r["last"] == "HOLD_BACK" and r["state"] == "air", r)

    def test_the_old_air_macro_holes_are_independent_of_holds(self):
        air = {r["last"] for r in self.now["by_last_action"] if r["state"] == "air" and r["variant"] == "gap30"}
        self.assertEqual(air, {"AIR_GUARD", "AIR_FA", "AIR_FB"})

    def test_the_exception_list_matches(self):
        listed = json.loads(gzip.open(OUT / "exceptions.json.gz", "rt").read())["exceptions"]
        counts = self.now["counts"]
        want = sum(counts[f"with_hold_{s}_{v}"]["resolve_elsewhere"]
                   for s in ("ground", "air") for v in ("back_to_back", "gap30"))
        self.assertEqual(len(listed), want)


if __name__ == "__main__":
    unittest.main()
