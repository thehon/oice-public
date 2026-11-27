"""17.2a detector: the firing rule and the start extraction on hand-built frames (no log files needed)."""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("detect172a", ROOT / "eval/research/17.2a/detect.py")
det = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(det)


def frame(me, opp="NEUTRAL", opp_hp=400):
    return {"P1": {"action": me, "hp": 400}, "P2": {"action": opp, "hp": opp_hp}}


def game(*starts):
    """Each start is 'int' (interrupted) or 'whiff'; 5 idle frames between them."""
    frames = []
    for s in starts:
        frames += [frame("NEUTRAL")] * 5
        frames += [frame("STAND_D_DB_BB")] * 3
        frames += [frame("STAND_RECOV" if s == "int" else "NEUTRAL")] * 2
    return frames + [frame("NEUTRAL")] * 5


class Detect(unittest.TestCase):
    def test_starts_are_counted_with_the_delay_and_only_class_zero(self):
        frames = game("int", "whiff", "int")
        starts, length = det.starts_of_game(frames, 0)
        self.assertEqual([h for _, h in starts], [True, False, True])
        self.assertEqual(length, len(frames))
        # the first start leaves the class at frame 8 (5 idle + 3 attack), visible 14 frames later
        self.assertEqual(starts[0][0], 8 + det.DELAY)
        # a poke is another class and is not counted
        poke = [frame("NEUTRAL")] * 3 + [frame("CROUCH_A")] * 3 + [frame("STAND_RECOV")] * 2
        self.assertEqual(det.starts_of_game(poke, 0)[0], [])

    def test_seat_one_reads_player_two(self):
        frames = [{"P1": {"action": "NEUTRAL", "hp": 400}, "P2": {"action": a, "hp": 400}}
                  for a in ["NEUTRAL"] * 3 + ["STAND_D_DB_BB"] * 3 + ["STAND_RECOV"] * 2]
        self.assertEqual(len(det.starts_of_game(frames, 1)[0]), 1)
        self.assertEqual(det.starts_of_game(frames, 0)[0], [])

    def test_the_rule_needs_all_three_conditions_and_fires_at_the_first_start_that_meets_them(self):
        starts = [(100, False), (200, True), (300, True), (400, False)]
        self.assertEqual(det.fire_frame(starts, 2, 0.5, 3), 300)   # 3 resolved, 2 interrupted, 0.67
        self.assertEqual(det.fire_frame(starts, 2, 0.5, 2), 300)   # 2 resolved has 1 interrupted; 3 resolved has 2
        self.assertIsNone(det.fire_frame(starts, 3, 0.1, 2))       # only 2 interrupted ever
        self.assertIsNone(det.fire_frame(starts, 1, 0.9, 2))       # the share never reaches 0.9
        self.assertIsNone(det.fire_frame(starts, 1, 0.1, 5))       # never 5 starts
        self.assertEqual(det.fire_frame(starts, 1, 0.3, 2), 200)

    def test_the_grid_and_the_draft_reading_flags(self):
        self.assertTrue(all(m >= a for a, _, m in det.DETECTORS))
        # an EXP1-like group that always trips early and a false group that never does
        games = [("EXP1 (15.3a sim)", f"e{i}", [(50, True), (60, True), (70, True)], 1000) for i in range(5)]
        games += [("EXP1 (16.9 Java)", f"j{i}", [(50, True), (60, True), (70, True)], 1000) for i in range(5)]
        for g in det.FALSE_GROUPS:
            games += [(g, f"f{i}", [(50, False), (60, False), (70, False)], 1000) for i in range(20)]
        rows = det.table(games)
        self.assertTrue(any(r["meets_draft_reading"] for r in rows))
        # one false-switching group breaks it for every detector that fires there
        games2 = [g for g in games if g[0] != det.FALSE_GROUPS[0]] + \
            [(det.FALSE_GROUPS[0], f"t{i}", [(50, True), (60, True), (70, True)], 1000) for i in range(20)]
        self.assertFalse(any(r["meets_draft_reading"] for r in det.table(games2)))
        # late firing does not count as early: EXP1 fires at 900 of 1000
        late = [(g, n, [(300, True), (600, True), (900, True)], 1000) if g.startswith("EXP1") else (g, n, s, L)
                for g, n, s, L in games]
        self.assertFalse(any(r["meets_draft_reading"] for r in det.table(late) if r["m"] == 3 and r["a"] == 3))

    def test_whole_match_carries_state_across_rounds_and_reads_the_clock(self):
        r1 = ([(100, True), (200, False)], 1000)      # 1 interrupt in round 1
        r2 = ([(50, True)], 800)                       # a second one early in round 2
        starts, ends = det.flatten([r1, r2])
        self.assertEqual(ends, [1000, 1800])
        self.assertEqual(starts[-1], (1050, True))
        # a=2, q=0.3, m=3 needs three resolved starts and two interrupts: only round 2 can supply them
        row = det.match_row([r1, r2], (2, 0.3, 3))
        self.assertTrue(row["any"] and not row["by_r1"] and row["by_r2"])
        self.assertEqual(row["fire_frame"], 1050)
        # the same starts in one round fire in round 1
        self.assertTrue(det.match_row([([(100, True), (200, False), (300, True)], 1000)], (2, 0.3, 3))["by_r1"])
        # a start visible after round 1's last frame counts for round 2
        late = det.match_row([([(1005, True)], 1000), ([], 800)], (1, 0.1, 1))
        self.assertTrue(late["by_r2"] and not late["by_r1"])
        # a one-round match: "by round 2" is its end
        self.assertTrue(det.match_row([([(900, True)], 1000)], (1, 0.1, 1))["by_r2"])

    def test_the_logged_tables_say_what_the_readme_says(self):
        import json
        path = ROOT / "eval/research/17.2a/table.json"
        if not path.is_file():
            self.skipTest("table.json not generated")
        d = json.loads(path.read_text())
        self.assertEqual(len(d["detectors"]), len(det.DETECTORS))
        self.assertEqual(sum(r["meets_draft_reading"] for r in d["detectors"]), 0)
        whole = ROOT / "eval/research/17.2a/table_whole.json"
        if whole.is_file():
            w = json.loads(whole.read_text())
            self.assertEqual(len(w["detectors"]), len(det.DETECTORS))
            self.assertEqual(sum(r["meets_draft_reading"] for r in w["detectors"]), 0)


if __name__ == "__main__":
    unittest.main()
