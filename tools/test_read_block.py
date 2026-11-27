"""Task 16.10a acceptance 4: the block computed from real Java logs equals a hand count, and an outcome appears only
after its deciding frame plus the delay. Five EXP1 logs (eval/research/16.9/exp1logs, 16.9 step 1) and five Thunder2021
logs (eval/research/16.7/final, B-S-Thunder2021); skipped where the logs are not on the machine."""
import unittest
from pathlib import Path

from bridge.fice import Engine
from tools import guard_metrics as gm
from tools import read_block_logs as rb

ROOT = Path(__file__).resolve().parent.parent
EXP1 = ROOT / "eval/research/16.9/exp1logs/logs/X1-S"
THUNDER = ROOT / "eval/research/16.7/final/logs/B-S-Thunder2021"
DELAY = 14


def rounds_of(path):
    return [r for r in gm.load_json_auto(path)["rounds"] if r]


class SyntheticTest(unittest.TestCase):
    def frame(self, mine, theirs="STAND", hp=100):
        return {"P1": {"action": mine, "hp": 400}, "P2": {"action": theirs, "hp": hp}}

    def test_hand_count_outcomes(self):
        f = self.frame
        rounds = [[f("STAND"), f("STAND_D_DB_BB"), f("STAND_D_DB_BB"), f("STAND_RECOV"),          # interrupted
                   f("STAND_D_DB_BB"), f("STAND_D_DB_BB", hp=90), f("STAND"),                     # landed
                   f("STAND_D_DB_BB"), f("STAND_D_DB_BB", "STAND_GUARD_RECOV", 90), f("STAND"),   # blocked
                   f("CROUCH_A", hp=90), f("STAND_B", hp=90), f("STAND", hp=90)]]                 # poke, whiffed
        got = [(c, o) for _r, _i, c, o, _e in rb.hand_count(rounds)]
        self.assertEqual(got, [(0, "interrupted"), (0, "landed"), (0, "blocked"), (2, "whiffed")])


@unittest.skipUnless(EXP1.is_dir() and THUNDER.is_dir(), "needs the 16.9 EXP1 logs and the 16.7 Thunder2021 logs")
class LogTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = Engine()

    def check(self, path):
        rounds = rounds_of(path)
        resolved = rb.hand_count(rounds)
        blocks = rb.c_block(self.engine, rounds, DELAY)
        # End of game: the engine's counts and shares are the hand count's.
        # (A start left open by the game's last round is never closed: no next round, no empty frame.)
        want = rb.shares([x for x in resolved if not (x[4] and x[0] == len(rounds) - 1)])
        got = blocks[-1][2][:15]
        for a, b in zip(want, got):
            self.assertAlmostEqual(a, b, places=5, msg=str(path))
        # The delay: at delayed index t of round r the block holds the starts whose deciding frame index d has
        # d + DELAY <= t (a start decided at the round's last frame is held back the same way).
        checked = 0
        for r, t, block in blocks:
            if t % 7 and t != DELAY:
                continue
            # A start that only ends with the round is counted when the next round's first empty frame arrives.
            seen = [i for i, item in enumerate(resolved)
                    if item[0] < r or (item[0] == r and not item[4] and item[1] + DELAY <= t)]
            want = rb.shares(resolved, upto=len(seen))
            for a, b in zip(want, block[:15]):
                self.assertAlmostEqual(a, b, places=5, msg=f"{path} round {r} delayed index {t}")
            checked += 1
        self.assertGreater(checked, 100)
        return resolved

    def test_exp1_logs(self):
        total = []
        for path in sorted(EXP1.glob("game-*.json.gz"))[:5]:
            total += self.check(path)
        kinds = {item[3] for item in total}
        self.assertGreaterEqual(len(total), 20)
        self.assertTrue({"interrupted", "landed", "whiffed"} <= kinds, kinds)

    def test_thunder_logs(self):
        total = []
        for path in sorted(THUNDER.glob("*.json*"))[:5]:
            total += self.check(path)
        self.assertGreaterEqual(len(total), 20)
        # Thunder2021 rarely interrupts the ship's DBBB (6%): the log counts agree with the engine's all the same.


class WireGapTest(unittest.TestCase):
    """The bridge's tracker counts frames it never saw (the real-time agent skips frames it is late for)."""

    def test_skipped_frames_are_counted_and_drop_the_start_in_flight(self):
        import gzip
        import json
        from bridge.test_fice import delayed_frame
        eng = Engine()
        with gzip.open(ROOT / "fixtures/smoke/agent_P1.jsonl.gz", "rt", encoding="utf-8") as stream:
            calls = [json.loads(line) for line in stream if '"delayed"' in line]
        wires = []
        for record in calls[:60]:
            frame = delayed_frame(record)
            if not frame.empty_flag:
                wires.append(eng.pack(frame, 600))
        self.assertGreater(len(wires), 20)
        state = eng.read_new()
        for wire in wires[:10]:
            eng.read_update(state, wire, 0)
        self.assertEqual(eng.read_gaps(state), 0)
        for wire in wires[10:]:
            eng.read_update(state, wire, 0)
        self.assertEqual(eng.read_gaps(state), 0)
        # Skip three: the tracker sees frame numbers jump.
        state = eng.read_new()
        for wire in wires[:5] + wires[8:12]:
            eng.read_update(state, wire, 0)
        self.assertEqual(eng.read_gaps(state), 3)
        # The v8 row the bridge builds: v3's 264 floats, then the tracker's block; no tracker is an error.
        wire = wires[11]
        row = list(eng.obs(wire, 0, spec=8, read=state))
        self.assertEqual(row[:264], list(eng.obs(wire, 0))[:264])
        self.assertEqual(row[264:280], eng.read_fill(state))
        with self.assertRaises(ValueError):
            eng.obs(wire, 0, spec=8)
        # The same frame twice is ignored, not a gap.
        eng.read_update(state, wires[11], 0)
        self.assertEqual(eng.read_gaps(state), 3)


if __name__ == "__main__":
    unittest.main()
