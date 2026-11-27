"""16.9. dfb_context: bins, hit attribution, the TV proxy and the predicate on synthetic logs (control is logged)."""
from __future__ import annotations

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from tools import dfb_context as dc
from tools import guard_metrics as gm

MOTIONS = gm.load_motions()
DFB = MOTIONS[dc.DFB]


def fighter(action="STAND", state="STAND", hp=400, rem=0, x=100, speed_x=0, energy=100, control=True):
    return {"action": action, "state": state, "hp": hp, "remaining_frames": rem, "x": x, "speed_x": speed_x,
            "energy": energy, "projectiles": [], "left": x, "right": x + 40, "top": 0, "bottom": 100,
            "_extra": {"control": control}}


def game(ship_x=100, gap=90, ship=None, dfb_at=10, hit=True, hp_drop=40, length=60):
    """One round: the opponent starts the DFB at frame dfb_at; the ship loses hp_drop on the frame after the
    first active frame (elapsed == start_up + 1)."""
    frames = []
    hit_at = dfb_at + DFB["start_up"] + 1
    for i in range(length):
        e = i - dfb_at
        opp = fighter(x=ship_x + gap)
        if 0 <= e < DFB["frames"]:
            opp = fighter(action=dc.DFB, rem=DFB["frames"] - e, x=ship_x + gap, control=False)
        me = fighter(x=ship_x, hp=400 - (hp_drop if hit and i >= hit_at else 0), **(ship or {}))
        frames.append({"current_frame": i, "P1": me, "P2": opp})
    return {"max_hp": {"P1": 400, "P2": 400}, "character_names": {"P1": "ZEN", "P2": "ZEN"}, "stage_size": {},
            "rounds": [frames]}


class Bins(unittest.TestCase):
    def test_index_and_describe(self):
        stand = fighter()
        opp = fighter(x=190)
        self.assertEqual(dc.bin_index(stand, opp, MOTIONS), 1)  # STAND, none, not toward, 90 -> bin 1
        air = fighter(state="AIR", speed_x=5, x=100)
        self.assertEqual(dc.bin_index(air, fighter(x=300), MOTIONS), ((2 * 4 + 0) * 2 + 1) * 3 + 2)
        away = fighter(state="AIR", speed_x=-5, x=100)
        self.assertEqual(dc.bin_index(away, fighter(x=300), MOTIONS), ((2 * 4 + 0) * 2 + 0) * 3 + 2)
        stand_b = MOTIONS["STAND_B"]
        startup = fighter(action="STAND_B", rem=stand_b["frames"])  # elapsed 0, before start-up ends
        active = fighter(action="STAND_B", rem=stand_b["frames"] - stand_b["start_up"] - 1)
        recovery = fighter(action="STAND_B", rem=2)
        for ship, phase in ((startup, 1), (active, 2), (recovery, 3)):
            self.assertEqual(dc.phase_of(ship, MOTIONS), phase)
        self.assertEqual(dc.describe(dc.bin_index(stand, opp, MOTIONS)),
                         {"state": "STAND", "phase": "none", "toward": 0, "distance": "60-120"})
        self.assertEqual(dc.NBINS, 96)
        self.assertEqual(max(dc.bin_index(fighter(state="DOWN"), fighter(x=900), MOTIONS), 0), 3 * 24 + 2)


def write_log(path: Path, log):
    with gzip.open(path, "wt") as handle:
        json.dump(log, handle)


class Tables(unittest.TestCase):
    def run_tables(self, games):
        with tempfile.TemporaryDirectory() as d:
            paths = []
            for k, log in enumerate(games):
                path = Path(d) / f"g{k}.json.gz"
                write_log(path, log)
                paths.append(path)
            return dc.tables(paths, MOTIONS, 0)

    def test_hit_is_attributed_to_the_start_bin(self):
        t = self.run_tables([game(gap=90)])
        self.assertEqual(t["dfb_hits"], 1)
        self.assertEqual(t["dfb_hp_total"], 40)
        self.assertEqual(t["dfb_starts"], 1)
        row = t["bins"]["1"]
        self.assertEqual((row["hp"], row["landed"], row["starts"]), (40, 1, 1))
        self.assertAlmostEqual(row["hp_share"], 1.0)
        self.assertGreater(row["frames"], 40)
        self.assertGreater(row["opportunities"], 0)
        self.assertIsNotNone(row["usage"])

    def test_a_dfb_that_misses_is_a_start_not_a_hit(self):
        t = self.run_tables([game(hit=False)])
        self.assertEqual((t["dfb_hits"], t["dfb_starts"], t["dfb_hp_total"]), (0, 1, 0))

    def test_wake_up_and_move_class(self):
        t = self.run_tables([game(ship={"action": "RISE", "rem": 10})])
        self.assertEqual(t["wake_up_hits"], 1)

    def test_proxy_and_predicate(self):
        a = self.run_tables([game(gap=90), game(gap=90), game(gap=30)])
        b = self.run_tables([game(gap=90), game(gap=30), game(gap=30)])
        tv = dc.tv_distance(a, b)
        self.assertAlmostEqual(tv, 1 / 3, places=6)  # shares 2/3,1/3 against 1/3,2/3
        self.assertGreater(tv, dc.TV_BAR)
        self.assertAlmostEqual(dc.tv_distance(a, a), 0.0)
        pred = dc.predicate(a, b)
        self.assertTrue(pred["met"])
        self.assertEqual(len(pred["bins"]), 2)
        table = dc.search_table(pred)
        self.assertEqual(len(table), 96)
        self.assertTrue(all(0.0 <= x <= 1.0 for x in table))
        self.assertGreater(sum(1 for x in table if x > 0), 0)


if __name__ == "__main__":
    unittest.main()
