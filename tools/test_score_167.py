"""16.7. The outcome classifier and the descriptive scorer on synthetic per-frame logs (no Java, no replay)."""
from __future__ import annotations

import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from tools import guard_metrics as gm
from tools import guard_outcomes as go

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("score167", ROOT / "eval/research/16.7/score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)
MOTIONS = gm.load_motions()


def fighter(action="STAND", state="STAND", hp=400, rem=0, x=100, keys=(), control=True):
    out = {"action": action, "state": state, "hp": hp, "remaining_frames": rem, "x": x, "projectiles": [],
           "left": x, "right": x + 40, "top": 0, "bottom": 100,
           "key_left": "key_left" in keys, "key_right": "key_right" in keys, "key_down": "key_down" in keys,
           "_extra": {"control": control}}
    return out


def frames(spec):
    """spec: list of (me kwargs, opp kwargs) per frame."""
    return [{"current_frame": i, "P1": fighter(**a), "P2": fighter(**{"x": 300, **b})} for i, (a, b) in enumerate(spec)]


def idle(n):
    return [({}, {}) for _ in range(n)]


def attack_frames(action, start_at, n):
    """The opponent runs `action` from frame start_at: remaining_frames counts down so elapsed passes StartUp."""
    motion = MOTIONS[action]
    out = []
    for i in range(n):
        e = i - start_at
        if 0 <= e < motion["frames"]:
            out.append({"action": action, "state": "AIR" if action.startswith("AIR_") else "STAND",
                        "rem": motion["frames"] - e})
        else:
            out.append({})
    return out


class Classify(unittest.TestCase):
    def test_move_class(self):
        for name, cls in (("STAND_B", "poke"), ("CROUCH_FA", "poke"), ("AIR_DB", "jump_normal"),
                          ("STAND_D_DF_FB", "special"), ("AIR_D_DB_BB", "special"), ("STAND_D_DF_FC", "super"),
                          ("THROW_A", "throw"), ("NEUTRAL", "other")):
            self.assertEqual(go.move_class(name), cls, name)

    def test_block_hit_throw_events(self):
        spec = idle(30)
        # frame 10: we enter STAND_GUARD_RECOV and lose 3 (chip) while the opponent's STAND_B is active
        opp = attack_frames("STAND_B", 4, 30)
        mine = [{} for _ in range(30)]
        for i in range(10, 16):
            mine[i] = {"action": "STAND_GUARD_RECOV", "hp": 397, "rem": 10}
        for i in range(16, 30):  # then a hit of 10 from the same attack type, low HP afterwards
            mine[i] = {"hp": 387}
        f = frames(list(zip(mine, opp)))
        events, ledger = go.round_events(f, 0, MOTIONS)
        kinds = [e["kind"] for e in events]
        self.assertEqual(kinds[0], "blocked")
        self.assertEqual(sum(l for l, _ in ledger.values()), 13)
        # a throw
        t = idle(20)
        t = [({"action": "THROW_SUFFER", "hp": 380} if i >= 8 else {}, {"action": "THROW_A"} if i >= 6 else {})
             for i in range(20)]
        events, ledger = go.round_events(frames(t), 0, MOTIONS)
        self.assertEqual([e["kind"] for e in events], ["thrown"])
        self.assertEqual(ledger[8][1], "throw")

    def test_hit_type_names(self):
        for action, kind in (("STAND_B", "hit_overhead"), ("STAND_FB", "hit_mid"), ("CROUCH_B", "hit_low")):
            opp = attack_frames(action, 2, 40)
            motion = MOTIONS[action]
            at = 2 + motion["start_up"] + 1
            mine = [({"hp": 400} if i < at else {"hp": 390}) for i in range(40)]
            events, _ = go.round_events(frames(list(zip(mine, opp))), 0, MOTIONS)
            self.assertEqual(events[0]["kind"], kind, action)

    def test_outcomes(self):
        # nothing
        res = go.decision_outcome(frames(idle(60)), 5, [], [], 0)
        self.assertEqual(res["outcome"], "nothing")
        # whiff, then punished or not
        opp = attack_frames("STAND_A", 8, 60)
        f = frames(list(zip([{} for _ in range(60)], opp)))
        starts = go.opponent_attack_starts(f, 0, MOTIONS)
        self.assertTrue(starts)
        self.assertEqual(go.decision_outcome(f, 5, [], starts, 0)["outcome"], "whiff_unpunished")
        hurt = [({}, dict(o, hp=390) if i >= 20 else o) for i, o in enumerate(opp)]
        f2 = frames(hurt)
        res = go.decision_outcome(f2, 5, [], go.opponent_attack_starts(f2, 0, MOTIONS), 0)
        self.assertEqual(res["outcome"], "whiff_punished")
        self.assertEqual(res["hp_dealt"], 10)
        # an event inside the window wins; outside it does not
        ev = [{"i": 20, "kind": "blocked", "lost": 2, "attacker": "STAND_A", "atype": 1}]
        self.assertEqual(go.decision_outcome(f, 5, ev, starts, 0)["outcome"], "blocked")
        self.assertEqual(go.decision_outcome(f, 5, [dict(ev[0], i=50)], [], 0)["outcome"], "nothing")

    def test_offered_rule_and_key_check(self):
        grounded = frames(idle(10))
        air = frames([({}, {"state": "AIR"}) for _ in range(10)])
        row = {"fn": 3 - go.FRAME_LAG, "legal_back": 1, "legal_down_back": 0}
        self.assertTrue(go.offered_by_rule(row, air, 0))
        self.assertTrue(go.offered_by_rule(row, grounded, 0))  # the fallback, as the search does
        self.assertFalse(go.offered_by_rule(dict(row, legal_back=0), grounded, 0))
        self.assertTrue(go.offered_by_rule(dict(row, legal_down_back=1), grounded, 0))
        held = frames([({"keys": ("key_down",)} if 0 <= i <= 9 else {}, {}) for i in range(12)])
        base = {"game": 0, "round": 0, "fn": -go.FRAME_LAG}
        rows = [dict(base, action=43), dict(base, action=42)]
        got = go.key_check(rows, {(0, 0): held})
        self.assertEqual((got["checked"], got["held"]), (2, 1))

    def test_wilson(self):
        lo, hi = go.wilson(50, 100)
        self.assertTrue(0.39 < lo < 0.41 and 0.59 < hi < 0.61)
        self.assertEqual(go.wilson(0, 0), [None, None])


def write_gz(path: Path, obj, lines=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        if lines:
            handle.write("".join(json.dumps(x) + "\n" for x in obj))
        else:
            json.dump(obj, handle)


def java_log(guard_at=None):
    rounds = []
    for _ in range(3):
        spec = [({"hp": 400}, {"hp": 400}) for _ in range(60)]
        spec = [(dict(a), dict(b)) for a, b in spec]
        if guard_at is not None:
            for j in range(0, 4):
                spec[guard_at + j][0]["keys"] = ("key_down", "key_left")
        for i in range(40, 60):  # the opponent takes 20 HP late in the round
            spec[i][1]["hp"] = 380
        rounds.append(frames(spec))
    return {"max_hp": {"P1": 400, "P2": 400}, "character_names": {"P1": "ZEN", "P2": "ZEN"}, "stage_size": {},
            "rounds": rounds}


def results_row(margin):
    return {"hp_diff_sum": float(margin), "match_outcome": "win" if margin > 0 else "loss",
            "round_results": [{"round_index": k, "remaining_hps": [300, 280], "elapsed_frames": 60} for k in range(3)]}


class Scorer(unittest.TestCase):
    def build(self, tmp: Path, late=0.0):
        for arm in ("S", "G"):
            cell = f"B-{arm}-Thunder2021"
            (tmp / "ck" / cell).mkdir(parents=True)
            (tmp / "ck" / cell / "Thunder2021.jsonl").write_text(
                "".join(json.dumps(results_row(m)) + "\n" for m in (30, -10)))
            (tmp / "reports").mkdir(exist_ok=True)
            (tmp / "reports" / f"{cell}.json").write_text(json.dumps(
                {"latency": {"n": 1000, "over_16_67_ms": int(1000 * late), "p99_ms": 12.0, "p50_ms": 5.0,
                             "max_ms": 20.0}}))
            rows = []
            for game in (0, 1):
                write_gz(tmp / "logs" / cell / f"game-{game + 1:03d}.json.gz",
                         java_log(guard_at=10 if arm == "G" else None))
                for rnd in (0, 1, 2):
                    rows.append({"game": game, "round": rnd, "fn": 10 - go.FRAME_LAG, "action": 43 if arm == "G" else 3,
                                 "legal_back": 0, "legal_down_back": 1, "offered": 1 if arm == "G" else 0,
                                 "chosen": 1 if arm == "G" else 0})
            write_gz(tmp / "dec" / f"{cell}.jsonl.gz", rows, lines=True)

    def test_groups_and_part_b(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self.build(tmp)
            out = score.score(tmp, None)
        s = out["groups"]["B S Thunder2021"]
        self.assertEqual((s["games"], s["wins"], s["losses"], s["hp_positive"]), (2, 1, 1, 1))
        self.assertAlmostEqual(s["late_share"], 0.0)
        self.assertEqual(s["frame_metrics"]["rounds"], 6)
        self.assertEqual(s["frame_metrics"]["round_timeouts"], 6)
        self.assertEqual(s["frame_metrics"]["per_game"]["dealt"], 60.0)  # 3 rounds x 20
        b = out["part_b_guard_outcomes"]["Thunder2021"]
        self.assertEqual(b["G_guards_chosen"]["n"], 6)
        self.assertEqual(b["G_guards_chosen"]["outcomes"]["whiff_unpunished"]["n"] +
                         b["G_guards_chosen"]["outcomes"]["nothing"]["n"], 6)
        self.assertEqual(b["S_on_offered_decisions"]["n"], 6)  # S's rows offer a legal guard too
        self.assertEqual(b["key_check_G"], {"checked": 6, "held": 6, "share": 1.0})
        self.assertEqual(b["offered_rule_agrees_with_search"], 1.0)
        self.assertIn("G_minus_S", out["part_b_damage_dealt_per_game"]["Thunder2021"])
        self.assertTrue(any("A-sync-167" in p for p in out["partial"]))  # a missing group is listed, not filled

    def test_late_s_cell_is_invalid(self):
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d)
            self.build(tmp, late=0.02)
            out = score.score(tmp, None)
        group = out["groups"]["B S Thunder2021"]
        self.assertEqual(group["invalid"][0]["cell"], "B-S-Thunder2021")


if __name__ == "__main__":
    unittest.main()
