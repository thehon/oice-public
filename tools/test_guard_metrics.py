"""Task 16.0a. Guard detector, contact range, and the unchanged poke path."""
import copy
import gzip
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools import guard_metrics as gm
from tools import position_archive as archive

MOTIONS = gm.load_motions()
STAND_B = MOTIONS["STAND_B"]  # StartUp 5, Active 3, frames 23


def _fighter(action="STAND", rem=10, hp=400, control=True, projectiles=None, box=(100, 140)):
    return {
        "action": action, "remaining_frames": rem, "hp": hp, "state": "STAND",
        "left": box[0], "right": box[1], "top": 100, "bottom": 300,
        "projectiles": projectiles or [], "_extra": {"control": control},
    }


def _frame(t, me, opp):
    return {"current_frame": t, "P1": me, "P2": opp}


def _attack_at(elapsed, action="STAND_B"):
    motion = MOTIONS[action]
    return _fighter(action, rem=motion["frames"] - elapsed, control=False)


def _count(frames, **kw):
    return gm.analyse_rounds([frames], 0, MOTIONS, **kw)


class DetectorTest(unittest.TestCase):
    def test_one_frame_guard_on_first_active_frame_counts(self):
        su = STAND_B["start_up"]
        frames = [
            _frame(0, _fighter(), _attack_at(su - 1)),
            _frame(1, _fighter("STAND_GUARD", control=True), _attack_at(su)),
            _frame(2, _fighter(), _attack_at(su + 1)),
        ]
        counts = _count(frames)
        self.assertEqual(counts["secondary_opportunities"], 1)
        self.assertEqual(counts["secondary_guarding"], 1)
        self.assertEqual(counts["guard_runs"], {"1": 1})
        self.assertEqual(counts["guard_frames"], 1)
        self.assertEqual(counts["blocked"], 0)

    def test_guard_recov_is_not_a_guard(self):
        su = STAND_B["start_up"]
        frames = [
            _frame(0, _fighter(), _attack_at(su - 1)),
            _frame(1, _fighter("STAND_GUARD_RECOV", rem=6, control=True), _attack_at(su)),
        ]
        counts = _count(frames)
        self.assertEqual(counts["secondary_opportunities"], 1)
        self.assertEqual(counts["secondary_guarding"], 0)
        self.assertEqual(counts["guard_frames"], 0)
        self.assertEqual(counts["guard_runs"], {})

    def test_blocked_hit_counts_once_and_a_reblock_counts_again(self):
        su = STAND_B["start_up"]
        frames = [
            _frame(0, _fighter("STAND_GUARD"), _attack_at(su)),
            _frame(1, _fighter("STAND_GUARD_RECOV", rem=6, control=False), _attack_at(su + 1)),
            _frame(2, _fighter("STAND_GUARD_RECOV", rem=5, control=False), _attack_at(su + 2)),
            _frame(3, _fighter("STAND_GUARD_RECOV", rem=4, control=False), _attack_at(su + 3)),
            # remaining_frames jumps up while already in recovery: a second block.
            _frame(4, _fighter("STAND_GUARD_RECOV", rem=6, control=False), _attack_at(su)),
        ]
        counts = _count(frames)
        self.assertEqual(counts["blocked"], 2)
        self.assertEqual(counts["hit_free"] + counts["hit_committed"], 0)
        self.assertEqual(counts["blocked_by_attacker"], {"STAND_B": 2})

    def test_whiff_is_secondary_only(self):
        su = STAND_B["start_up"]
        frames = [
            _frame(0, _fighter(), _attack_at(su - 1)),
            _frame(1, _fighter(), _attack_at(su)),
            _frame(2, _fighter(), _attack_at(su + 1)),
        ]
        counts = _count(frames)
        self.assertEqual(counts["secondary_opportunities"], 1)
        self.assertEqual(counts["secondary_guarding"], 0)
        self.assertEqual(counts["blocked"] + counts["hit_free"] + counts["hit_committed"], 0)

    def test_hit_while_free_and_hit_during_own_attack(self):
        su = STAND_B["start_up"]
        free = [
            _frame(0, _fighter(control=True), _attack_at(su)),
            _frame(1, _fighter("STAND_RECOV", hp=390, control=False), _attack_at(su + 1)),
        ]
        counts = _count(free)
        self.assertEqual((counts["hit_free"], counts["hit_committed"]), (1, 0))
        self.assertEqual(counts["hit_free_by_attacker"], {"STAND_B": 1})
        committed = [
            _frame(0, _fighter("CROUCH_B", rem=15, control=False), _attack_at(su)),
            _frame(1, _fighter("STAND_RECOV", hp=390, control=False), _attack_at(su + 1)),
        ]
        counts = _count(committed)
        self.assertEqual((counts["hit_free"], counts["hit_committed"]), (0, 1))
        self.assertEqual(counts["hit_committed_by_action"], {"CROUCH_B": 1})

    def test_follow_up_hit_in_reaction_is_split_from_commitment(self):
        su = STAND_B["start_up"]
        for reaction in gm.REACTION_ACTIONS:
            frames = [
                _frame(0, _fighter(reaction, control=False), _attack_at(su)),
                _frame(1, _fighter("STAND_RECOV", hp=380, control=False), _attack_at(su + 1)),
            ]
            if reaction == "THROW_SUFFER":
                continue  # a hit inside THROW_SUFFER is the throw's, tested separately
            counts = _count(frames)
            self.assertEqual((counts["hit_in_reaction"], counts["hit_committed"], counts["hit_free"]),
                             (1, 0, 0), reaction)
            self.assertEqual(counts["hit_in_reaction_by_action"], {reaction: 1})
            self.assertEqual(counts["hit_in_reaction_by_attacker"], {"STAND_B": 1})
            self.assertEqual(counts["hp_hit_in_reaction"], 20)
        for own in ("STAND_FB", "STAND_D_DF_FA", "FOR_JUMP", "DASH", "BACK_STEP", "AIR_B"):
            frames = [
                _frame(0, _fighter(own, rem=10, control=False), _attack_at(su)),
                _frame(1, _fighter("STAND_RECOV", hp=380, control=False), _attack_at(su + 1)),
            ]
            counts = _count(frames)
            self.assertEqual((counts["hit_in_reaction"], counts["hit_committed"]), (0, 1), own)

    def test_reaction_set_is_real_actions_and_excludes_guard_recov(self):
        for name in gm.REACTION_ACTIONS:
            self.assertIn(name, MOTIONS)
        self.assertFalse([n for n in gm.REACTION_ACTIONS if "GUARD" in n])
        self.assertEqual(set(gm.REACTION_ACTIONS), {
            "STAND_RECOV", "CROUCH_RECOV", "AIR_RECOV", "CHANGE_DOWN", "DOWN", "RISE", "THROW_SUFFER"})

    def test_hp_is_summed_per_class(self):
        su = STAND_B["start_up"]
        frames = [
            _frame(0, _fighter(control=True, hp=400), _attack_at(su)),
            _frame(1, _fighter("STAND_RECOV", hp=395, control=False), _attack_at(su + 1)),        # free 5
            _frame(2, _fighter("STAND_RECOV", hp=355, control=False), _attack_at(su + 1)),        # reaction 40
            _frame(3, _fighter("STAND_GUARD", hp=355, control=True), _attack_at(su)),
            _frame(4, _fighter("STAND_GUARD_RECOV", rem=6, hp=353, control=False), _attack_at(su + 1)),  # chip 2
            _frame(5, _fighter("CROUCH_B", rem=15, hp=353, control=False), _attack_at(su)),
            _frame(6, _fighter("STAND_RECOV", hp=343, control=False), _attack_at(su + 1)),        # committed 10
        ]
        c = _count(frames)
        self.assertEqual((c["hp_hit_free"], c["hp_hit_in_reaction"], c["hp_blocked_chip"],
                          c["hp_hit_committed"]), (5, 40, 2, 10))
        self.assertEqual(c["hp_lost"], 57)
        self.assertEqual(gm.derive(c)["hp"]["hit_in_reaction"], 40)

    def test_throw_hp_counts_on_every_suffer_frame(self):
        frames = [
            _frame(0, _fighter(control=True), _fighter("THROW_A", rem=25, control=False)),
            _frame(1, _fighter("THROW_SUFFER", hp=390, control=False), _fighter("THROW_HIT", control=False)),
            _frame(2, _fighter("THROW_SUFFER", hp=385, control=False), _fighter("THROW_HIT", control=False)),
        ]
        self.assertEqual(_count(frames)["hp_throw"], 15)

    def test_projectile_window_ends_at_the_measured_last_visible_frame(self):
        ball = {"hit_area": {"left": 100, "right": 140, "top": 150, "bottom": 250}}
        last = STAND_B["start_up"] + STAND_B["active"] + gm.LAST_VISIBLE_EXTRA
        def run(elapsed):
            opp = _attack_at(elapsed)
            opp["projectiles"] = [ball]
            return _count([
                _frame(0, _fighter(control=True), _fighter("STAND", control=True)),
                _frame(1, _fighter("STAND_RECOV", hp=390, control=False), opp),
            ])
        self.assertEqual(run(last)["hit_free"], 1)
        self.assertEqual(run(last + 1)["projectile_hit"], 1)

    def test_first_difference_names_round_frame_side_and_field(self):
        a = [[_frame(3, _fighter(), _fighter()) for _ in range(2)]]
        for frame in a[0]:
            for side in gm.SIDES:
                frame[side].update({"x": 1, "y": 2, "state_id": 0, "action_id": 1})
        b = copy.deepcopy(a)
        b[0][1]["P2"]["hp"] = 399
        self.assertEqual(gm.first_difference(a, b), {
            "round": 0, "frame": 3, "side": "P2", "field": "hp", "logged": 400, "replayed": 399})
        self.assertEqual(gm.first_difference(a, copy.deepcopy(a)), {"field": "none"})
        self.assertEqual(gm.first_difference(a, a + a)["field"], "round_count")
        # a physics difference is reported even when the lengths also differ
        c = copy.deepcopy(a)
        c[0][0]["P1"]["x"] = 9
        c[0].append(c[0][0])
        self.assertEqual(gm.first_difference(a, c)["field"], "x")

    def test_attacker_is_the_motion_that_acted_not_the_recovery_after_it(self):
        frames = [
            _frame(0, _fighter(control=True), _attack_at(STAND_B["start_up"] + STAND_B["active"])),
            _frame(1, _fighter("STAND_RECOV", hp=390, control=False), _fighter("STAND_RECOV", control=False)),
        ]
        counts = _count(frames)
        self.assertEqual(counts["hit_free_by_attacker"], {"STAND_B": 1})

    def test_throw_has_its_own_row(self):
        frames = [
            _frame(0, _fighter(control=True), _fighter("THROW_A", rem=25, control=False)),
            _frame(1, _fighter("THROW_SUFFER", hp=390, control=False), _fighter("THROW_HIT", control=False)),
            _frame(2, _fighter("THROW_SUFFER", hp=385, control=False), _fighter("THROW_HIT", control=False)),
        ]
        counts = _count(frames)
        self.assertEqual(counts["throws"], 1)
        self.assertEqual(counts["throw_by_attacker"], {"THROW_A": 1})
        self.assertEqual(counts["hit_free"] + counts["hit_committed"] + counts["blocked"], 0)

    def test_projectile_event_has_its_own_row(self):
        ball = {"hit_area": {"left": 100, "right": 140, "top": 150, "bottom": 250}}
        frames = [
            _frame(0, _fighter(control=True), _fighter("STAND", projectiles=[ball])),
            _frame(1, _fighter("STAND_RECOV", hp=390, control=False),
                   _fighter("STAND", projectiles=[])),
        ]
        counts = _count(frames)
        self.assertEqual(counts["projectile_hit"], 1)
        self.assertEqual(counts["hit_free"] + counts["hit_committed"], 0)

    def test_missing_control_is_refused_for_the_primary_count(self):
        me = _fighter()
        del me["_extra"]
        frames = [_frame(0, me, _fighter()), _frame(1, me, _fighter())]
        with self.assertRaises(gm.GuardRefused):
            _count(frames)

    def test_replayed_control_stands_in_for_a_missing_logged_bit(self):
        me, opp = _fighter(), _fighter()
        del me["_extra"], opp["_extra"]
        frames = [_frame(7, me, opp)]
        controls = {(0, 7): (1, 0)}
        counts = gm.analyse_rounds([frames], 0, MOTIONS, controls=controls)
        self.assertEqual(counts["frames"], 1)

    def test_control_unavailable_reports_only_counts_that_need_none(self):
        su = STAND_B["start_up"]
        me = _fighter()
        del me["_extra"]
        hit = _fighter("STAND_RECOV", hp=390)
        del hit["_extra"]
        opp = _attack_at(su)
        del opp["_extra"]
        frames = [_frame(0, me, opp), _frame(1, hit, copy.deepcopy(opp))]
        counts = _count(frames, control_available=False)
        self.assertEqual(counts["hit_unclassified"], 1)
        self.assertEqual((counts["hit_free"], counts["hit_committed"]), (0, 0))
        self.assertEqual(counts["secondary_opportunities"], 0)
        derived = gm.derive(counts, control_available=False)
        self.assertEqual(derived["control"], "unavailable")
        self.assertIsNone(derived["hit_free"])
        self.assertIsNone(derived["block_rate"])

    def test_guard_run_lengths(self):
        frames = [_frame(t, _fighter("STAND_GUARD" if t in (1, 2, 3, 6) else "STAND"), _fighter())
                  for t in range(8)]
        counts = _count(frames)
        self.assertEqual(counts["guard_runs"], {"3": 1, "1": 1})
        self.assertEqual(counts["guard_frames"], 4)


@unittest.skipUnless(Path("engine/build/contact_range").is_file(), "make -C engine build/contact_range")
class ContactRangeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.measured = gm.measure_contact()

    def test_ranges_pinned_in_both_facings(self):
        expected = {"STAND_A": 125, "STAND_B": 140, "CROUCH_A": 125, "CROUCH_B": 145,
                    "STAND_FA": 150, "STAND_FB": 230}
        for name, value in expected.items():
            row = self.measured["moves"][name]
            self.assertEqual(row["contact_attacker_left"], value, name)
            self.assertEqual(row["contact_attacker_right"], value, name)
            self.assertTrue(row["agree"], name)
            self.assertEqual(row["gaps"], 0, name)
        self.assertEqual(self.measured["poke_contact"], 145)

    def test_first_active_frame_convention(self):
        for name in ("STAND_B", "CROUCH_B"):
            row = self.measured["moves"][name]
            # The HP drop is logged on the frame after the first active frame.
            self.assertEqual(row["hit_elapsed_before_step"], row["start_up"], name)
            self.assertEqual(row["hit_elapsed_after_step"], row["start_up"] + 1, name)

    def test_last_active_frame_is_measured_not_assumed(self):
        for name, row in self.measured["moves"].items():
            self.assertEqual(row["walk_in_first_hit_elapsed"], row["start_up"] + 1, name)
            self.assertEqual(row["walk_in_last_hit_elapsed"],
                             row["start_up"] + row["active"] + gm.LAST_VISIBLE_EXTRA, name)
        for name in ("STAND_B", "CROUCH_B"):
            row = self.measured["moves"][name]
            self.assertEqual(row["walk_in_last_hit_elapsed"], row["start_up"] + 4, name)

    def test_committed_table_matches_a_fresh_measurement(self):
        self.assertEqual(gm.load_contact()["poke_contact"], self.measured["poke_contact"])
        self.assertEqual(archive.load_contact()["contact"]["STAND_B"], 140)


class PokeUnchangedTest(unittest.TestCase):
    def test_poke_and_old_tags_are_untouched(self):
        left, right, poke = archive.matchup_tables(archive.CHARS, "ZEN", "ZEN")
        self.assertEqual(poke, 350)
        self.assertNotIn("poke_contact", left)
        self.assertNotIn("contact", left)
        self.assertEqual(archive.TAGS, ("neutral_close", "approach", "anti_air", "pre_punish", "wakeup"))

    def test_contact_tags_use_new_names(self):
        fighters = [
            {"state": "STAND", "control": 1, "cx": 100, "sx": 0, "sy": 0, "action": "STAND", "rem": 10},
            {"state": "STAND", "control": 1, "cx": 240, "sx": 0, "sy": 0, "action": "STAND", "rem": 10},
        ]
        found = archive.contact_tags(fighters, 0, 145)
        self.assertEqual(found, ["neutral_contact", "slow_commitment_contact"])
        fighters[1]["cx"] = 100 + 145
        self.assertEqual(archive.contact_tags(fighters, 0, 145), ["slow_commitment_contact"])
        fighters[1]["cx"] = 100 + 200
        self.assertEqual(archive.contact_tags(fighters, 0, 145), [])
        # at 200 the old tag still fires (poke 350), so the old path is separate
        left, right, poke = archive.matchup_tables(archive.CHARS, "ZEN", "ZEN")
        self.assertIn("neutral_close", archive.tags_for_seat(fighters, 0, (left, right), poke))

    def test_committed_14_3a_manifests_rederive(self):
        left, right, poke = archive.matchup_tables(archive.CHARS, "ZEN", "ZEN")
        found = 0
        for name in ("archive", "archive2"):
            path = Path("eval/research/14.3a") / name / "manifest.json"
            if not path.is_file():
                continue
            found += 1
            manifest = json.loads(path.read_text(encoding="utf-8"))
            constants = manifest["constants"]
            self.assertEqual(constants["characters"]["ZEN"], {k: v for k, v in left.items() if k != "name"})
            self.assertEqual(constants["poke"], poke)
        if not found:
            self.skipTest("no 14.3a manifests in this tree")

    def test_guard_at_next_decision_keeps_the_old_count_under_a_new_name(self):
        from tools.research14_probe import behaviour_report
        table = {"jump_in": 80, "recovery_frames": {}, "down_frames": {}}
        self.assertIn("guard_at_next_decision", behaviour_report([], 0, 350, 80, (table, table)))


class ReplayAndScoreTest(unittest.TestCase):
    TRACE = Path("eval/research/8.10d/short/seat0-seed1/env_eval_trace.json")

    def _bare_log(self):
        log = json.loads(self.TRACE.read_text(encoding="utf-8"))
        for frames in log["rounds"]:
            for frame in frames:
                frame.pop("_delayed", None)
                for side in ("P1", "P2"):
                    frame[side].pop("_extra", None)
        return log

    @unittest.skipUnless(TRACE.is_file() and Path("engine/build/fice_replay").is_file(), "needs fixtures")
    def test_a_log_without_control_is_confirmed_through_fice_replay(self):
        bare = self._bare_log()
        rounds, kind, detail = gm.confirm_rounds(bare)
        self.assertEqual(kind, "replayed", detail)
        self.assertTrue(all(isinstance(f["P1"]["_extra"]["control"], bool)
                            for frames in rounds for f in frames))
        logged = json.loads(self.TRACE.read_text(encoding="utf-8"))
        self.assertEqual(gm.confirm_rounds(logged)[1], "logged")
        a = gm.analyse_rounds(rounds, 0, MOTIONS)
        b = gm.analyse_rounds(logged["rounds"], 0, MOTIONS)
        self.assertEqual(a, b)

    LONG_LATER_ROUND = Path("eval/research/8.10c/seat0-seed3/java_log.json.gz")

    @unittest.skipUnless(LONG_LATER_ROUND.is_file() and Path("engine/build/fice_replay").is_file(),
                         "needs the 8.10c fixture")
    def test_a_round_longer_than_round_zero_still_replays(self):
        # Round 0 ends on a KO, round 1 runs longer. The frame budget is the longest round.
        log = gm.load_json_auto(self.LONG_LATER_ROUND)
        self.assertGreater(len(log["rounds"][1]), len(log["rounds"][0]))
        _rounds, kind, detail = gm.confirm_rounds(log)
        self.assertEqual(kind, "replayed", detail)

    @unittest.skipUnless(TRACE.is_file() and Path("engine/build/fice_replay").is_file(), "needs fixtures")
    def test_a_log_that_does_not_replay_reports_control_unavailable(self):
        bare = self._bare_log()
        bare["rounds"][0][10]["P1"]["key_a"] = not bare["rounds"][0][10]["P1"].get("key_a", False)
        bare["rounds"][0][10]["P1"]["key_left"] = True
        for frame in bare["rounds"][0][11:60]:
            frame["P1"]["hp"] = 1  # physics no longer matches
        _rounds, kind, _detail = gm.confirm_rounds(bare)
        self.assertEqual(kind, "unavailable")

    @unittest.skipUnless(TRACE.is_file() and Path("engine/build/fice_replay").is_file()
                         and Path("eval/research/16.0a/contact_range.json").is_file(), "needs fixtures")
    def test_score_mode_writes_old_and_new_side_by_side(self):
        log = self._bare_log()
        for frame in log["rounds"][0]:
            if frame["current_frame"] % 4 == 0:
                frame["_decision"] = {"P1": 0, "P2": 0}
        with tempfile.TemporaryDirectory() as tmp:
            cell = Path(tmp) / "s41c-plain-s32-s0"
            game = cell / "captures" / "g0" / "game"
            game.mkdir(parents=True)
            with gzip.open(game / "java_log.json.gz", "wt", encoding="utf-8") as handle:
                json.dump(log, handle)
            manifest = {
                "producer": "eval_bridge", "game_id": "g0", "characters": ["ZEN", "ZEN"],
                "rounds": 1, "round_frames": len(log["rounds"][0]), "delay": 14, "action_repeat": 4,
                "seed": 141, "seat": 0, "files": {"java_log": "java_log.json.gz"},
                "checkpoint": {"kind": "checkpoint", "path": "x"},
                "opponent": {"kind": "checkpoint", "path": "y"},
                "source": "s41c", "stratum": "plain", "split": "train", "family": "s32",
            }
            (game / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
            report = gm.score_capture(tmp)
        row = report["rows"][0]
        self.assertEqual((row["source"], row["stratum"], row["seat"]), ("s41c", "plain", 0))
        self.assertEqual(row["slow_commitment"]["old_poke"], 350)
        self.assertEqual(row["slow_commitment"]["new_poke_contact"], 145)
        self.assertIn("guard_at_next_decision", row["guard"])
        self.assertEqual(row["guard"]["per_frame"]["control"], "available")

    def test_appendix_b_summary_matches_the_old_script_on_a_synthetic_replay(self):
        frames = []
        for t in range(10):
            action = "STAND_GUARD" if t in (2, 5, 6) else "STAND"
            frames.append({"current_frame": t, "P1": _fighter(action), "P2": _fighter()})
        log = {"max_hp": {"P1": 400, "P2": 400}, "character_names": {"P1": "ZEN", "P2": "ZEN"},
               "stage_size": {"x": 960, "y": 640}, "rounds": [frames]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "HPMode_PufferAgent_Thunder_2026.01.01-00.00.00.json"
            path.write_text(json.dumps(log), encoding="utf-8")
            report = gm.summarise_replays(str(Path(tmp) / "HPMode_PufferAgent_*.json"), confirm=False)
        self.assertEqual(report["files"], 1)
        self.assertEqual(report["total"]["guard_runs"], {"1": 1, "2": 1})
        self.assertEqual(report["by_opponent"]["Thunder"]["frames"], 10)


if __name__ == "__main__":
    unittest.main()
