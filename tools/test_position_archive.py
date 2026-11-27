"""Task 12.6a. Tag polarity, source refusal, split rules, and prefix replay."""

import json
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools import position_archive as archive
from tools.local_data import needs_local_data


def _fighter(**overrides):
    row = {
        "state": "STAND", "action": "STAND", "control": 1, "front": 1,
        "x": 100, "y": 300, "sx": 0, "sy": 0, "rem": 30, "cx": 200, "hp": 400,
    }
    row.update(overrides)
    return row


class TagTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        left, right, poke = archive.matchup_tables(archive.CHARS, "ZEN", "ZEN")
        cls.tables = (left, right)
        cls.poke = poke

    def _tags(self, me, opp, seat=0):
        return archive.tags_for_seat([me, opp] if seat == 0 else [opp, me], seat, self.tables, self.poke)

    def test_each_tag_has_a_positive_and_a_negative(self):
        close = (_fighter(cx=200), _fighter(cx=300))
        self.assertIn("neutral_close", self._tags(*close))
        far = (_fighter(cx=200), _fighter(cx=800))
        self.assertNotIn("neutral_close", self._tags(*far))

        approaching = (_fighter(cx=200, sx=6), _fighter(cx=700, sx=-6))
        self.assertIn("approach", self._tags(*approaching))
        still = (_fighter(cx=200, sx=0), _fighter(cx=700, sx=0))
        self.assertNotIn("approach", self._tags(*still))

        falling = (_fighter(cx=200), _fighter(cx=400, state="AIR", action="AIR", sy=4, control=1))
        self.assertIn("anti_air", self._tags(*falling))
        rising = (_fighter(cx=200), _fighter(cx=400, state="AIR", action="AIR", sy=-8, control=1))
        self.assertNotIn("anti_air", self._tags(*rising))

        punish = (_fighter(action="STAND_RECOV", control=0, rem=12), _fighter())
        self.assertIn("pre_punish", self._tags(*punish))
        early = (_fighter(action="STAND_RECOV", control=0, rem=13), _fighter())
        self.assertNotIn("pre_punish", self._tags(*early))

        wake = (_fighter(state="DOWN", action="RISE", control=0, rem=20), _fighter())
        self.assertIn("wakeup", self._tags(*wake))
        early_rise = (_fighter(state="DOWN", action="RISE", control=0, rem=21), _fighter())
        self.assertNotIn("wakeup", self._tags(*early_rise))
        still_down = (_fighter(state="DOWN", action="DOWN", control=0, rem=5), _fighter())
        self.assertNotIn("wakeup", self._tags(*still_down))

    def test_measured_windows_are_reachable(self):
        zen = self.tables[0]
        self.assertGreaterEqual(zen["recovery_frames"]["STAND_RECOV"], archive.RECOVERY_WINDOW)
        self.assertGreaterEqual(zen["down_frames"]["RISE"], archive.WAKEUP_WINDOW)
        self.assertEqual(zen["poke"], 350)
        self.assertEqual(zen["jump_in"], 265)
        self.assertLess(zen["recovery_frames"]["STAND_GUARD_RECOV"], archive.RECOVERY_WINDOW)


class SourceTest(unittest.TestCase):
    def test_blackmamba_is_refused(self):
        with self.assertRaises(archive.ArchiveRefused):
            archive.refuse_source("BlackMamba-final", "bot2", ())
        with self.assertRaises(archive.ArchiveRefused):
            archive.refuse_source("sim-bot2-seat0-seed1", "BlackMamba", ())

    def test_held_out_panel_member_is_refused(self):
        held = archive.load_held_out()
        self.assertIn("g999-s75", held)
        with self.assertRaises(archive.ArchiveRefused):
            archive.refuse_source("sim-g999", "g999-s75", held)

    def test_a_pool_bot_is_kept_and_a_lower_bot_is_refused(self):
        held = archive.load_held_out()
        archive.refuse_source("sim-bot8-seat0-seed1", "bot8", held)
        archive.refuse_player("bot9", held)
        with self.assertRaises(archive.ArchiveRefused):
            archive.refuse_player("bot2", held)
        with self.assertRaises(archive.ArchiveRefused):
            archive.refuse_player("bot1", held)

    def test_a_held_out_run_is_refused(self):
        held = archive.load_held_out()
        self.assertIn("s6-exp-s75-s93", held)
        self.assertIn("exp-s93", held)
        with self.assertRaises(archive.ArchiveRefused):
            archive.refuse_player("s6-exp-s75-s93", held)
        archive.refuse_player("s6-exp-s75-s91", held)


class SelectionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        left, right, poke = archive.matchup_tables(archive.CHARS, "ZEN", "ZEN")
        cls.tables = (left, right)
        cls.poke = poke

    def _game(self, source, opponent, seat, frames, pairing="learned"):
        policy = "s32-exp-ship-s94"
        header = {
            "source_id": source, "producer": "sim", "opponent": opponent, "policy": policy,
            "seat": seat, "seed": 1, "delay": 14, "action_repeat": 4, "rounds": 1,
            "round_frames": 3600, "c1": "ZEN", "c2": "ZEN",
            "java_round_start": 1, "mirror_spawn": 0, "policy_cadence": "frame",
            "engine_sha256": "a" * 64,
            "policy_sha256": "b" * 64, "opponent_sha256": "c" * 64,
            "policy_sampling": "sample", "opponent_sampling": "sample",
            "pairing": pairing,
            "seat0": policy if seat == 0 else opponent,
            "seat1": opponent if seat == 0 else policy,
        }
        decisions = []
        for frame in frames:
            decisions.append({
                "round": 0, "frame": frame, "actions": [0, 0], "keys": [[0, 0]] * 4,
                "hash": "0", "rng": [1, 1],
                "p": [_fighter(cx=200), _fighter(cx=300)],
            })
        return header, decisions

    def test_spacing_cap_and_one_split_per_game(self):
        frames = list(range(0, 800, 4))
        games = [
            self._game("sim-s3-seat0-seed1", "s3-obsv3-d8-s75", 0, frames),
            self._game("sim-s6-seat1-seed1", "s6-exp-s75-s91", 1, frames),
            self._game("sim-s7-seat0-seed1", "s7-league-d8-s73", 0, frames),
        ]
        selected = archive.select_sources(
            games, self.tables, self.poke, (),
            ["s3-obsv3-d8-s75", "s6-exp-s75-s91", "s7-league-d8-s73"],
            seed=archive.SELECTION_SEED)
        reserved = (selected["reserved"]["opponent"], selected["reserved"]["seat"])
        by_source = {}
        for entry in selected["entries"]:
            by_source.setdefault(entry["source_id"], set()).add(entry["split"])
            if (entry["opponent"], 1 if "seat1" in entry["source_id"] else 0) == reserved:
                self.assertEqual(entry["split"], "validation")
        for splits in by_source.values():
            self.assertEqual(len(splits), 1)
        close = [entry for entry in selected["entries"]
                 if entry["tag"] == "neutral_close" and entry["source_id"] == "sim-s3-seat0-seed1"]
        self.assertLessEqual(len(close), archive.PER_GAME_CAP)
        frames_kept = sorted(entry["frame"] for entry in close)
        for earlier, later in zip(frames_kept, frames_kept[1:]):
            self.assertGreaterEqual(later - earlier, archive.MIN_SPACING)

    def test_log_frames_match_only_when_physics_matches(self):
        frame = {"current_frame": 4, "P1": {"hp": 400, "x": 1, "y": 2, "state_id": 0,
                                             "action_id": 1, "remaining_frames": 9},
                 "P2": {"hp": 390, "x": 3, "y": 4, "state_id": 2, "action_id": 5,
                        "remaining_frames": 8}}
        other = json.loads(json.dumps(frame))
        self.assertTrue(archive.frames_exact([frame], [other]))
        other["P1"]["hp"] = 100
        self.assertFalse(archive.frames_exact([frame], [other]))


@needs_local_data
class QualificationTest(unittest.TestCase):
    def test_reserved_families_are_fixed_before_entries(self):
        left, right, poke = archive.matchup_tables(archive.CHARS, "ZEN", "ZEN")
        families = ["s39a-gen2-d14-s73", "s39d-gen2-d14-s77", "s41c-ctl-d14-s101"]
        reserved = archive.choose_reserved_families(families, archive.SELECTION_SEED)
        self.assertEqual(reserved, archive.choose_reserved_families(list(reversed(families)), archive.SELECTION_SEED))
        frames = list(range(0, 200, 4))
        games = []
        for opponent in families:
            games.append((
                {
                    "source_id": f"sim-{opponent}", "producer": "sim", "opponent": opponent,
                    "policy": "s41c-ctl-d14-s101", "seat": 0, "seed": 1, "delay": 14,
                    "action_repeat": 4, "rounds": 1, "round_frames": 3600, "c1": "ZEN", "c2": "ZEN",
                    "java_round_start": 1, "mirror_spawn": 0, "policy_cadence": "frame",
                    "engine_sha256": "a" * 64, "policy_sha256": "b" * 64, "opponent_sha256": "c" * 64,
                    "policy_sampling": "sample", "opponent_sampling": "sample", "pairing": "learned",
                    "seat0": "s41c-ctl-d14-s101", "seat1": opponent,
                },
                [{
                    "round": 0, "frame": frame, "actions": [0, 0], "keys": [[0, 0]] * 4,
                    "hash": "0", "rng": [1, 1],
                    "p": [_fighter(cx=200), _fighter(cx=300)],
                } for frame in frames],
            ))
        selected = archive.select_sources(
            games, (left, right), poke, (), families, reserved_families=reserved)
        self.assertEqual(selected["reserved_families"], reserved)
        for entry in selected["entries"]:
            if entry["opponent"] in reserved:
                self.assertEqual(entry["split"], "validation")

    def test_delay14_sources_are_hashed_and_s30c_cannot_launch(self):
        plan = archive.qualification_sources()
        self.assertEqual(plan["ship"], "s41c-ctl-d14-s101")
        self.assertFalse(plan["training_allowed"])
        self.assertFalse(plan["collection_launched"])
        self.assertEqual(plan["reserved_families"], ["s39b2-gen2-d14-s75"])
        ids = [row["id"] for row in plan["sources"]]
        self.assertIn("s41c-ctl-d14-s101", ids)
        self.assertIn("s42a-cont-d14-s102", ids)
        self.assertIn("s34a2-exp-shipsearch-s95", ids)
        self.assertIn("s40a2-exp-picksearch-frompick-s99", ids)
        self.assertNotIn("s39b2-gen2-d14-s75", ids)
        self.assertNotIn("s30c-warm100m-d8-s75", ids)
        ship = plan["sources"][0]
        self.assertEqual(ship["weights_sha256"], archive.sha256_file(ship["weights"]))
        self.assertEqual(ship["parent_run"], "s39d-gen2-d14-s77")
        self.assertEqual(len(ship["parent_weights_sha256"]), 64)
        self.assertEqual(ship["parent_source"], "sweeps/s41.json")
        continued = next(row for row in plan["sources"] if row["id"] == "s42a-cont-d14-s102")
        self.assertEqual(continued["parent_run"], "s39d-gen2-d14-s77")
        self.assertEqual(continued["experiment_parent"], "s41c-ctl-d14-s101")
        scratch = next(row for row in plan["sources"] if row["id"] == "s39a-gen2-d14-s73")
        self.assertIsNone(scratch["parent_run"])
        command = archive.collection_command()
        self.assertIn("14301", command)
        self.assertIn("eval/research/14.3a/archive", command)
        self.assertIn("delay14", command)
        with self.assertRaises(archive.ArchiveRefused):
            archive.qualification_sources(("s32-exp-ship-s94",))
        self.assertEqual(ship["delay"], 14)
        with self.assertRaises(archive.ArchiveRefused):
            archive.refuse_launch("s30c-warm100m-d8-s75")
        with self.assertRaises(archive.ArchiveRefused):
            archive.refuse_launch("s30c75")

    def test_historical_archive_cannot_train(self):
        report = archive.audit_historical()
        self.assertFalse(report["training_allowed"])
        self.assertTrue(any("s41c" in reason for reason in report["reasons"]))
        self.assertTrue(any("s23" in reason for reason in report["reasons"]))
        self.assertTrue(any("s30c" in reason for reason in report["reasons"]))
        thin = {
            "task": "14.3a", "entries": 5000, "replay_confirmed": False,
            "learned_opponents": ["s41c-ctl-d14-s101"],
            "opponents": ["s41c-ctl-d14-s101", "bot8"],
            "pairing": {"neutral_close": {"learned_share": 1.0, "bot_share": 0.0, "entries": 5000}},
            "sources": [{"source_id": "g", "opponent": "s41c-ctl-d14-s101"}],
        }
        self.assertFalse(archive.audit_archive(thin)["training_allowed"])
        thin["replay_confirmed"] = True
        thin["replay"] = {"confirmed": 5000, "dropped": 0}
        thin["sources"] = [{
            "source_id": "g", "opponent": "s41c-ctl-d14-s101", "weights_sha256": "ab" * 32,
        }]
        ready = archive.audit_archive(thin)
        self.assertTrue(ready["training_allowed"], ready["reasons"])
        thin["opponents"] = ["s41c-ctl-d14-s101", "bot2"]
        self.assertFalse(archive.audit_archive(thin)["training_allowed"])

    def test_tag_counts_without_provenance_do_not_qualify(self):
        entry = {"tag": "neutral_close", "delay": 8}
        for key in archive.PROVENANCE:
            entry[key] = "x"
        entry["policy_sha256"] = "b" * 64
        entry["opponent_sha256"] = "c" * 64
        self.assertFalse(archive.entry_provenance_ok(entry))
        entry["delay"] = 14
        self.assertTrue(archive.entry_provenance_ok(entry))
        bot = dict(entry)
        bot["opponent"] = "bot8"
        bot["pairing"] = "bot"
        bot["opponent_sha256"] = ""
        bot["engine_sha256"] = "ab" * 32
        self.assertTrue(archive.entry_provenance_ok(bot))
        bot["opponent"] = "bot2"
        self.assertFalse(archive.entry_provenance_ok(bot))
        bot["opponent"] = "bot8"
        bot["engine_sha256"] = ""
        self.assertFalse(archive.entry_provenance_ok(bot))


class ShareTest(unittest.TestCase):
    def _row(self, opponent, pairing, index):
        return {
            "opponent": opponent, "source_id": f"{pairing}-{index}",
            "frame": index, "seat": index % 2, "pairing": pairing,
        }

    def test_bots_stay_at_or_below_a_quarter(self):
        learned = [self._row("s3-obsv3-d8-s75" if i % 2 == 0 else "s32-exp-ship-s94", "learned", i)
                   for i in range(80)]
        bot = [self._row("bot8", "bot", i) for i in range(80)]
        kept = archive.cap_tag(learned + bot, 100, seed=1)
        bots = [entry for entry in kept if entry["pairing"] == "bot"]
        learned_kept = [entry for entry in kept if entry["pairing"] == "learned"]
        self.assertEqual(len(kept), 100)
        self.assertLessEqual(len(bots), 25)
        self.assertGreaterEqual(len(learned_kept), 75)

    def test_a_short_learned_set_is_not_filled_with_bots(self):
        learned = [self._row("s3-obsv3-d8-s75", "learned", i) for i in range(10)]
        bot = [self._row("bot9", "bot", i) for i in range(100)]
        kept = archive.cap_tag(learned + bot, 100, seed=1)
        bots = [entry for entry in kept if entry["pairing"] == "bot"]
        learned_kept = [entry for entry in kept if entry["pairing"] == "learned"]
        self.assertEqual(len(learned_kept), 10)
        self.assertLessEqual(len(bots), len(learned_kept) // 3)
        self.assertEqual(archive.cap_tag(bot, 100, seed=1), [])


@needs_local_data
class FreshBuildTest(unittest.TestCase):
    def test_manifest_with_replay_and_source_records_qualifies(self):
        records = archive.qualification_sources()["sources"]
        entries = []
        for tag in archive.TAGS:
            entries.append({
                "tag": tag, "pairing": "learned", "opponent": archive.SHIP_ID,
                "policy": archive.SHIP_ID, "source_id": f"g-{tag}",
                "seat0": archive.SHIP_ID, "seat1": "s39d-gen2-d14-s77", "seat": 0,
            })
        selection = {
            "entries": entries,
            "coverage": {tag: archive.TAG_TARGET for tag in archive.TAGS},
            "sources": [{"source_id": "g", "opponent": archive.SHIP_ID, "policy": archive.SHIP_ID,
                         "pairing": "learned", "seat": 0, "seat0": archive.SHIP_ID,
                         "seat1": archive.SHIP_ID, "seed": 1, "producer": "sim", "decisions": 1,
                         "kept": {}, "split": "train"}],
            "reserved": None,
        }
        left, right, poke = archive.matchup_tables(archive.CHARS, "ZEN", "ZEN")
        document = archive.manifest_document(
            selection, (left, right), poke, "ab" * 32, [], archive.CHARS, task="14.3a")
        document["replay_confirmed"] = True
        document["replay"] = {"confirmed": len(entries), "dropped": 0}
        document["source_records"] = records
        document["shortfall"] = {}
        ready = archive.audit_archive(document)
        self.assertTrue(ready["training_allowed"], ready["reasons"])

    def test_a_short_build_writes_replay_and_source_hashes(self):
        import os
        import tempfile
        from pathlib import Path
        lib = "third_party/PufferLib/raylib-5.5_linux_amd64/lib"
        previous = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = lib if not previous else lib + ":" + previous
        binary = archive.archive_binary()
        self.assertTrue(binary.is_file(), "engine/build/fice_archive is missing")
        roster = [
            archive.learned_player("s41c-ctl-d14-s101", "0000000099614720.bin"),
            archive.learned_player("s39d-gen2-d14-s77", "0000000299892736.bin"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            document = archive.build(
                tmp, [1], [1], binary=binary, round_frames=160, roster=roster,
                selection_seed=archive.COLLECTION_SEED,
                reserved_families=archive.RESERVED_FAMILY, task="14.3a")
            self.assertTrue(document["replay_confirmed"], document.get("replay"))
            self.assertGreater(document["replay"]["confirmed"], 0)
            self.assertIn("dropped", document["replay"])
            self.assertTrue(document["source_records"])
            self.assertTrue(all(len(row["weights_sha256"]) == 64 for row in document["source_records"]))
            self.assertEqual(document["source_records"][0]["id"], archive.SHIP_ID)
            import gzip
            checked = 0
            with gzip.open(Path(tmp) / "entries.jsonl.gz", "rt", encoding="utf-8") as handle:
                for line in handle:
                    entry = json.loads(line)
                    self.assertTrue(archive.entry_provenance_ok(entry), entry.get("opponent"))
                    checked += 1
            self.assertGreater(checked, 0)
            reasons = archive.audit_archive(document)["reasons"]
        self.assertFalse(any("replay is not confirmed" in reason for reason in reasons))
        self.assertFalse(any("weights hash" in reason for reason in reasons))
        self.assertTrue(any("short" in reason for reason in reasons))


@needs_local_data
class ReplayTest(unittest.TestCase):
    def test_the_player_refuses_a_bot_below_8(self):
        binary = archive.archive_binary()
        self.assertTrue(binary.is_file(), "engine/build/fice_archive is missing")
        sha = archive.sha256_file(binary)
        weights = archive.POOL / "s32-exp-ship-s94" / "0000000099614720.bin"
        cmd = [
            str(binary), "play",
            "--chars", str(archive.CHARS), "--c1", "ZEN", "--c2", "ZEN",
            "--source", "sim-bad", "--seed", "1", "--seat", "0",
            "--policy-bot", "1",
            "--opponent-weights", str(weights), "--opponent-id", "s32-exp-ship-s94",
            "--java-round-start", "1", "--mirror-spawn", "0", "--policy-cadence", "frame",
            "--engine-sha", sha, "--rounds", "1", "--round-frames", "60",
            "--delay", "14", "--action-repeat", "4",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("below 8", result.stderr)

    def test_one_hundred_prefixes_restore_the_source_state(self):
        binary = archive.archive_binary()
        self.assertTrue(binary.is_file(), "engine/build/fice_archive is missing")
        left, right, poke = archive.matchup_tables(archive.CHARS, "ZEN", "ZEN")
        roster = [
            archive.learned_player("s3-obsv3-d8-s75", "0000000099614720.bin"),
            archive.learned_player("s32-exp-ship-s94", "0000000099614720.bin"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            games = archive.generated_games(
                binary, archive.CHARS, list(range(1, 7)), Path(tmp), round_frames=1600,
                roster=roster, bot_seeds=[])
            selected = archive.select_sources(
                games, (left, right), poke, archive.load_held_out(),
                [player["id"] for player in roster])
            entries = selected["entries"]
        self.assertGreaterEqual(len(entries), 100)
        entry = entries[0]
        self.assertEqual(entry["policy_cadence"], "frame")
        self.assertEqual(entry["java_round_start"], 1)
        self.assertEqual(entry["mirror_spawn"], 0)
        self.assertEqual(entry["policy_sampling"], "sample")
        self.assertEqual(entry["opponent_sampling"], "sample")
        self.assertEqual(entry["pairing"], "learned")
        self.assertEqual(len(entry["policy_sha256"]), 64)
        self.assertEqual(len(entry["opponent_sha256"]), 64)
        self.assertEqual(entry["engine_sha256"], archive.sha256_file(binary))
        bad = dict(entry)
        bad["mirror_spawn"] = 1
        with self.assertRaises(RuntimeError) as caught:
            archive.restore_state(binary, entry, archive.CHARS, config=bad)
        self.assertIn("mirror_spawn", str(caught.exception))
        sample = random.Random(12601).sample(entries, 100)
        for row in sample:
            restored = archive.restore_state(binary, row, archive.CHARS)
            self.assertEqual(restored["hash"], row["state_hash"])
            self.assertEqual(restored["p"], row["p"])
            self.assertNotIn(row["tag"], restored)
