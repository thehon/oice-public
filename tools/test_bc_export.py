import gzip
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bc_export as bc  # noqa: E402

A, B, C, U, D, L, R = bc.A, bc.B, bc.C, bc.U, bc.D, bc.L, bc.R
SCRIPT = ROOT / "eval/research/18.0/capture_bots.sh"


def fr(key=0, front=True, air=False):
    return {"key": key, "front": front, "air": air}


def label(keys, **kw):
    return bc.label_round([fr(k, **kw) for k in keys])


def name(i):
    return bc.ISSUABLE[i] if i >= 0 else None


def replay_frame(key, front=True, state="STAND"):
    f = {"front": front, "state": state, "action": "STAND", "hp": 400}
    for field, bit in bc.KEY_FIELDS:
        f[field] = bool(key & bit)
    return f


def replay(p1_rounds, p2_rounds, **header):
    rounds = [[{"P1": replay_frame(a), "P2": replay_frame(b)} for a, b in zip(r1, r2)] for r1, r2 in zip(p1_rounds, p2_rounds)]
    return {"max_hp": {"P1": 400, "P2": 400}, "character_names": {"P1": "ZEN", "P2": "ZEN"}, "rounds": rounds, **header}


class Labels(unittest.TestCase):
    def test_one_key_normals(self):
        ids, dec = label([A, 0, B, R | A])
        self.assertEqual([name(i) for i in ids], ["STAND_A", "NEUTRAL", "STAND_B", "STAND_FA"])
        self.assertEqual(dec, [1, 1, 1, 1])

    def test_held_guards_are_a_decision_every_frame(self):
        ids, dec = label([D | L] * 5)
        self.assertEqual({name(i) for i in ids}, {"CROUCH_GUARD"})
        self.assertEqual(dec, [1] * 5)
        ids, dec = label([L] * 4)
        self.assertEqual({name(i) for i in ids}, {"STAND_GUARD"})
        self.assertEqual(dec, [1] * 4)

    def test_three_key_dfb_front_and_back(self):
        # STAND_F_D_DFB: 6, 2, 3 with B on the last key.
        ids, dec = label([R, D, D | R | B])
        self.assertEqual([name(i) for i in ids], ["STAND_F_D_DFB"] * 3)
        self.assertEqual(dec, [1, 0, 0])
        ids, dec = label([L, D, D | L | B], front=False)
        self.assertEqual([name(i) for i in ids], ["STAND_F_D_DFB"] * 3)

    def test_three_key_dbbb(self):
        # STAND_D_DB_BB: 2, 1, 4+B.
        ids, dec = label([0, D, D | L, L | B, 0])
        self.assertEqual([name(i) for i in ids], ["NEUTRAL", "STAND_D_DB_BB", "STAND_D_DB_BB", "STAND_D_DB_BB", "NEUTRAL"])
        self.assertEqual(dec, [1, 1, 0, 0, 1])

    def test_dash_and_back_step_are_three_keys(self):
        ids, dec = label([R, 0, R, L, 0, L])
        self.assertEqual([name(i) for i in ids], ["DASH"] * 3 + ["BACK_STEP"] * 3)
        self.assertEqual(dec, [1, 0, 0, 1, 0, 0])

    def test_air_state_picks_the_air_macro(self):
        self.assertEqual(name(label([D | A])[0][0]), "CROUCH_A")
        self.assertEqual(name(label([D | A], air=True)[0][0]), "AIR_DA")
        self.assertEqual(name(label([U | L])[0][0]), "BACK_JUMP")
        self.assertEqual(name(label([U | L], air=True)[0][0]), "AIR_GUARD")

    def test_unmapped_keys_are_minus_one_and_still_a_decision(self):
        ids, dec = label([A | B, D | R, A])
        self.assertEqual(ids, [-1, -1, bc.ISSUABLE.index("STAND_A")])
        self.assertEqual(dec, [1, 1, 1])

    def test_round_boundary_never_splits_a_macro(self):
        # The two rounds each end mid-pattern; nothing crosses.
        rep = replay([[R, D], [D | R | B]], [[0, 0], [0, 0]])
        rec, _ = bc.game_record(rep, {"bot": "Thunder2021", "game": 0, "seed": 1, "target_seat": 0})
        self.assertEqual(rec["round_lengths"], [2, 1])
        self.assertEqual([name(i) for i in rec["cc_action_id"]], ["FORWARD_WALK", "CROUCH", "CROUCH_FB"])

    def test_macro_keys_match_the_engine_table(self):
        self.assertEqual(bc.macro_keys("STAND_D_DB_BB", True), (D, D | L, L | B))
        self.assertEqual(bc.macro_keys("STAND_D_DB_BB", False), (D, D | R, R | B))
        self.assertEqual(bc.macro_keys("DASH", True), (R, 0, R))
        self.assertEqual(bc.macro_keys("NEUTRAL", True), (0,))
        self.assertEqual(len(bc.ISSUABLE), 42)

    def test_every_macro_labels_back_to_itself(self):
        for front in (True, False):
            for i, nm in enumerate(bc.ISSUABLE):
                keys = bc.macro_keys(nm, front)
                ids, _ = bc.label_round([fr(k, front=front, air=nm in bc.AIR_ACTIONS) for k in keys] + [fr(A | B, front=front)])
                self.assertEqual(name(ids[0]), nm, (front, nm))

    def test_re_expansion_matches_keys(self):
        frames = [fr(k) for k in [R, D, D | R | B, A, A | B, 0]]
        ids, dec = bc.label_round(frames)
        self.assertEqual(bc.re_expand(frames, ids, dec), [R, D, D | R | B, A, None, 0])


class CommandTablePort(unittest.TestCase):
    def test_spec_motions_reach_their_action(self):
        self.assertEqual(bc.command_table([R, D, D | R | B], True, False), "STAND_F_D_DFB")
        self.assertEqual(bc.command_table([D, D | L, L | B], True, False), "STAND_D_DB_BB")
        self.assertEqual(bc.command_table([R, 0, R], True, False), "DASH")
        self.assertEqual(bc.command_table([D | L], True, False), "CROUCH_GUARD")
        self.assertEqual(bc.command_table([0, A], True, False), "STAND_A")
        self.assertEqual(bc.command_table([A, A], True, False), "STAND")  # a held button is not a new press
        self.assertEqual(bc.command_table([D, D | L, L | B] + [0] * 30 + [A], True, False), "STAND_A")  # window is 30
        self.assertEqual(bc.command_table([D, D | L, L | B, 0, A], True, False), "STAND_D_DB_BA")


class Export(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name) / "capture"
        self.out = Path(self.tmp.name) / "out"

    def game(self, bot, g, keys, seat=1, gz=False, **header):
        d = self.root / bot / f"g{g:04d}"
        (d / "game").mkdir(parents=True)
        mine = [[0] * len(keys[0])]
        rep = replay(mine, keys) if seat == 1 else replay(keys, mine)
        rep.update(header)
        path = d / "game" / ("java_log.json.gz" if gz else "java_log.json")
        with (gzip.open(path, "wt") if gz else open(path, "w")) as fh:
            fh.write(json.dumps(rep))
        (d / "meta.json").write_text(json.dumps({"bot": bot, "game": g, "seed": 100 + g, "target_seat": seat}))

    def test_export_roundtrip_split_and_fidelity(self):
        for g in range(60):
            self.game("Thunder2021", g, [[R, D, D | R | B] + [0] * 30 + [A, D | L, D | L, 0, A | B]], gz=g % 2 == 0)
        s = bc.export(self.root, self.out)
        row = s["bots"]["Thunder2021"]
        self.assertEqual(row["games"], 60)
        self.assertAlmostEqual(row["mapped_share"], 35 / 36, places=6)  # 36 decisions, 35 mapped
        self.assertEqual(row["train_games"] + row["val_games"], 60)
        self.assertTrue(row["train_games"] > row["val_games"] > 0)
        self.assertTrue(row["cloneable"])
        self.assertAlmostEqual(row["exact_key_match"], 37 / 38)
        self.assertEqual(row["exact_action_start_match"], 1.0)
        seen = {}
        for split in ("train", "val"):
            for shard in (self.out / "Thunder2021" / split).glob("*.jsonl.gz"):
                for line in gzip.open(shard, "rt"):
                    rec = json.loads(line)
                    self.assertNotIn(rec["game"], seen, "a game is in two splits")
                    seen[rec["game"]] = split
                    self.assertEqual(set(rec) & {"delayed_obs", "legal_mask"}, set())
                    self.assertEqual(rec["target_seat"], 1)
                    self.assertEqual(len(rec["keys_p1"]), len(rec["cc_action_id"]))
        self.assertEqual(len(seen), 60)
        self.assertEqual(set(seen.values()), {"train", "val"})

    def test_split_is_deterministic_and_game_level(self):
        self.assertEqual(bc.split_of("RHEA_PI", 7), bc.split_of("RHEA_PI", 7))
        share = sum(bc.split_of("RHEA_PI", g) == "train" for g in range(2000)) / 2000
        self.assertTrue(0.82 < share < 0.88)

    def test_low_mapped_share_is_listed_not_cloneable(self):
        for g in range(4):
            self.game("JayBot_GM", g, [[A | B, U | D, A | B, A]])
        s = bc.export(self.root, self.out)
        self.assertEqual(s["not_cloneable"], ["JayBot_GM"])
        self.assertFalse(s["bots"]["JayBot_GM"]["cloneable"])

    def test_blackmamba_refused_in_path_meta_and_replay(self):
        self.game("Thunder2021", 0, [[0, 0]], extra="from BlackMamba")
        with self.assertRaises(SystemExit) as cm:
            bc.export(self.root, self.out)
        self.assertEqual(cm.exception.code, 2)
        bm = Path(self.tmp.name) / "BlackMamba"
        bm.mkdir()
        with self.assertRaises(SystemExit):
            bc.export(bm, self.out)
        p = subprocess.run([sys.executable, str(ROOT / "tools/bc_export.py"), "--root", str(bm), "--out", "x"],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 2)

    def test_meta_naming_blackmamba_is_refused(self):
        self.game("Thunder2021", 0, [[0, 0]])
        meta = self.root / "Thunder2021/g0000/meta.json"
        meta.write_text(json.dumps({"bot": "Thunder2021", "game": 0, "target_seat": 1, "partner": "BlackMamba"}))
        with self.assertRaises(SystemExit) as cm:
            bc.export(self.root, self.out)
        self.assertEqual(cm.exception.code, 2)


class CaptureDriver(unittest.TestCase):
    def run_sh(self, env):
        import os
        return subprocess.run(["bash", str(SCRIPT)], capture_output=True, text=True, env={**os.environ, **env})

    def test_dry_run_lists_every_default_bot_with_real_flags(self):
        p = self.run_sh({"DRY": "1", "GAMES": "4"})
        self.assertEqual(p.returncode, 0, p.stderr)
        for bot in bc.CLONED:
            self.assertIn(f"--opponents {bot} ", p.stdout)
        self.assertNotIn("--opponents MctsAi23i ", p.stdout)
        self.assertEqual(p.stdout.count("tools/eval_bridge.py"), 7 * 4)
        self.assertIn("--capture-dir", p.stdout)
        self.assertIn("--games 1", p.stdout)
        self.assertIn("--search 3,4,16", p.stdout)

    def test_flags_exist_in_eval_bridge(self):
        text = (ROOT / "tools/eval_bridge.py").read_text()
        p = self.run_sh({"DRY": "1", "GAMES": "1", "BOTS": "Thunder2021"})
        flags = {tok for tok in p.stdout.split() if tok.startswith("--")}
        for flag in flags:
            self.assertIn(f'"{flag}"', text, flag)

    def test_mcts23i_can_be_named(self):
        p = self.run_sh({"DRY": "1", "GAMES": "1", "BOTS": "MctsAi23i"})
        self.assertEqual(p.returncode, 0)
        self.assertIn("--opponents MctsAi23i ", p.stdout)

    def test_blackmamba_and_unknown_bots_exit_nonzero(self):
        for bots in ("BlackMamba", "Thunder2021,blackmamba", "Foo"):
            self.assertEqual(self.run_sh({"DRY": "1", "BOTS": bots}).returncode, 2, bots)

    def test_seeds_do_not_repeat_across_bots(self):
        p = self.run_sh({"DRY": "1", "GAMES": "3"})
        seeds = [line.split("--seed ")[1].split()[0] for line in p.stdout.splitlines() if "--seed " in line]
        self.assertEqual(len(seeds), len(set(seeds)))


if __name__ == "__main__":
    unittest.main()
