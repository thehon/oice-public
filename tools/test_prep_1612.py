"""16.12a prep: sweeps/s52.json is the 16.10b control pairing plus a second population member, the trainer's split
is the uniform one, the cell lists are exact, and the stage-1 and stage-2 scorer applies the frozen rule to
fabricated cells."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.test_score_1610 import arm_cells, jar, rounds, sim_cell

ROOT = Path(__file__).resolve().parent.parent
RUN = ROOT / "eval/research/16.12/run.sh"
GUARD = ROOT / "eval/research/16.12/guard.sh"
spec = importlib.util.spec_from_file_location("score1612", ROOT / "eval/research/16.12/score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def sh(script, env_extra):
    return subprocess.run(["bash", str(script)], cwd=ROOT, env=dict(os.environ, **env_extra), capture_output=True,
                          text=True)


class S52(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s52 = json.loads((ROOT / "sweeps/s52.json").read_text())
        cls.s49 = json.loads((ROOT / "sweeps/s49.json").read_text())

    def test_each_d_arm_is_its_c_arm_with_the_two_member_population(self):
        self.assertIs(self.s52["launch_allowed"], False)
        d_arms, c_arms = self.s52["arms"], [a for a in self.s49["arms"] if "-C-" in a["id"]]
        self.assertEqual([a["id"] for a in d_arms], [f"s52{c}-D-d14-s{181 + i}" for i, c in enumerate("abcde")])
        for d, c in zip(d_arms, c_arms):
            do, co = dict(d["overrides"]), dict(c["overrides"])
            self.assertEqual(do.pop("selfplay.population_runs"),
                             "s34a2-exp-shipsearch-s95@99614720,s42a-cont-d14-s102@99614720")
            self.assertEqual(do.pop("selfplay.population_share"), "0.40625")
            co.pop("selfplay.population_runs"), co.pop("selfplay.population_share")
            self.assertEqual(do, co, "D differs from its C arm in the population and nothing else")
            self.assertEqual(do["env.read_block_off"], "1")
            self.assertEqual(do["env.obs_spec"], "8")
            self.assertEqual(d["overrides"]["base.seed"], c["overrides"]["base.seed"])
            self.assertEqual(d["proposal"]["overrides"], d["overrides"])
            self.assertEqual(d["population_allow"], ["s34a2-exp-shipsearch-s95", "s42a-cont-d14-s102"])
            self.assertEqual({k: v for k, v in d.items() if k not in ("id", "overrides", "proposal",
                                                                      "population_allow")},
                             {k: v for k, v in c.items() if k not in ("id", "overrides", "proposal",
                                                                      "population_allow")})

    def test_the_share_is_416_envs_of_1024_and_a_clean_split(self):
        o = self.s52["arms"][0]["overrides"]
        pop = int(float(o["selfplay.population_share"]) * 1024 + 0.5)
        self.assertEqual(pop, 416)
        self.assertEqual(pop % (2 * 2), 0)          # both seats of both members
        self.assertEqual((1024 - pop) % 16, 0)      # eight frozen anchors, both seats each
        self.assertEqual(len(o["selfplay.frozen_runs"].split(",")), 8)

    def test_the_sweep_validator_accepts_it_and_refuses_a_reserved_member(self):
        sys.path.insert(0, str(ROOT / "tools"))
        import sweep
        sweep.refuse_before_build(self.s52["arms"], False, self.s52["base_commit"])
        o = dict(self.s52["arms"][0]["overrides"])
        self.assertIsNone(sweep.population_override_problem(o, ("s34a2-exp-shipsearch-s95", "s42a-cont-d14-s102")))
        arm = dict(self.s52["arms"][0])
        arm.pop("population_allow")  # s34a2 is calibration split: it needs the allowance, s42a does not
        with self.assertRaises(SystemExit):
            sweep.refuse_before_build([arm], False, self.s52["base_commit"])
        self.assertIn("reserved", sweep.population_override_problem(
            {**o, "selfplay.population_runs": "s43a-atk-ship_plain-L1-s111@99614720,s42a-cont-d14-s102@99614720"},
            ("s43a-atk-ship_plain-L1-s111",)) or "")

    def test_the_smoke_sweep_is_one_d_arm_at_2m(self):
        smoke = json.loads((ROOT / "sweeps/s52-smoke.json").read_text())
        self.assertIs(smoke["launch_allowed"], False)
        self.assertEqual([a["id"] for a in smoke["arms"]], ["s52smoke-D-d14-s181"])
        self.assertEqual(smoke["arms"][0]["overrides"]["train.total_timesteps"], "2000000")
        self.assertEqual(smoke["arms"][0]["overrides"]["selfplay.population_share"], "0.40625")

    def test_the_trainers_split_in_code_is_uniform_between_the_two_members(self):
        # engine/tests/test_population.c asserts 208 and 208 envs per buffer and 104 per member and seat (make
        # sweep-self-test); this reads the same function so a change to the assignment cannot slip past it.
        text = (ROOT / "engine/population.h").read_text()
        self.assertIn("out->member = (hist_index / 2) % pop_n;", text)
        self.assertIn("out->learner_seat = hist_index % 2;", text)
        self.assertIn("population on", (ROOT / "tools/puffer_population.patch").read_text())


class PopulationLog(unittest.TestCase):
    LINE = ("population on 1664 envs members s34a2-exp-shipsearch-s95:832,s42a-cont-d14-s102:832 share 0.406 "
            "buffer0 416/1024\n")

    def test_the_two_member_line_is_read(self):
        from tools import check_population_log as cpl
        members = [("s34a2-exp-shipsearch-s95", 832), ("s42a-cont-d14-s102", 832)]
        with tempfile.TemporaryDirectory() as tmp:
            good, bad, swapped, none = (Path(tmp) / n for n in ("good.log", "bad.log", "swap.log", "none.log"))
            good.write_text("x\n" + self.LINE)
            bad.write_text(self.LINE.replace("832,s42a-cont-d14-s102:832", "416,s42a-cont-d14-s102:1248"))
            swapped.write_text(self.LINE.replace("buffer0 416", "buffer0 208"))
            none.write_text("nothing\n")
            self.assertTrue(cpl.check_members(good, members, 416)[0])
            self.assertFalse(cpl.check_members(bad, members, 416)[0])
            self.assertFalse(cpl.check_members(swapped, members, 416)[0])
            self.assertFalse(cpl.check_members(none, members, 416)[0])
            arg = "s34a2-exp-shipsearch-s95:832,s42a-cont-d14-s102:832"
            self.assertEqual(cpl.main([str(good), "--members", arg, "--buffer0", "416"]), 0)
            self.assertEqual(cpl.main([str(bad), "--members", arg, "--buffer0", "416"]), 1)
            with self.assertRaises(SystemExit):
                cpl.main([str(good), "--members", arg])  # the buffer count must be stated
            self.assertEqual(cpl.main([str(good)]), 1)   # the one-member defaults still refuse a two-member line


class PoolSmoke(unittest.TestCase):
    def test_the_smoke_script_checks_the_two_member_line_nan_and_the_zero_block(self):
        out = subprocess.run(
            ["bash", str(ROOT / "eval/research/16.12/pool_smoke.sh"), "a.log", "b.bin"], cwd=ROOT,
            env=dict(os.environ, DRY="1"), capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("--members s34a2-exp-shipsearch-s95:832,s42a-cont-d14-s102:832 --buffer0 416", out.stdout)
        self.assertIn("check_zero_block.py b.bin", out.stdout)


class Cells(unittest.TestCase):
    def test_stage1_sim_lists_only_the_d_arms_cells(self):
        out = sh(RUN, {"STAGE": "1", "PART": "sim", "DRY": "1"})
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("cells 90 ", out.stdout)               # 5 D arms x 2 seats x (EXP1 + 8 families)
        self.assertIn("--seed 1610", out.stdout)
        self.assertIn("--seed 1611", out.stdout)
        self.assertNotIn("s41c-ctl-d14-s101/", out.stdout.split("--opponent-weights")[0])
        self.assertNotIn("E1-s41c", out.stdout)               # the ship's and the C arms' cells are reused
        self.assertNotIn("s49", out.stdout)
        self.assertNotIn("BlackMamba", out.stdout)

    def test_stage1_guard_lists_every_arm_opponent_seat_and_seed(self):
        out = sh(GUARD, {"DRY": "1", "DRY_LINES": "1000"})
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertIn("jobs 880 ", out.stdout)               # 11 arms x 2 opponents x 2 seats x 20 games
        lines = [l.split() for l in out.stdout.splitlines() if l.startswith(("s52", "s49", "s41c"))]
        self.assertEqual(len(lines), 880)
        self.assertEqual({l[3] for l in lines}, {str(160000 + 1000 * g) for g in range(20)})
        self.assertEqual({l[1] for l in lines}, {"s42b", "s42c"})
        self.assertEqual({l[0] for l in lines}, set(score.D_ARMS + score.C_ARMS + [score.SHIP]))
        self.assertTrue(all(sum(1 for l in lines if l[0] == a) == 80 for a in score.D_ARMS + score.C_ARMS))

    def test_stage2_parts_and_their_seeds_for_a_d_candidate(self):
        want = {"sim": ("cells 4 ", "--seed 1612"), "rt": ("cells 4 ", "--seed 13165"),
                "h2h": ("cells 2 ", "--seed 1613"), "mech": ("cells 1 ", "--seed 1614")}
        for part, (cells, seed) in want.items():
            out = sh(RUN, {"STAGE": "2", "PART": part, "CAND": "s52c-D-d14-s183", "DRY": "1"})
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn(cells, out.stdout)
            self.assertIn(seed, out.stdout)
            self.assertIn("s52c-D-d14-s183", out.stdout)

    def test_stage2_refuses_a_missing_c_or_unknown_candidate(self):
        for cand in ("", "s49a-C-d14-s181", "s52z-D-d14-s190", "s49f-B-d14-s181"):
            env = {"STAGE": "2", "PART": "sim", "DRY": "1"}
            if cand:
                env["CAND"] = cand
            self.assertNotEqual(sh(RUN, env).returncode, 0, cand)
        self.assertNotEqual(sh(RUN, {"STAGE": "3", "DRY": "1"}).returncode, 0)

    def test_a_d_arm_with_a_nonzero_block_column_is_voided_and_its_cells_dropped(self):
        import array
        from tools import pad_obs
        from tools.test_pad_actions import write_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            src_bin, src_json, _ = write_checkpoint(tmp, hidden=16, layers=2)
            for arm, bad in (("s52a-D-d14-s181", False), ("s52b-D-d14-s182", True)):
                d = tmp / "ck" / arm
                d.mkdir(parents=True)
                out = d / "0000000099614720.bin"
                pad_obs.pad(str(src_bin), str(src_json), str(out), str(out.with_suffix(".json")), 8)
                if bad:
                    w = array.array("f")
                    w.frombytes(out.read_bytes())
                    w[5 * 280 + 270] = 0.25
                    out.write_bytes(w.tobytes())
            out = sh(RUN, {"STAGE": "1", "PART": "sim", "DRY": "1", "CK": str(tmp / "ck"),
                           "D_ARMS": "s52a-D-d14-s181 s52b-D-d14-s182", "FAMS": "s43a-atk-ship_plain-L1-s111"})
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("voided C arms: s52b-D-d14-s182", out.stdout)
            self.assertNotIn("E1-s52b-D-d14-s182", out.stdout)
            self.assertIn("E1-s52a-D-d14-s181-p1", out.stdout)


def guard_rows(root, arm, per_game_starts, hp=20, seed_shift=0):
    """80 rows for one arm: 20 games a seat against each of s42b and s42c."""
    folder = Path(root) / "rows" / arm
    folder.mkdir(parents=True, exist_ok=True)
    for opp in score.GUARD_OPPS:
        for seat in (0, 1):
            for g in range(20):
                seed = 160000 + 1000 * g
                (folder / f"{opp}-p{seat + 1}-{seed}.json").write_text(json.dumps({
                    "opponent": opp, "seat": seat, "seed": seed, "hp_diff": 0, "starts": per_game_starts,
                    "interrupted": 1, "dealt60": hp * per_game_starts, "frames": 5000}))


class Stage1(unittest.TestCase):
    SHIP_S43, SHIP_STARTS = -300, 20

    def build(self, tmp, exp1=None, s43=None, starts=None, drop=(), short_guard=(), no_ship_guard=False, c_missing=()):
        d, c, g = tmp / "d", tmp / "c", tmp / "guard"
        exp1 = exp1 or [-250, -250, -250, -250, -250]
        s43 = s43 or [-300, -300, -300, -300, -300]
        starts = starts or [20, 20, 20, 20, 20]
        for i, (da, ca) in enumerate(zip(score.D_ARMS, score.C_ARMS)):
            if da not in drop:
                arm_cells(d, da, exp1[i], s43[i])
            if ca not in c_missing:
                arm_cells(c, ca, -300, -300)
                guard_rows(g, ca, 10)
            if da not in short_guard:
                guard_rows(g, da, starts[i])
        arm_cells(c, score.SHIP, -250, self.SHIP_S43)
        if not no_ship_guard:
            guard_rows(g, score.SHIP, self.SHIP_STARTS)
        return d, c, g

    def run_case(self, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            d, c, g = self.build(Path(tmp), **kw)
            return score.stage1(d, c, g)

    def test_the_best_eligible_exp1_arm_is_the_candidate_and_ties_go_to_the_lower_seed(self):
        out = self.run_case(exp1=[-250, -150, -200, -150, -100], starts=[20, 20, 20, 20, 12])
        self.assertEqual(out["eligible"], score.D_ARMS[:4])      # the fifth keeps 12/20 = 0.6 of the ship's starts
        self.assertEqual(out["candidate"], "s52b-D-d14-s182")     # tie at -150 between b and d: the lower seed
        self.assertEqual(out["verdict"], "LEAD: candidate s52b-D-d14-s182")
        self.assertAlmostEqual(out["keeps_the_move"]["s52e-D-d14-s185"], 0.6)

    def test_the_two_eligibility_floors_are_checked_alone(self):
        out = self.run_case(s43=[-360, -300, -300, -300, -300])    # 60 below the ship: not within -50
        self.assertNotIn(score.D_ARMS[0], out["eligible"])
        out = self.run_case(s43=[-350, -300, -300, -300, -300])    # exactly -50: eligible
        self.assertIn(score.D_ARMS[0], out["eligible"])
        out = self.run_case(starts=[15, 16, 16, 20, 20])           # 0.8 x 20 = 16: 15 is out, 16 is in
        self.assertEqual(out["eligible"], score.D_ARMS[1:])

    def test_no_lead_when_nothing_is_eligible(self):
        out = self.run_case(starts=[5, 5, 5, 5, 5])
        self.assertTrue(out["verdict"].startswith("NO LEAD"))
        self.assertNotIn("candidate", out)

    def test_the_d_minus_c_pairing_is_reported_not_gating(self):
        out = self.run_case(exp1=[-200, -200, -200, -200, -200])
        self.assertAlmostEqual(out["D_minus_C"]["exp1_M"][0], 100.0)
        self.assertAlmostEqual(out["D_minus_C"]["starts_per_game"][0], 10.0)
        self.assertEqual(len(out["D_minus_C_pairs"]), 5)

    def test_partial_on_a_missing_d_cell_a_short_guard_or_a_missing_ship(self):
        for kw in ({"drop": (score.D_ARMS[2],)}, {"short_guard": (score.D_ARMS[1],)}, {"no_ship_guard": True}):
            with self.subTest(kw):
                out = self.run_case(**kw)
                self.assertTrue(out["verdict"].startswith("PARTIAL"), out["verdict"])
                self.assertNotIn("candidate", out)

    def test_a_missing_c_cell_blanks_only_the_reported_line(self):
        out = self.run_case(c_missing=(score.C_ARMS[0],))
        self.assertTrue(out["verdict"].startswith("LEAD"), out["verdict"])
        self.assertEqual(len(out["D_minus_C_pairs"]), 4)
        self.assertTrue(out["reported_missing"])

    def test_a_short_guard_opponent_is_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            d, c, g = self.build(Path(tmp))
            row = next((g / "rows" / score.D_ARMS[0]).glob("s42c-p2-*.json"))
            row.unlink()
            out = score.stage1(d, c, g)
        self.assertTrue(out["verdict"].startswith("PARTIAL"))
        self.assertIn("39 of 40", " ".join(out["partial"]))


class Stage2(unittest.TestCase):
    CAND = "s52b-D-d14-s182"

    def build(self, tmp, e1=150, s43=0, bot=0, late=0.002, h2h=10, screen="ADVANCE", fixture=False, no_screen=False,
              drop=False):
        d, c, sim, rt, h2 = (tmp / n for n in ("d", "c", "sim", "rt", "h2h"))
        arm_cells(d, self.CAND, -250 + s43, -300 + s43)
        arm_cells(c, score.SHIP, -250, -300)
        for k in (1, 2):
            sim_cell(sim, f"E1-{self.CAND}-p{k}", -250 + e1, 200)
            sim_cell(sim, f"E1-{score.SHIP}-p{k}", -250, 200)
        for bot_name in ("Thunder2021", "ERHEA_PI"):
            for arm in ("K", "S"):
                name = f"R-{arm}-{bot_name}"
                jar(rt / "ck" / name / f"{bot_name}.jsonl", 100 + (bot if arm == "K" else 0), 100)
                (rt / "reports").mkdir(exist_ok=True)
                if not (drop and name == "R-K-ERHEA_PI"):
                    (rt / "reports" / f"{name}.json").write_text(json.dumps({"latency": {
                        "n": 10000, "over_16_67_ms": int(10000 * (late if arm == "K" else 0.001))}}))
        for name, idx in (("H-K-p1", 0), ("H-K-p2", 1)):
            cell = h2 / "ck" / name
            cell.mkdir(parents=True)
            (cell / "checkpoint.jsonl").write_text("".join(
                json.dumps({"round_results": rounds(h2h + (i % 5) * 3, idx)}) + "\n" for i in range(200)))
        shot = tmp / "screen.json"
        if not no_screen:
            shot.write_text(json.dumps({"status": screen, "fixture": fixture}))
        return d, c, sim, rt, h2, shot

    def run_case(self, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            d, c, sim, rt, h2, shot = self.build(Path(tmp), **kw)
            return score.stage2(self.CAND, d, c, sim, rt, h2, shot)

    def test_confirmed_needs_all_five(self):
        out = self.run_case()
        self.assertIn("CONFIRMED", out["verdict"])
        self.assertNotIn("NOT", out["verdict"])
        self.assertEqual(len(out["items"]), 5)

    def test_each_item_fails_alone(self):
        self.assertIn("1 simulator EXP1", self.run_case(e1=60)["verdict"])
        self.assertIn("2 simulator s43", self.run_case(s43=-80, e1=300)["verdict"])
        self.assertIn("3 short Thunder2021 screen", self.run_case(screen="STOP")["verdict"])
        self.assertIn("4 Java real time", self.run_case(bot=-80)["verdict"])
        self.assertIn("4 Java real time", self.run_case(late=0.02)["verdict"])
        self.assertIn("5 head to head", self.run_case(h2h=-120)["verdict"])

    def test_a_fixture_or_missing_screen_never_counts(self):
        self.assertIn("3 short Thunder2021 screen", self.run_case(fixture=True)["verdict"])
        for screen in ("PARTIAL", "INVALID_TIMING"):
            self.assertIn("NOT CONFIRMED", self.run_case(screen=screen)["verdict"])
        self.assertTrue(self.run_case(no_screen=True)["verdict"].startswith("PARTIAL"))

    def test_a_missing_report_is_partial(self):
        self.assertTrue(self.run_case(drop=True)["verdict"].startswith("PARTIAL"))


if __name__ == "__main__":
    unittest.main()
