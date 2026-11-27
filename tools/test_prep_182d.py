"""18.2d prep: sweeps/s57.json (parity of the Ctrl and Blind arms, the starter pool's numbers, the validators), the Phase 1 driver's
cell lists (DRY=1), and the scorer on fabricated cells."""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import sweep  # noqa: E402
from test_league_v2 import C_SOURCE  # noqa: E402
from test_score_1610 import rounds  # noqa: E402

RUN = ROOT / "eval/research/18.2/run_phase1.sh"
FINAL = "0000000499875840"


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


score = load("score_phase1", "eval/research/18.2/score_phase1.py")


def dry(part, **env):
    full = dict(os.environ, DRY="1", PART=part, **env)
    return subprocess.run(["bash", str(RUN)], cwd=ROOT, env=full, capture_output=True, text=True)


class S57(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sweep = json.loads((ROOT / "sweeps/s57.json").read_text())
        cls.arms = {a["id"]: a for a in cls.sweep["arms"]}

    def test_nine_arms_three_paired_seeds_and_no_launch(self):
        self.assertIs(self.sweep["launch_allowed"], False)
        self.assertEqual(list(self.arms), score.ARMS)
        self.assertEqual(len(self.arms), 9)
        for group in (score.CTRL, score.BLIND, score.CLEAN):
            self.assertEqual([a.rsplit("-s", 1)[1] for a in group], ["2001", "2002", "2003"])
            for arm in group:
                self.assertEqual(self.arms[arm]["overrides"]["base.seed"], arm.rsplit("-s", 1)[1])
                self.assertEqual(self.arms[arm]["proposal"]["overrides"], self.arms[arm]["overrides"])
                self.assertEqual(self.arms[arm]["overrides"]["train.total_timesteps"], "500000000")

    def test_ctrl_and_blind_differ_only_in_use_live_control(self):
        for c, b in zip(score.CTRL, score.BLIND):
            oc, ob = dict(self.arms[c]["overrides"]), dict(self.arms[b]["overrides"])
            self.assertEqual((oc.pop("env.use_live_control"), ob.pop("env.use_live_control")), ("1", "0"))
            self.assertEqual(oc, ob)
            self.assertEqual({k: v for k, v in self.arms[c].items() if k not in ("id", "overrides", "proposal")},
                             {k: v for k, v in self.arms[b].items() if k not in ("id", "overrides", "proposal")})

    def test_the_v2_arms_are_the_frozen_recipe_and_the_control_is_legacy(self):
        want = {"env.cadence_mode": "cc", "env.obs_spec": "9", "policy.arch": "resmlp", "policy.hidden_size": "512",
                "policy.num_layers": "4", "train.learner_rows_only": "1", "train.norm_adv": "1",
                "train.mask_draining_frames": "1", "train.priv_critic": "1", "train.aux_pred_coef": "0.1",
                "train.reward_clip": "2.0", "train.replay_ratio": "1.0", "train.ent_coef": "0.02"}
        for arm in score.CTRL + score.BLIND:
            for key, value in want.items():
                self.assertEqual(self.arms[arm]["overrides"][key], value, (arm, key))
        for arm in score.CLEAN:
            o = self.arms[arm]["overrides"]
            self.assertEqual((o["env.cadence_mode"], o["env.obs_spec"], o["policy.arch"], o["train.learner_rows_only"]),
                             ("repeat", "3", "mingru", "1"))
            for key in ("env.use_live_control", "train.priv_critic", "train.aux_pred_coef", "train.mask_draining_frames",
                        "train.norm_adv", "policy.hidden_size", "train.replay_ratio"):   # replay_ratio: the legacy default, 1.0
                self.assertNotIn(key, o)

    def test_every_arm_has_the_same_starter_pool_with_no_ancient_checkpoint(self):
        keys = ("vec.total_agents", "vec.num_buffers", "vec.hist_policy_percent", "selfplay.pool_mode", "selfplay.pool_slots",
                "selfplay.population_runs", "selfplay.population_share", "selfplay.pfsp_p")
        first = {k: self.arms[score.ARMS[0]]["overrides"][k] for k in keys}
        for arm in score.ARMS:
            o = self.arms[arm]["overrides"]
            self.assertEqual({k: o[k] for k in keys}, first)
            for forbidden in ("selfplay.frozen_runs", "selfplay.frozen_run", "train.init_run", "selfplay.frozen_path"):
                self.assertNotIn(forbidden, o)
        self.assertEqual(first["selfplay.population_runs"], ",".join(f"bot:{i}" for i in range(154, 160)))

    def test_the_starter_pool_is_a_quarter_a_half_and_a_quarter(self):
        o = self.arms[score.ARMS[0]]["overrides"]
        envs = int(o["vec.total_agents"]) // int(o["vec.num_buffers"]) // 2
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "layout.c"
            src.write_text(C_SOURCE)
            exe = Path(tmp) / "layout"
            subprocess.run(["cc", "-std=c11", "-O1", f"-I{ROOT / 'engine'}", str(src), "-o", str(exe)], check=True)
            out = subprocess.run([str(exe), str(envs), o["vec.hist_policy_percent"], o["selfplay.population_share"], "6",
                                  o["selfplay.pool_slots"]], capture_output=True, text=True, check=True).stdout
        lay = json.loads(out)
        self.assertEqual(lay["rc"], 0)
        self.assertEqual((lay["live"], lay["recipe"], lay["population"]), (envs // 4, envs // 2, envs // 4))
        self.assertEqual(lay["member_envs"][:6], [envs // 24] * 6)
        self.assertEqual(lay["slot_envs"][:4], [envs // 8] * 4)

    def test_the_validators_pass_every_arm_and_the_final_step_is_the_driver_default(self):
        for arm in self.sweep["arms"]:
            sweep.refuse_before_build([arm], False, self.sweep["base_commit"])
        step = sweep.scheduled_checkpoint_step(self.arms[score.ARMS[0]]["overrides"], self.sweep["base_commit"])
        self.assertEqual(f"{step:016d}", FINAL)
        self.assertIn(f"FINAL=${{FINAL:-{FINAL}}}", RUN.read_text())

    def test_make_s57_reproduces_the_committed_file(self):
        subprocess.run(["python3", str(ROOT / "eval/research/18.2/make_s57.py")], check=True, capture_output=True)
        again = json.loads((ROOT / "sweeps/s57.json").read_text())
        self.assertEqual(again, self.sweep)


class Driver(unittest.TestCase):
    def test_sim_cells_are_plain_for_every_arm_and_searched_only_for_the_ship(self):
        res = dry("sim")
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = [line for line in res.stdout.splitlines() if "|sim|" in line]
        self.assertEqual(len(lines), 9 * 2 * 3)
        self.assertIn("cells 54", res.stdout)
        for line in lines:
            name, _kind, _keep, args = line.split("|", 3)
            arm = name.split("-")[1] if name[0] != "E" else name.split("-")[2]
            if name.startswith("X-"):
                self.assertIn("--search 3,4,16", args)
                self.assertIn("s41c-ctl-d14-s101", args.split("--weights")[1].split()[0])
                self.assertIn(f"{arm}-", args.split("--opponent-weights")[1].split()[0] + "-")
            else:
                self.assertNotIn("--search", args, name)
                self.assertTrue(args.split("--weights")[1].split()[0].endswith(f"{FINAL}.bin"), name)
        self.assertNotIn("BlackMamba", res.stdout)

    def test_seats_pair_up_in_every_cell_kind(self):
        lines = [line for line in dry("sim").stdout.splitlines() if "|sim|" in line]
        for line in lines:
            name, _k, _g, args = line.split("|", 3)
            seat = int(args.split("--seat ")[1].split()[0])
            k = int(name[-1])
            want = (k - 1) if not name.startswith("X-") else (2 - k)
            self.assertEqual(seat, want, name)   # X: s41c is the player, so it sits opposite the arm
            self.assertIn("--episodes 200", args)

    def test_bots_cells_use_the_cc_cadence_for_v2_arms_only(self):
        res = dry("bots")
        self.assertIn("cells 18", res.stdout)
        for line in res.stdout.splitlines():
            if "|bots|" not in line:
                continue
            self.assertIn("--bots 154,155,156,157,158,159", line)
            self.assertEqual("--cadence-mode cc" in line, "V1Clean" not in line, line)
            self.assertNotIn("--search", line)

    def test_rt_needs_the_two_best_arms_and_runs_them_plain(self):
        self.assertNotEqual(dry("rt").returncode, 0)
        self.assertNotEqual(dry("rt", CTRL_BEST="s57d-V2Blind-s2001", BLIND_BEST="s57d-V2Blind-s2001").returncode, 0)
        res = dry("rt", CTRL_BEST="s57b-V2Ctrl-s2002", BLIND_BEST="s57e-V2Blind-s2002")
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = [line for line in res.stdout.splitlines() if "|plain|" in line]
        self.assertEqual(len(lines), 4)
        for line in lines:
            self.assertIn("--no-input-sync", line)
            self.assertNotIn("--search", line)
            self.assertIn("--games 100", line)
        self.assertEqual({line.split("--seed ")[1].split()[0] for line in lines}, {"13165", "14165"})
        self.assertEqual({line.split("--opponents ")[1].split()[0] for line in lines}, {"Thunder2021", "ERHEA_PI"})

    def test_an_unknown_part_and_an_output_directory_with_output_are_refused(self):
        self.assertNotEqual(dry("nope").returncode, 0)
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "x").write_text("a")
            res = subprocess.run(["bash", str(RUN)], cwd=ROOT, capture_output=True, text=True,
                                 env=dict(os.environ, PART="sim", EVAL_OUT=tmp, CK=tmp))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("refusing", res.stdout)


def write_sim(root, name, margin, n=200):
    path = Path(root) / "ck" / name / "checkpoint.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"hp_diff_sum": margin + (i % 5) * 2 - 4}) + "\n" for i in range(n)))


def write_bots(root, arm, margin):
    reports = Path(root) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    for bot in score.BOT_IDS:
        for k in (1, 2):
            (reports / f"20261124T000000Z-phase1-{arm}-p{k}-bot{bot}.json").write_text(json.dumps(
                {"results": {"hp_differential": {"mean": margin, "low": margin - 10, "high": margin + 10, "n": 100}}}))


def write_rt(root, arm, bot, margin, late_n=0, n=100):
    path = Path(root) / "ck" / f"R-{arm}-{bot}" / f"{bot}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"round_results": rounds(margin + (i % 5) * 3, 0)}) + "\n" for i in range(n)))
    rep = Path(root) / "reports"
    rep.mkdir(parents=True, exist_ok=True)
    (rep / f"R-{arm}-{bot}.json").write_text(json.dumps({"latency": {"n": 1000, "over_16_67_ms": late_n}}))


class Picks(unittest.TestCase):
    """18.2d-prep.1. CTRL_BEST and BLIND_BEST: in each family the highest plain head-to-head margin, a tie to the lower seed, from the
    H cells alone (no bot or real-time cell needed)."""

    def h2h_only(self, tmp, ctrl, blind, short=()):
        sim = Path(tmp) / "sim"
        for group, margins in ((score.CTRL, ctrl), (score.BLIND, blind)):
            for arm, m in zip(group, margins):
                for k in (1, 2):
                    write_sim(sim, f"H-{arm}-p{k}", m, n=150 if arm in short else 200)
        (Path(tmp) / "bots").mkdir()
        return str(sim), str(Path(tmp) / "bots")

    def test_the_best_of_each_family_is_named_from_the_h_cells_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots = self.h2h_only(tmp, ctrl=(100, 300, 200), blind=(50, 40, 70))
            out = score.score(sim, bots)
        self.assertTrue(out["verdict"].startswith("PARTIAL"))
        self.assertEqual((out["best_ctrl"], out["best_blind"]), ("s57b-V2Ctrl-s2002", "s57f-V2Blind-s2003"))
        self.assertEqual(out["best_v2"], "s57b-V2Ctrl-s2002")

    def test_a_tie_goes_to_the_lower_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots = self.h2h_only(tmp, ctrl=(300, 100, 300), blind=(80, 80, 80))
            out = score.score(sim, bots)
        self.assertEqual((out["best_ctrl"], out["best_blind"]), ("s57a-V2Ctrl-s2001", "s57d-V2Blind-s2001"))

    def test_an_arm_with_a_short_h_cell_is_not_picked(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots = self.h2h_only(tmp, ctrl=(100, 300, 200), blind=(50, 40, 70), short=("s57b-V2Ctrl-s2002",))
            out = score.score(sim, bots)
        self.assertEqual(out["best_ctrl"], "s57c-V2Ctrl-s2003")

    def test_the_cli_prints_the_two_lines_even_when_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots = self.h2h_only(tmp, ctrl=(100, 300, 200), blind=(50, 40, 70))
            res = subprocess.run([sys.executable, str(ROOT / "eval/research/18.2/score_phase1.py"), "--sim", sim, "--bots", bots],
                                 capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = res.stdout.strip().splitlines()
        self.assertEqual(lines[-2:], ["CTRL_BEST=s57b-V2Ctrl-s2002", "BLIND_BEST=s57f-V2Blind-s2003"])

    def test_nothing_is_named_with_no_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "bots").mkdir()
            out = score.score(str(Path(tmp) / "sim"), str(Path(tmp) / "bots"))
        self.assertIsNone(out["best_ctrl"])
        self.assertIsNone(out["best_blind"])

    def test_the_rt_driver_reads_the_score_and_the_environment_overrides_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots = self.h2h_only(tmp, ctrl=(100, 300, 200), blind=(50, 40, 70))
            printed = subprocess.run([sys.executable, str(ROOT / "eval/research/18.2/score_phase1.py"), "--sim", sim, "--bots", bots],
                                     capture_output=True, text=True).stdout
            score_json = Path(tmp) / "score.txt"
            score_json.write_text(printed)   # the CLI's own output: the JSON, the verdict, the two lines
            res = dry("rt", SCORE_JSON=str(score_json))
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("rt arms: CTRL_BEST=s57b-V2Ctrl-s2002 BLIND_BEST=s57f-V2Blind-s2003 (source: " + str(score_json) + ")",
                          res.stderr)
            self.assertEqual(len([line for line in res.stdout.splitlines() if "|plain|" in line]), 4)
            self.assertIn("s57b-V2Ctrl-s2002", res.stdout)
            over = dry("rt", SCORE_JSON=str(score_json), CTRL_BEST="s57a-V2Ctrl-s2001")
            self.assertIn("CTRL_BEST=s57a-V2Ctrl-s2001 BLIND_BEST=s57f-V2Blind-s2003", over.stderr)
            both = dry("rt", SCORE_JSON=str(score_json), CTRL_BEST="s57c-V2Ctrl-s2003", BLIND_BEST="s57e-V2Blind-s2002")
            self.assertIn("CTRL_BEST=s57c-V2Ctrl-s2003 BLIND_BEST=s57e-V2Blind-s2002 (source: the environment)", both.stderr)
            self.assertNotEqual(dry("rt", SCORE_JSON=str(Path(tmp) / "absent.json")).returncode, 0)
            empty = Path(tmp) / "empty.txt"
            empty.write_text('{"best_ctrl": null, "best_blind": null}\n')
            self.assertNotEqual(dry("rt", SCORE_JSON=str(empty)).returncode, 0)


class Scorer(unittest.TestCase):
    def build(self, tmp, ctrl=(300, 280, 320), blind=(250, 240, 260), clean=(20, 10, 30), rt_margin=400, late=0):
        sim, bots, rt = Path(tmp) / "sim", Path(tmp) / "bots", Path(tmp) / "rt"
        for group, plain in ((score.CTRL, ctrl), (score.BLIND, blind), (score.CLEAN, clean)):
            for arm, m in zip(group, plain):
                for k in (1, 2):
                    write_sim(sim, f"H-{arm}-p{k}", m)
                    if arm in score.CLEAN:   # 18.2d: env_eval refuses search against a cc seat; only V1Clean has X cells
                        write_sim(sim, f"X-{arm}-p{k}", -(m - 150))
                    write_sim(sim, f"E1-{arm}-p{k}", m + 50)
                write_bots(bots, arm, m + 100)
        best_c = score.CTRL[ctrl.index(max(ctrl))]
        best_b = score.BLIND[blind.index(max(blind))]
        for arm in (best_c, best_b):
            for bot in score.RT_BOTS:
                write_rt(rt, arm, bot, rt_margin, late)
        return str(sim), str(bots), str(rt)

    def test_a_clean_win_is_go_and_picks_the_live_control_by_the_paired_margin(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots, rt = self.build(tmp)
            out = score.score(sim, bots, rt)
        self.assertTrue(out["verdict"].startswith("GO:"), out["verdict"])
        self.assertEqual(out["best_ctrl"], "s57c-V2Ctrl-s2003")
        self.assertEqual(out["best_blind"], "s57f-V2Blind-s2003")
        self.assertEqual(out["go_arm"], "s57c-V2Ctrl-s2003")
        self.assertEqual(out["use_live_control"], 1)
        self.assertTrue(out["use_live_control_significant"])
        self.assertAlmostEqual(out["ctrl_minus_blind"]["h2h_plain"][0], 50.0, delta=15)
        self.assertEqual(out["arms"]["s57g-V1Clean-s2001"]["h2h_searched"], 20 - 150)   # X is negated: the arm's view
        self.assertIsNone(out["arms"]["s57a-V2Ctrl-s2001"]["h2h_searched"])               # a v2 arm's X is not runnable
        self.assertNotIn("X-", " ".join(out["partial"]))
        self.assertEqual(len(out["ctrl_minus_blind"]["pairs"]), 3)

    def test_blind_ahead_chooses_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots, rt = self.build(tmp, ctrl=(220, 215, 225), blind=(300, 290, 310))
            out = score.score(sim, bots, rt)
        self.assertEqual(out["use_live_control"], 0)
        self.assertEqual(out["go_arm"], "s57f-V2Blind-s2003")

    def test_each_gate_can_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots, rt = self.build(tmp, ctrl=(150, 140, 160), blind=(120, 110, 130))
            self.assertIn("1 plain h2h vs s41c >= +200", score.score(sim, bots, rt)["verdict"])
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots, rt = self.build(tmp, rt_margin=100)
            self.assertIn("2 real time M >= +150 vs both", score.score(sim, bots, rt)["verdict"])
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots, rt = self.build(tmp, late=6)   # 6 of 1000 is 0.6% late
            self.assertIn("3 late share <= 0.5%", score.score(sim, bots, rt)["verdict"])
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots, rt = self.build(tmp, late=5)   # exactly 0.5% passes
            self.assertTrue(score.score(sim, bots, rt)["verdict"].startswith("GO"))

    def test_a_missing_or_short_cell_is_partial_and_no_rt_is_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots, rt = self.build(tmp)
            write_sim(sim, "H-s57a-V2Ctrl-s2001-p1", 300, n=150)
            self.assertTrue(score.score(sim, bots, rt)["verdict"].startswith("PARTIAL"))
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots, rt = self.build(tmp)
            (Path(bots) / "reports" / next(p.name for p in (Path(bots) / "reports").glob("*bot155*"))).unlink()
            self.assertTrue(score.score(sim, bots, rt)["verdict"].startswith("PARTIAL"))
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots, _rt = self.build(tmp)
            out = score.score(sim, bots)
            self.assertTrue(out["verdict"].startswith("PARTIAL"))
            self.assertIn("best_ctrl", out)   # the sim and bots scores name the two arms to play in real time

    def test_the_cli_prints_a_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            sim, bots, rt = self.build(tmp)
            res = subprocess.run([sys.executable, str(ROOT / "eval/research/18.2/score_phase1.py"), "--sim", sim, "--bots", bots,
                                  "--rt", rt], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = res.stdout.strip().splitlines()
        self.assertTrue(lines[-3].startswith("GO:"))
        self.assertEqual(lines[-2:], ["CTRL_BEST=s57c-V2Ctrl-s2003", "BLIND_BEST=s57f-V2Blind-s2003"])


if __name__ == "__main__":
    unittest.main()
