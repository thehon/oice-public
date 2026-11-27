"""18.4a: the PSRO generation generator (eval/research/18.4/make_psro_gen.py), its scorer (score_gen.py), the cell runner
(run_gen.sh DRY=1), the clone publisher (tools/publish_clone_run.py) and eval.py's --no-build. No training, no box."""
import contextlib
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import eval as eval_tool  # noqa: E402
import publish_clone_run as pub  # noqa: E402
import sweep  # noqa: E402

RUN = ROOT / "eval/research/18.4/run_gen.sh"
MAIN0 = "s57c-V2Ctrl-s2003@499875840"


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


gen = load("make_psro_gen", "eval/research/18.4/make_psro_gen.py")
score = load("score_gen", "eval/research/18.4/score_gen.py")


def sidecar_reader(live=0):
    def read(run_id, step):
        return {"obs_spec": 9, "obs_size": 752, "hidden_size": 512, "num_layers": 4, "cadence_mode": "cc",
                "use_live_control": bool(live)}
    return read


def member_reader(live=0, **bad):
    """A sidecar reader for make_psro_gen: every member is a good 512 x 4 cc resmlp obs-9 member with use_live_control `live`, except
    those named in `bad` (member -> dict of sidecar keys to override)."""
    def read(member):
        side = {"obs_spec": 9, "obs_size": 752, "hidden_size": 512, "num_layers": 4, "cadence_mode": "cc", "arch": "resmlp",
                "use_live_control": bool(live)}
        side.update(bad.get(member, {}))
        return side
    return read


def validate(doc, live=0):
    for arm in doc["arms"]:
        sweep.refuse_before_build([dict(arm)], False, doc["base_commit"], member_sidecar=sidecar_reader(live))


def final_step(doc, index=0):
    return sweep.scheduled_checkpoint_step(doc["arms"][index]["overrides"], doc["base_commit"])


def fake_clone(bot, tag="x"):
    return {"bot": bot, "sha256": (tag * 64)[:64]}


def write_sim(root, name, margin, n=200):
    path = Path(root) / "ck" / name / "checkpoint.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"hp_diff_sum": margin + (i % 5) * 2 - 4}) + "\n" for i in range(n)))


def write_bots(root, arm, bots, margin, n=100):
    reports = Path(root) / "reports"
    reports.mkdir(parents=True, exist_ok=True)
    for bot in bots:
        for k in (1, 2):
            (reports / f"20261124T000000Z-psro-{arm}-p{k}-bot{bot}.json").write_text(json.dumps(
                {"results": {"hp_differential": {"mean": margin, "n": n}}}))


def write_diversity(root, arm, counts=None, games=4):
    counts = counts or [10] * 42
    for k in (1, 2):
        path = Path(root) / "ck" / f"D-{arm}-p{k}" / "diversity.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"games": games, "counts": counts, "decisions": sum(counts), "in_range": sum(counts), "seat": k - 1}))


def qualified_file(tmp, g, ids, extra=None, main=MAIN0):
    exp, probe = gen.exp_sweeps(g, MAIN0, 0, read_sidecar=member_reader(0))
    steps = final_step(exp)
    doc = {"gen": g, "main": main, "qualified": [{"id": i, "run_step": f"{i}@{steps}"} for i in ids], "exploiters": {},
           "partial": [], "verdict": f"{len(ids)} of 4 exploiters qualify"}
    doc.update(extra or {})
    path = Path(tmp) / f"g{g}-exp-score.json"
    path.write_text(json.dumps(doc))
    return path


class Exploiters(unittest.TestCase):
    def test_gen1_and_gen3_sweeps_pass_the_arm_validators(self):
        for g, main in ((1, MAIN0), (3, "s58g2m-main-s58250@1499999999")):
            exp, probe = gen.exp_sweeps(g, main, 0, read_sidecar=member_reader(0))
            for doc in (exp, probe):
                self.assertIs(doc["launch_allowed"], False)
                self.assertEqual(doc["base_commit"], gen.BASE_COMMIT)
                validate(doc)
            self.assertEqual([a["id"] for a in exp["arms"]], [f"s58g{g}x-{s}-s{58000 + 100 * g + k}" for k, s in enumerate(gen.STYLES)])
            self.assertEqual([a["id"] for a in probe["arms"]], [f"s58g{g}p-probe-s{s}" for s in (3901, 3902, 3903)])

    def test_the_mix_is_the_frozen_main_and_the_six_bots_and_the_envs_divide(self):
        exp, probe = gen.exp_sweeps(1, MAIN0, 1, read_sidecar=member_reader(1))
        for arm in exp["arms"] + probe["arms"]:
            o = arm["overrides"]
            self.assertEqual((o["vec.hist_policy_percent"], o["selfplay.frozen_runs"], o["selfplay.pool_mode"]), ("1.0", MAIN0, "frozen"))
            self.assertEqual(o["selfplay.population_runs"], "bot:154,bot:155,bot:156,bot:157,bot:158,bot:159")
            self.assertEqual(o["selfplay.population_share"], "0.2")
            self.assertEqual(o["train.total_timesteps"], "300000000")
            self.assertEqual(o["env.use_live_control"], "1")
            envs = int(o["vec.total_agents"]) // int(o["vec.num_buffers"]) // 2
            self.assertEqual(round(0.2 * envs), 96)
            self.assertEqual(96 % 12, 0)
            self.assertEqual(round(0.2 * envs) % (2 * 6), 0)

    def test_pool_keys_come_from_s57_pool(self):
        exp, probe = gen.exp_sweeps(1, MAIN0, 0, read_sidecar=member_reader(0))
        for arm in exp["arms"] + probe["arms"]:
            for key in ("vec.total_agents", "vec.num_buffers", "selfplay.opp_timeout_steps"):
                self.assertEqual(arm["overrides"][key], gen.s57.POOL[key], key)
        saved = dict(gen.s57.POOL)
        try:
            gen.s57.POOL.update({"vec.total_agents": "1920", "vec.num_buffers": "2", "selfplay.opp_timeout_steps": "777"})
            exp, _ = gen.exp_sweeps(1, MAIN0, 0, read_sidecar=member_reader(0))
            o = exp["arms"][0]["overrides"]
            self.assertEqual((o["vec.total_agents"], o["vec.num_buffers"], o["selfplay.opp_timeout_steps"]), ("1920", "2", "777"))
        finally:
            gen.s57.POOL.clear()
            gen.s57.POOL.update(saved)

    def test_the_recipe_is_imported_from_s57_not_copied(self):
        exp, _ = gen.exp_sweeps(1, MAIN0, 0, read_sidecar=member_reader(0))
        s57 = gen.s57
        for arm in exp["arms"]:
            for key, value in {**s57.V2}.items():
                self.assertEqual(arm["overrides"][key], value, key)
            self.assertEqual(arm["overrides"]["base.async"], "0")
            self.assertEqual(arm["overrides"]["env.delay"], "14")
        self.assertEqual(exp["arms"][0]["overrides"]["train.ent_coef"], "0.02")

    def test_no_init_run_on_any_exploiter_or_probe(self):
        exp, probe = gen.exp_sweeps(2, MAIN0, 0, read_sidecar=member_reader(0))
        for arm in exp["arms"] + probe["arms"]:
            self.assertNotIn("train.init_run", arm["overrides"])

    def test_the_four_style_key_sets(self):
        exp, _ = gen.exp_sweeps(1, MAIN0, 0, read_sidecar=member_reader(0))
        style_keys = {k for k in sweep_style_keys()}
        got = {}
        for arm in exp["arms"]:
            got[arm["id"].split("-")[1]] = {k: v for k, v in arm["overrides"].items() if k in style_keys}
        self.assertEqual(got, {"std": {}, "def": {"env.style_taken": "1.0"},
                               "agg": {"env.style_dealt": "1.0", "env.style_time": "0.25"},
                               "zone": {"env.style_dist": "0.25", "env.style_dist_pref": "220"}})

    def test_probes_are_standard_with_the_fixed_seeds_every_generation(self):
        for g in (1, 2, 5):
            exp, probe = gen.exp_sweeps(g, MAIN0, 0, read_sidecar=member_reader(0))
            std = exp["arms"][0]["overrides"]
            for arm, seed in zip(probe["arms"], (3901, 3902, 3903)):
                o = arm["overrides"]
                self.assertEqual(o["base.seed"], str(seed))
                self.assertEqual({k: v for k, v in o.items() if k != "base.seed"}, {k: v for k, v in std.items() if k != "base.seed"})

    def run_cli(self, argv):
        """gen.main in process with the sidecar reader stubbed (the real one fetches origin/run/<id>)."""
        real = gen.sidecar_reader
        gen.sidecar_reader = lambda clone_paths=None, **kw: member_reader(0)
        try:
            with contextlib.redirect_stdout(io.StringIO()) as out:
                code = gen.main(argv)
        finally:
            gen.sidecar_reader = real
        return code, out.getvalue()

    def test_cli_writes_both_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            code, _ = self.run_cli(["exp", "--gen", "1", "--main", MAIN0, "--live-control", "0", "--sweeps-dir", tmp])
            self.assertEqual(code, 0)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["s58-g1-exp.json", "s58-g1-probe.json"])
        res = subprocess.run([sys.executable, str(ROOT / "eval/research/18.4/make_psro_gen.py"), "exp", "--gen", "1", "--main", MAIN0],
                             capture_output=True, text=True)
        self.assertNotEqual(res.returncode, 0)   # --live-control has no default

    def test_the_main_cli_reads_clone_sidecars_from_the_manifest_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            entries = []
            for bot, live in (("Thunder2021", 0), ("ERHEA_PI", 1)):
                binf = tmp / f"{bot}.bin"
                binf.write_bytes(b"x")
                binf.with_suffix(".json").write_text(json.dumps(member_reader(live)("c")))
                entries.append({"bot": bot, "sha256": ("a" if live else "b") * 64, "bin": str(binf)})
            manifest = tmp / "m.json"
            manifest.write_text(json.dumps({"qualified": entries}))
            score_path = qualified_file(tmp, 1, ["s58g1x-std-s58100"])
            real = gen.sidecar_reader
            argv = ["main", "--gen", "1", "--exp-scores", str(score_path), "--prev-mains", MAIN0, "--clones-manifest", str(manifest),
                    "--live-control", "0", "--sweeps-dir", str(tmp)]
            gen.sidecar_reader = lambda clone_paths=None, **kw: (
                lambda m: json.loads(Path(clone_paths[m]).with_suffix(".json").read_text()) if m in clone_paths else member_reader(0)(m))
            try:
                with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
                    gen.main(argv)              # the ERHEA_PI clone is live 1, the run is live 0
                self.assertIn("ERHEA_PI", err.getvalue())
                manifest.write_text(json.dumps({"qualified": entries[:1]}))
                with contextlib.redirect_stdout(io.StringIO()):
                    self.assertEqual(gen.main(argv), 0)
            finally:
                gen.sidecar_reader = real
            doc = json.loads((tmp / "s58-g1-main.json").read_text())
            self.assertIn("c18-Thunder2021-", doc["arms"][0]["overrides"]["selfplay.population_runs"])


def sweep_style_keys():
    return ("env.style_dealt", "env.style_taken", "env.style_time", "env.style_dist", "env.style_dist_pref")


class League(unittest.TestCase):
    def build(self, prev, exps, clones, bots=6):
        return gen.build_league([f"m{i}@1" for i in range(prev)], [f"e{i}@1" for i in range(exps)],
                                [f"c{i}@0" for i in range(clones)], tuple(f"bot:{154 + i}" for i in range(bots)))

    def test_allowed_counts_divide_the_180_league_envs(self):
        self.assertEqual(gen.ALLOWED_COUNTS, (1, 2, 3, 5, 6, 9, 10, 15))

    def test_member_counts_after_trimming(self):
        for prev in range(1, 3):
            for exps in range(0, 9):
                for clones in range(0, 7):
                    try:
                        league = self.build(prev, exps, clones)
                    except SystemExit:
                        continue
                    n = len(league)
                    self.assertIn(n, gen.ALLOWED_COUNTS)
                    kinds = [w for _m, w in league]
                    self.assertEqual(kinds.count("previous main"), prev)
                    self.assertGreaterEqual(kinds.count("C bot"), 2)

    def test_a_gen3_league_trims_bots_first_then_the_oldest_exploiter(self):
        prev = ["pm1@1", "pm2@1"]
        exps = [f"e{i}@1" for i in range(8)]          # newest first
        clones = [f"c{i}@0" for i in range(4)]
        league = gen.build_league(prev, exps, clones)
        members = [m for m, _ in league]
        self.assertEqual(len(members), 15)             # 2 + 8 + 4 + 6 = 20 -> bots to 2 = 16 -> not allowed -> one exploiter
        self.assertEqual([m for m in members if m.startswith("bot:")], ["bot:154", "bot:155"])
        self.assertEqual([m for m in members if m.startswith("e")], [f"e{i}@1" for i in range(7)])   # the oldest, e7, is gone
        self.assertEqual(members[:2], prev)
        self.assertEqual(len([m for m in members if m.startswith("c")]), 4)

    def test_fill_caps_two_prev_mains_eight_exploiters_six_clones(self):
        league = gen.build_league([f"m{i}@1" for i in range(5)], [f"e{i}@1" for i in range(12)], [f"c{i}@0" for i in range(9)])
        kinds = [w for _m, w in league]
        self.assertLessEqual(kinds.count("previous main"), 2)
        self.assertLessEqual(kinds.count("qualified exploiter"), 8)
        self.assertLessEqual(kinds.count("qualified BC clone"), 6)
        self.assertLessEqual(len(league), 16)

    def test_clones_go_last_among_the_trimmed(self):
        league = gen.build_league(["m@1"], [], [f"c{i}@0" for i in range(6)], ("bot:154", "bot:155"))   # 1 + 6 + 2 = 9
        self.assertEqual(len(league), 9)
        league = gen.build_league(["m@1"], [], [f"c{i}@0" for i in range(5)], ("bot:154", "bot:155"))   # 8 -> not allowed
        # 1 + 5 + 2 = 8 is not allowed, 7 is not, 6 is: the last two clones go, one at a time
        self.assertEqual([m for m, w in league if w == "qualified BC clone"], [f"c{i}@0" for i in range(3)])

    def test_no_fitting_size_is_refused(self):
        with self.assertRaises(SystemExit):
            gen.build_league(["m1@1", "m2@1"], [], [], ("bot:154", "bot:155"))   # 4 members, nothing left to trim


class Mains(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.prev = ["s58g2m-main-s58250@1499999999", "s58g1m-main-s58150@1499999999"]
        ids1 = ["s58g1x-std-s58100", "s58g1x-agg-s58102"]
        ids2 = ["s58g2x-def-s58201", "s58g2x-std-s58200", "s58g2x-zone-s58203"]
        ids3 = ["s58g3x-std-s58300", "s58g3x-def-s58301", "s58g3x-agg-s58302"]
        cls.scores = [qualified_file(cls.tmp.name, 1, ids1), qualified_file(cls.tmp.name, 2, ids2, main=cls.prev[1]),
                      qualified_file(cls.tmp.name, 3, ids3, main=cls.prev[0])]
        cls.clones = [gen.publish_clone_run.clone_member(fake_clone(b, c)) for b, c in
                      (("Thunder2021", "a"), ("ERHEA_PI", "b"), ("ReiwaThunder", "c"), ("DiceAI", "d"))]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_load_scores_is_newest_generation_first_whatever_the_argument_order(self):
        got = gen.load_scores(list(reversed(self.scores)), 3, self.prev[0])
        self.assertEqual([m.split("@")[0] for m in got], ["s58g3x-std-s58300", "s58g3x-def-s58301", "s58g3x-agg-s58302",
                                                          "s58g2x-def-s58201", "s58g2x-std-s58200", "s58g2x-zone-s58203",
                                                          "s58g1x-std-s58100", "s58g1x-agg-s58102"])

    def test_gen3_main_passes_validation_with_the_trim_applied(self):
        doc, league = gen.main_sweep(3, self.prev, gen.load_scores(self.scores, 3, self.prev[0]), self.clones, 0, read_sidecar=member_reader(0))
        validate(doc)
        self.assertEqual([a["id"] for a in doc["arms"]], ["s58g3m-main-s58350", "s58g3m-main-s58351"])
        o = doc["arms"][0]["overrides"]
        members = o["selfplay.population_runs"].split(",")
        self.assertEqual(len(members), len(league))
        self.assertEqual(len(members), 15)   # 2 + 8 + 4 + 6 = 20 -> two bots kept -> 16 -> the oldest exploiter goes
        self.assertEqual(members[:2], self.prev)
        self.assertEqual(sum(m.startswith("bot:") for m in members), 2)
        self.assertNotIn("s58g1x-agg-s58102@" + str(final_step(gen.exp_sweeps(1, MAIN0, 0, read_sidecar=member_reader(0))[0])), members)   # the oldest exploiter
        self.assertEqual(180 % (2 * len(members)), 0)
        for key, want in {"vec.hist_policy_percent": "0.75", "selfplay.population_share": "0.5", "selfplay.pool_mode": "grow",
                          "selfplay.pool_slots": "3", "train.total_timesteps": "1500000000", "env.cadence_mode": "cc",
                          "env.use_live_control": "0"}.items():
            self.assertEqual(o[key], want, key)
        self.assertNotIn("selfplay.frozen_runs", o)
        for member in members:
            self.assertIn(member, doc["note"])
        self.assertIn("FROM SCRATCH", doc["note"])

    def test_the_incumbent_is_always_in_the_trimmed_league_with_three_previous_mains(self):
        a, b, c = "s58g3m-main-s58350@1", "s58g2m-main-s58250@1", "s58g1m-main-s58150@1"
        doc, league = gen.main_sweep(3, [a, b, c], gen.load_scores(self.scores, 3, self.prev[0]), self.clones, 0,
                                     read_sidecar=member_reader(0))
        members = doc["arms"][0]["overrides"]["selfplay.population_runs"].split(",")
        self.assertEqual(members[:2], [a, b])
        self.assertNotIn(c, members)
        self.assertEqual(len(members), 15)
        self.assertIn(f"INCUMBENT {a}", doc["note"])
        for exploiters in ([], gen.load_scores(self.scores, 3, self.prev[0])):    # however hard the trim bites
            doc, _ = gen.main_sweep(3, [a, b, c], exploiters, self.clones, 0, read_sidecar=member_reader(0))
            self.assertEqual(doc["arms"][0]["overrides"]["selfplay.population_runs"].split(",")[0], a)

    def test_warm_start_is_the_incumbent_and_main_steps_land_in_mains_only(self):
        a, b = "s58g3m-main-s58350@1", "s58g2m-main-s58250@1"
        warm, _ = gen.main_sweep(4, [a, b], [], [], 0, steps=300_000_000, warm=True, read_sidecar=member_reader(0))
        for arm in warm["arms"]:
            self.assertEqual(arm["overrides"]["train.init_run"], a)
            self.assertEqual(arm["overrides"]["train.total_timesteps"], "300000000")
        self.assertIn(f"WARM FROM {a}", warm["note"])
        self.assertIn("300,000,000 steps", warm["note"])
        exp, probe = gen.exp_sweeps(4, a, 0, read_sidecar=member_reader(0))
        for arm in exp["arms"] + probe["arms"]:
            self.assertEqual(arm["overrides"]["train.total_timesteps"], "300000000")    # the exploiters' own default, unchanged
            self.assertNotIn("train.init_run", arm["overrides"])
        with tempfile.TemporaryDirectory() as tmp:
            sc = qualified_file(tmp, 1, [], main=MAIN0)
            manifest = Path(tmp) / "m.json"
            manifest.write_text('{"qualified": []}')
            real = gen.sidecar_reader
            gen.sidecar_reader = lambda clone_paths=None, **kw: member_reader(0)
            try:
                with contextlib.redirect_stdout(io.StringIO()):
                    gen.main(["main", "--gen", "1", "--exp-scores", str(sc), "--prev-mains", MAIN0, "--clones-manifest",
                              str(manifest), "--live-control", "0", "--sweeps-dir", tmp, "--warm-from-prev",
                              "--main-steps", "250000000"])
            finally:
                gen.sidecar_reader = real
            doc = json.loads((Path(tmp) / "s58-g1-main.json").read_text())
            self.assertEqual({a["overrides"]["train.total_timesteps"] for a in doc["arms"]}, {"250000000"})

    def test_gen1_main_passes_validation(self):
        doc, league = gen.main_sweep(1, [MAIN0], gen.load_scores(self.scores[:1], 1, MAIN0), self.clones[:2], 0, read_sidecar=member_reader(0))
        validate(doc)
        self.assertIn(len(league), gen.ALLOWED_COUNTS)

    def test_seeds_are_58000_plus_100g_plus_50_plus_k(self):
        for g in (1, 4, 6):
            doc, _ = gen.main_sweep(g, [MAIN0], [], [], 0, read_sidecar=member_reader(0))
            self.assertEqual([a["overrides"]["base.seed"] for a in doc["arms"]], [str(58050 + 100 * g), str(58051 + 100 * g)])

    def test_init_run_only_on_a_main_under_warm_from_prev(self):
        cold, _ = gen.main_sweep(2, [MAIN0], [], [], 0, read_sidecar=member_reader(0))
        for arm in cold["arms"]:
            self.assertNotIn("train.init_run", arm["overrides"])
        warm, _ = gen.main_sweep(2, [MAIN0], [], [], 0, warm=True, read_sidecar=member_reader(0))
        for arm in warm["arms"]:
            self.assertEqual(arm["overrides"]["train.init_run"], MAIN0)
        validate(warm)
        self.assertIn("ANNEALED CONTINUATION", warm["note"])
        self.assertIn("FROM SCRATCH", cold["note"])

    def test_without_clones_live_control_1_is_fine(self):
        doc, _ = gen.main_sweep(1, [MAIN0], [], [], 1, read_sidecar=member_reader(1))
        validate(doc, live=1)

    def test_member_sidecars_a_live_1_clone_passes_under_1_and_the_mismatches_are_refused(self):
        clone = self.clones[0]
        doc, league = gen.main_sweep(1, [MAIN0], [], [clone], 1, read_sidecar=member_reader(1))
        self.assertIn(clone, doc["arms"][0]["overrides"]["selfplay.population_runs"])
        gen.main_sweep(1, [MAIN0], [], [clone], 0, read_sidecar=member_reader(0))    # a live-0 clone under 0
        for live, bad in ((1, {clone: {"use_live_control": False}}),      # a live-0 clone under 1
                          (0, {clone: {"use_live_control": True}}),       # a live-1 clone under 0
                          (1, {clone: {"hidden_size": 256, "num_layers": 3}}),   # a 256 x 3 clone
                          (1, {MAIN0: {"use_live_control": False}})):     # a live-0 previous main under 1
            with self.subTest(live=live, bad=bad), self.assertRaises(SystemExit) as ctx, \
                    contextlib.redirect_stderr(io.StringIO()) as err:
                gen.main_sweep(1, [MAIN0], [], [clone], live, read_sidecar=member_reader(live, **bad))
            self.assertEqual(ctx.exception.code, 2)
            self.assertIn(next(iter(bad)), err.getvalue())    # the refusal names the member

    def test_each_sidecar_key_is_checked_and_named(self):
        for key, value in (("cadence_mode", "repeat"), ("arch", "mlp"), ("hidden_size", 256), ("num_layers", 3), ("obs_spec", 8)):
            with self.subTest(key=key), self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
                gen.main_sweep(1, [MAIN0], [], [], 0, read_sidecar=member_reader(0, **{MAIN0: {key: value}}))
            self.assertIn(key, err.getvalue())

    def test_bots_have_no_sidecar_and_are_not_read(self):
        seen = []
        def read(member):
            seen.append(member)
            return member_reader(0)(member)
        gen.main_sweep(1, [MAIN0], [], [], 0, read_sidecar=read)
        self.assertEqual(seen, [MAIN0])

    def test_the_exploiter_sweep_checks_the_frozen_main(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
            gen.exp_sweeps(1, MAIN0, 1, read_sidecar=member_reader(1, **{MAIN0: {"use_live_control": False}}))
        self.assertIn("use_live_control", err.getvalue())
        with self.assertRaises(SystemExit):
            gen.exp_sweeps(1, MAIN0, 0, read_sidecar=member_reader(0, **{MAIN0: {"hidden_size": 256}}))

    def test_a_partial_score_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = qualified_file(tmp, 2, [], {"verdict": "PARTIAL: no qualification (X-a: no games)", "qualified": None,
                                              "partial": ["X-a: no games"]}, main=MAIN0)
            with self.assertRaises(SystemExit):
                gen.load_scores([path], 2, MAIN0)
            for extra in ({"qualified": None}, {"verdict": None}, {"partial": ["short"]}):
                path = qualified_file(tmp, 2, [], extra, main=MAIN0)
                with self.assertRaises(SystemExit):
                    gen.load_scores([path], 2, MAIN0)
            path = qualified_file(tmp, 2, [], main=MAIN0)       # an empty qualified list on a complete verdict is fine
            self.assertEqual(gen.load_scores([path], 2, MAIN0), [])

    def test_a_score_file_from_another_generation_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            g2 = qualified_file(tmp, 2, ["s58g2x-std-s58200"])
            with self.assertRaises(SystemExit):
                gen.load_scores([g2], 1, MAIN0)             # a gen-2 file passed to --gen 1
            g1 = qualified_file(tmp, 1, ["s58g1x-std-s58100"])
            with self.assertRaises(SystemExit):
                gen.load_scores([g1], 2, MAIN0)             # no file of the generation being built
            with self.assertRaises(SystemExit):
                gen.load_scores([g1, g1], 1, MAIN0)         # two files of one generation

    def test_a_score_file_for_another_main_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = qualified_file(tmp, 1, ["s58g1x-std-s58100"], main="s58g0m-other@5")
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()) as err:
                gen.load_scores([path], 1, MAIN0)
            self.assertIn("s58g0m-other@5", err.getvalue())

    def test_a_probe_in_any_score_file_is_refused(self):
        for key in ("qualified", "exploiters"):
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "g1-exp-score.json"
                item = {"id": "s58g1p-probe-s3901", "run_step": "s58g1p-probe-s3901@299827200"}
                path.write_text(json.dumps({"gen": 1, "qualified": [item] if key == "qualified" else [],
                                            "exploiters": [item] if key == "exploiters" else []}))
                with self.assertRaises(SystemExit):
                    gen.load_scores([path], 1, MAIN0)

    def test_no_blackmamba_in_any_emitted_file_in_any_case(self):
        exp, probe = gen.exp_sweeps(1, MAIN0, 0, read_sidecar=member_reader(0))
        main, _ = gen.main_sweep(3, self.prev, gen.load_scores(self.scores, 3, self.prev[0]), self.clones, 0, read_sidecar=member_reader(0))
        for doc in (exp, probe, main):
            self.assertNotIn("blackmamba", json.dumps(doc).lower())
        for bad in ("BlackMamba", "blackmamba", "BLACKMAMBA"):
            with self.assertRaises(SystemExit):
                gen.run_at_step(f"{bad}-x@1")
            with self.assertRaises(SystemExit):
                gen.main_sweep(1, [f"{bad}@1"], [], [], 0, read_sidecar=member_reader(0))
            with self.assertRaises(SystemExit):
                gen.exp_sweeps(1, f"s57c-{bad}@1", 0, read_sidecar=member_reader(0))

    def test_the_bot_range_has_no_held_out_id(self):
        self.assertEqual(gen.BOTS, tuple(f"bot:{i}" for i in range(154, 160)))


class Rules(unittest.TestCase):
    def test_qualification_edges(self):
        self.assertTrue(score.qualifies([60.0, 40.0], 50.0))          # exactly +50
        self.assertFalse(score.qualifies([60.0, 39.0], 49.5))
        self.assertFalse(score.qualifies([100.0, 0.0], 50.0))        # one seat at 0
        self.assertFalse(score.qualifies([120.0, -5.0], 57.5))       # one seat below 0
        self.assertTrue(score.qualifies([51.0, 51.0], 51.0))

    def test_pick_takes_the_higher_mean_and_a_tie_goes_to_the_lower_seed(self):
        self.assertEqual(score.pick({58150: 10.0, 58151: 12.0}), 58151)
        self.assertEqual(score.pick({58151: 10.0, 58150: 10.0}), 58150)
        self.assertIsNone(score.pick({}))

    def test_guard_ids_come_from_the_engine_action_table(self):
        ids = score.guard_macro_ids()
        self.assertEqual(ids, [8, 9, 10])
        text = (ROOT / "engine/fice_action.c").read_text()
        table = text[text.index("fice_issuable[FICE_NUM_ISSUABLE] = {"):]
        table = table[:table.index("};")]
        names = [n for n in re.findall(r"FICE_A_([A-Z0-9_]+)", table)]
        self.assertEqual(len(names), 42)
        self.assertEqual([i for i, n in enumerate(names) if n.endswith("_GUARD")], ids)
        # bc_export.ISSUABLE is a copy of the C table: it must equal it in order, or the scorer's source and the reader's disagree
        self.assertEqual(list(score.bc_export.ISSUABLE), names)
        self.assertEqual(score.engine_issuable(), names)

    def test_diversity_entropy_and_guard_share(self):
        flat = score.diversity([10] * 42)
        self.assertAlmostEqual(flat["entropy"], __import__("math").log(42))
        self.assertAlmostEqual(flat["guard_share"], 3 / 42)
        one = score.diversity([0] * 41 + [7])
        self.assertEqual((one["entropy"], one["guard_share"]), (0.0, 0.0))
        self.assertIsNone(score.diversity([0] * 42))

    def test_convergence_is_this_generation_minus_the_previous(self):
        cur = score.exploitability({"a": 100.0, "b": 200.0, "c": 150.0})
        prev = score.exploitability({"a": 300.0, "b": 350.0, "c": 400.0})  # mean 350, max 400
        self.assertEqual(cur["mean"], 150.0)
        self.assertEqual(cur["max"], 200.0)
        self.assertEqual(score.convergence(cur, prev), {"mean": -200.0, "max": -200.0})
        self.assertIsNone(score.convergence(cur, None))


class Scoring(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.exp, self.probe = gen.exp_sweeps(1, MAIN0, 0, read_sidecar=member_reader(0))

    def tearDown(self):
        self.tmp.cleanup()

    def fill_exp(self, margins, probes=(10, 20, 30)):
        for arm, (m1, m2) in zip(self.exp["arms"], margins):
            write_sim(self.dir, f"X-{arm['id']}-p1", m1)
            write_sim(self.dir, f"X-{arm['id']}-p2", m2)
        for arm, m in zip(self.probe["arms"], probes):
            write_sim(self.dir, f"X-{arm['id']}-p1", m)
            write_sim(self.dir, f"X-{arm['id']}-p2", m)

    def test_exp_scoring_qualifies_by_the_frozen_rule(self):
        self.fill_exp([(50, 50), (100, 0), (200, 200), (-10, 300)])
        out = score.score_exp(1, self.exp, self.probe, MAIN0, self.dir)
        names = [q["id"] for q in out["qualified"]]
        self.assertEqual(names, ["s58g1x-std-s58100", "s58g1x-agg-s58102"])   # exactly +50 in; one seat 0 and one seat < 0 out
        step = final_step(self.exp)
        self.assertEqual(out["qualified"][0]["run_step"], f"s58g1x-std-s58100@{step}")
        self.assertEqual(out["exploitability"]["mean"], 20.0)
        self.assertEqual(out["exploitability"]["max"], 30.0)
        self.assertEqual(set(out["exploitability"]["per_probe"]), {a["id"] for a in self.probe["arms"]})
        for probe in self.probe["arms"]:
            self.assertNotIn(probe["id"], names)
            self.assertNotIn(probe["id"], out["exploiters"])

    def test_a_probe_never_qualifies_however_strong(self):
        self.fill_exp([(0, 0)] * 4, probes=(900, 900, 900))
        out = score.score_exp(1, self.exp, self.probe, MAIN0, self.dir)
        self.assertEqual(out["qualified"], [])

    def test_a_missing_or_short_exp_cell_is_partial(self):
        self.fill_exp([(80, 80)] * 4)
        write_sim(self.dir, f"X-{self.exp['arms'][1]['id']}-p2", 80, n=199)
        out = score.score_exp(1, self.exp, self.probe, MAIN0, self.dir)
        self.assertIsNone(out["qualified"])
        self.assertTrue(out["verdict"].startswith("PARTIAL"))
        self.assertIn("199 of 200", out["partial"][0])
        (self.dir / "ck" / f"X-{self.probe['arms'][0]['id']}-p1" / "checkpoint.jsonl").unlink()
        out = score.score_exp(1, self.exp, self.probe, MAIN0, self.dir)
        self.assertIsNone(out["qualified"])
        self.assertEqual(len(out["partial"]), 2)

    def test_the_main_comes_from_the_sweeps_and_a_wrong_main_is_refused(self):
        self.assertEqual(score.sweep_main((self.exp, self.probe)), MAIN0)
        self.assertEqual(score.sweep_main((self.exp, self.probe), MAIN0), MAIN0)
        self.assertEqual(len(score.exp_cells(1, self.exp, self.probe, None, "CK")), 14)
        for wrong in ("s58g0m-other@5", MAIN0 + "0"):
            with self.assertRaises(SystemExit):
                score.exp_cells(1, self.exp, self.probe, wrong, "CK")
            with self.assertRaises(SystemExit):
                score.score_exp(1, self.exp, self.probe, wrong, self.dir)
        self.fill_exp([(100, 100)] * 4)
        self.assertEqual(score.score_exp(1, self.exp, self.probe, None, self.dir)["main"], MAIN0)
        mixed = json.loads(json.dumps(self.exp))
        mixed["arms"][1]["overrides"]["selfplay.frozen_runs"] = "s58g0m-other@5"
        with self.assertRaises(SystemExit):
            score.sweep_main((mixed, self.probe))
        with self.assertRaises(SystemExit):
            score.exp_cells(1, mixed, self.probe, None, "CK")

    def test_exp_reports_the_convergence_line_against_the_previous_gen(self):
        self.fill_exp([(80, 80)] * 4)
        prev = self.dir / "prev.json"
        prev.write_text(json.dumps({"exploitability": {"mean": 50.0, "max": 60.0}}))
        out = score.score_exp(2, self.exp, self.probe, MAIN0, self.dir, prev)
        self.assertEqual(out["exploitability_vs_previous_gen"], {"mean": -30.0, "max": -30.0})

    def main_doc(self, **kw):
        doc, league = gen.main_sweep(1, [MAIN0], [f"s58g1x-std-s58100@{final_step(self.exp)}"], [], 0, read_sidecar=member_reader(0))
        return doc, league

    def fill_main(self, doc, margins, bots_margin=5, skip=None, inc=None):
        """inc: {arm index: (seat 1 margin, seat 2 margin)} against the incumbent; every other member gets the arm's base."""
        for index, (arm, base) in enumerate(zip(doc["arms"], margins)):
            mid = arm["id"]
            policies, bots = score.league_members(arm)
            for member in policies:
                for k in (1, 2):
                    own = inc[index][k - 1] if inc and index in inc and member == MAIN0 else base
                    write_sim(self.dir, f"L-{mid}-{member.split('@')[0]}-p{k}", own)
            write_bots(self.dir, mid, bots, bots_margin)
            for tag in ("s41c", "exp1"):
                for k in (1, 2):
                    write_sim(self.dir, f"R-{mid}-{tag}-p{k}", 40)
            write_diversity(self.dir, mid)

    def test_main_pick_is_the_higher_mean_non_bot_margin(self):
        doc, _ = self.main_doc()
        self.fill_main(doc, (30, 50))
        out = score.score_main(1, doc, self.dir, self.dir)
        self.assertEqual(out["pick"], doc["arms"][1]["id"])
        self.assertEqual(out["pick_final"], f"{doc['arms'][1]['id']}@{final_step(doc, 1)}")
        self.assertTrue(out["verdict"].startswith("PICK"))
        pick = out["mains"][out["pick"]]
        self.assertEqual(pick["exp1_reported_only"], 40.0)
        self.assertAlmostEqual(pick["diversity"]["guard_share"], 3 / 42)

    def test_the_incumbent_comes_from_the_sweep_and_a_sweep_without_one_is_refused(self):
        doc, _ = self.main_doc()
        self.assertEqual(score.sweep_incumbent(doc), MAIN0)
        self.assertIn(f"INCUMBENT {MAIN0}", doc["note"])
        for bad in (dict(doc, note="no incumbent here"),):
            with self.assertRaises(SystemExit):
                score.sweep_incumbent(bad)
        split = json.loads(json.dumps(doc))
        split["arms"][1]["overrides"]["selfplay.population_runs"] = "bot:154,bot:155"
        with self.assertRaises(SystemExit):
            score.sweep_incumbent(split)

    def test_a_seed_that_loses_a_seat_to_the_incumbent_is_ineligible_whatever_its_league_mean(self):
        doc, _ = self.main_doc()
        self.fill_main(doc, (30, 90), inc={0: (60, 40), 1: (200, -5)})   # seed 1 pooled > 0 but one seat < 0
        out = score.score_main(1, doc, self.dir, self.dir)
        self.assertEqual(out["pick"], doc["arms"][0]["id"])
        self.assertTrue(out["new_best"])
        self.assertEqual(out["league_mean_leader"], doc["arms"][1]["id"])     # the old rule's winner, reported only
        self.assertFalse(out["mains"][doc["arms"][1]["id"]]["vs_incumbent"]["eligible"])
        self.assertEqual(out["mains"][doc["arms"][0]["id"]]["vs_incumbent"]["seats"], [60.0, 40.0])
        self.assertEqual(out["incumbent"], MAIN0)

    def test_a_seat_at_exactly_zero_is_ineligible(self):
        doc, _ = self.main_doc()
        self.fill_main(doc, (30, 30), inc={0: (0, 100), 1: (100, 1)})
        self.assertEqual(score.score_main(1, doc, self.dir, self.dir)["pick"], doc["arms"][1]["id"])

    def test_no_eligible_seed_keeps_the_incumbent(self):
        doc, _ = self.main_doc()
        self.fill_main(doc, (30, 90), inc={0: (-50, -60), 1: (-10, 5)})
        out = score.score_main(1, doc, self.dir, self.dir)
        self.assertIsNone(out["pick"])
        self.assertFalse(out["new_best"])
        self.assertEqual(out["pick_final"], MAIN0)
        self.assertEqual(out["verdict"], f"KEPT {MAIN0}: no seed beats it head to head")
        self.assertEqual(out["league_mean_leader"], doc["arms"][1]["id"])

    def test_a_missing_incumbent_cell_is_partial(self):
        doc, _ = self.main_doc()
        self.fill_main(doc, (30, 50))
        mid = doc["arms"][0]["id"]
        (self.dir / "ck" / f"L-{mid}-{MAIN0.split('@')[0]}-p2" / "checkpoint.jsonl").unlink()
        out = score.score_main(1, doc, self.dir, self.dir)
        self.assertIsNone(out["pick"])
        self.assertTrue(out["verdict"].startswith("PARTIAL"))

    def test_a_kept_score_round_trips_into_the_next_generation(self):
        doc, _ = self.main_doc()
        self.fill_main(doc, (30, 90), inc={0: (-50, -60), 1: (-10, 5)})
        kept = score.score_main(1, doc, self.dir, self.dir)["pick_final"]
        exp, probe = gen.exp_sweeps(2, kept, 0, read_sidecar=member_reader(0))
        self.assertEqual(score.sweep_main((exp, probe)), kept)
        path = qualified_file(self.dir, 2, ["s58g2x-std-s58200"], main=kept)
        gen.load_scores([path], 2, kept)                      # the next gen's --prev-mains[0] is the kept incumbent
        with self.assertRaises(SystemExit):
            gen.load_scores([path], 2, "s58g1m-main-s58150@1")
        nxt, _ = gen.main_sweep(2, [kept], gen.load_scores([path], 2, kept), [], 0, read_sidecar=member_reader(0))
        self.assertEqual(score.sweep_incumbent(nxt), kept)

    def test_a_tied_main_goes_to_the_lower_seed(self):
        doc, _ = self.main_doc()
        self.fill_main(doc, (30, 30))
        self.assertEqual(score.score_main(1, doc, self.dir, self.dir)["pick"], doc["arms"][0]["id"])

    def test_bot_margins_never_decide_the_pick(self):
        doc, _ = self.main_doc()
        self.fill_main(doc, (30, 31))
        write_bots(self.dir, doc["arms"][0]["id"], score.league_members(doc["arms"][0])[1], 900)
        self.assertEqual(score.score_main(1, doc, self.dir, self.dir)["pick"], doc["arms"][1]["id"])

    def test_a_short_or_missing_main_cell_means_no_pick(self):
        doc, _ = self.main_doc()
        for what in ("sim", "bots", "diversity", "exp1"):
            with self.subTest(what):
                self.setUp()
                self.fill_main(doc, (30, 50))
                mid = doc["arms"][0]["id"]
                if what == "sim":
                    write_sim(self.dir, f"L-{mid}-{MAIN0.split('@')[0]}-p1", 30, n=150)
                elif what == "bots":
                    next((self.dir / "reports").glob(f"*psro-{mid}-p2-bot155.json")).unlink()
                elif what == "diversity":
                    (self.dir / "ck" / f"D-{mid}-p2" / "diversity.json").unlink()
                else:
                    write_sim(self.dir, f"R-{mid}-exp1-p1", 40, n=0)
                out = score.score_main(1, doc, self.dir, self.dir)
                self.assertIsNone(out["pick"])
                self.assertTrue(out["verdict"].startswith("PARTIAL"), out["verdict"])
                self.tearDown()
        self.setUp()

    def test_cells_cover_the_league_and_the_refs_with_the_frozen_seeds(self):
        doc, _ = self.main_doc()
        lines = score.main_cells(1, doc, "CK")
        names = [line.split("|")[0] for line in lines]
        self.assertEqual(len(names), len(set(names)))
        mid = doc["arms"][0]["id"]
        for want in (f"L-{mid}-{MAIN0.split('@')[0]}-p1", f"B-{mid}-p2", f"R-{mid}-s41c-p1", f"R-{mid}-exp1-p2", f"D-{mid}-p1"):
            self.assertIn(want, names)
        for line in lines:
            name, kind, _keep, args = line.split("|")
            self.assertNotIn("--search", args)
            seed = args.split("--seed ")[1].split()[0] if "--seed " in args else args.split("--seeds ")[1].split()[0]
            self.assertEqual(seed, {"L": "5803", "B": "5803", "R": "5804", "D": "5804"}[name[0]], name)
            if kind == "sim":
                self.assertIn("--episodes 200", args)
            if kind == "bots":
                self.assertIn("--cadence-mode cc", args)
                self.assertIn("--no-build", args)
                self.assertIn("--episodes 100", args)
        exp_lines = score.exp_cells(1, self.exp, self.probe, MAIN0, "CK")
        self.assertEqual(len(exp_lines), 14)
        self.assertEqual({line.split("--seed ")[1].split()[0] for line in exp_lines if "-probe-" in line}, {"5802"})
        self.assertEqual({line.split("--seed ")[1].split()[0] for line in exp_lines if "-probe-" not in line}, {"5801"})


class DiversityCell(unittest.TestCase):
    def test_the_step_log_cell_plays_a_cc_net_and_writes_counts(self):
        s41c = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
        binary = ROOT / "engine/build/env_eval"
        if not (s41c.is_file() and binary.is_file()):
            self.skipTest("needs engine/build/env_eval and the s41c checkpoint")
        import train_bc_clone as bc
        import test_resmlp_cpu as ref
        flat, w = ref.make_weights(bc.OBS, 16, 2, seed=5)
        tensors = {k: w[k] for k in ("stem_fc1", "stem_fc2", "stem_ln_w", "stem_ln_b", "dec", "out_ln_w", "out_ln_b")}
        for layer, blk in enumerate(w["blocks"]):
            for key in ("ln_w", "ln_b", "fc1", "fc2"):
                tensors[f"blk{layer}_{key}"] = blk[key]
        with tempfile.TemporaryDirectory() as tmp:
            clone, _ = bc.write_clone(Path(tmp) / "net-h16l2-s0", tensors, 16, 2, "Thunder2021")
            out = Path(tmp) / "D-x-p2"
            res = subprocess.run([sys.executable, str(ROOT / "eval/research/18.4/score_gen.py"), "diversity", "--weights", str(clone),
                                  "--opponent-weights", str(s41c), "--seat", "1", "--episodes", "1", "--seed", "5804",
                                  "--binary", str(binary), "--out", str(out)], cwd=ROOT, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            doc = json.loads((out / "diversity.json").read_text())
        self.assertEqual(doc["games"], 1)
        self.assertEqual(sum(doc["counts"]), doc["in_range"])
        self.assertGreater(doc["decisions"], 100)
        stats = score.diversity(doc["counts"])
        self.assertGreater(stats["entropy"], 0.0)


class Publish(unittest.TestCase):
    def sh(self, repo, *args):
        return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()

    def clone_files(self, tmp, bot="Thunder2021", live=False, hidden=512):
        d = Path(tmp) / "clones"
        d.mkdir(exist_ok=True)
        binp = d / f"bc-{bot}-h{hidden}l4-s1.bin"
        binp.write_bytes(os.urandom(4096))
        side = {"abi": 6, "arch": "resmlp", "obs_size": 752, "obs_spec": 9, "hidden_size": hidden, "num_layers": 4,
                "cadence_mode": "cc", "use_live_control": live}
        binp.with_suffix(".json").write_text(json.dumps(side))
        return {"bot": bot, "bin": str(binp), "sha256": pub.sha256_file(binp), "sidecar_sha256": pub.sha256_file(binp.with_suffix(".json"))}

    def test_a_published_clone_resolves_through_resolve_frozen_run_in_another_repo(self):
        with tempfile.TemporaryDirectory() as tmp:
            origin, work = Path(tmp) / "origin", Path(tmp) / "work"
            for r in (origin, work):
                subprocess.run(["git", "init", "-q", str(r)], check=True)
            for r in (origin, work):
                self.sh(r, "config", "user.email", "t@example.com")
                self.sh(r, "config", "user.name", "t")
            (origin / "keep").write_text("tracked\n")
            self.sh(origin, "add", "keep")
            self.sh(origin, "commit", "-qm", "base")
            index_before = self.sh(origin, "status", "--porcelain")
            entry = self.clone_files(tmp)
            manifest = Path(tmp) / "clones_manifest.json"
            manifest.write_text(json.dumps({"qualified": [entry]}))
            res = subprocess.run([sys.executable, str(ROOT / "tools/publish_clone_run.py"), str(manifest), "--live-control", "0",
                                  "--repo", str(origin)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            run_id = pub.clone_run_id(entry)
            self.assertEqual(run_id, f"c18-Thunder2021-{entry['sha256'][:8]}")
            self.assertEqual(self.sh(origin, "status", "--porcelain"), index_before)   # tree and index untouched
            self.sh(origin, "rev-parse", "--verify", f"refs/heads/run/{run_id}")
            self.sh(work, "remote", "add", "origin", str(origin))

            def run(cmd):
                p = subprocess.run(cmd, shell=True, cwd=work, capture_output=True, text=True)
                return p.returncode, p.stdout, p.stderr

            got = sweep.resolve_frozen_run(pub.clone_member(entry), run, stage_root=str(Path(tmp) / "stage"))
            self.assertEqual((got["run"], got["step"]), (run_id, 0))
            self.assertEqual(got["sha256"], entry["sha256"])
            self.assertEqual(got["sidecar_sha256"], entry["sidecar_sha256"])
            self.assertEqual(Path(got["path"]).read_bytes(), Path(entry["bin"]).read_bytes())
            again = pub.publish_one(origin, entry)   # a second publish is a no-op
            self.assertFalse(again["created"])

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "r"
            subprocess.run(["git", "init", "-q", str(repo)], check=True)
            entry = self.clone_files(tmp)
            with self.assertRaises(SystemExit):
                pub.publish_one(repo, dict(entry, sha256="0" * 64))                     # the manifest's hash is wrong
            with self.assertRaises(SystemExit):
                pub.publish_one(repo, dict(entry, bot="BlackMamba"))
            with self.assertRaises(SystemExit):
                pub.publish_one(repo, dict(entry, bot="blackmamba"))
            with self.assertRaises(SystemExit):
                pub.publish_one(repo, self.clone_files(tmp, hidden=256), hidden=512)      # not the 512 x 4 architecture
            with self.assertRaises(SystemExit):
                pub.publish_one(repo, entry, live=1)                                      # a clone's use_live_control is 0
            with self.assertRaises(SystemExit):
                pub.clone_run_id({"bot": "BLACKMAMBA", "sha256": "a" * 64})
            self.assertEqual(self.sh(repo, "branch", "--list"), "")                      # nothing was written
            res = subprocess.run([sys.executable, str(ROOT / "tools/publish_clone_run.py"), "m.json", "--live-control", "0"],
                                 capture_output=True, text=True, cwd=tmp)
            self.assertNotEqual(res.returncode, 0)

    def test_the_generator_takes_clone_ids_from_the_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            entry = fake_clone("ERHEA_PI", "9")
            manifest = Path(tmp) / "m.json"
            manifest.write_text(json.dumps({"qualified": [entry]}))
            self.assertEqual(gen.clones_from_manifest(manifest), [f"c18-ERHEA_PI-{'9' * 8}@0"])
            manifest.write_text(json.dumps({"qualified": [dict(entry, bot="BlackMamba")]}))
            with self.assertRaises(SystemExit):
                gen.clones_from_manifest(manifest)


class Driver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.sweeps = Path(cls.tmp.name)
        exp, probe = gen.exp_sweeps(1, MAIN0, 0, read_sidecar=member_reader(0))
        gen.write_sweep(cls.sweeps / "s58-g1-exp.json", exp)
        gen.write_sweep(cls.sweeps / "s58-g1-probe.json", probe)
        main, _ = gen.main_sweep(1, [MAIN0], [f"s58g1x-std-s58100@{final_step(exp)}"], [], 0, read_sidecar=member_reader(0))
        gen.write_sweep(cls.sweeps / "s58-g1-main.json", main)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def dry(self, **env):
        full = dict(os.environ, DRY="1", PY=sys.executable, SWEEPS=str(self.sweeps), **env)
        return subprocess.run(["bash", str(RUN)], cwd=ROOT, env=full, capture_output=True, text=True)

    def test_exp_dry_run_lists_fourteen_plain_cells(self):
        res = self.dry(STEP="exp", GEN="1", MAIN=MAIN0)
        self.assertEqual(res.returncode, 0, res.stderr)
        lines = [line for line in res.stdout.splitlines() if "|sim|" in line]
        self.assertEqual(len(lines), 14)
        self.assertIn("cells 14", res.stdout)
        for line in lines:
            self.assertNotIn("--search", line)
            self.assertIn(f"s58g1", line)
        self.assertNotIn("blackmamba", res.stdout.lower())

    def test_main_dry_run_lists_every_cell_kind(self):
        res = self.dry(STEP="main", GEN="1")
        self.assertEqual(res.returncode, 0, res.stderr)
        kinds = {}
        for line in res.stdout.splitlines():
            parts = line.split("|")
            if len(parts) >= 4:
                kinds[parts[1]] = kinds.get(parts[1], 0) + 1
        # two main seeds x two seats: 2 policy members (prev main, one exploiter) + s41c + exp1 sim cells; one bots cell; one step-log cell
        self.assertEqual(kinds, {"sim": 2 * 2 * 4, "bots": 4, "diversity": 4})

    def test_bad_arguments_and_an_existing_output_are_refused(self):
        self.assertNotEqual(self.dry(STEP="nope", GEN="1").returncode, 0)
        self.assertNotEqual(self.dry(STEP="exp", GEN="9", MAIN=MAIN0).returncode, 0)
        self.assertEqual(self.dry(STEP="exp", GEN="1").returncode, 0)                  # MAIN is optional: the sweeps carry it
        self.assertEqual(self.dry(STEP="exp", GEN="1", MAIN=MAIN0).returncode, 0)
        wrong = self.dry(STEP="exp", GEN="1", MAIN="s58g0m-other@5")
        self.assertNotEqual(wrong.returncode, 0)
        self.assertIn("not the sweep's main", wrong.stderr)
        with tempfile.TemporaryDirectory() as out:
            Path(out, "x").write_text("a")
            res = subprocess.run(["bash", str(RUN)], cwd=ROOT, capture_output=True, text=True,
                                 env=dict(os.environ, STEP="exp", GEN="1", MAIN=MAIN0, PY=sys.executable, SWEEPS=str(self.sweeps),
                                          EVAL_OUT=out))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("refusing", res.stdout)

    def test_a_stale_psro_report_is_refused_and_not_adopted(self):
        stale = ROOT / "eval/reports/20000101T000000Z-psro-s58g1m-main-s58150-p1-bot154.json"
        self.assertFalse(stale.exists())
        try:
            stale.write_text("{}")
            with tempfile.TemporaryDirectory() as out:
                res = subprocess.run(["bash", str(RUN)], cwd=ROOT, capture_output=True, text=True,
                                     env=dict(os.environ, STEP="main", GEN="1", PY=sys.executable, SWEEPS=str(self.sweeps),
                                              EVAL_OUT=out))
            self.assertNotEqual(res.returncode, 0)
            self.assertIn("stale report", res.stdout)
            self.assertTrue(stale.exists())      # left where it was
        finally:
            stale.unlink(missing_ok=True)

    def fake_run(self, rc):
        """Run one exp cell through a fake PY: cells go to the real scorer, the binary is /bin/true, every cell exits `rc`."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            fake = tmp / "py"
            fake.write_text(f"#!/bin/bash\ncase \"$*\" in\n *score_gen.py\\ cells*) exec {sys.executable} \"$@\" ;;\n"
                            f" *ensure_binary*) echo /bin/true ;;\n *) exit {rc} ;;\nesac\n")
            fake.chmod(0o755)
            exp = json.loads((self.sweeps / "s58-g1-exp.json").read_text())
            cell = score.exp_cells(1, exp, json.loads((self.sweeps / "s58-g1-probe.json").read_text()), MAIN0, str(tmp / "ck"))[0]
            for w in (cell.split("--weights ")[1].split()[0], cell.split("--opponent-weights ")[1].split()[0]):
                Path(w).parent.mkdir(parents=True, exist_ok=True)
                Path(w).write_bytes(b"w")
            out = tmp / "out"
            res = subprocess.run(["bash", str(RUN)], cwd=ROOT, capture_output=True, text=True,
                                 env=dict(os.environ, STEP="exp", GEN="1", PY=str(fake), SWEEPS=str(self.sweeps), CK=str(tmp / "ck"),
                                          EVAL_OUT=str(out), ONLY=cell.split("|")[0], SLOTS="1"))
            return res, (out / "driver.log").read_text() if (out / "driver.log").exists() else ""

    def test_the_driver_counts_nonzero_cell_exits_and_exits_nonzero(self):
        res, log = self.fake_run(3)
        self.assertIn("exit 3 X-", log)
        self.assertIn("cells with a nonzero exit: 1", res.stdout)
        self.assertNotEqual(res.returncode, 0)
        res, log = self.fake_run(0)
        self.assertIn("cells with a nonzero exit: 0", res.stdout)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)

    def test_env_eval_is_built_once_before_the_cells_and_no_cell_builds(self):
        text = RUN.read_text()
        self.assertEqual(text.count("ensure_binary()"), 1)
        self.assertLess(text.index("ensure_binary()"), text.index("worker()"))
        self.assertNotIn("build_env_eval", text)
        self.assertIn('--binary "$BIN"', text)
        cells = score.main_cells(1, json.loads((self.sweeps / "s58-g1-main.json").read_text()), "CK")
        self.assertTrue(all("--no-build" in c for c in cells if "|bots|" in c))


class NoBuild(unittest.TestCase):
    def test_prebuilt_env_eval_never_builds_and_refuses_a_missing_binary(self):
        with tempfile.TemporaryDirectory() as tmp:
            old = eval_tool.ROOT
            try:
                eval_tool.ROOT = Path(tmp)
                with self.assertRaises(SystemExit) as ctx:
                    eval_tool.prebuilt_env_eval()
                self.assertIn("--no-build", str(ctx.exception))
                (Path(tmp) / "engine/build").mkdir(parents=True)
                (Path(tmp) / "engine/build/env_eval").write_bytes(b"x")
                self.assertEqual(eval_tool.prebuilt_env_eval(), Path(tmp) / "engine/build/env_eval")
            finally:
                eval_tool.ROOT = old

    def test_the_flag_exists_and_defaults_off(self):
        res = subprocess.run([sys.executable, str(ROOT / "tools/eval.py"), "--help"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--no-build", res.stdout)
        src = (ROOT / "tools/eval.py").read_text()
        self.assertIn('parser.add_argument("--no-build", action="store_true"', src)
        self.assertIn("prebuilt_env_eval() if args.no_build else build_env_eval()", src)


if __name__ == "__main__":
    unittest.main()
