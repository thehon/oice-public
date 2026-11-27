"""17.7a. The retention anchor, as far as this host can test it (there is no nvcc here): the KL arithmetic the CUDA kernel calls
against an independent double-precision reference, the patch's wiring and refusals, the sweep keys, the smoke sweep and checker,
and the logit-identity checker on a CPU-made dump. The kernels, the off-is-identical comparison and the real identity leg run
on the box (eval/research/17.7/box.sh)."""
import array
import importlib.util
import json
import math
import random
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import sweep  # noqa: E402


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


check_smoke = load("check_smoke177", "eval/research/17.7/check_smoke.py")
check_identity = load("check_identity177", "eval/research/17.7/check_identity.py")
PATCH = (ROOT / "tools/puffer_anchor.patch").read_text()


def softmax(z, legal):
    m = max(v for v, l in zip(z, legal) if l)
    e = [math.exp(v - m) if l else 0.0 for v, l in zip(z, legal)]
    s = sum(e)
    return [v / s for v in e]


def kl(q, logp):
    return sum(qj * (math.log(qj) - lp) for qj, lp in zip(q, logp) if qj > 0)


class Arithmetic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        exe = Path(cls.tmp.name) / "test_anchor"
        subprocess.run(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-o", str(exe), str(ROOT / "engine/tests/test_anchor.c"),
                        "-lm"], check=True, cwd=ROOT)
        out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.splitlines()
        cls.cases, cls.coef = {}, None
        for line in out:
            t = line.split()
            if t[0] == "case":
                k = t.index("kl")
                g = t.index("grad")
                cls.cases[t[1]] = ([float(x) for x in t[3:k]], float(t[k + 1]), [float(x) for x in t[g + 1:]])
            elif t[0] == "coef":
                cls.coef = [float(x) for x in t[1:]]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def inputs(self, name):
        n = 46
        a = [0.37 * ((j * 7) % 11) - 1.9 for j in range(n)]
        l = [0.21 * ((j * 5) % 13) - 1.1 for j in range(n)]
        legal = {"all_legal": [1] * n, "holds_masked": [1] * 42 + [0] * 4,
                 "three_legal": [1 if j in (0, 5, 17) else 0 for j in range(n)],
                 "one_legal": [1 if j == 3 else 0 for j in range(n)], "large_logits": [1] * n}[name]
        if name == "large_logits":
            a = [80.0 + j for j in range(n)]
        return a, l, legal

    def test_every_case_matches_the_reference(self):
        self.assertEqual(set(self.cases), {"all_legal", "holds_masked", "three_legal", "one_legal", "large_logits"})
        for name, (q, klv, grad) in self.cases.items():
            a, l, legal = self.inputs(name)
            want_q = softmax(a, legal)
            want_p = softmax(l, legal)
            logp = [math.log(p) if p > 0 else -1e4 for p in want_p]
            for got, want in zip(q, want_q):
                self.assertAlmostEqual(got, want, delta=1e-6 * max(1.0, abs(want)) + 1e-12, msg=name)
            self.assertAlmostEqual(klv, kl(want_q, logp), delta=2e-5, msg=name)
            for got, p, qq in zip(grad, want_p, want_q):
                self.assertAlmostEqual(got, p - qq, delta=1e-6, msg=name)

    def test_the_gradient_is_the_derivative_of_the_kl(self):
        # d KL / d z_j of the learner's logits z, by central differences on the double-precision reference.
        for name in ("all_legal", "holds_masked", "three_legal"):
            a, l, legal = self.inputs(name)
            q = softmax(a, legal)
            grad = self.cases[name][2]

            def f(z):
                p = softmax(z, legal)
                return kl(q, [math.log(v) if v > 0 else -1e4 for v in p])
            for j in range(46):
                if not legal[j]:
                    continue
                h = 1e-6
                up, dn = list(l), list(l)
                up[j] += h
                dn[j] -= h
                self.assertAlmostEqual(grad[j], (f(up) - f(dn)) / (2 * h), delta=1e-5, msg=f"{name} {j}")

    def test_masked_actions_carry_no_probability_and_no_gradient(self):
        for name in ("holds_masked", "three_legal", "one_legal"):
            a, l, legal = self.inputs(name)
            q, _, grad = self.cases[name]
            for j in range(46):
                if not legal[j]:
                    self.assertEqual(q[j], 0.0)
                    self.assertEqual(grad[j], 0.0)
        self.assertEqual(self.cases["one_legal"][1], 0.0)      # one legal action: both are the point mass

    def test_the_kl_is_nonnegative_and_zero_when_the_learner_is_the_anchor(self):
        for name, (_, klv, _) in self.cases.items():
            self.assertGreaterEqual(klv, -1e-6, name)
        a, _, legal = self.inputs("all_legal")
        q = softmax(a, legal)
        self.assertAlmostEqual(kl(q, [math.log(v) for v in q]), 0.0, delta=1e-12)

    def test_the_coefficient_is_a_straight_line_that_ends_where_it_says(self):
        self.assertEqual(self.coef[:4], [1.0, 0.75, 0.0, 0.0])    # 0, 25, 100 and 150 epochs of 100
        self.assertAlmostEqual(self.coef[4], 0.35, places=6)      # 0.5 -> 0.2 at the middle

    def test_numpy_agrees_with_the_reference_when_it_is_installed(self):
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy is not in this venv")
        a, l, legal = self.inputs("holds_masked")
        z = np.array(a)
        mask = np.array(legal, dtype=bool)
        e = np.where(mask, np.exp(z - z[mask].max()), 0.0)
        self.assertTrue(np.allclose(e / e.sum(), softmax(a, legal)))


class Wiring(unittest.TestCase):
    def test_the_patch_is_marked_ordered_and_skipped_with_the_patches_it_builds_on(self):
        build = (ROOT / "tools/build_env.sh").read_text()
        self.assertIn('apply_cu_patch "17.7a. The anchor: policy 0" "$root/tools/puffer_anchor.patch"', build)
        self.assertIn("17.7a. The anchor: policy 0", PATCH)                  # the marker is text the patch adds
        self.assertLess(build.index("puffer_learner_rows.patch"), build.index("puffer_anchor.patch"))
        self.assertIn("FICE_NO_ANCHOR_PATCH", build)
        listed = (ROOT / "tools/patch_check.sh").read_text()
        self.assertIn('"$root/tools/puffer_anchor.patch"\n  "$root/tools/puffer_v2_ppo.patch"\n', listed)  # 18.2b follows it
        self.assertIn("*puffer_learner_rows.patch|*puffer_anchor.patch|*puffer_v2_ppo.patch|*puffer_resmlp.patch|*puffer_league_v2.patch) ;;", listed)

    def test_the_kernel_and_trainer_pieces_are_there(self):
        for needle in ("if constexpr (DISTIL == 2)", "anchor_count_inv", "ppo_loss_compute<0, 2>", "ppo_loss_compute<0, 2, 1>",
                       "anchor_write_rows", "anchor_forward_step", "Policy anchor;", "fice_anchor_coef_at",
                       "static int anchor_check(Ini* ini, const char* path)", "FICE_ANCHOR_DUMP",
                       'printf("anchor_kl %.6f anchor_coef %.6f anchor_rows %.0f anchor_ent %.6f anchor_ent_uniform %.6f\\n"',
                       "anchor: the loaded weights do not match", "anchor params: n %ld file sum",
                       "a weight tensor is not inside the anchor's parameter block", "atomicAdd(&ent_acc[0], h);",
                       "hypers.distil_coef > 0.0f || hypers.anchor_on", "train.anchor_coef > 0 is refused with"):
            self.assertIn(needle, PATCH)

    def test_the_log_line_is_guarded_by_keys_that_exist_only_with_the_anchor(self):
        i = PATCH.index('printf("anchor_kl %.6f')
        guard = PATCH[PATCH.rindex("DictItem* an_kl", 0, i):i]
        for key in ("loss/anchor_kl", "loss/anchor_coef", "loss/anchor_rows", "loss/anchor_ent", "loss/anchor_ent_uniform"):
            self.assertIn(key, PATCH)
        self.assertIn("if (an_kl && an_coef && an_rows && an_ent && an_uni)", guard)
        # and the keys are set only inside the anchor_on block
        j = PATCH.index('dict_set(log, "loss/anchor_kl"')
        self.assertIn("if (pufferl->hypers.anchor_on)", PATCH[j - 1200:j])

    def test_the_weights_are_loaded_and_checked_inside_create_and_not_after_it(self):
        # 17.7a rework 1: the load sits in create_pufferl, before any forward can run, and nothing loads them a second time.
        self.assertEqual(PATCH.count("puf_load_weights_into(an->master_weights"), 1)
        self.assertNotIn("puf_load_weights_into(pufferl->anchor.master_weights", PATCH)
        i = PATCH.index("puf_load_weights_into(an->master_weights")
        self.assertLess(PATCH.index("master_weights_setup(&an->master_weights"), i)
        self.assertLess(i, PATCH.index("anchor: the loaded weights do not match"))
        self.assertIn("exit(1);", PATCH[PATCH.index("anchor: the loaded weights do not match"):][:200])

    def test_the_anchor_is_not_a_policy_slot_and_is_not_written_off_policy_zero(self):
        self.assertNotIn("policies[pufferl->num_policies]", PATCH)
        self.assertIn("int off = vec->policy_layout[0];", PATCH)
        self.assertIn("int n = vec->policy_layout[1] - off;", PATCH)

    def test_the_trainer_refuses_what_the_ticket_lists(self):
        self.assertIn("is refused with the GPU env, selfplay.minimax_coef,", PATCH)
        for word in ("base.reset_every_horizon", "train.decision_loss", "train.distil_coef", "env.reset_share"):
            self.assertIn(word, PATCH[PATCH.index("train.anchor_coef > 0 is refused with the GPU env"):][:400])

    def test_v8_is_v3_plus_an_appended_block(self):
        fice = (ROOT / "engine/fice.h").read_text()
        self.assertIn("#define FICE_OBS_V3_SIZE 264", fice)
        self.assertIn("#define FICE_OBS_V8_BLOCK FICE_OBS_V3_SIZE", fice)
        self.assertRegex(fice, r"#define FICE_OBS_V8_SIZE \(FICE_OBS_V3_SIZE \+ FICE_OBS_READ_W\)")
        env = (ROOT / "env/ocean/fice/fice.h").read_text()
        self.assertIn("width == FICE_OBS_V8_SIZE ? FICE_OBS_V8_BLOCK", env)       # the first 264 columns of the full row
        self.assertIn("if (width == FICE_OBS_V8_SIZE) fice_env_read_block(env, player, view, observation);", env)
        ini = (ROOT / "env/config/fice.ini").read_text()
        for key, value in (("anchor_coef", "0"), ("anchor_coef_end", "0"), ("anchor_model_path", "None")):
            self.assertRegex(ini, rf"(?m)^{key} = {value}$")


class SweepKeys(unittest.TestCase):
    BASE = {"train.anchor_run": "s41c-ctl-d14-s101@99614720", "train.anchor_coef": "1.0", "train.anchor_coef_end": "0"}

    def problem(self, **kw):
        o = dict(self.BASE)
        o.update({k.replace("__", "."): v for k, v in kw.items()})
        return sweep.anchor_override_problem({k: v for k, v in o.items() if v is not None})

    def test_off_and_on(self):
        self.assertIsNone(sweep.anchor_override_problem({}))
        self.assertIsNone(sweep.anchor_override_problem({"train.anchor_coef": "0"}))
        self.assertIsNone(self.problem())
        self.assertIsNone(self.problem(train__anchor_coef_end=None))          # the end defaults to 0

    def test_refusals(self):
        self.assertIn("needs train.anchor_run", self.problem(train__anchor_run=None))
        self.assertIn("needs train.anchor_coef above 0", sweep.anchor_override_problem({"train.anchor_run": "a@1"}))
        self.assertIn("needs train.anchor_coef above 0", sweep.anchor_override_problem({"train.anchor_coef_end": "0.5"}))
        self.assertIn("not a number", self.problem(train__anchor_coef="x"))
        self.assertIn("at least 0", self.problem(train__anchor_coef="-1"))
        self.assertIn("at least 0", self.problem(train__anchor_coef_end="-0.1"))
        self.assertIn("is not a checkpoint", self.problem(train__anchor_run="bot:8"))
        self.assertIn("resolved from train.anchor_run", self.problem(train__anchor_model_path="/x/y.bin"))
        for key, value in (("selfplay.minimax_coef", "0.5"), ("base.reset_every_horizon", "1"), ("train.decision_loss", "1"),
                           ("train.distil_coef", "0.5"), ("env.reset_share", "0.3"), ("env.hold_actions", "1")):
            self.assertIn("refused with", self.problem(**{key.replace(".", "__"): value}), key)
        self.assertIsNone(self.problem(train__learner_rows_only="1"))         # the anchor and learner_rows_only coexist

    def test_the_sidecar_rule(self):
        learner = lambda spec, size: {"obs_spec": spec, "obs_size": size, "hidden_size": 256, "num_layers": 4, "encoder": "linear"}
        side = lambda spec, size, **kw: dict({"obs_spec": spec, "obs_size": size, "hidden_size": 256, "num_layers": 4}, **kw)
        self.assertIsNone(sweep.anchor_arch_problem("x", side(3, 264), learner(3, 264)))
        self.assertIsNone(sweep.anchor_arch_problem("x", side(8, 280), learner(8, 280)))
        self.assertIsNone(sweep.anchor_arch_problem("x", side(3, 264), learner(8, 280)))       # the v3 prefix
        for bad in (side(5, 728), side(4, 516), side(3, 264, encoder="mlp"), dict(side(3, 264), hidden_size=128),
                    dict(side(3, 264), num_layers=2), {"obs_spec": 3}):
            self.assertIsNotNone(sweep.anchor_arch_problem("x", bad, learner(8, 280)), bad)
        self.assertIsNotNone(sweep.anchor_arch_problem("x", side(8, 280), learner(3, 264)))    # never the other way round
        self.assertIsNotNone(sweep.anchor_arch_problem("x", side(3, 264), learner(5, 728)))

    def test_the_train_command_passes_the_staged_path_and_not_the_run(self):
        cmd = sweep.train_command("rid", dict(self.BASE, **{"train.total_timesteps": "1"}), anchor_path="/tmp/oice-anchor/x.bin")
        self.assertIn("--train.anchor_model_path=/tmp/oice-anchor/x.bin", cmd)
        self.assertIn("--train.anchor_coef=1.0", cmd)
        self.assertNotIn("anchor_run", cmd)
        self.assertNotIn("anchor_model_path", sweep.train_command("rid", {"train.total_timesteps": "1"}))

    def test_the_resolve_stages_checks_and_pads(self):
        cmds = []

        def run(cmd):
            cmds.append(cmd)
            if cmd.startswith("cat "):
                return 0, json.dumps({"obs_spec": 3, "obs_size": 264, "hidden_size": 256, "num_layers": 4, "act_sizes": [42]}), ""
            return 0, "", ""
        orig_frozen, orig_pad = sweep.resolve_frozen_run, sweep.pad_staged_actions
        sweep.resolve_frozen_run = lambda spec, run, stage_root="": {"path": "/tmp/oice-anchor/run/0000000099614720.bin", "run": "s"}
        padded = []
        sweep.pad_staged_actions = lambda entry, run, mode, label, script="": padded.append(mode) or dict(entry, padded=True)
        try:
            learner = {"obs_spec": 8, "obs_size": 280, "hidden_size": 256, "num_layers": 4, "encoder": "linear"}
            out = sweep.resolve_anchor_run("s41c-ctl-d14-s101@99614720", run, learner, pad_head=True)
            self.assertTrue(out["padded"])
            self.assertEqual(padded, ["masked"])
            self.assertTrue(cmds[0].startswith("cat ") and cmds[0].endswith("0000000099614720.json"))
            padded.clear()
            self.assertNotIn("padded", sweep.resolve_anchor_run("s41c-ctl-d14-s101@99614720", run, learner, pad_head=False))
            self.assertEqual(padded, [])
            with self.assertRaises(SystemExit):
                sweep.resolve_anchor_run("s41c-ctl-d14-s101@99614720", run, dict(learner, obs_spec=5, obs_size=728))
        finally:
            sweep.resolve_frozen_run, sweep.pad_staged_actions = orig_frozen, orig_pad


class SmokeSweep(unittest.TestCase):
    def test_the_smoke_sweep_is_the_s52a_arm_with_the_anchor_at_20m(self):
        smoke = json.loads((ROOT / "sweeps/s55-smoke.json").read_text())
        s52 = json.loads((ROOT / "sweeps/s52.json").read_text())
        self.assertIs(smoke["launch_allowed"], False)
        arm = smoke["arms"][0]
        self.assertEqual(arm["id"], "s55smoke-D-d14-s181")
        o = dict(arm["overrides"])
        self.assertEqual(o.pop("train.anchor_run"), "s41c-ctl-d14-s101@99614720")
        self.assertEqual(o.pop("train.anchor_coef"), "1.0")
        self.assertEqual(o.pop("train.anchor_coef_end"), "0")
        self.assertEqual(o.pop("train.total_timesteps"), "20000000")
        want = dict(next(a for a in s52["arms"] if a["id"] == "s52a-D-d14-s181")["overrides"])
        want.pop("train.total_timesteps")
        self.assertEqual(o, want)
        self.assertEqual(arm["proposal"]["overrides"], arm["overrides"])
        sweep.refuse_before_build(json.loads(json.dumps(smoke["arms"])), False, smoke["base_commit"])

    def test_the_validator_refuses_an_anchor_arm_with_a_bad_key(self):
        smoke = json.loads((ROOT / "sweeps/s55-smoke.json").read_text())
        arm = json.loads(json.dumps(smoke["arms"][0]))
        arm["overrides"]["train.distil_coef"] = "0.5"
        with self.assertRaises(SystemExit):
            sweep.refuse_before_build([arm], False, smoke["base_commit"])


def console(coefs, epochs, kl=0.05, rows=1000, extra="", ent=2.6, uni=3.1):
    out = ["anchor on: /tmp/oice-anchor/x/0000000099614720.bin coef 1 to 0 over the run"]
    for e, c in zip(epochs, coefs):
        out += [f"\x1b[96m│ Epoch               {e}    Train         279ms  59%    old_kl       0.013    │\x1b[0m",
                f"anchor_kl {kl} anchor_coef {c:.6f} anchor_rows {rows} anchor_ent {ent} anchor_ent_uniform {uni}"]
    return "\n".join(out) + extra + "\n"


class Smoke(unittest.TestCase):
    EPOCHS = [10, 20, 30, 40, 50, 60]

    def run_check(self, text, **kw):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "c.log"
            p.write_text(text)
            return check_smoke.check(p, **kw)

    def test_a_good_console_passes(self):
        coefs = [1 - (e - 1) / 100 for e in self.EPOCHS]
        problems, info = self.run_check(console(coefs, self.EPOCHS), total_epochs=100)
        self.assertEqual(problems, [])
        self.assertAlmostEqual(info["slope"], -0.01, places=6)
        self.assertAlmostEqual(info["reaches_end_at_epoch"], 100, delta=0.5)

    def test_each_failure_is_named(self):
        good = [1 - (e - 1) / 100 for e in self.EPOCHS]
        cases = {
            "flat": (console([1.0] * 6, self.EPOCHS), "does not fall"),
            "rises": (console(good[::-1], self.EPOCHS), "rises|straight line"),
            "kinked": (console([1.0, 0.9, 0.8, 0.5, 0.4, 0.3], self.EPOCHS), "straight line"),
            "nan": (console(good, self.EPOCHS, extra="\nloss nan"), "nan or crash"),
            "zero kl": (console(good, self.EPOCHS, kl=0.0), "not positive"),
            "no rows": (console(good, self.EPOCHS, rows=0), "anchor_rows is 0"),
            "uniform": (console(good, self.EPOCHS, ent=3.1, uni=3.1), "anchor_ent equals anchor_ent_uniform"),
            "entropy too high": (console(good, self.EPOCHS, ent=3.3, uni=3.1), "above anchor_ent_uniform"),
            "all empty": (console(good, self.EPOCHS, ent=0.0, uni=0.0), "0 on every line"),
            "no lines": ("anchor on: /x coef 1 to 0 over the run\nnothing\n", "no 'anchor_kl"),
            "no on line": (console(good, self.EPOCHS).split("\n", 1)[1], "no 'anchor on"),
            "wrong start": (console([0.5 - (e - 1) / 200 for e in self.EPOCHS], self.EPOCHS), "epoch 0"),
        }
        for name, (text, want) in cases.items():
            problems, _ = self.run_check(text, total_epochs=100)
            self.assertTrue(any(re.search(want, p) for p in problems), (name, problems))

    def test_a_partial_last_interval_with_empty_entropy_is_skipped(self):
        coefs = [1 - (e - 1) / 100 for e in self.EPOCHS]
        text = console(coefs, self.EPOCHS) + "anchor_kl 0.002 anchor_coef 0.400000 anchor_rows 500 anchor_ent 0 anchor_ent_uniform 0\n"
        problems, _ = self.run_check(text, total_epochs=100)
        self.assertEqual([p for p in problems if "anchor_ent" in p], [])

    def test_the_end_of_the_line_is_checked_against_the_run_length(self):
        coefs = [1 - (e - 1) / 100 for e in self.EPOCHS]
        problems, _ = self.run_check(console(coefs, self.EPOCHS), total_epochs=200)
        self.assertTrue(any("reaches" in p for p in problems), problems)


class Identity(unittest.TestCase):
    def test_a_cpu_made_dump_matches_and_a_change_is_caught(self):
        from bridge.fice import Engine
        from bridge.policy import CheckpointPolicy
        from tools.test_pad_actions import write_checkpoint
        with tempfile.TemporaryDirectory() as tmp:
            src_bin, src_json, _ = write_checkpoint(tmp, hidden=16, layers=2)
            from tools import pad_actions
            out_bin, out_json = Path(tmp) / "m.bin", Path(tmp) / "m.json"
            pad_actions.pad(str(src_bin), str(src_json), str(out_bin), str(out_json), "masked")
            eng = Engine()
            pol = CheckpointPolicy(str(out_bin), engine=eng)
            rng = random.Random(5)
            rows, terms = [], {7, 13}
            pol.reset()
            for agent in range(2):
                pol.reset()
                for t in range(20):
                    term = 1 if t in terms else 0
                    if term:
                        pol.reset()
                    o = [rng.uniform(-1, 1) for _ in range(264)]
                    full = o + [rng.uniform(-1, 1) for _ in range(16)]       # a v8 row: the v3 prefix, then a block
                    mask = [1 if rng.random() < 0.6 else 0 for _ in range(42)] + [0] * 4
                    mask[0] = 1
                    pol.observe(o, mask)
                    pol.store_probs(mask)
                    q = eng.policy_last_probs(pol._handle, macros=True)
                    rows.append({"t": t, "a": agent, "term": term, "o": full, "m": mask, "q": q})
            dump = Path(tmp) / "d.jsonl"
            dump.write_text("".join(json.dumps(r) + "\n" for r in rows))
            res = check_identity.replay(dump, out_bin, tol=1e-5)
            self.assertTrue(res["ok"], res)
            self.assertEqual(res["obs_columns_read"], 264)
            self.assertEqual(res["rows"], 40)
            self.assertEqual(res["terminal_resets"], 4)
            # a changed probability is caught
            bad = [dict(r) for r in rows]
            bad[25]["q"] = list(bad[25]["q"])
            bad[25]["q"][0] += 0.01
            dump.write_text("".join(json.dumps(r) + "\n" for r in bad))
            self.assertFalse(check_identity.replay(dump, out_bin, tol=1e-5)["ok"])
            # not vacuous: ignoring the terminal reset gives different probabilities
            nores = [dict(r, term=0) for r in rows]
            dump.write_text("".join(json.dumps(r) + "\n" for r in nores))
            self.assertFalse(check_identity.replay(dump, out_bin, tol=1e-5)["ok"])
            # a gap in the sequence is reported
            gap = [r for r in rows if not (r["a"] == 0 and r["t"] == 5)]
            dump.write_text("".join(json.dumps(r) + "\n" for r in gap))
            self.assertIn("not consecutive", " ".join(check_identity.replay(dump, out_bin)["problems"]))
            # 17.7a rework 1: a dump whose q is uniform over the legal actions on every row is refused by name
            flat = []
            for r in rows:
                legal = [i for i, m in enumerate(r["m"]) if m]
                q = [1.0 / len(legal) if i in legal else 0.0 for i in range(len(r["q"]))]
                flat.append(dict(r, q=q))
            dump.write_text("".join(json.dumps(r) + "\n" for r in flat))
            res = check_identity.replay(dump, out_bin, tol=1e9)
            self.assertFalse(res["ok"])
            self.assertEqual(res["uniform_rows"], len(rows))
            self.assertIn("exactly uniform", " ".join(res["problems"]))
            # and the real rows are not counted as uniform
            dump.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(check_identity.replay(dump, out_bin, tol=1e-5)["uniform_rows"], 0)


class BoxScript(unittest.TestCase):
    def test_dry_lists_the_legs(self):
        out = subprocess.run(["bash", str(ROOT / "eval/research/17.7/box.sh"), "dry"], capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(out.returncode, 0, out.stderr)
        for needle in ("FICE_NO_ANCHOR_PATCH=1", "FICE_ANCHOR_DUMP", "check_identity.py", "sweeps/s55-smoke.json", "check_smoke.py",
                       "--base.cudagraphs=-1", "puffer_float --float", "fails if old != old2"):
            self.assertIn(needle, out.stdout)
        src = (ROOT / "eval/research/17.7/box.sh").read_text()
        self.assertIn("--base.cudagraphs=-1\"", src[src.index("identical_args="):][:400])
        self.assertIn("build_trainer patched float", src)
        self.assertIn("./puffer_float train", src)
        self.assertIn('"${sha[old]}" != "${sha[old2]}"', src)
        self.assertNotEqual(subprocess.run(["bash", str(ROOT / "eval/research/17.7/box.sh"), "nope"], capture_output=True,
                                           cwd=ROOT).returncode, 0)


if __name__ == "__main__":
    unittest.main()
