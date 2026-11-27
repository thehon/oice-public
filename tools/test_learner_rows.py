"""17.1a. The census, the patch's wiring, the config keys, the sweep refusals, and a Python mirror of the loss row math.

The CUDA kernel and the trainer cannot be built on this host (no nvcc): `make patch-check` proves the patch applies to the
pinned PufferLib in order, `./puffer forced-self-test` (extended by the patch) runs the kernel cases on a GPU box, and the
mirror below pins the contract those cases assert: a masked row has no gradient, the divisor is the kept count, and
learner_rows_value 0 keeps masked rows in the value loss only, over every row."""
import importlib.util
import json
import math
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("census171", ROOT / "eval/research/17.1/census.py")
census = importlib.util.module_from_spec(spec)
spec.loader.exec_module(census)
S49_CONSOLE = ROOT / "eval/research/16.10/box2/oice/sweeps/out/s49smoke-C-d14-s181/console"
PATCH = ROOT / "tools/puffer_learner_rows.patch"
sys.path.insert(0, str(ROOT / "tools"))
import sweep  # noqa: E402


class Census(unittest.TestCase):
    @unittest.skipUnless(S49_CONSOLE.is_file(), "needs the 16.10 box console")
    def test_the_s49_console_matches_the_layout_and_the_learner_share_is_half(self):
        rows, info = census.from_console(S49_CONSOLE)
        self.assertEqual(rows, {"learner": 4096, "checkpoint": 2448, "bot": 816, "population": 832})
        self.assertEqual(info["slots"], 8)
        lay, meta = census.layout(4, 1024, 1.0, 6, 2, 208 / 1024, 1)
        self.assertEqual(lay, rows)
        self.assertEqual((meta["population_per_buffer"], meta["recipe_envs_per_slot"]), (208, 102))
        shares = census.shares(lay)
        self.assertEqual(shares["learner"], 0.5)
        self.assertAlmostEqual(shares["checkpoint"] + shares["bot"] + shares["population"], 0.5)
        for name, seat0, seat1 in info["seat_split"]:
            self.assertEqual(seat0, seat1)

    def test_the_cli_agrees_with_the_console_and_reports_the_kept_share(self):
        if not S49_CONSOLE.is_file():
            self.skipTest("needs the 16.10 box console")
        out = subprocess.run([sys.executable, str(ROOT / "eval/research/17.1/census.py"), str(S49_CONSOLE)],
                             capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        report = json.loads(out.stdout)
        self.assertTrue(report["agree"])
        self.assertEqual(report["learner_rows_only"], {"dropped_share": 0.5, "kept_share": 0.5})
        self.assertEqual(report["minibatches"]["with_a_learner_row"], 32)
        self.assertEqual(report["minibatches"]["per_epoch"], 64)

    def test_the_16_12_layout_has_two_members_and_still_half_learner(self):
        lay, meta = census.layout(4, 1024, 1.0, 6, 2, 0.40625, 2)
        self.assertEqual(lay, {"learner": 4096, "checkpoint": 1824, "bot": 608, "population": 1664})
        self.assertEqual((meta["population_per_buffer"], meta["recipe_envs_per_slot"]), (416, 76))

    def test_without_a_population_and_with_non_history_envs(self):
        lay, _ = census.layout(4, 1024, 1.0, 4, 0)
        self.assertEqual(lay, {"learner": 4096, "checkpoint": 4096, "bot": 0, "population": 0})
        lay, meta = census.layout(1, 1024, 0.5, 2, 0)  # half the envs play both seats as the learner
        self.assertEqual(meta["hist_per_buffer"], 512)
        self.assertEqual(lay, {"learner": 1024 + 512, "checkpoint": 512, "bot": 0, "population": 0})

    def test_a_layout_the_trainer_refuses_is_refused(self):
        with self.assertRaises(ValueError):
            census.layout(4, 1024, 1.0, 6, 2, 0.2, 1)        # 205 population envs: odd
        with self.assertRaises(ValueError):
            census.layout(4, 1000, 1.0, 7, 0)                # 1000 history envs is not a multiple of 14
        with self.assertRaises(ValueError):
            census.layout(4, 1024, 1.0, 0, 0)

    def test_minibatches_with_a_learner_row(self):
        # The learner block is the first 1024 of each buffer's 2048 agents; a 128-segment minibatch is all one side.
        self.assertEqual(census.minibatches(4, 2048, 1024), (32, 64))
        # A learner block that does not fill a whole number of minibatches leaves a straddling one: it is kept.
        kept, total = census.minibatches(4, 2048, 1100)
        self.assertEqual((kept, total), (36, 64))
        self.assertEqual(census.minibatches(4, 2048, 2048), (64, 64))     # no opponent rows: nothing is skipped
        self.assertEqual(census.minibatches(1, 2048, 1024, minibatch_size=65536, horizon=64), (1, 2))

    def test_a_log_without_the_lines_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "none.log"
            log.write_text("nothing\n")
            self.assertIsNone(census.from_console(log))
            bad = Path(tmp) / "bad.log"
            bad.write_text("selfplay frozen_path bot:8 envs=408 learner_seat0=200 learner_seat1=204\n")
            with self.assertRaises(ValueError):
                census.from_console(bad)


class Wiring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.patch = PATCH.read_text()

    def test_the_patch_touches_the_two_trainer_files_and_is_applied_last_in_both_lists(self):
        self.assertEqual(sorted(set(re.findall(r"^\+\+\+ b/(\S+)", self.patch, re.M))), ["src/algo.cu", "src/pufferl.cu"])
        build = (ROOT / "tools/build_env.sh").read_text()
        self.assertIn('apply_cu_patch "17.1a. train.learner_rows_only" "$root/tools/puffer_learner_rows.patch"', build)
        self.assertLess(build.index("puffer_hold_actions_fst.patch"), build.index("puffer_learner_rows.patch"))
        self.assertIn("17.1a. train.learner_rows_only", self.patch.replace("\n+", "\n"))  # the marker text the patch adds
        listed = (ROOT / "tools/patch_check.sh").read_text()
        self.assertIn('"$root/tools/puffer_learner_rows.patch"\n  "$root/tools/puffer_anchor.patch"\n', listed)  # 17.7a follows it
        self.assertIn("puffer_learner_rows.patch|*puffer_anchor.patch|*puffer_v2_ppo.patch|*puffer_resmlp.patch|*puffer_league_v2.patch) ;;", listed)  # skipped with the reset patches it builds on

    def test_the_step_skip_is_for_L_only_and_the_self_test_covers_the_predicate(self):
        text = (ROOT / "tools/puffer_learner_rows.patch").read_text()
        self.assertIn("return learner_rows_only && learner_rows_value && !has_learner_row;", text)
        # the loop skips through the predicate, never on learner_rows_only alone
        self.assertNotIn("if (hypers->learner_rows_only && !minibatch_has_learner_rows", text)
        self.assertIn("if (learner_rows_step_skipped(hypers->learner_rows_only, hypers->learner_rows_value,", text)
        for call, want in (("(1, 1, 0)", 1), ("(1, 0, 0)", 0), ("(0, 1, 0)", 0), ("(1, 1, 1)", 0), ("(1, 0, 1)", 0)):
            self.assertIn(f"FST_CHECK(learner_rows_step_skipped{call} == {want});", text)

        def skipped(only, value, has):  # Python mirror of the predicate
            return bool(only and value and not has)
        # on the s49 layout: 64 minibatches, 32 all-opponent. L takes 32 steps, V takes 64, off takes 64.
        steps = lambda only, value: sum(not skipped(only, value, mb < 32) for mb in range(64))
        self.assertEqual((steps(1, 1), steps(1, 0), steps(0, 1)), (32, 64, 64))
        self.assertIn("value only on %d", text)

    def test_the_patch_carries_the_contract(self):
        added = "\n".join(l[1:] for l in self.patch.splitlines() if l.startswith("+") and not l.startswith("+++"))
        for needle in ("policy != 0", "vec->forced[phys] = 1.0f", "eptr->forced_flag[s] = NULL",
                       "learner_rows_only is refused with the GPU env", "learner_rows_value 0 needs train.learner_rows_only 1",
                       "minibatch_has_learner_rows", "loss/learner_rows_kept", "loss/learner_row_frac",
                       "if (a.value_all) inv_val = 1.0f / float(total_elements);", "fst_value_all_tests",
                       "no learner row, no loss, no optimizer step", "learner_rows_kept %.0f learner_row_frac %.6f forced_minibatch_skips %.0f"):
            self.assertIn(needle, added, needle)
        # The comment the review named is corrected, and the corrected text no longer says every row is a non-loss row.
        removed = "\n".join(l[1:] for l in self.patch.splitlines() if l.startswith("-") and not l.startswith("---"))
        self.assertIn("Only the learner's rows reach the loss, so a", removed)
        self.assertNotIn("Task 9.3h. Only the learner's rows reach the loss, so a", added)
        self.assertIn("the oracle", added)

    def test_off_leaves_the_kernel_expressions_alone(self):
        # With value_all 0 the new scale is the old one and the new branches are not taken.
        added = "\n".join(l[1:] for l in self.patch.splitlines() if l.startswith("+"))
        self.assertIn("float inv_val = inv_NT;", added)
        self.assertIn("if (row_forced && !a.value_all) a.grad_values_pred[nt] = 0.0f;", added)
        self.assertIn("int value_all = 0) {", added)  # the default is off, so every existing call is unchanged
        self.assertNotIn("learner_rows_only = 1", added)

    def test_the_config_has_both_keys_in_train_with_the_off_defaults(self):
        section, keys = None, {}
        for line in (ROOT / "env/config/fice.ini").read_text().splitlines():
            if line.startswith("["):
                section = line.strip("[]")
            elif "=" in line and not line.startswith("#") and section == "train":
                name, _, value = line.partition("=")
                keys[name.strip()] = value.strip()
        self.assertEqual((keys.get("learner_rows_only"), keys.get("learner_rows_value")), ("0", "1"))

    def test_the_sweep_validator_accepts_and_refuses(self):
        ok = sweep.learner_rows_override_problem
        self.assertIsNone(ok({}))
        self.assertIsNone(ok({"train.learner_rows_only": "0"}))
        self.assertIsNone(ok({"train.learner_rows_only": "1"}))
        self.assertIsNone(ok({"train.learner_rows_only": "1", "train.learner_rows_value": "0"}))
        self.assertIsNone(ok({"train.learner_rows_only": "1", "train.decision_loss": "0", "train.distil_coef": "0"}))
        for bad in ({"train.learner_rows_only": "2"}, {"train.learner_rows_value": "0"},
                    {"train.learner_rows_only": "0", "train.learner_rows_value": "0"},
                    {"train.learner_rows_only": "1", "train.decision_loss": "1"},
                    {"train.learner_rows_only": "1", "train.distil_coef": "0.5"},
                    {"train.learner_rows_only": "1", "selfplay.minimax_coef": "0.1"},
                    {"train.learner_rows_only": "1", "base.reset_every_horizon": "1"},
                    {"train.learner_rows_only": "yes"}):
            self.assertIsNotNone(ok(bad), bad)

    def test_a_sweep_arm_with_a_refused_combination_is_refused_before_build(self):
        s52 = json.loads((ROOT / "sweeps/s52.json").read_text())
        arm = json.loads(json.dumps(s52["arms"][0]))
        arm["overrides"]["train.learner_rows_only"] = "1"
        arm["proposal"]["overrides"] = dict(arm["overrides"])
        sweep.refuse_before_build([arm], False, s52["base_commit"])
        arm["overrides"]["train.decision_loss"] = "1"
        arm["proposal"]["overrides"] = dict(arm["overrides"])
        with self.assertRaises(SystemExit):
            sweep.refuse_before_build([arm], False, s52["base_commit"])


class Smoke(unittest.TestCase):
    """The box smoke's checker on fabricated logs, and the box script's dry list."""

    def run_check(self, ini_extra="", console_extra="", kept=(32, 64), frac="1.0,1.0", kept_rows="262144,262144",
                  skips="0,0", v_line=None):
        spec2 = importlib.util.spec_from_file_location("check171", ROOT / "eval/research/17.1/check_smoke.py")
        mod = importlib.util.module_from_spec(spec2)
        spec2.loader.exec_module(mod)
        with tempfile.TemporaryDirectory() as tmp:
            console = Path(tmp) / "console"
            line = v_line if v_line is not None else (f"learner_rows_only on: {kept[0]} of {kept[1]} minibatches per epoch "
                                                      f"have a learner row and take an optimizer step\n")
            console.write_text(S49_CONSOLE.read_text() + line + console_extra)
            rows = [float(x) for x in kept_rows.split(",") if x]
            fracs = [x for x in frac.split(",") if x]
            sk = [x for x in skips.split(",") if x]
            lines = "".join(f"learner_rows_kept {r:.0f} learner_row_frac {fr} forced_minibatch_skips {s} free_row_frac 0.5\n"
                            for r, fr, s in zip(rows, fracs, sk))
            console.write_text(console.read_text() + lines + ini_extra)
            return mod.check(console, None, value_only=v_line is not None)[0]

    @unittest.skipUnless(S49_CONSOLE.is_file(), "needs the 16.10 box console")
    def test_a_good_smoke_passes_and_each_defect_is_named(self):
        self.assertEqual(self.run_check(), [])
        self.assertTrue(any("census says 32 of 64" in p for p in self.run_check(kept=(64, 64))))
        self.assertTrue(any("learner_row_frac" in p for p in self.run_check(frac="0.5,0.5")))
        self.assertTrue(any("forced_minibatch_skips" in p for p in self.run_check(skips="0,3")))
        self.assertTrue(any("not positive" in p for p in self.run_check(kept_rows="0,0")))
        self.assertTrue(any("non-finite" in p for p in self.run_check(frac="nan,1.0")))
        # no counter line at all (the 2M smoke's situation): named, not a crash
        self.assertTrue(any("no 'learner_rows_kept" in p for p in self.run_check(kept_rows="", frac="", skips="")))
        self.assertTrue(any("nan or crash" in p for p in self.run_check(console_extra="loss is nan\n")))

    V_OK = ("learner_rows_only on (value only on opponent rows): 64 of 64 minibatches per epoch take an optimizer step; "
            "value only on 32\n")

    @unittest.skipUnless(S49_CONSOLE.is_file(), "needs the 16.10 box console")
    def test_arm_v_expects_64_of_64_and_masked_minibatches_reaching_the_kernel(self):
        self.assertEqual(self.run_check(v_line=self.V_OK, frac="0.5,0.5", skips="16,16"), [])
        bad = self.V_OK.replace("64 of 64", "32 of 64")
        self.assertTrue(any("arm V line says 32 of 64" in p for p in self.run_check(v_line=bad, frac="0.5", skips="16")))
        self.assertTrue(any("expected positive in arm V" in p for p in self.run_check(v_line=self.V_OK, skips="0,0")))

    def test_the_box_script_lists_its_steps_and_the_smoke_sweep_is_the_two_arms(self):
        out = subprocess.run(["bash", str(ROOT / "eval/research/17.1/box.sh"), "dry"], capture_output=True, text=True)
        self.assertEqual(out.returncode, 0, out.stderr)
        for need in ("kernels: ./puffer forced-self-test", "identical: FICE_NO_LEARNER_ROWS_PATCH=1 bash tools/build_env.sh",
                     "smoke: --train.learner_rows_value=0", "check_smoke.py"):
            self.assertIn(need, out.stdout)
        spec_ = json.loads((ROOT / "sweeps/s17a-smoke.json").read_text())
        self.assertIs(spec_["launch_allowed"], False)
        arms = {a["id"]: a["overrides"] for a in spec_["arms"]}
        self.assertEqual(set(arms), {"s17asmoke20-L-d14-s181", "s17asmoke20-V-d14-s181"})
        self.assertTrue(all(o["train.total_timesteps"] == "20000000" for o in arms.values()))
        self.assertEqual(arms["s17asmoke20-L-d14-s181"]["train.learner_rows_only"], "1")
        self.assertNotIn("train.learner_rows_value", arms["s17asmoke20-L-d14-s181"])
        self.assertEqual(arms["s17asmoke20-V-d14-s181"]["train.learner_rows_value"], "0")
        for o in arms.values():
            self.assertEqual(o["train.total_timesteps"], "20000000")
        sweep.refuse_before_build(spec_["arms"], False, spec_["base_commit"])


def row_math(rows, free, value_all, vf_coef=0.5):
    """The kernel's per-row arithmetic for one minibatch, in plain Python. rows: [(policy_grad, value_grad_unscaled,
    v_loss, pg_loss, entropy)]; free: 1 for a kept row. Mirrors ppo_loss_compute's FORCED path with the 17.1a value
    scale: the policy, entropy and (unless value_all) value terms scale by 1 / n_free, the value term by 1 / rows when
    value_all; a forced row's policy and entropy are zero."""
    n = len(rows)
    n_free = sum(free)
    inv_nt = 1.0 / n_free if n_free else 0.0
    inv_val = 1.0 / n if value_all else inv_nt
    out = []
    for (pg_grad, v_grad, v_loss, pg_loss, ent), f in zip(rows, free):
        keep_value = f or value_all
        out.append({
            "policy_grad": pg_grad * inv_nt if f else 0.0,
            "value_grad": vf_coef * v_grad * inv_val if keep_value else 0.0,
            "loss": ((pg_loss - 0.01 * ent) * inv_nt if f else 0.0) + (vf_coef * v_loss * inv_val if keep_value else 0.0),
            "vf": v_loss * inv_val if keep_value else 0.0})
    return out


class KernelMirror(unittest.TestCase):
    ROWS = [(0.3 + 0.1 * i, 0.2 - 0.05 * i, 0.4 + 0.02 * i, 0.1 * i, 1.0 + 0.1 * i) for i in range(8)]
    FREE = [1, 0, 1, 0, 1, 1, 0, 1]

    def test_a_masked_row_has_no_policy_or_value_gradient_and_the_divisor_is_the_kept_count(self):
        out = row_math(self.ROWS, self.FREE, value_all=False)
        n_free = sum(self.FREE)
        for row, f, mine in zip(self.ROWS, self.FREE, out):
            if not f:
                self.assertEqual(mine, {"policy_grad": 0.0, "value_grad": 0.0, "loss": 0.0, "vf": 0.0})
            else:
                self.assertAlmostEqual(mine["policy_grad"], row[0] / n_free)
                self.assertAlmostEqual(mine["value_grad"], 0.5 * row[1] / n_free)

    def test_every_row_kept_is_the_unmasked_loss(self):
        masked = row_math(self.ROWS, [1] * 8, value_all=False)
        n = len(self.ROWS)
        for row, mine in zip(self.ROWS, masked):
            self.assertAlmostEqual(mine["policy_grad"], row[0] / n)
            self.assertAlmostEqual(mine["vf"], row[2] / n)

    def test_all_rows_masked_is_zero_everywhere_and_finite(self):
        zero = {"policy_grad": 0.0, "value_grad": 0.0, "loss": 0.0, "vf": 0.0}
        out = row_math(self.ROWS, [0] * 8, value_all=False)
        self.assertTrue(all(m == zero for m in out))
        # With the value loss keeping every row there is still no policy or entropy term, and nothing is non-finite.
        out = row_math(self.ROWS, [0] * 8, value_all=True)
        self.assertTrue(all(m["policy_grad"] == 0.0 for m in out))
        self.assertTrue(all(math.isfinite(v) for m in out for v in m.values()))

    def test_value_all_keeps_masked_rows_in_the_value_loss_only_over_every_row(self):
        n, n_free = len(self.ROWS), sum(self.FREE)
        out = row_math(self.ROWS, self.FREE, value_all=True)
        for row, f, mine in zip(self.ROWS, self.FREE, out):
            self.assertAlmostEqual(mine["value_grad"], 0.5 * row[1] / n)        # every row, over every row
            self.assertAlmostEqual(mine["vf"], row[2] / n)
            self.assertAlmostEqual(mine["policy_grad"], row[0] / n_free if f else 0.0)
        total_vf = sum(m["vf"] for m in out)
        self.assertAlmostEqual(total_vf, sum(r[2] for r in self.ROWS) / n)        # the unmasked value loss

    def test_value_all_with_every_row_kept_is_the_default(self):
        self.assertEqual(row_math(self.ROWS, [1] * 8, True), row_math(self.ROWS, [1] * 8, False))


if __name__ == "__main__":
    unittest.main()
