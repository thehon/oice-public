"""18.2b. The v2 PPO patch's contract on a host with no nvcc: the masked advantage normalization against a pure-Python double
reference (through the C host replay of the kernel's reduction order), the patch's wiring and defaults, the sweep refusals,
and the box script's dry list. `make patch-check` proves the patch applies; the kernels run on the reviewer's box
(eval/research/18.2/box_ppo.sh kernels)."""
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

PATCH = ROOT / "tools/puffer_v2_ppo.patch"
BOX = ROOT / "eval/research/18.2/box_ppo.sh"


def build_c_test(tmp):
    exe = Path(tmp) / "test_v2_ppo"
    subprocess.run(["cc", "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", str(ROOT / "engine/tests/test_v2_ppo.c"), "-lm",
                    "-o", str(exe)], check=True)
    return exe


def reference(adv, forced, drain):
    """The ticket's formula in double, unbiased variance. A forced or draining row is written 0."""
    kept = [i for i in range(len(adv)) if not forced[i] and not drain[i]]
    out = list(adv)
    if len(kept) < 2:
        return out, 0.0
    mean = math.fsum(adv[i] for i in kept) / len(kept)
    var = math.fsum((adv[i] - mean) ** 2 for i in kept) / (len(kept) - 1)
    for i in range(len(adv)):
        out[i] = (adv[i] - mean) / math.sqrt(var + 1e-8) if i in set(kept) else 0.0
    return out, math.sqrt(var)


class HostMath(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.exe = build_c_test(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_exe(self, adv, forced, drain):
        text = f"{len(adv)}\n" + "".join(f"{a!r} {f} {d}\n" for a, f, d in zip(adv, forced, drain))
        res = subprocess.run([str(self.exe), "--stdin"], input=text, capture_output=True, text=True, check=True)
        lines = res.stdout.split("\n")
        kept, raw = lines[0].split()
        return int(kept), float(raw), [float(x) for x in lines[1:1 + len(adv)]]

    def test_the_c_test_binary_passes(self):
        res = subprocess.run([str(self.exe)], capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("test_v2_ppo OK", res.stdout)

    def test_random_batches_match_the_double_reference(self):
        rng = random.Random(18)
        for n in (2, 5, 64, 255, 256, 257, 1500, 4096):
            for fshare, dshare in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.4), (0.3, 0.3)):
                scale, shift = rng.choice(((1.0, 0.0), (30.0, 5.0), (0.05, -2.0)))
                adv = [shift + scale * (rng.random() - 0.5) for _ in range(n)]
                forced = [1 if rng.random() < fshare else 0 for _ in range(n)]
                drain = [1 if rng.random() < dshare else 0 for _ in range(n)]
                # the C side reads float32; the reference starts from the same rounded values
                adv = [float(f"{a:.9g}") for a in adv]
                kept, raw, got = self.run_exe(adv, forced, drain)
                want, want_std = reference(adv, forced, drain)
                self.assertEqual(kept, sum(1 for f, d in zip(forced, drain) if not f and not d))
                self.assertAlmostEqual(raw, want_std, delta=1e-4 * (1.0 + want_std), msg=(n, fshare, dshare))
                for g, w in zip(got, want):
                    self.assertAlmostEqual(g, w, delta=2e-4, msg=(n, fshare, dshare))

    def test_forced_and_draining_rows_come_back_zero_and_do_not_move_the_rest(self):
        rng = random.Random(3)
        adv = [rng.random() for _ in range(300)]
        forced = [1 if i % 4 == 0 else 0 for i in range(300)]
        drain = [1 if i % 5 == 1 else 0 for i in range(300)]
        _, _, base = self.run_exe(adv, forced, drain)
        poisoned = [1e30 if (forced[i] or drain[i]) else adv[i] for i in range(300)]
        _, _, again = self.run_exe(poisoned, forced, drain)
        self.assertEqual(base, again)
        for i in range(300):
            if forced[i] or drain[i]:
                self.assertEqual(base[i], 0.0)

    def test_small_and_constant_batches_are_safe(self):
        kept, raw, got = self.run_exe([2.0], [0], [0])
        self.assertEqual((kept, raw, got), (1, 0.0, [2.0]))
        kept, raw, got = self.run_exe([1.0, 2.0, 3.0], [1, 1, 1], [0, 0, 0])
        self.assertEqual((kept, got), (0, [1.0, 2.0, 3.0]))
        kept, raw, got = self.run_exe([5.0] * 10, [0] * 10, [0] * 10)
        self.assertEqual(kept, 10)
        self.assertTrue(all(math.isfinite(x) and abs(x) < 0.1 for x in got))
        kept, raw, got = self.run_exe([], [], [])
        self.assertEqual(kept, 0)


class Wiring(unittest.TestCase):
    def setUp(self):
        self.patch = PATCH.read_text()

    def test_the_patch_adds_the_marker_build_env_greps_for(self):
        self.assertRegex(self.patch, r"(?m)^\+.*18\.2b\. train\.norm_adv")
        build = (ROOT / "tools/build_env.sh").read_text()
        self.assertIn('apply_cu_patch "18.2b. train.norm_adv" "$root/tools/puffer_v2_ppo.patch"', build)
        self.assertIn("FICE_NO_V2_PPO_PATCH", build)
        self.assertIn('cp "$root/engine/fice_v2_ppo_impl.h" "$puffer/src/"', build)

    def test_patch_check_applies_it_with_and_without(self):
        text = (ROOT / "tools/patch_check.sh").read_text()
        self.assertIn("puffer_v2_ppo.patch", text)
        self.assertIn("nov2", text)
        # the patch builds on the row-mask and anchor hunks, so the no-reset set leaves it out too
        self.assertRegex(text, r"\*puffer_anchor\.patch\|\*puffer_v2_ppo\.patch\|\*puffer_resmlp\.patch\|\*puffer_league_v2\.patch\)")

    def test_reward_clip_replaces_the_hardcoded_clamp_and_one_is_the_old_value(self):
        self.assertRegex(self.patch, r"(?m)^-\s+rollouts->rewards\.data, -1\.0f, 1\.0f, numel")
        self.assertRegex(self.patch, r"(?m)^\+\s+rollouts->rewards\.data, -hypers->reward_clip, hypers->reward_clip, numel")
        self.assertIn("hypers.reward_clip = 1.0f;", self.patch)   # other envs' inis have no key
        self.assertIn("train.reward_clip %g must be above 0", self.patch)

    def test_the_norm_runs_between_gae_and_the_loss_and_only_when_asked(self):
        added = "\n".join(line[1:] for line in self.patch.splitlines() if line.startswith("+"))
        adv = added.index("if (hypers->norm_adv) {")
        self.assertLess(adv, added.index("adv_norm_masked<<<1, FICE_V2_ADV_THREADS, 0, stream>>>"))
        # in the file the launch sits after puff_advantage and before the loss: its hunk context says so
        hunk = self.patch[self.patch.index("18.2b. train.norm_adv. After GAE"):]
        self.assertIn("graph.mb_returns = graph.mb_gae_v;", hunk[:900])

    def test_the_draining_mask_is_refused_without_cc_and_learner_rows(self):
        self.assertIn("train.mask_draining_frames 1 needs env.cadence_mode cc", self.patch)
        self.assertIn("train.mask_draining_frames 1 needs train.learner_rows_only 1", self.patch)

    def test_the_epoch_zero_line_names_learner_steps_per_epoch(self):
        self.assertIn('printf("learner_steps_per_epoch %d of %d (replay_ratio %g, minibatch_size %d, batch_size %d)\\n",', self.patch)

    def test_the_counters_the_ticket_names_are_logged(self):
        self.assertIn('"loss/adv_std_raw"', self.patch)
        self.assertIn('"loss/decision_row_frac"', self.patch)

    def test_the_self_test_mode_exists(self):
        self.assertIn('strcmp(mode, "v2-ppo-self-test") == 0', self.patch)
        self.assertIn("static int v2_drain_loss_test(void)", self.patch)

    def test_the_ini_keys_default_off(self):
        section = None
        keys = {}
        for line in (ROOT / "env/config/fice.ini").read_text().splitlines():
            if line.startswith("["):
                section = line.strip("[]")
            elif "=" in line and not line.startswith("#") and section == "train":
                name, _, value = line.partition("=")
                keys[name.strip()] = value.strip()
        self.assertEqual((keys.get("norm_adv"), keys.get("mask_draining_frames"), keys.get("reward_clip")), ("0", "0", "1.0"))

    def test_the_header_is_shared_by_the_patch_and_the_test(self):
        header = (ROOT / "engine/fice_v2_ppo_impl.h").read_text()
        self.assertIn("fice_v2_adv_norm_host", header)
        self.assertIn('#include "fice_v2_ppo_impl.h"', self.patch)
        self.assertIn("fice_v2_tree_step(sh, stride, tid);", self.patch)   # the kernel uses the header's tree step


class Drain(unittest.TestCase):
    """A Python mirror of the loss kernel's row math with the draining mask, as test_learner_rows mirrors the 14.3b one."""

    @staticmethod
    def scales(forced, drain):
        rows = len(forced)
        free = sum(1 for f in forced if not f)
        policy = sum(1 for f, d in zip(forced, drain) if not f and not d)
        return rows, free, policy

    def test_a_draining_row_keeps_its_value_gradient_and_loses_its_policy_gradient(self):
        forced = [0, 0, 0, 0, 1, 1]
        drain = [0, 1, 0, 1, 0, 1]
        rows, free, policy = self.scales(forced, drain)
        self.assertEqual((rows, free, policy), (6, 4, 2))
        value_scale = 1.0 / free              # the value loss averages over every non-forced row, draining ones included
        policy_scale = 1.0 / policy           # policy and entropy average over the rows the policy reads
        for i in range(rows):
            has_policy = not forced[i] and not drain[i]
            has_value = not forced[i]
            self.assertEqual(has_policy, i in (0, 2))
            self.assertEqual(has_value, i in (0, 1, 2, 3))
        self.assertAlmostEqual(policy_scale / (1.0 / free), 2.0)

    def test_every_row_draining_leaves_no_policy_scale_and_no_nan(self):
        forced, drain = [0] * 4, [1] * 4
        _, free, policy = self.scales(forced, drain)
        self.assertEqual((free, policy), (4, 0))
        inv = 1.0 / policy if policy else 0.0   # the kernel writes 0 here
        self.assertEqual(inv, 0.0)


class Sweep(unittest.TestCase):
    def test_the_validator_accepts_and_refuses(self):
        ok = sweep.v2_ppo_override_problem
        self.assertIsNone(ok({}))
        self.assertIsNone(ok({"train.norm_adv": "1", "train.reward_clip": "2.0"}))
        self.assertIsNone(ok({"train.mask_draining_frames": "0"}))
        self.assertIsNone(ok({"train.mask_draining_frames": "1", "env.cadence_mode": "cc", "train.learner_rows_only": "1"}))
        for bad in ({"train.norm_adv": "2"}, {"train.mask_draining_frames": "yes"}, {"train.reward_clip": "0"},
                    {"train.reward_clip": "-1"}, {"train.reward_clip": "nan"}, {"train.reward_clip": "inf"},
                    {"train.reward_clip": "big"},
                    {"train.mask_draining_frames": "1"},
                    {"train.mask_draining_frames": "1", "train.learner_rows_only": "1"},
                    {"train.mask_draining_frames": "1", "env.cadence_mode": "cc"},
                    {"train.mask_draining_frames": "1", "env.cadence_mode": "repeat", "train.learner_rows_only": "1"},
                    {"train.mask_draining_frames": "1", "env.cadence_mode": "cc", "train.learner_rows_only": "0"}):
            self.assertIsNotNone(ok(bad), bad)

    def test_a_sweep_arm_with_a_refused_combination_is_refused_before_build(self):
        s52 = json.loads((ROOT / "sweeps/s52.json").read_text())
        arm = json.loads(json.dumps(s52["arms"][0]))
        arm["overrides"]["train.norm_adv"] = "1"
        arm["proposal"]["overrides"] = dict(arm["overrides"])
        sweep.refuse_before_build([arm], False, s52["base_commit"])
        arm["overrides"]["train.mask_draining_frames"] = "1"
        arm["proposal"]["overrides"] = dict(arm["overrides"])
        with self.assertRaises(SystemExit):
            sweep.refuse_before_build([arm], False, s52["base_commit"])


class BoxScript(unittest.TestCase):
    def test_dry_lists_every_leg(self):
        out = subprocess.run(["bash", str(BOX), "dry"], capture_output=True, text=True, check=True).stdout
        for needle in ("./puffer v2-ppo-self-test", "FICE_NO_V2_PPO_PATCH=1 bash tools/build_env.sh", "--train.norm_adv=1",
                       "--train.mask_draining_frames=1", "--train.reward_clip=2.0", "check_smoke.py"):
            self.assertIn(needle, out)

    def test_the_identical_leg_is_deterministic_and_covers_the_forced_path(self):
        src = BOX.read_text()
        self.assertIn("--base.cudagraphs=-1\"", src[src.index("identical_args="):][:400])
        self.assertIn("for pass in plain rows", src)
        self.assertIn('extra="--train.learner_rows_only=1"', src)
        self.assertIn("for tag in old old2 new", src)
        self.assertIn('"${sha[old]}" != "${sha[old2]}"', src)
        self.assertIn('"${sha[old]}" != "${sha[new]}"', src)
        self.assertGreaterEqual(src.count("exit 1"), 2)
        out = subprocess.run(["bash", str(BOX), "dry"], capture_output=True, text=True, check=True).stdout
        for needle in ("pass plain", "pass rows", "--train.learner_rows_only=1", "fails if old != old2, or new != old"):
            self.assertIn(needle, out)

    def test_a_bad_mode_is_refused(self):
        res = subprocess.run(["bash", str(BOX), "nope"], capture_output=True, text=True)
        self.assertEqual(res.returncode, 2)

    def test_the_smoke_checker_reads_fabricated_consoles(self):
        spec = importlib.util.spec_from_file_location("check182", ROOT / "eval/research/18.2/check_smoke.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        adv = "adv_std_raw 0.412000 decision_row_frac 1.000000\nadv_std_raw 0.390000 decision_row_frac 1.000000\n"
        self.assertEqual(mod.check(adv, "adv"), [])
        self.assertTrue(mod.check(adv.replace("1.000000", "0.700000"), "adv"))
        cc = ("learner_steps_per_epoch 64 of 128 (replay_ratio 2, minibatch_size 16384, batch_size 1048576)\n"
              "adv_std_raw 0.4 decision_row_frac 0.71\n")
        self.assertEqual(mod.check(cc, "cc"), [])
        self.assertTrue(mod.check(cc.replace("0.71", "1.000000"), "cc"))
        self.assertTrue(mod.check(cc.replace("learner_steps_per_epoch", "steps"), "cc"))
        self.assertTrue(mod.check("adv_std_raw nan decision_row_frac 1.0\n", "adv"))
        self.assertTrue(mod.check("nothing printed\n", "adv"))


if __name__ == "__main__":
    unittest.main()
