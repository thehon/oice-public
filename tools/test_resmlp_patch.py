"""18.2c3. The CUDA patch for the ResNet-MLP actor, the separate critic and the aux head (tools/puffer_resmlp.patch), on a host with
no nvcc: `make patch-check` proves it applies; these tests pin its wiring, its refusals against the sweep validator's, the sidecar
the run manifest writes against the CPU loader (18.2c2), the *.train.bin skips, a replay of the indexing the critic's values travel
through, and the box scripts. The kernels themselves run on the reviewer's box (box_resmlp.sh kernels)."""
import importlib.util
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import panel  # noqa: E402
import run_manifest  # noqa: E402
import sweep  # noqa: E402
import test_resmlp_cpu as cpu  # noqa: E402

PATCH = ROOT / "tools/puffer_resmlp.patch"
BOX = ROOT / "eval/research/18.2/box_resmlp.sh"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class Wiring(unittest.TestCase):
    def setUp(self):
        self.patch = PATCH.read_text()

    def test_patch_check_applies_it_with_and_without(self):
        text = (ROOT / "tools/patch_check.sh").read_text()
        self.assertIn('"$root/tools/puffer_v2_ppo.patch"\n  "$root/tools/puffer_resmlp.patch"\n', text)
        self.assertIn("*puffer_v2_ppo.patch|*puffer_resmlp.patch", text)   # skipped with the 18.2b patch and with the reset set
        self.assertIn("noresmlp", text)
        self.assertIn("FICE_NO_RESMLP_PATCH=1", text)

    def test_build_env_applies_it_last_with_a_marker_the_patch_adds(self):
        build = (ROOT / "tools/build_env.sh").read_text()
        self.assertIn("FICE_NO_RESMLP_PATCH", build)
        self.assertIn('apply_cu_patch "18.2c3. The training-only block. Registered" "$root/tools/puffer_resmlp.patch"', build)
        self.assertLess(build.index("puffer_v2_ppo.patch"), build.index("puffer_resmlp.patch"))
        self.assertRegex(self.patch, r"(?m)^\+.*18\.2c3\. The training-only block\. Registered")

    def test_the_network_vtable_is_a_feedforward_one_and_mingru_keeps_its_size(self):
        self.assertIn("size_t activation_size;", self.patch)
        self.assertIn("p->network.activation_size ? p->network.activation_size : sizeof(MinGRUActivations)", self.patch)
        for fn in ("resmlp_forward", "resmlp_forward_train", "resmlp_backward", "resmlp_init_weights", "resmlp_reg_params",
                   "resmlp_reg_train", "resmlp_reg_rollout", "resmlp_create_weights"):
            self.assertRegex(self.patch, rf"(?m)^\+.*\b{fn}\b")
        self.assertIn("(void)state;", self.patch)   # the state is accepted and never touched
        self.assertIn("// Blocks: LN gamma 1, beta 0, fc1 Kaiming with gain sqrt(2), fc2 ALL ZERO", self.patch)

    def test_the_hooks_sit_after_the_decoder_and_are_null_by_default(self):
        self.assertIn("static arch_hook_fn g_value_hook = NULL;", self.patch)
        self.assertIn("static arch_hook_fn g_aux_hook = NULL;", self.patch)
        self.assertIn("if (g_aux_hook) g_aux_hook(g_hook_ctx, &grad_h, stream);", self.patch)
        self.assertIn("if (g_value_hook) g_value_hook(g_hook_ctx, &dec_out, stream);", self.patch)

    def test_the_decoder_gets_no_value_gradient_when_the_critic_trains(self):
        self.assertIn("critic_backward(pufferl->critic, grad_values.data, stream);", self.patch)
        self.assertIn("cudaMemsetAsync(grad_values.data, 0,", self.patch)
        # a second optimizer, the same learning rate
        self.assertIn("muon_step(&pufferl->muon_c, pufferl->critic_master, pufferl->critic_grad,", self.patch)
        self.assertIn("cudaMemcpy(pufferl->muon_c.lr, &lr, sizeof(float), cudaMemcpyHostToDevice);", self.patch)

    def test_the_critic_has_no_float_atomics(self):
        added = "\n".join(line[1:] for line in self.patch.splitlines()
                          if line.startswith("+") and not line[1:].lstrip().startswith("//"))
        block = added[added.index("constexpr int CRITIC_H"):added.index("static void critic_aux_hook")]
        self.assertNotIn("atomicAdd", block)
        self.assertIn("block_reduce_sum", block)
        added_resmlp = added[added.index("struct ResMlpWeights"):added.index("constexpr int CRITIC_H")]
        self.assertNotIn("atomicAdd", added_resmlp)

    def test_the_refusals_are_the_trainers_and_the_sweeps(self):
        for text in ("policy.arch resmlp needs env.obs_spec 9", "policy.arch resmlp needs env.hold_actions 0",
                     "train.priv_critic 1 needs policy.arch resmlp, train.learner_rows_only 1 and train.learner_rows_value 1",
                     "train.priv_critic_legal_only 1 needs train.priv_critic 1",
                     "train.aux_pred_coef above 0 needs policy.arch resmlp and train.learner_rows_only 1"):
            self.assertIn(text, self.patch)
            self.assertIn(text, (ROOT / "tools/sweep.py").read_text())
        self.assertIn("are refused with base.async 1 and with more than one GPU", self.patch)

    def test_a_member_of_the_other_arch_is_refused_naming_the_file(self):
        self.assertIn("a resmlp run takes only resmlp members ", self.patch)
        self.assertIn("and a mingru run only mingru ones", self.patch)
        for what in ("selfplay.frozen_path", "train.init_model_path", "train.anchor_model_path"):
            self.assertIn(f'sidecar_encoder_or_arch(ini, "{what}", text, side)', self.patch)
        self.assertIn("(a resmlp learner takes only resmlp members of its own shape)", self.patch)

    def test_the_train_block_is_written_beside_a_checkpoint_and_the_scan_skips_it(self):
        self.assertIn('memcpy(path + (nlen - 4), ".train.bin", 11);', self.patch)
        self.assertIn('if (plen >= 10 && strcmp(path + plen - 10, ".train.bin") == 0) continue;', self.patch)
        self.assertIn("puf_save_train_beside(pufferl, initial_checkpoint);", self.patch)
        self.assertIn("puf_save_train_beside(pufferl, saved_checkpoint);", self.patch)
        self.assertIn("init: training-only block fresh (", self.patch)

    def test_the_three_console_names_the_ticket_asks_for_are_printed(self):
        self.assertIn('printf("aux_loss %.6f vf_loss_priv %.6f actor_ent %.6f\\n"', self.patch)
        self.assertIn('"loss/aux_loss"', self.patch)

    def test_the_self_test_mode_exists(self):
        self.assertIn('strcmp(mode, "resmlp-self-test") == 0', self.patch)
        for fn in ("rs_actor_test", "rs_critic_test", "rs_aux_test"):
            self.assertIn(f"static int {fn}(bool grad)", self.patch)

    def test_the_value_row_is_zeroed_after_both_points_and_only_under_the_critic(self):
        patch = self.patch
        self.assertIn("static void zero_decoder_value_row(Weights* w, Prec* param, Float* master, cudaStream_t stream)", patch)
        self.assertIn("(long)dw->output_dim * (long)dw->hidden_dim", patch)   # row output_dim, H values in
        added = "\n".join(line[1:] for line in patch.splitlines() if line.startswith("+"))
        # point 1: right after the master weights are set up, behind the priv_critic flag
        i1 = added.index("master_weights_setup(&pufferl->critic_master")
        j1 = added.index("if (hypers.priv_critic) {\n        zero_decoder_value_row(&primary->weights", i1)
        self.assertLess(i1, j1)
        # point 2: right after the init load (that call is a context line of the hunk; the zeroing is added straight after it)
        self.assertRegex(patch, r"(?m)^ +pufferl_load_policy\(pufferl, 0, init_path\);\n\+ +// 18\.2c3\.1\.[^\n]*\n\+ +if \(pufferl->hypers\.priv_critic\) \{")
        self.assertIn("zero_decoder_value_row(&p0->weights, &p0->param, &p0->master_weights, pufferl->default_stream);", added)
        # the self test runs init plus two optimizer steps and asserts the row is exactly zero in both copies
        self.assertIn("static int rs_value_row_test(void)", patch)
        self.assertIn("for (int step = 0; step < 2; step++) {", patch)
        self.assertIn("row_param[i] == 0.0f && row_master[i] == 0.0f", patch)
        self.assertIn("if (rs_value_row_test() != 0) return 1;", patch)

    def test_the_ini_keys_default_off(self):
        section, keys = None, {}
        for line in (ROOT / "env/config/fice.ini").read_text().splitlines():
            if line.startswith("["):
                section = line.strip("[]")
            elif "=" in line and not line.startswith("#"):
                name, _, value = line.partition("=")
                keys[(section, name.strip())] = value.strip()
        self.assertEqual(keys[("policy", "arch")], "mingru")
        self.assertEqual((keys[("train", "priv_critic")], keys[("train", "priv_critic_legal_only")],
                          keys[("train", "aux_pred_coef")]), ("0", "0", "0.0"))


class Sweep(unittest.TestCase):
    def test_the_validator_accepts_and_refuses(self):
        ok = sweep.resmlp_override_problem
        good = {"policy.arch": "resmlp", "env.obs_spec": "9", "train.learner_rows_only": "1", "train.priv_critic": "1",
                "train.aux_pred_coef": "0.1"}
        self.assertIsNone(ok({}))
        self.assertIsNone(ok(good))
        self.assertIsNone(ok({**good, "train.priv_critic_legal_only": "1"}))
        self.assertIsNone(ok({"policy.arch": "resmlp", "env.obs_spec": "9"}))
        for bad in ({"train.priv_critic": "1"},                                          # a mingru run
                    {**good, "policy.arch": "mingru"},
                    {**good, "train.learner_rows_only": "0"},
                    {**good, "train.learner_rows_value": "0"},
                    {**good, "env.obs_spec": "8"},
                    {**good, "env.hold_actions": "1"},
                    {**good, "train.distil_coef": "0.5"},
                    {**good, "train.anchor_coef": "1"},
                    {**good, "train.decision_loss": "1"},
                    {**good, "selfplay.minimax_coef": "0.1"},
                    {"train.priv_critic_legal_only": "1"},
                    {"policy.arch": "resmlp", "env.obs_spec": "9", "train.aux_pred_coef": "0.1"},
                    {"train.aux_pred_coef": "0.1"},
                    {**good, "train.aux_pred_coef": "-0.1"},
                    {"policy.arch": "transformer"}, {**good, "train.priv_critic": "2"}):
            self.assertIsNotNone(ok(bad), bad)

    def test_mask_draining_frames_with_repeat_is_refused_by_the_18_2b_validator(self):
        self.assertIsNotNone(sweep.v2_ppo_override_problem({"train.mask_draining_frames": "1", "train.learner_rows_only": "1"}))

    def test_the_smoke_sweep_is_accepted_and_each_arm_has_its_flags(self):
        smoke = json.loads((ROOT / "sweeps/s18c-smoke.json").read_text())
        self.assertFalse(smoke["launch_allowed"])
        ids = [a["id"] for a in smoke["arms"]]
        self.assertEqual(len(ids), 2)
        for arm in smoke["arms"]:
            sweep.refuse_before_build([arm], False, smoke["base_commit"])
            ov = arm["overrides"]
            for key, want in (("policy.arch", "resmlp"), ("env.cadence_mode", "cc"), ("env.obs_spec", "9"),
                              ("train.learner_rows_only", "1"), ("train.norm_adv", "1"), ("train.mask_draining_frames", "1"),
                              ("train.priv_critic", "1"), ("train.aux_pred_coef", "0.1"), ("train.reward_clip", "2.0"),
                              ("train.total_timesteps", "20000000")):
                self.assertEqual(ov.get(key), want, (arm["id"], key))
        self.assertEqual(smoke["arms"][1]["overrides"].get("train.priv_critic_legal_only"), "1")
        self.assertNotIn("train.priv_critic_legal_only", smoke["arms"][0]["overrides"])

    def test_an_arm_with_a_refused_combination_is_refused_before_build(self):
        smoke = json.loads((ROOT / "sweeps/s18c-smoke.json").read_text())
        arm = json.loads(json.dumps(smoke["arms"][0]))
        arm["overrides"]["policy.arch"] = "mingru"
        arm["proposal"]["overrides"] = dict(arm["overrides"])
        with self.assertRaises(SystemExit):
            sweep.refuse_before_build([arm], False, smoke["base_commit"])


class Sidecar(unittest.TestCase):
    """What the run manifest writes for a resmlp run is what the CPU loader reads."""

    @classmethod
    def setUpClass(cls):
        subprocess.run(["make", "-C", str(ROOT / "engine"), "build/test_resmlp"], check=True, capture_output=True)
        cls.exe = ROOT / "engine/build/test_resmlp"

    def config(self, priv="0", aux="0.0", cadence="cc", live="1", arch="resmlp", encoder="linear"):
        return {"policy": {"hidden_size": "8", "num_layers": "2", "arch": arch, "encoder": encoder},
                "env": {"obs_spec": "9", "hold_actions": "0", "cadence_mode": cadence, "use_live_control": live},
                "train": {"priv_critic": priv, "priv_critic_legal_only": "0", "aux_pred_coef": aux}}

    def test_a_resmlp_run_writes_a_sidecar_the_loader_accepts(self):
        flat, _ = cpu.make_weights(752, 8, 2, seed=1)
        for priv, row in (("1", "zero"), ("0", "fused")):
            with tempfile.TemporaryDirectory() as tmp:
                bin_path = Path(tmp) / "0000000000000010.bin"
                bin_path.write_bytes(flat.tobytes())
                side = run_manifest.write_sidecar(bin_path, self.config(priv=priv, aux="0.1"), "run-x", "deadbeef")
                data = json.loads(side.read_text())
                self.assertEqual((data["arch"], data["abi"], data["obs_spec"], data["obs_size"], data["act_sizes"]),
                                 ("resmlp", 6, 9, 752, [46]))
                self.assertEqual((data["cadence_mode"], data["use_live_control"], data["value_row"]), ("cc", True, row))
                self.assertNotIn("encoder", data)   # the stem is part of the arch, whatever [policy] encoder says
                self.assertEqual(data["aux_pred_coef"], 0.1)
                res = subprocess.run([str(self.exe), "--load", str(bin_path)], capture_output=True, text=True)
                self.assertEqual((res.returncode, res.stdout.strip()), (0, "ok"), res.stdout)

    def test_a_mingru_run_keeps_its_sidecar_and_a_cc_run_says_so(self):
        flat, _ = cpu.make_weights(752, 8, 2, seed=1)
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "0000000000000010.bin"
            bin_path.write_bytes(flat.tobytes())
            data = json.loads(run_manifest.write_sidecar(
                bin_path, self.config(arch="mingru", cadence="repeat", live="0"), "run-x", "c").read_text())
            self.assertNotIn("arch", data)
            self.assertNotIn("cadence_mode", data)
            self.assertEqual(data["abi"], 4)   # the 46-wide hold ABI, as before
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "0000000000000010.bin"
            bin_path.write_bytes(flat.tobytes())
            data = json.loads(run_manifest.write_sidecar(bin_path, self.config(arch="mingru"), "run-x", "c").read_text())
            self.assertEqual((data["cadence_mode"], data["use_live_control"]), ("cc", True))

    def test_a_bad_arch_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "0000000000000010.bin"
            bin_path.write_bytes(b"\0" * 32)
            with self.assertRaises(RuntimeError):
                run_manifest.write_sidecar(bin_path, self.config(arch="transformer"), "run-x", "c")


class TrainBinSkips(unittest.TestCase):
    NAMES = ["0000000000000010.bin", "0000000000000010.ema.bin", "0000000000000010.train.bin", "0000000000000020.bin"]

    def test_the_scans_skip_the_training_only_block(self):
        self.assertEqual(panel.live_checkpoint_names(self.NAMES), ["0000000000000010.bin", "0000000000000020.bin"])
        self.assertEqual(panel.ema_checkpoint_names(self.NAMES), ["0000000000000010.ema.bin"])
        self.assertIsNone(panel.checkpoint_step("0000000000000010.train.bin"))
        self.assertEqual(panel.checkpoint_step("0000000000000010.bin"), 10)

    def test_the_manifest_walk_skips_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in self.NAMES:
                (root / name).write_bytes(b"\0" * 8)
                if not name.endswith(".train.bin"):
                    (root / name).with_suffix(".json").write_text("{}")
            cfg = {"policy": {"hidden_size": "8", "num_layers": "1"}, "env": {"obs_spec": "3"}}
            rows = run_manifest.checkpoints_from_dir(root, cfg, "run", "c")
            names = sorted(Path(r.get("path", r.get("name", ""))).name for r in rows)
            self.assertNotIn("0000000000000010.train.bin", " ".join(names))
            self.assertEqual(len(rows), 3)

    def test_every_other_checkpoint_scan_goes_through_the_filtered_names_or_skips_it(self):
        for rel in ("tools/run_tournament.py", "tools/box_collect.py", "tools/eval.py", "tools/vast.py", "tools/sweep.py"):
            text = (ROOT / rel).read_text()
            self.assertIn('.train.bin', text, rel)


class IndexingReplay(unittest.TestCase):
    """A CPU replay of the two index maps the critic's values travel through, from the pinned source's own lines and the patch's."""

    def pinned_algo(self):
        pin = re.search(r"^puffer_commit=([0-9a-f]{40})", (ROOT / "third_party/fetch.sh").read_text(), re.M).group(1)
        res = subprocess.run(["git", "-C", str(ROOT / "third_party/PufferLib"), "show", f"{pin}:src/algo.cu"],
                             capture_output=True, text=True, check=True)
        return res.stdout

    def test_the_value_column_the_loss_reads_is_the_one_the_scatter_writes(self):
        algo = self.pinned_algo()
        self.assertIn("int logits_base = nt * (a.A_total + 1);", algo)
        self.assertIn(".values_pred = dec_out.data + A_total,", algo)
        patch = PATCH.read_text()
        self.assertIn("dec[(long)r * cols + (cols - 1)] = v[r];", patch)
        self.assertIn("dec_out->data, c->v.data, R, (int)dec_out->shape[1]);", patch)
        A, rows = 46, 37
        cols = A + 1                                  # dec_out->shape[1]: the fused logits and value
        for nt in range(rows):
            read_at = nt * (A + 1) + A                # the loss kernel: values_pred[logits_base]
            wrote_at = nt * cols + (cols - 1)         # the scatter kernel
            self.assertEqual(read_at, wrote_at)

    def test_the_prefill_lands_where_each_minibatch_slice_reads_the_old_values(self):
        patch = PATCH.read_text()
        self.assertIn("rollouts->values.data + (size_t)off * hypers->horizon", patch)
        horizon, agents, per = 64, 4096, 128
        # values is (agents, horizon) after the transpose; slice_rows(values, off, n) starts at off * horizon.
        for off in range(0, agents, per):
            written = list(range(off * horizon, (off + per) * horizon))
            sliced = [off * horizon + i for i in range(per * horizon)]
            self.assertEqual(written, sliced)

    def test_the_env_writes_both_targets_and_the_patch_points_them_at_the_learner_rows(self):
        fice_h = (ROOT / "env/ocean/fice/fice.h").read_text()
        self.assertIn("if (env->priv_obs[player] != NULL) fice_obs_priv(&env->game, player, env->priv_obs[player]);", fice_h)
        self.assertIn("if (env->aux_target[player] != NULL) fice_obs_aux_target(&env->game, player, env->aux_target[player]);", fice_h)
        patch = PATCH.read_text()
        self.assertIn("eptr->priv_obs[s] = (vec->priv_obs && policy == 0)", patch)
        self.assertIn("eptr->aux_target[s] = (vec->aux_target && policy == 0)", patch)
        self.assertIn("(size_t)phys * FICE_PRIV_SIZE", patch)


class BoxScripts(unittest.TestCase):
    def test_dry_lists_every_leg(self):
        out = subprocess.run(["bash", str(BOX), "dry"], capture_output=True, text=True, check=True).stdout
        for needle in ("--bot 8 --episodes 1 --policy checkpoint", "--cadence-mode cc", "a game with no frames",
                       "resmlp-self-test", "puffer_float", "FICE_NO_RESMLP_PATCH=1", "pass plain", "pass rows",
                       "--base.cudagraphs=-1", "fails unless the checkpoints are identical", "FICE_AGREE", "0.999",
                       "fice_resmlp_weight_count", ".train.bin", "sweeps/s18c-smoke.json", "check_resmlp_smoke.py"):
            self.assertIn(needle, out)
        src = BOX.read_text()
        self.assertIn("--base.cudagraphs=-1\"", src[src.index("identical_args="):][:400])
        self.assertIn('"${sha[old]}" != "${sha[old2]}"', src)
        self.assertIn('"${sha[a]}" != "${sha[b]}"', src)
        self.assertIn("for pass in plain rows", src)
        self.assertNotEqual(subprocess.run(["bash", str(BOX), "nope"], capture_output=True).returncode, 0)

    def test_the_smoke_checker_reads_fabricated_consoles(self):
        mod = load("check_resmlp_smoke", ROOT / "eval/research/18.2/check_resmlp_smoke.py")
        lines = "".join(f"aux_loss {0.5 - 0.04 * i:.4f} vf_loss_priv {1.0 - 0.08 * i:.4f} actor_ent 3.1\n" for i in range(9))
        problems, sps = mod.check(lines + "SPS 412k\n")
        self.assertEqual(problems, [])
        self.assertEqual(sps, ("412", "k"))
        flat = "".join("aux_loss 0.5 vf_loss_priv 1.0 actor_ent 3.1\n" for _ in range(9))
        self.assertTrue(mod.check(flat)[0])
        self.assertTrue(mod.check(lines.replace("0.5000", "nan"))[0])
        self.assertTrue(mod.check("aux_loss 0.5 vf_loss_priv 1.0 actor_ent 3.1\n")[0])

    def test_the_export_checker_accepts_a_good_file_and_refuses_a_bad_one(self):
        mod = load("check_resmlp_export", ROOT / "eval/research/18.2/check_resmlp_export.py")
        flat, _ = cpu.make_weights(752, 8, 2, seed=2)
        off = (cpu.align8(cpu.align8(cpu.align8(cpu.align8(8 * 752) + 64) + 8) + 8)) + 46 * 8
        for i in range(off, off + 8):
            flat[i] = 0.0
        side = cpu.sidecar(hidden=8, layers=2, value_row="zero", priv_critic=1, aux_pred_coef=0.1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "0000000000000010.bin"
            path.write_bytes(flat.tobytes())
            path.with_suffix(".json").write_text(json.dumps(side))
            self.assertTrue(any(".train.bin" in p for p in mod.check(path)))   # no training-only block beside it
            (Path(tmp) / "0000000000000010.train.bin").write_bytes(b"\0" * 16)
            self.assertEqual(mod.check(path, game=False), [])
            flat[off] = 1.0   # a value row that is not zero
            path.write_bytes(flat.tobytes())
            self.assertTrue(any("row 46" in p for p in mod.check(path, game=False)))

    def test_the_export_checker_plays_one_cc_game_with_a_resmlp_checkpoint(self):
        """The real env_eval, the real CPU forward, a fabricated checkpoint: exit 0 and a game row with frames."""
        mod = load("check_resmlp_export_game", ROOT / "eval/research/18.2/check_resmlp_export.py")
        flat, _ = cpu.make_weights(752, 8, 2, seed=3)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "0000000000000010.bin"
            path.write_bytes(flat.tobytes())
            path.with_suffix(".json").write_text(json.dumps(cpu.sidecar(hidden=8, layers=2)))
            self.assertEqual(mod.play_one_game(path), [])
            # a checkpoint env_eval cannot load is a failure, not a pass
            path.with_suffix(".json").write_text(json.dumps(cpu.sidecar(hidden=8, layers=2, act_sizes=[42])))
            self.assertTrue(mod.play_one_game(path))


if __name__ == "__main__":
    unittest.main()
