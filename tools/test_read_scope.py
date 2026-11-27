"""17.4b1. env.read_scope round|match for the v8 opponent-reading block: the C self-tests through env_eval, the plumbing in
eval_cell, run.sh and the bridge CLI, and the config key. The byte-identity of the default (match) against the build before this
change is a trace comparison run once on the VM (ARCHITECTURE_IMPLEMENTATION.md, 17.4b1 status); it needs two builds and is not repeated here."""
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))
import eval_cell  # noqa: E402


class ReadScope(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import eval as eval_tools
        cls.binary = eval_tools.build_env_eval()

    def run_self_test(self, flag):
        env = dict(os.environ, LD_LIBRARY_PATH=str(ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib"))
        out = subprocess.run([str(self.binary), flag], cwd=ROOT, capture_output=True, text=True, env=env, timeout=600)
        self.assertEqual(out.returncode, 0, out.stdout + out.stderr)
        return out.stdout

    def test_both_scopes_against_a_model_tracker_and_non_vacuous(self):
        out = self.run_self_test("--read-scope-self-test")
        self.assertIn("read-scope self-test ok", out)
        self.assertRegex(out, r"carried counts across [1-9]")

    def test_shadow_bridge_tracker_and_env_rows_agree_over_three_rounds(self):
        out = self.run_self_test("--search-parity-v8-round-scope-self-test")
        self.assertRegex(out, r"read scope round: [2-9] round boundaries, shadow, bridge tracker and env rows identical")

    def test_the_game_scope_parity_test_is_unchanged(self):
        self.assertIn("v8 rows: 160 checked", self.run_self_test("--search-parity-v8-self-test"))

    def test_a_bad_scope_is_refused(self):
        env = dict(os.environ, LD_LIBRARY_PATH=str(ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib"))
        out = subprocess.run([str(self.binary), "--read-scope", "sometimes", "--episodes", "1"], cwd=ROOT,
                             capture_output=True, text=True, env=env)
        self.assertEqual(out.returncode, 2)
        self.assertIn("--read-scope must be round or match", out.stderr)


class Plumbing(unittest.TestCase):
    def test_eval_cell_adds_the_flag_only_for_round(self):
        args = (Path("env_eval"), Path("a.bin"), Path("b.bin"), 2, 1, 0, None, None, None, None)
        self.assertNotIn("--read-scope", eval_cell.command(*args))
        self.assertNotIn("--read-scope", eval_cell.command(*args, read_scope="match"))
        got = eval_cell.command(*args, read_scope="round")
        self.assertEqual(got[got.index("--read-scope") + 1], "round")

    def test_the_config_key_exists_and_defaults_to_match(self):
        self.assertRegex((ROOT / "env/config/fice.ini").read_text(), r"(?m)^read_scope = match$")

    def run_dry(self, **extra):
        env = dict(os.environ, DRY="1", STAGE="1", **extra)
        env.pop("EVAL_OUT", None)
        return subprocess.run(["bash", str(ROOT / "eval/research/16.10/run.sh")], cwd=ROOT, capture_output=True, text=True,
                              env=env)

    def test_run_sh_passes_the_scope_and_keeps_the_default_unchanged(self):
        base = self.run_dry()
        self.assertEqual(base.returncode, 0, base.stderr)
        self.assertNotIn("--read-scope", base.stdout)
        rnd = self.run_dry(READ_SCOPE="round")
        self.assertEqual(rnd.returncode, 0, rnd.stderr)
        # DRY cuts each cell to 250 columns, so the flag is read from the script and the output directory from the dry run
        self.assertIn("-readscope-round", rnd.stdout)
        self.assertNotIn("-readscope", base.stdout)
        self.assertIn('${READ_SCOPE:+ --read-scope $READ_SCOPE}', (ROOT / "eval/research/16.10/run.sh").read_text())
        bad = self.run_dry(READ_SCOPE="sometimes")
        self.assertNotEqual(bad.returncode, 0)

    def test_the_bridge_cli_and_agent_know_the_scope(self):
        text = (ROOT / "tools/eval_bridge.py").read_text()
        self.assertIn('"--read-scope", choices=("match", "round")', text)
        agent = (ROOT / "bridge/agent.py").read_text()
        self.assertRegex(agent, r'if self\._read_scope == "round" and self\._obs_spec == 8:\n\s+self\._read = self\.engine\.read_new\(\)')
        self.assertIn("search_set_read_scope", agent)


if __name__ == "__main__":
    unittest.main()
