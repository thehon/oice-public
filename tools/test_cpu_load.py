"""16.8. tools/cpu_load.py: core lists, SMT siblings from a fake sysfs, and a short real burn."""
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from tools import cpu_load

ROOT = Path(__file__).resolve().parent.parent


class CpuLoad(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(cpu_load.parse_cpus("0,2-4, 9"), [0, 2, 3, 4, 9])

    def test_siblings_from_fake_sysfs(self):
        with tempfile.TemporaryDirectory() as d:
            for cpu, group in ((0, "0,8"), (1, "1,9"), (8, "0,8"), (9, "1,9")):
                folder = Path(d) / f"cpu{cpu}" / "topology"
                folder.mkdir(parents=True)
                (folder / "thread_siblings_list").write_text(group + "\n")
            self.assertEqual(cpu_load.siblings_of([0, 1], d), [8, 9])
            self.assertEqual(cpu_load.siblings_of([0, 8], d), [])  # both threads of one core: no outside sibling
            with self.assertRaises(SystemExit):
                cpu_load.siblings_of([5], d)

    def test_dry_and_burn(self):
        cpu = sorted(os.sched_getaffinity(0))[0]
        out = subprocess.run([sys.executable, str(ROOT / "tools/cpu_load.py"), "--cpus", str(cpu), "--seconds", "1",
                              "--dry"], capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(out.returncode, 0)
        self.assertIn(f"cores {cpu}", out.stdout)
        started = time.monotonic()
        out = subprocess.run([sys.executable, str(ROOT / "tools/cpu_load.py"), "--cpus", str(cpu), "--seconds", "1"],
                             capture_output=True, text=True, cwd=ROOT)
        self.assertEqual(out.returncode, 0)
        self.assertGreaterEqual(time.monotonic() - started, 0.9)


if __name__ == "__main__":
    unittest.main()
