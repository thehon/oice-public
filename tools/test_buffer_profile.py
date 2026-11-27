"""14P.0b. Compile the trainer's reduction and check it."""
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class BufferProfileTest(unittest.TestCase):
    def test_harness_matches_the_shared_reduction(self):
        binary = ROOT / "engine" / "build" / "buffer_profile_harness"
        binary.parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call([
            "cc", "-std=c11", "-D_POSIX_C_SOURCE=200809L", "-O2", "-Wall", "-Wextra",
            "-Werror", "-Wshadow", "-Wconversion",
            "-I", str(ROOT / "engine"),
            str(ROOT / "engine" / "tests" / "buffer_profile_harness.c"),
            "-o", str(binary),
        ])
        text = subprocess.check_output([str(binary)], text=True).strip()
        tokens = text.split()
        got = {tokens[i]: float(tokens[i + 1]) for i in range(0, len(tokens), 2)}
        self.assertEqual(got["max"], 100.0)
        self.assertLess(got["mean"], 30.0)
        self.assertEqual(got["one_max"], 100.0)
        self.assertGreater(got["off_ns"], 0.0)
        self.assertGreater(got["on_ns"], 0.0)
        print(f"buffer_profile extra_ns={got['extra_ns']:.3f} off_ns={got['off_ns']:.3f} on_ns={got['on_ns']:.3f}")


if __name__ == "__main__":
    unittest.main()
