"""16.8. placement.py on a synthetic topology: 3 L3 domains of 8 SMT-2 cores."""
import importlib.util
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("placement168", ROOT / "eval/research/16.8/placement.py")
placement = importlib.util.module_from_spec(spec)
spec.loader.exec_module(placement)


def lscpu(domains=3, per=8):
    lines = ["# CPU,Core,Cache"]
    n = domains * per
    for core in range(n):
        l3 = core // per
        for t in range(2):
            lines.append(f"{core + t * n},{core},{core}:{core}:{core}:{l3}")
    return "\n".join(lines)


class Placement(unittest.TestCase):
    def test_parse(self):
        cores = placement.physical_cores(lscpu())
        self.assertEqual(len(cores), 24)
        self.assertEqual(cores[0], ("0", [0, 24]))
        self.assertEqual(cores[9][0], "1")

    def test_same_and_split(self):
        cores = placement.physical_cores(lscpu())
        got = placement.allocate(cores, [("a", "same", 4), ("b", "split", 4)])
        ours_a, jvm_a, _ = got["a"]
        self.assertEqual(sorted(ours_a + jvm_a), sorted(c for i in range(8) for c in cores[i][1]))  # domain 0
        ours_b, jvm_b, _ = got["b"]
        dom = {c: cores[i][0] for i in range(24) for c in cores[i][1]}
        self.assertEqual(len({dom[c] for c in ours_b}), 1)
        self.assertEqual(len({dom[c] for c in jvm_b}), 1)
        self.assertNotEqual(dom[ours_b[0]], dom[jvm_b[0]])
        used = ours_a + jvm_a + ours_b + jvm_b
        self.assertEqual(len(used), len(set(used)))  # nothing is shared between cells

    def test_unplaceable_is_an_error(self):
        cores = placement.physical_cores(lscpu(domains=1, per=8))
        with self.assertRaises(SystemExit):
            placement.allocate(cores, [("s", "split", 4)])  # one domain cannot split
        with self.assertRaises(SystemExit):
            placement.allocate(cores, [("a", "same", 4), ("b", "same", 4)])  # 16 cores wanted, 8 there

    def test_smt_split_leaves_siblings_for_the_load(self):
        cores = placement.physical_cores(lscpu())
        ours, jvm, rest = placement.allocate(cores, [("a", "plain", 4)], smt_split=True)["a"]
        self.assertEqual(ours, [0, 1, 2, 3])
        self.assertEqual(sorted(rest), [24, 25, 26, 27, 28, 29, 30, 31])


if __name__ == "__main__":
    unittest.main()
