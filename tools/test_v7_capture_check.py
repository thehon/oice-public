"""16.1c. The v7 capture checker accepts a well-formed block and refuses a broken one."""
import copy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v7_capture_check as cc  # noqa: E402


def row(lever=None, hold_slot=None, reset=False, mask_holds=(1, 1, 1, 1)):
    block = [0.0] * 56
    lever = lever or [4, 4, 4, 4]
    for k, j in enumerate(lever):
        block[k * 9 + j] = 1.0
        block[36 + k] = 0.0 if j == 4 else 0.25
    if hold_slot is not None:
        block[40 + hold_slot] = 1.0
    block[52:56] = [1.0, 1.0, 1.0, 1.0]
    mask = [1] * 42 + list(mask_holds)
    return {"reset": 1 if reset else 0, "action": 0, "obs": [0.0] * 516 + block + [0.0] * 212, "mask": mask}


class CaptureTest(unittest.TestCase):
    def good(self):
        return [row(reset=True), row(lever=[1, 4, 4, 4]), row(lever=[1, 7, 4, 4], hold_slot=2)]

    def test_accepts_a_good_capture(self):
        out = cc.check(self.good(), holds=True)
        self.assertEqual((out["rows"], out["resets"], out["rows_with_hold_history"]), (3, 1, 1))

    def test_refuses_each_break(self):
        def broken(edit):
            rows = copy.deepcopy(self.good())
            edit(rows)
            with self.assertRaises(SystemExit):
                cc.check(rows, holds=True)
        broken(lambda r: r[1]["obs"].__setitem__(516 + 3, 1.0))             # two ones in a lever group
        broken(lambda r: r[1]["obs"].__setitem__(516 + 52, 0.0))            # hold back illegal
        broken(lambda r: r[2]["mask"].__setitem__(43, 0))                   # legality differs from the mask
        broken(lambda r: r[0]["obs"].__setitem__(516 + 41, 1.0))            # history on a reset row
        broken(lambda r: r[1]["obs"].__setitem__(516 + 36, 2.0))            # age out of range
        broken(lambda r: r.__setitem__(slice(None), [row(reset=True)]))     # no lever ever used
        broken(lambda r: r.__setitem__(slice(None), [row(reset=True), row(lever=[1, 4, 4, 4])]))   # hold net, no hold
        broken(lambda r: r[1].__setitem__("obs", r[1]["obs"][:500]))        # too short


if __name__ == "__main__":
    unittest.main()
