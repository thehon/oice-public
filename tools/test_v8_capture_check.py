import unittest

from tools import v8_capture_check as c


def row(block, pad=264):
    return {"obs": [0.0] * pad + block}


class V8CaptureCheckTest(unittest.TestCase):
    def test_a_filled_block_passes_and_a_bad_one_is_refused(self):
        live = [0.125, 0.0, 1.0, 0.0, 0.0] + [0.0] * 10 + [1.0]
        rest = [0.125, 0.0, 1.0, 0.0, 0.0] + [0.0] * 10 + [0.0]
        self.assertEqual(c.check([row(live), row(rest)])["rows_in_flight"], 1)
        with self.assertRaises(SystemExit):
            c.check([row([0.125, 0.5, 0.0, 0.0, 0.0] + [0.0] * 10 + [1.0])])        # shares do not sum to 1
        with self.assertRaises(SystemExit):
            c.check([row([0.0, 0.2, 0.0, 0.0, 0.0] + [0.0] * 10 + [0.0])])           # shares with no starts
        with self.assertRaises(SystemExit):
            c.check([row([0.0] * 16)])                                               # never exercised
        with self.assertRaises(SystemExit):
            c.check([{"obs": [0.0] * 100}])                                          # too short

    def test_off_demands_zeros(self):
        self.assertEqual(c.check([row([0.0] * 16)], off=True)["off"], True)
        with self.assertRaises(SystemExit):
            c.check([row([0.0] * 15 + [1.0])], off=True)


if __name__ == "__main__":
    unittest.main()
