import array
import json
import tempfile
import unittest
from pathlib import Path

from tools import check_zero_block as czb
from tools import pad_obs
from tools.test_pad_actions import write_checkpoint


class ZeroBlockTest(unittest.TestCase):
    def test_a_padded_checkpoint_is_zero_and_a_trained_one_is_not(self):
        for mlp in (False, True):
            with tempfile.TemporaryDirectory() as tmp:
                src_bin, src_json, _ = write_checkpoint(tmp, mlp=mlp)
                out_bin, out_json = Path(tmp) / "v8.bin", Path(tmp) / "v8.json"
                pad_obs.pad(str(src_bin), str(src_json), str(out_bin), str(out_json), 8)
                self.assertEqual(czb.block_columns_max(out_bin), 0.0)
                self.assertEqual(czb.main([str(out_bin)]), 0)
                weights = array.array("f")
                weights.frombytes(out_bin.read_bytes())
                weights[3 * 280 + 270] = 1e-9           # one block weight moved in one hidden unit
                out_bin.write_bytes(weights.tobytes())
                self.assertGreater(czb.block_columns_max(out_bin), 0.0)
                self.assertEqual(czb.main([str(out_bin)]), 1)

    def test_a_non_v8_checkpoint_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            src_bin, src_json, _ = write_checkpoint(tmp)
            with self.assertRaises(SystemExit):
                czb.block_columns_max(src_bin, src_json)


if __name__ == "__main__":
    unittest.main()
