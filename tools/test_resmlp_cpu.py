"""18.2c2. The CPU FicePolicy for arch "resmlp" (FICE_ABI_RESMLP, eval/research/18.2/DESIGN_RESMLP.md) against a pure-Python
float64 reference of section 2, on seeded random weights at the v2 default size (obs 752, H 512, 4 blocks): logits within 1e-5,
the same argmax, probabilities within 1e-6, over 100 random rows and masks. Also the sidecar refusals through the C loader, the
size pins, and the single-row latency, printed as measured."""
import array
import json
import math
import operator
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OBS, H, L, A = 752, 512, 4, 46


def align8(n):
    return (n + 7) & ~7


def weight_count(obs, hidden, layers):
    n = 0
    for size in (hidden * obs, hidden * hidden, hidden, hidden, 47 * hidden):
        n = align8(n + size)
    for _ in range(layers):
        for size in (hidden, hidden, hidden * hidden, hidden * hidden):
            n = align8(n + size)
    return align8(align8(n + hidden) + hidden)


def make_weights(obs, hidden, layers, seed):
    """Tensors in the file's order, as float32-rounded lists, flat (rows of matrices concatenated)."""
    rng = random.Random(seed)

    def mat(rows, cols, gain=1.0):
        a = gain * math.sqrt(3.0 / cols)
        return [rng.uniform(-a, a) for _ in range(rows * cols)]

    def gamma():
        return [1.0 + 0.2 * rng.uniform(-1, 1) for _ in range(hidden)]

    def beta():
        return [0.1 * rng.uniform(-1, 1) for _ in range(hidden)]

    t = {"stem_fc1": mat(hidden, obs), "stem_fc2": mat(hidden, hidden), "stem_ln_w": gamma(), "stem_ln_b": beta(),
         "dec": mat(47, hidden), "blocks": [], "out_ln_w": gamma(), "out_ln_b": beta()}
    for _ in range(layers):
        t["blocks"].append({"ln_w": gamma(), "ln_b": beta(), "fc1": mat(hidden, hidden), "fc2": mat(hidden, hidden, 0.5)})
    order = [t["stem_fc1"], t["stem_fc2"], t["stem_ln_w"], t["stem_ln_b"], t["dec"]]
    for b in t["blocks"]:
        order += [b["ln_w"], b["ln_b"], b["fc1"], b["fc2"]]
    order += [t["out_ln_w"], t["out_ln_b"]]
    flat = array.array("f")
    for tensor in order:
        flat.extend(tensor)
        flat.extend([0.0] * (align8(len(flat)) - len(flat)))
    assert len(flat) == weight_count(obs, hidden, layers)
    # The reference reads the float32-rounded values, as the C side does.
    rounded = {}
    cursor = 0

    def take(n):
        nonlocal cursor
        out = list(flat[cursor:cursor + n])
        cursor = align8(cursor + n)
        return out

    rounded["stem_fc1"] = take(hidden * obs)
    rounded["stem_fc2"] = take(hidden * hidden)
    rounded["stem_ln_w"] = take(hidden)
    rounded["stem_ln_b"] = take(hidden)
    rounded["dec"] = take(47 * hidden)
    rounded["blocks"] = []
    for _ in range(layers):
        rounded["blocks"].append({"ln_w": take(hidden), "ln_b": take(hidden), "fc1": take(hidden * hidden),
                                  "fc2": take(hidden * hidden)})
    rounded["out_ln_w"] = take(hidden)
    rounded["out_ln_b"] = take(hidden)
    return flat, rounded


def matvec(flat, rows, cols, x):
    mul = operator.mul
    return [sum(map(mul, flat[r * cols:(r + 1) * cols], x)) for r in range(rows)]


def gelu(v):
    return 0.5 * v * (1.0 + math.erf(v * 0.7071067811865476))


def layer_norm(x, g, b):
    n = len(x)
    mean = sum(x) / n
    var = sum((v - mean) ** 2 for v in x) / n
    inv = 1.0 / math.sqrt(var + 1e-5)
    return [(v - mean) * inv * gi + bi for v, gi, bi in zip(x, g, b)]


def reference_forward(w, obs, hidden, obs_size):
    x = [gelu(v) for v in matvec(w["stem_fc1"], hidden, obs_size, obs)]
    x = layer_norm(matvec(w["stem_fc2"], hidden, hidden, x), w["stem_ln_w"], w["stem_ln_b"])
    for blk in w["blocks"]:
        t = layer_norm(x, blk["ln_w"], blk["ln_b"])
        t = [gelu(v) for v in matvec(blk["fc1"], hidden, hidden, t)]
        t = matvec(blk["fc2"], hidden, hidden, t)
        x = [a + b for a, b in zip(x, t)]
    h = layer_norm(x, w["out_ln_w"], w["out_ln_b"])
    return matvec(w["dec"], 47, hidden, h)   # 46 logits, then the value row


def reference_probs(logits, mask):
    """Masked softmax. The four hold actions are always cleared: a net without holds cannot pick them."""
    legal = [bool(m) and i < 42 for i, m in enumerate(mask)]
    best = max(l for l, ok in zip(logits[:46], legal) if ok)
    e = [math.exp(l - best) if ok else 0.0 for l, ok in zip(logits[:46], legal)]
    total = sum(e)
    return [v / total for v in e]


def sidecar(obs=OBS, hidden=H, layers=L, **over):
    side = {"abi": 6, "arch": "resmlp", "obs_size": obs, "obs_spec": 9, "hidden_size": hidden, "num_layers": layers,
            "act_sizes": [46], "hold_actions": False, "cadence_mode": "cc", "use_live_control": True, "sampling": "argmax",
            "value_row": "fused", "priv_critic": 0, "priv_critic_legal_only": 0, "aux_pred_coef": 0.0}
    side.update(over)
    return {k: v for k, v in side.items() if v is not None}


class Resmlp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["make", "-C", str(ROOT / "engine"), "build/test_resmlp"], check=True, capture_output=True)
        cls.exe = ROOT / "engine/build/test_resmlp"
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def write(self, name, flat, side):
        path = self.dir / f"{name}.bin"
        path.write_bytes(flat.tobytes())
        path.with_suffix(".json").write_text(json.dumps(side))
        return path

    def load(self, path):
        res = subprocess.run([str(self.exe), "--load", str(path)], capture_output=True, text=True)
        return res.returncode, res.stdout.strip()

    def test_the_c_self_tests_pass(self):
        res = subprocess.run([str(self.exe)], capture_output=True, text=True, cwd=ROOT / "engine")
        self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
        self.assertIn("test_resmlp OK", res.stdout)

    def test_the_two_pinned_sizes(self):
        self.assertEqual(weight_count(752, 512, 4), 2774528)
        self.assertEqual(weight_count(264, 256, 1), 277760)

    def test_the_default_size_matches_the_float64_reference_on_100_rows(self):
        flat, w = make_weights(OBS, H, L, seed=18)
        path = self.write("big", flat, sidecar())
        rng = random.Random(2)
        rows, masks = [], []
        for _ in range(100):
            rows.append([float(f"{rng.uniform(-0.5, 1.5):.6g}") for _ in range(OBS)])
            mask = [1 if rng.random() < 0.7 else 0 for _ in range(46)]
            mask[rng.randrange(42)] = 1   # never an empty legal set
            masks.append(mask)
        text = "100\n" + "".join(" ".join(repr(v) for v in r) + "\n" + " ".join(map(str, m)) + "\n"
                                 for r, m in zip(rows, masks))
        res = subprocess.run([str(self.exe), "--eval", str(path)], input=text, capture_output=True, text=True, check=True)
        lines = res.stdout.strip().split("\n")
        self.assertEqual(len(lines), 100)
        worst_logit = worst_prob = worst_value = 0.0
        for line, row, mask in zip(lines, rows, masks):
            vals = line.split()
            act = int(vals[0])
            c_logits = [float(v) for v in vals[1:47]]
            c_value = float(vals[47])
            c_probs = [float(v) for v in vals[48:94]]
            row32 = list(array.array("f", row))
            ref = reference_forward(w, row32, H, OBS)
            probs = reference_probs(ref, mask)
            legal = [bool(m) and i < 42 for i, m in enumerate(mask)]
            ref_act = max((i for i in range(46) if legal[i]), key=lambda i: ref[i])
            self.assertEqual(act, ref_act)
            worst_logit = max(worst_logit, max(abs(a - b) for a, b in zip(c_logits, ref[:46])))
            worst_value = max(worst_value, abs(c_value - ref[46]))
            worst_prob = max(worst_prob, max(abs(a - b) for a, b in zip(c_probs, probs)))
        print(f"\nresmlp 752/512/4 vs float64: max |logit| diff {worst_logit:.2e}, value {worst_value:.2e}, prob {worst_prob:.2e}")
        self.assertLess(worst_logit, 1e-5)
        self.assertLess(worst_value, 1e-5)
        self.assertLess(worst_prob, 1e-6)

    def test_sidecar_and_file_refusals(self):
        flat, _ = make_weights(OBS, 8, 2, seed=3)
        good = sidecar(hidden=8, layers=2)
        self.assertEqual(self.load(self.write("ok", flat, good)), (0, "ok"))
        cases = {
            "wrong_abi": (flat, sidecar(hidden=8, layers=2, abi=5), "abi"),
            "abi_six_without_arch": (flat, sidecar(hidden=8, layers=2, arch=None), "abi"),
            "encoder_present": (flat, sidecar(hidden=8, layers=2, encoder="mlp"), "encoder"),
            "act_42": (flat, sidecar(hidden=8, layers=2, act_sizes=[42]), "act_sizes"),
            "hold_true": (flat, sidecar(hidden=8, layers=2, hold_actions=True), "hold_actions"),
            "wrong_obs_spec": (flat, sidecar(hidden=8, layers=2, obs_spec=8), "obs_spec"),
            "wrong_obs_size": (flat, sidecar(hidden=8, layers=2, obs_size=751), "obs_size"),
            "hidden_not_multiple_of_8": (flat, sidecar(hidden=12, layers=2), "hidden_size"),
            "bad_value_row": (flat, sidecar(hidden=8, layers=2, value_row="learned"), "value_row"),
            "missing_value_row": (flat, sidecar(hidden=8, layers=2, value_row=None), "value_row"),
            "truncated": (flat[:-8], good, "floats"),
            "one_float_short": (flat[:-1], good, "floats"),
            "one_float_long": (array.array("f", list(flat) + [0.0]), good, "floats"),
        }
        for name, (data, side, needle) in cases.items():
            with self.subTest(name):
                code, msg = self.load(self.write(name, array.array("f", data), side))
                self.assertEqual(code, 1, msg)
                self.assertIn(needle, msg)

    def test_latency_is_reported(self):
        flat, _ = make_weights(OBS, H, L, seed=18)
        path = self.write("bench", flat, sidecar())
        res = subprocess.run([str(self.exe), "--bench", str(path)], capture_output=True, text=True, check=True)
        print("\n" + res.stdout.strip())
        self.assertIn("mean", res.stdout)


if __name__ == "__main__":
    unittest.main()
