"""18.3b. The BC clone pipeline: the materializer on recorded games, the exporter against the float64 reference and the C loader,
the trainer (torch; skipped where torch is not installed, e.g. the repo .venv), the closed-loop validator's rules, refusals.

Run the torch cases with an interpreter that has PyTorch: `~/tv/bin/python -m unittest tools.test_bc_clone`.
"""
import array
import gzip
import importlib.util
import json
import math
import os
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import bc_export  # noqa: E402
import test_resmlp_cpu as ref  # noqa: E402
import train_bc_clone as bc  # noqa: E402

HAVE_TORCH = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("numpy") is not None
S41C = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
RAYLIB = ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib"


def load_validator():
    spec = importlib.util.spec_from_file_location("validate_clones", ROOT / "eval/research/18.3/validate_clones.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fixture_game(seed=1, rounds=2, frames=240, bot="Thunder2021", game=0):
    """A self-consistent recorded game: a random macro sequence for seat 1 (the target), expanded to keys; seat 0 holds nothing. Frame 0
    of every round is the opening frame (no label of its own, NEUTRAL)."""
    rng = random.Random(seed)
    names = [n for n in bc_export.ISSUABLE if n != "NEUTRAL"]
    keys0, keys1, ids, dec, lengths = [], [], [], [], []
    for _ in range(rounds):
        k1, i1, d1 = [0], [0], [1]
        while len(k1) < frames:
            idx = bc_export.ISSUABLE.index(rng.choice(names))
            macro = bc_export.macro_keys(bc_export.ISSUABLE[idx], True)
            for j, key in enumerate(macro):
                if len(k1) >= frames:
                    break
                k1.append(key)
                i1.append(idx)
                d1.append(1 if j == 0 else 0)
        keys0 += [0] * frames
        keys1 += k1
        ids += i1
        dec += d1
        lengths.append(frames)
    return {"bot": bot, "game": game, "seed": seed, "chars": ["ZEN", "ZEN"], "target_seat": 1, "round_lengths": lengths,
            "keys_p1": keys0, "keys_p2": keys1, "cc_action_id": ids, "is_decision": dec}


def write_dataset(root, bot, recs_by_split):
    for split, recs in recs_by_split.items():
        folder = Path(root) / bot / split
        folder.mkdir(parents=True)
        with gzip.open(folder / "shard-0000.jsonl.gz", "wt") as fh:
            for rec in recs:
                fh.write(json.dumps(rec) + "\n")


class Refusals(unittest.TestCase):
    def test_blackmamba_is_refused_everywhere(self):
        with tempfile.TemporaryDirectory() as tmp:
            for call in (lambda: bc.train("BlackMamba", tmp, tmp), lambda: bc.train("Thunder2021", Path(tmp) / "blackmamba", tmp),
                         lambda: bc.train("Thunder2021", tmp, Path(tmp) / "BlackMamba-out"),
                         lambda: list(bc.games(tmp, "blackmamba", "train")),
                         lambda: bc.write_clone(Path(tmp) / "bc-BlackMamba", {}, 8, 1, "BlackMamba")):
                with self.assertRaises(SystemExit) as ctx:
                    call()
                self.assertEqual(ctx.exception.code, 2)
            data = Path(tmp) / "d"
            write_dataset(data, "Thunder2021", {"train": [dict(fixture_game(), bot="BlackMamba")]})
            with self.assertRaises(SystemExit) as ctx:
                list(bc.games(data, "Thunder2021", "train"))
            self.assertEqual(ctx.exception.code, 2)
            res = subprocess.run([sys.executable, str(ROOT / "tools/train_bc_clone.py"), "--bot", "BlackMamba", "--dataset", tmp,
                                  "--out", tmp], capture_output=True, text=True)
            self.assertEqual(res.returncode, 2)
            self.assertIn("BlackMamba", res.stderr)

    def test_a_bot_that_is_not_cloned_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit):
                bc.train("MctsAi23i", tmp, tmp)

    def test_the_validator_refuses_a_clone_path_naming_blackmamba(self):
        val = load_validator()
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "bc-BlackMamba-h8l1-s0.bin").write_bytes(b"")
            with self.assertRaises(SystemExit) as ctx:
                val.main(["--clones", tmp, "--dataset", tmp, "--captures", tmp, "--s41c", str(S41C)])
            self.assertEqual(ctx.exception.code, 2)


class Materializer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = bc.build_materializer()

    def test_rows_are_the_decision_frames_with_masks_and_no_mismatches(self):
        rec = fixture_game(seed=3)
        out = bc.materialize_game(rec, self.binary)
        self.assertEqual(out["mismatches"], 0)
        self.assertGreater(out["rows"], 40)
        n = out["rows"]
        self.assertEqual(len(out["obs"]), n * bc.OBS * 4)
        self.assertEqual(len(out["masks"]), n * bc.MASK_BYTES)
        self.assertTrue(all(0 <= label < 42 for label in out["labels"]))
        # No row on the opening frame of a round; rounds are 0 and 1.
        self.assertTrue(all(f >= 1 for f in out["frames"]))
        self.assertEqual(set(out["rounds"]), {0, 1})
        # A row at a decision frame; its frame's recorded flag is 1.
        flat = {(r, f): d for r, f, d in zip(
            [r for r, n_ in enumerate(rec["round_lengths"]) for _ in range(n_)],
            [f for n_ in rec["round_lengths"] for f in range(n_)], rec["is_decision"])}
        self.assertTrue(all(flat[(r, f)] == 1 for r, f in zip(out["rounds"], out["frames"])))
        # The mask is a 0/1 vector of the 46 actions, the holds off, and the first frames leave NEUTRAL legal.
        masks = [out["masks"][i * 48:(i + 1) * 48] for i in range(n)]
        self.assertTrue(all(set(m) <= {0, 1} for m in masks))
        self.assertTrue(all(m[42:] == bytes(6) for m in masks))
        obs = struct.unpack(f"<{bc.OBS}f", out["obs"][:bc.OBS * 4])
        self.assertTrue(all(math.isfinite(v) for v in obs))

    def test_a_decision_flag_the_queue_disagrees_with_is_counted(self):
        rec = fixture_game(seed=4)
        rec["is_decision"][5] = 1 - rec["is_decision"][5]
        self.assertGreater(bc.materialize_game(rec, self.binary)["mismatches"], 0)

    def test_an_unmapped_decision_gives_no_row(self):
        rec = fixture_game(seed=5)
        base = bc.materialize_game(rec, self.binary)
        i = next(k for k in range(10, 200) if rec["is_decision"][k] and rec["is_decision"][k + 1])
        rec["cc_action_id"][i] = -1
        out = bc.materialize_game(rec, self.binary)
        self.assertEqual(out["rows"], base["rows"] - 1)

    def test_a_round_that_ends_early_still_replays(self):
        rec = fixture_game(seed=6, rounds=2, frames=120)
        out = bc.materialize_game(rec, self.binary, round_frames=3600)   # the engine round is longer than the record
        self.assertGreater(out["rows"], 0)

    def test_live_control_fills_only_the_live_entry(self):
        # 18.3b.1. --live-control 1 changes one v9 entry, the live control flag, and it is 1 on some rows and 0 on others.
        rec = fixture_game(seed=3)
        off = bc.materialize_game(rec, self.binary)
        on = bc.materialize_game(rec, self.binary, live_control=1)
        self.assertEqual((on["rows"], on["mismatches"], on["labels"], on["masks"]),
                         (off["rows"], off["mismatches"], off["labels"], off["masks"]))
        n = on["rows"]
        a = struct.unpack(f"<{n * bc.OBS}f", off["obs"])
        b = struct.unpack(f"<{n * bc.OBS}f", on["obs"])
        cols = {i % bc.OBS for i in range(n * bc.OBS) if a[i] != b[i]}
        self.assertEqual(len(cols), 1, cols)
        col = cols.pop()
        live = [b[r * bc.OBS + col] for r in range(n)]
        self.assertTrue(set(live) == {0.0, 1.0}, set(live))
        self.assertTrue(all(a[r * bc.OBS + col] == 0.0 for r in range(n)))

    def test_the_input_text_covers_every_frame(self):
        rec = fixture_game(seed=7)
        text = bc.game_input(rec).splitlines()
        self.assertEqual(len(text), sum(rec["round_lengths"]))
        self.assertEqual(text[0].split()[:2], ["0", "0"])
        self.assertEqual(text[240].split()[:2], ["1", "0"])
        bad = dict(rec, round_lengths=[10])
        with self.assertRaises(SystemExit):
            bc.game_input(bad)


class Exporter(unittest.TestCase):
    def test_the_file_layout_is_the_reference_layout_with_a_zero_value_row(self):
        flat, w = ref.make_weights(bc.OBS, 16, 2, seed=5)
        tensors = {"stem_fc1": w["stem_fc1"], "stem_fc2": w["stem_fc2"], "stem_ln_w": w["stem_ln_w"],
                   "stem_ln_b": w["stem_ln_b"], "dec": w["dec"], "out_ln_w": w["out_ln_w"], "out_ln_b": w["out_ln_b"]}
        for layer, blk in enumerate(w["blocks"]):
            for key in ("ln_w", "ln_b", "fc1", "fc2"):
                tensors[f"blk{layer}_{key}"] = blk[key]
        with tempfile.TemporaryDirectory() as tmp:
            bin_path, json_path = bc.write_clone(Path(tmp) / "bc-Thunder2021-h16l2-s0", tensors, 16, 2, "Thunder2021")
            blob = bin_path.read_bytes()
            side = json.loads(json_path.read_text())
        self.assertEqual(len(blob) // 4, ref.weight_count(bc.OBS, 16, 2))
        self.assertEqual(bc.weight_count(752, 512, 4), 2774528)
        self.assertEqual(bc.weight_count(752, 256, 3), ref.weight_count(752, 256, 3))
        got = array.array("f")
        got.frombytes(blob)
        want = array.array("f", flat)
        # The reference's decoder row 46 is nonzero; the clone's is zero. Everything else is byte for byte the reference.
        dec_at = ref.align8(ref.align8(ref.align8(ref.align8(16 * 752) + 16 * 16) + 16) + 16)
        for i in range(len(want)):
            if dec_at + 46 * 16 <= i < dec_at + 47 * 16:
                self.assertEqual(got[i], 0.0)
            else:
                self.assertEqual(got[i], want[i], i)
        self.assertEqual((side["abi"], side["arch"], side["obs_spec"], side["obs_size"], side["act_sizes"]),
                         (6, "resmlp", 9, 752, [46]))
        self.assertEqual((side["cadence_mode"], side["use_live_control"], side["value_row"], side["hidden_size"],
                          side["num_layers"], side["hold_actions"]), ("cc", False, "zero", 16, 2, False))
        self.assertNotIn("encoder", side)
        self.assertTrue(bc.clone_sidecar("Thunder2021", 16, 2, "x", live_control=True)["use_live_control"])

    def test_a_wrong_sized_tensor_is_refused(self):
        with self.assertRaises(ValueError):
            bc.assemble_resmlp({"stem_fc1": [0.0] * 3}, 752, 16, 1)

    def test_the_c_loader_accepts_the_clone_and_matches_the_float64_reference(self):
        subprocess.run(["make", "-C", str(ROOT / "engine"), "build/test_resmlp"], check=True, capture_output=True)
        exe = ROOT / "engine/build/test_resmlp"
        hidden, layers = 24, 3
        flat, w = ref.make_weights(bc.OBS, hidden, layers, seed=9)
        tensors = {"stem_fc1": w["stem_fc1"], "stem_fc2": w["stem_fc2"], "stem_ln_w": w["stem_ln_w"],
                   "stem_ln_b": w["stem_ln_b"], "dec": w["dec"], "out_ln_w": w["out_ln_w"], "out_ln_b": w["out_ln_b"]}
        for layer, blk in enumerate(w["blocks"]):
            for key in ("ln_w", "ln_b", "fc1", "fc2"):
                tensors[f"blk{layer}_{key}"] = blk[key]
        with tempfile.TemporaryDirectory() as tmp:
            bin_path, _ = bc.write_clone(Path(tmp) / "bc-Thunder2021-h24l3-s0", tensors, hidden, layers, "Thunder2021")
            res = subprocess.run([str(exe), "--load", str(bin_path)], capture_output=True, text=True)
            self.assertEqual((res.returncode, res.stdout.strip()), (0, "ok"), res.stdout + res.stderr)
            rng = random.Random(4)
            rows = [[float(f"{rng.uniform(-0.5, 1.5):.6g}") for _ in range(bc.OBS)] for _ in range(8)]
            masks = []
            for _ in rows:
                m = [1 if rng.random() < 0.7 else 0 for _ in range(46)]
                m[rng.randrange(42)] = 1
                masks.append(m)
            text = "8\n" + "".join(" ".join(repr(v) for v in r) + "\n" + " ".join(map(str, m)) + "\n" for r, m in zip(rows, masks))
            out = subprocess.run([str(exe), "--eval", str(bin_path)], input=text, capture_output=True, text=True, check=True)
        dec = list(w["dec"])
        dec[46 * hidden:47 * hidden] = [0.0] * hidden
        clone = dict(w, dec=dec)
        worst = 0.0
        for line, row in zip(out.stdout.strip().split("\n"), rows):
            vals = line.split()
            logits = [float(v) for v in vals[1:47]]
            want = ref.reference_forward(clone, list(array.array("f", row)), hidden, bc.OBS)
            worst = max(worst, max(abs(a - b) for a, b in zip(logits, want[:46])))
            self.assertEqual(float(vals[47]), 0.0)   # the zero value row
        self.assertLess(worst, 1e-5)


class Validator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.val = load_validator()

    def test_tv_distance(self):
        v = self.val
        self.assertAlmostEqual(v.tv_distance([1, 0], [1, 0]), 0.0)
        self.assertAlmostEqual(v.tv_distance([1, 0], [0, 1]), 1.0)
        self.assertAlmostEqual(v.tv_distance([3, 1], [1, 1]), 0.25)
        self.assertEqual(v.tv_distance([0, 0], [1, 1]), 1.0)

    def test_the_three_rules_at_their_edges(self):
        j = self.val.judge
        ok = dict(tv=0.20, margin=-200.0, java_ref=0.0, clean=True, mapped_share=0.99, episodes_played=200, episodes_asked=200)
        self.assertTrue(j(**ok)["qualified"])
        self.assertFalse(j(**dict(ok, tv=0.2001))["qualified"])
        self.assertFalse(j(**dict(ok, margin=-200.1))["qualified"])
        self.assertTrue(j(**dict(ok, margin=500.0))["qualified"])   # stronger than the Java bot is fine
        self.assertFalse(j(**dict(ok, mapped_share=0.98))["qualified"])
        self.assertFalse(j(**dict(ok, clean=False))["qualified"])
        self.assertFalse(j(**dict(ok, episodes_played=199))["qualified"])
        self.assertFalse(j(**dict(ok, java_ref=None))["qualified"])
        self.assertFalse(j(**dict(ok, tv=None))["qualified"])
        self.assertEqual(j(**dict(ok, margin=-10.0, java_ref=40.0))["gap"], -50.0)

    def test_the_manifest_takes_each_bots_best_qualifying_clone(self):
        v = self.val
        results = []
        for bot, margins in (("A", (10, 50)), ("B", (5,)), ("C", (1,)), ("D", (2,)), ("E", (3,))):
            for k, m in enumerate(margins):
                results.append({"bot": bot, "bin": f"{bot}{k}.bin", "sha256": "x", "sidecar_sha256": "y",
                                "margin_vs_s41c_plain": m, "qualified": bot != "E"})
        out = v.manifest(results)
        self.assertEqual([q["bot"] for q in out["qualified"]], ["A", "B", "C", "D"])
        self.assertEqual(out["qualified"][0]["bin"], "A1.bin")
        self.assertTrue(out["ok"])
        self.assertFalse(v.manifest(results[:4])["ok"])
        self.assertEqual(out["thresholds"], {"tv_max": 0.2, "margin_gap_min": -200.0, "clean_mapped_min": 0.99})

    def test_the_java_reference_from_a_capture_and_the_dataset(self):
        v = self.val
        with tempfile.TemporaryDirectory() as tmp:
            for g, (partner, hp) in enumerate((("s41c-plain", (300, 100)), ("s41c-plain", (200, 100)), ("s41c-search", (0, 400)))):
                d = Path(tmp) / "cap" / "Thunder2021" / f"g{g:04d}"
                (d / "game").mkdir(parents=True)
                (d / "meta.json").write_text(json.dumps({"bot": "Thunder2021", "game": g, "partner": partner, "target_seat": 1}))
                last = {"P1": {"hp": hp[1]}, "P2": {"hp": hp[0]}}
                (d / "game" / "java_log.json").write_text(json.dumps({"rounds": [[last], [last]]}))
            mean, n = v.java_margin(Path(tmp) / "cap", "Thunder2021")
            self.assertEqual((n, mean), (2, 300.0))   # (200 + 400) / 2 over rounds: 2 * (300-100) and 2 * (200-100)
            self.assertEqual(v.java_margin(Path(tmp) / "cap", "ERHEA_PI"), (None, 0))
            write_dataset(Path(tmp) / "data", "Thunder2021", {"train": [fixture_game(seed=2)], "val": [fixture_game(seed=3, game=1)]})
            hist = v.hist_from_dataset(Path(tmp) / "data", "Thunder2021")
            self.assertEqual(len(hist), 42)
            self.assertGreater(sum(hist), 100)

    def test_the_step_log_gives_the_issued_action_distribution(self):
        v = self.val
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.jsonl"
            lines = [{"act": [3, -1]}, {"act": [-1, 5]}, {"act": [3, 5]}, {"act": [44, 0]}, {"act": [0, -1]}]
            path.write_text("".join(json.dumps(x) + "\n" for x in lines))
            counts, decisions, in_range = v.hist_from_step_log(path, 0)
        self.assertEqual((decisions, in_range, counts[3], counts[0]), (4, 3, 2, 1))   # act 44 is a hold id: counted, not in range

    def test_the_validator_plays_a_clone_end_to_end(self):
        v = self.val
        binary = ROOT / "engine/build/env_eval"
        if not (S41C.is_file() and binary.is_file()):
            self.skipTest("needs engine/build/env_eval and the s41c checkpoint")
        hidden, layers = 16, 2
        flat, w = ref.make_weights(bc.OBS, hidden, layers, seed=5)
        tensors = {k: w[k] for k in ("stem_fc1", "stem_fc2", "stem_ln_w", "stem_ln_b", "dec", "out_ln_w", "out_ln_b")}
        for layer, blk in enumerate(w["blocks"]):
            for key in ("ln_w", "ln_b", "fc1", "fc2"):
                tensors[f"blk{layer}_{key}"] = blk[key]
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            clone, _ = bc.write_clone(tmp / "bc-Thunder2021-h16l2-s0", tensors, hidden, layers, "Thunder2021")
            write_dataset(tmp / "data", "Thunder2021", {"train": [fixture_game(seed=2)], "val": [fixture_game(seed=3, game=1)]})
            d = tmp / "cap" / "Thunder2021" / "g0000"
            (d / "game").mkdir(parents=True)
            (d / "meta.json").write_text(json.dumps({"partner": "s41c-plain", "target_seat": 1}))
            last = {"P1": {"hp": 100}, "P2": {"hp": 300}}
            (d / "game" / "java_log.json").write_text(json.dumps({"rounds": [[last]]}))
            out = v.validate_clone(v.eval_cell.ensure_binary(), clone, "Thunder2021", S41C, tmp / "data", tmp / "cap", 2, 183, [])
        self.assertEqual(out["java_ref_margin"], 200.0)
        self.assertEqual(out["episodes"], 2)
        self.assertIsNotNone(out["margin_vs_s41c_plain"])
        self.assertGreater(out["decisions_logged"], 1000)
        self.assertEqual(out["mapped_share"], 1.0)
        self.assertTrue(out["checks"]["clean"], out["notes"])
        self.assertTrue(0.0 <= out["tv"] <= 1.0)
        self.assertIn("unsupported", out["vs_s41c_searched"])


@unittest.skipUnless(HAVE_TORCH, "PyTorch is not installed in this interpreter (the repo .venv has none)")
class Training(unittest.TestCase):
    def test_a_tiny_clone_trains_exports_and_agrees_with_the_c_policy(self):
        import numpy
        import torch
        subprocess.run(["make", "-C", str(ROOT / "engine"), "build/test_resmlp"], check=True, capture_output=True)
        exe = ROOT / "engine/build/test_resmlp"
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            write_dataset(data, "Thunder2021", {"train": [fixture_game(seed=s, game=s) for s in (1, 2, 3)],
                                                 "val": [fixture_game(seed=11, game=11)]})
            metrics = bc.train("Thunder2021", data, Path(tmp) / "out", hidden=16, layers=2, epochs=2, batch=128, lr=3e-3, seed=1,
                               max_games=10, log=lambda *_: None)
            self.assertEqual(len(metrics["history"]), 2)
            self.assertGreater(metrics["train_stats"]["kept"], 100)
            self.assertEqual(metrics["train_stats"]["mismatches"], 0)
            for key in ("ce", "top1", "top3"):
                self.assertTrue(math.isfinite(metrics["history"][-1]["train"][key]))
                self.assertTrue(math.isfinite(metrics["history"][-1]["val"][key]))
            self.assertLessEqual(metrics["history"][-1]["train"]["top1"], metrics["history"][-1]["train"]["top3"])
            bin_path = Path(metrics["bin"])
            res = subprocess.run([str(exe), "--load", str(bin_path)], capture_output=True, text=True)
            self.assertEqual((res.returncode, res.stdout.strip()), (0, "ok"), res.stdout + res.stderr)
            # Logits: PyTorch against the C FicePolicy on real materialised rows and masks.
            rec = fixture_game(seed=11, game=11)
            out = bc.materialize_game(rec, bc.build_materializer())
            n = min(out["rows"], 60)
            rows = numpy.frombuffer(out["obs"], dtype=numpy.float32).reshape(-1, bc.OBS)[:n]
            masks = numpy.frombuffer(out["masks"], dtype=numpy.uint8).reshape(-1, bc.MASK_BYTES)[:n, :46]
            net = bc.build_net(torch, 16, 2, 0)
            weights = array.array("f")
            weights.frombytes(bin_path.read_bytes())
            tensors, cursor = {}, 0

            def take(size):
                nonlocal cursor
                t = torch.tensor(list(weights[cursor:cursor + size]))
                cursor = ref.align8(cursor + size)
                return t
            net.fc1.weight.data = take(16 * bc.OBS).reshape(16, bc.OBS)
            net.fc2.weight.data = take(16 * 16).reshape(16, 16)
            net.ln.weight.data = take(16)
            net.ln.bias.data = take(16)
            net.dec.weight.data = take(47 * 16).reshape(47, 16)
            for block in net.blocks:
                block["ln"].weight.data = take(16)
                block["ln"].bias.data = take(16)
                block["fc1"].weight.data = take(256).reshape(16, 16)
                block["fc2"].weight.data = take(256).reshape(16, 16)
            net.out_ln.weight.data = take(16)
            net.out_ln.bias.data = take(16)
            with torch.no_grad():
                torch_logits = net(torch.from_numpy(numpy.array(rows)))[:, :46].numpy()
            text = f"{n}\n" + "".join(" ".join(repr(float(v)) for v in r) + "\n" + " ".join(str(int(m)) for m in mk) + "\n"
                                      for r, mk in zip(rows, masks))
            cout = subprocess.run([str(exe), "--eval", str(bin_path)], input=text, capture_output=True, text=True, check=True)
            worst = 0.0
            for line, want in zip(cout.stdout.strip().split("\n"), torch_logits):
                vals = [float(v) for v in line.split()[1:47]]
                worst = max(worst, max(abs(a - float(b)) for a, b in zip(vals, want)))
            print(f"\nbc clone: torch vs C FicePolicy, {n} rows, max |logit diff| {worst:.2e}")
            self.assertLess(worst, 1e-4)
            # env_eval plays the clone against itself for a short cc game.
            binary = ROOT / "engine/build/env_eval"
            if binary.is_file():
                argv = [str(binary), "--policy", "checkpoint", "--weights", str(bin_path), "--opponent-weights", str(bin_path),
                        "--episodes", "1", "--seed", "3", "--seat", "0", "--c1", "ZEN", "--c2", "ZEN", "--rounds", "1",
                        "--round-frames", "100", "--delay", "14", "--action-repeat", "4", "--policy-cadence", "frame",
                        "--print-rounds"]
                play = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, env=os.environ | {"LD_LIBRARY_PATH": str(RAYLIB)})
                self.assertEqual(play.returncode, 0, play.stderr[-300:])
                self.assertIn("cadence_mode seat0 cc seat1 cc", play.stdout)
                self.assertTrue(any(line.startswith("ROUNDS ") for line in play.stdout.splitlines()))


if __name__ == "__main__":
    unittest.main()
