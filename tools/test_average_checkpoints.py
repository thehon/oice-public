"""16.11c. The uniform checkpoint average on tiny fabricated members: a hand-computed mean, identical inputs, corrupted
payloads, incompatible contracts, provenance, aliasing and existing destinations, and a load through the CPU policy
loader."""
from __future__ import annotations

import array
import contextlib
import copy
import hashlib
import io
import json
import struct
import tempfile
import unittest
from pathlib import Path

from tools import average_checkpoints as avg
from tools import fabricate_checkpoint as fab

ROOT = Path(__file__).resolve().parent.parent
ENGINE = ROOT / "engine/build/libfice.so"
needs_engine = unittest.skipUnless(ENGINE.is_file(), "needs libfice")
HIDDEN, LAYERS = 16, 2


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def count():
    return fab.weight_count(fab.obs_size(), HIDDEN, LAYERS, fab.num_issuable())


def f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def make_member(directory, name, values, *, step=1, run_id="avg-src", edit=None, raw=None):
    """A fabricated checkpoint pair whose weights are `values` (a list of floats), or `raw` bytes."""
    path = Path(directory) / f"{name}.bin"
    fab.fabricate(path, HIDDEN, LAYERS, run_id)
    side = json.loads(path.with_suffix(".json").read_text())
    side["global_step"] = step
    if edit:
        edit(side)
    path.with_suffix(".json").write_text(json.dumps(side, indent=2, sort_keys=True) + "\n")
    path.write_bytes(raw if raw is not None else array.array("f", values).tobytes())
    return path


def pattern(j, n=None):
    n = n or count()
    return [(j + 1) * ((i % 5) - 2) * 0.25 for i in range(n)]


def spec(paths, run_id="avg-out", **extra):
    return dict({"schema_version": 1, "kind": "checkpoint_average", "run_id": run_id,
                 "members": [{"weights": str(p), "weights_sha256": sha(p)} for p in paths]}, **extra)


class AverageTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def members(self, k=3, **kwargs):
        return [make_member(self.dir, f"m{j}", pattern(j), step=10 * (j + 1), **kwargs) for j in range(k)]

    def refused(self, spec_, dest="out/avg.bin", needle=None):
        with self.assertRaises(avg.AverageRefused) as ctx:
            avg.build(spec_, self.dir / dest)
        if needle:
            self.assertIn(needle, str(ctx.exception))
        return ctx.exception

    def test_the_mean_is_the_hand_computed_one_and_the_files_are_the_right_shape(self):
        paths = self.members(3)
        record = avg.build(spec(paths), self.dir / "out/avg.bin")
        out = array.array("f")
        out.frombytes((self.dir / "out/avg.bin").read_bytes())
        self.assertEqual(len(out), count())
        for i in range(0, len(out), 997):  # member j is (j+1) * ((i%5)-2) * 0.25; their mean is 2 * ((i%5)-2) * 0.25
            self.assertEqual(out[i], 2 * ((i % 5) - 2) * 0.25)
        self.assertEqual(out.tolist()[:10], [2 * ((i % 5) - 2) * 0.25 for i in range(10)])
        side = json.loads((self.dir / "out/avg.json").read_text())
        self.assertEqual({k: side[k] for k in ("obs_size", "hidden_size", "num_layers", "act_sizes", "obs_spec", "abi",
                                               "sampling")},
                         {k: json.loads(paths[0].with_suffix(".json").read_text())[k]
                          for k in ("obs_size", "hidden_size", "num_layers", "act_sizes", "obs_spec", "abi",
                                    "sampling")})
        self.assertEqual((side["run_id"], side["global_step"]), ("avg-out", 30))
        self.assertEqual(side["averaged_from"]["method"], "uniform_elementwise_mean")
        self.assertEqual([m["weights_sha256"] for m in side["averaged_from"]["members"]], [sha(p) for p in paths])
        self.assertEqual([m["member_step"] for m in side["averaged_from"]["members"]], [10, 20, 30])
        saved = json.loads((self.dir / "out/avg.average.json").read_text())
        self.assertEqual(saved, json.loads(json.dumps(record)))
        self.assertEqual(saved["output"]["weights_sha256"], sha(self.dir / "out/avg.bin"))
        self.assertEqual(saved["output"]["sidecar_sha256"], sha(self.dir / "out/avg.json"))
        self.assertEqual(saved["output"]["bytes"], count() * 4)

    def test_rounding_is_float64_accumulation_cast_once_and_does_not_depend_on_the_run(self):
        a = [f32(1.0 + i * 1e-7) for i in range(count())]
        b = [f32(1e-9 * (i % 13)) for i in range(count())]
        c = [f32(-3.3 + (i % 7) * 0.1) for i in range(count())]
        paths = [make_member(self.dir, n, v) for n, v in (("a", a), ("b", b), ("c", c))]
        avg.build(spec(paths), self.dir / "one/avg.bin")
        avg.build(spec(paths), self.dir / "two/avg.bin")
        self.assertEqual((self.dir / "one/avg.bin").read_bytes(), (self.dir / "two/avg.bin").read_bytes())
        out = array.array("f")
        out.frombytes((self.dir / "one/avg.bin").read_bytes())
        for i in (0, 1, 2, count() // 2, count() - 1):
            self.assertEqual(out[i], f32((float(a[i]) + float(b[i]) + float(c[i])) / 3))

    def test_identical_members_give_exactly_that_member(self):
        values = [f32(0.1 * (i % 11) - 0.3) for i in range(count())]
        paths = [make_member(self.dir, f"same{j}", values) for j in range(3)]
        avg.build(spec(paths), self.dir / "out/avg.bin")
        self.assertEqual((self.dir / "out/avg.bin").read_bytes(), paths[0].read_bytes())

    def test_a_corrupted_payload_a_wrong_hash_and_a_wrong_size_are_refused(self):
        good = self.members(2)
        good_spec = spec(good)
        nan = pattern(0)
        nan[5] = float("nan")
        cases = {
            "nan": ([good[0], make_member(self.dir, "nan", nan)], "not finite"),
            "inf": ([good[0], make_member(self.dir, "inf", pattern(1)[:7] + [float("inf")] + pattern(1)[8:])],
                    "not finite"),
            "short": ([good[0], make_member(self.dir, "short", None, raw=good[1].read_bytes()[:-4])], "bytes"),
            "ragged": ([good[0], make_member(self.dir, "ragged", None, raw=good[1].read_bytes()[:-1])], "bytes"),
            "empty": ([good[0], make_member(self.dir, "empty", None, raw=b"")], "bytes"),
        }
        for name, (paths, needle) in cases.items():
            with self.subTest(name):
                self.refused(spec(paths), needle=needle)
        stale = copy.deepcopy(good_spec)
        stale["members"][1]["weights_sha256"] = "0" * 64
        self.refused(stale, needle="does not hash")
        good[1].write_bytes(good[1].read_bytes()[:-4] + b"\0\0\0\0")  # changed after the list was written
        self.refused(good_spec, needle="does not hash")
        self.assertFalse((self.dir / "out").exists())

    def test_incompatible_layouts_and_contracts_are_refused(self):
        base = make_member(self.dir, "base", pattern(0))
        other_size = make_member(self.dir, "wide", pattern(0, count() + 8), edit=lambda s: s.update(hidden_size=17))
        cases = {
            "hidden size": ([base, make_member(self.dir, "h", pattern(0), edit=lambda s: s.update(hidden_size=32))],
                            "bytes"),
            "obs spec": ([base, make_member(self.dir, "o", pattern(0), edit=lambda s: s.update(obs_spec=3))],
                         "obs_spec"),
            "sampling": ([base, make_member(self.dir, "s", pattern(0), edit=lambda s: s.update(sampling="argmax"))],
                         "sampling"),
            "abi": ([base, make_member(self.dir, "a", pattern(0), edit=lambda s: s.update(abi=99))], "abi"),
            "action width": ([base, make_member(self.dir, "act", pattern(0), edit=lambda s: s.update(act_sizes=[7]))],
                             "bytes"),
            "extra key": ([base, make_member(self.dir, "x", pattern(0), edit=lambda s: s.update(hold_actions=True))],
                          "hold_actions"),
            "encoder": ([base, make_member(self.dir, "e", pattern(0), edit=lambda s: s.update(encoder="mlp"))],
                        "bytes"),
            "layer count": ([base, make_member(self.dir, "l", pattern(0), edit=lambda s: s.update(num_layers=3))],
                            "bytes"),
            "other architecture": ([base, other_size], "bytes"),
            "missing key": ([base, make_member(self.dir, "m", pattern(0), edit=lambda s: s.pop("abi"))], "lacks abi"),
        }
        for name, (paths, needle) in cases.items():
            with self.subTest(name):
                self.refused(spec(paths), needle=needle)

    def test_a_contract_difference_with_matching_sizes_is_named(self):
        # Same byte count, different obs_spec value: the identity check, not the size check, refuses it.
        base = make_member(self.dir, "base", pattern(0))
        sneaky = make_member(self.dir, "sneaky", pattern(0), edit=lambda s: s.update(obs_spec=s["obs_spec"] + 1))
        self.assertIn("obs_spec", str(self.refused(spec([base, sneaky]))))

    def test_members_must_share_one_run_and_commit_unless_declared_mixed(self):
        a = make_member(self.dir, "a", pattern(0), run_id="run-one")
        b = make_member(self.dir, "b", pattern(1), run_id="run-two")
        self.refused(spec([a, b]), needle="run_id")
        c = make_member(self.dir, "c", pattern(1), run_id="run-one", edit=lambda s: s.update(commit="other"))
        self.refused(spec([a, c]), needle="commit")
        record = avg.build(spec([a, b], provenance="declared_mixed"), self.dir / "mixed/avg.bin")
        self.assertEqual(json.loads((self.dir / "mixed/avg.json").read_text())["averaged_from"]["provenance"],
                         "declared_mixed")
        self.assertEqual({m["member_run"] for m in record["members"]}, {"run-one", "run-two"})

    def test_a_padded_member_is_refused(self):
        a = make_member(self.dir, "a", pattern(0))
        b = make_member(self.dir, "b", pattern(1), edit=lambda s: s.update(padded_from={"obs_spec": 3}))
        self.refused(spec([a, b]), needle="padded")

    def test_the_destination_may_not_be_a_member_or_exist_and_sources_are_untouched(self):
        paths = self.members(2)
        before = {p: (p.read_bytes(), p.with_suffix(".json").read_bytes()) for p in paths}
        s = spec(paths)
        for dest in (paths[0], paths[1]):
            with self.assertRaises(avg.AverageRefused):
                avg.build(s, dest)
        link = self.dir / "link.bin"
        link.symlink_to(paths[0])
        with self.assertRaises(avg.AverageRefused):
            avg.build(s, link)
        for suffix in (".bin", ".json", ".average.json"):
            dest = self.dir / f"taken{suffix.replace('.', '_')}"
            existing = self.dir / "taken" / "avg"
            existing.parent.mkdir(exist_ok=True)
            (existing.parent / f"avg{suffix}").write_text("keep")
            with self.assertRaises(avg.AverageRefused):
                avg.build(s, existing.parent / "avg.bin")
            (existing.parent / f"avg{suffix}").unlink()
        self.assertEqual({p: (p.read_bytes(), p.with_suffix(".json").read_bytes()) for p in paths}, before)
        with self.assertRaises(avg.AverageRefused):
            avg.build(s, self.dir / "out/avg.txt")

    def test_a_refused_build_leaves_nothing_behind(self):
        a = make_member(self.dir, "a", pattern(0))
        b = make_member(self.dir, "b", pattern(1), edit=lambda s: s.update(sampling="argmax"))
        self.refused(spec([a, b]), dest="out/avg.bin")
        self.assertFalse((self.dir / "out").exists())

    def test_the_member_list_is_validated(self):
        paths = self.members(2)
        good = spec(paths)
        bad = {
            "one member": dict(good, members=good["members"][:1]),
            "duplicate": dict(good, members=[good["members"][0], dict(good["members"][0])]),
            "unknown key": dict(good, extra=1),
            "wrong kind": dict(good, kind="other"),
            "bad hash": dict(good, members=[dict(good["members"][0], weights_sha256="XYZ"), good["members"][1]]),
            "member key": dict(good, members=[dict(good["members"][0], step=1), good["members"][1]]),
            "run id": dict(good, run_id="a/b"),
            "provenance": dict(good, provenance="whatever"),
            "missing": dict(good, members=[dict(good["members"][0], weights=str(self.dir / "nope.bin")),
                                           good["members"][1]]),
        }
        for name, s in bad.items():
            with self.subTest(name), self.assertRaises(avg.AverageRefused):
                avg.build(s, self.dir / f"o_{name.replace(' ', '_')}/avg.bin")

    def test_the_cli_writes_and_refuses(self):
        paths = self.members(2)
        listing = self.dir / "list.json"
        listing.write_text(json.dumps(spec(paths)))
        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            self.assertEqual(avg.main([str(listing), str(self.dir / "cli/avg.bin")]), 0)
            self.assertEqual(avg.main([str(listing), str(self.dir / "cli/avg.bin")]), 1)
        self.assertIn("already exists", err.getvalue())


@needs_engine
class LoadTests(unittest.TestCase):
    def test_an_averaged_export_loads_through_the_cpu_policy_loader_and_runs(self):
        from bridge.fice import Engine, NUM_ISSUABLE
        from bridge.policy import CheckpointPolicy
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            values = [f32(0.05 * ((i * 7) % 13) - 0.3) for i in range(count())]
            same = [make_member(d, f"s{j}", values) for j in range(2)]
            other = make_member(d, "o", [f32(0.05 * ((i * 5) % 11) - 0.2) for i in range(count())])
            avg.build(spec(same), d / "same/avg.bin")
            avg.build(spec([same[0], other]), d / "mix/avg.bin")
            engine = Engine()
            row, mask = [0.1 * ((i * 3) % 7) - 0.2 for i in range(fab.obs_size())], [1] * NUM_ISSUABLE
            logits = {}
            for name, path in (("member", same[0]), ("same", d / "same/avg.bin"), ("mix", d / "mix/avg.bin"),
                               ("other", other)):
                policy = CheckpointPolicy(str(path), engine)
                policy.force_argmax()
                policy.act(row, mask)
                logits[name] = policy.last_logits()
                policy.close()
            self.assertEqual(len(logits["mix"]), NUM_ISSUABLE)
            self.assertEqual(logits["same"], logits["member"])  # the average of identical members is that member
            self.assertNotEqual(logits["mix"], logits["member"])
            self.assertNotEqual(logits["mix"], logits["other"])
            self.assertTrue(all(abs(x) < 1e6 for x in logits["mix"]))


if __name__ == "__main__":
    unittest.main()
