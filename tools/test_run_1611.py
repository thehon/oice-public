"""16.11b. The short-screen driver with a fake launcher: argv arrays, refusals, the timing gate, aborts, isolation, and
the scorer's status forwarded. No Java, no game."""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from tools import test_score_1611 as ts

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("run1611", ROOT / "eval/research/16.11/run.py")
run = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run)
FREEZE = ts.FREEZE
SHA = "a" * 64
GROUPS = [str(i) for i in range(8)]


class Fake:
    """A launcher that plays nothing: it writes the bridge's artifacts for a cell, as 16.10c's driver leaves them."""

    def __init__(self, *, cand_base=300, ship_base=300, timing_late=(0, 1000), cand_late=(5, 1000), exits=None):
        self.cand_base, self.ship_base = cand_base, ship_base
        self.timing_late, self.cand_late = timing_late, cand_late
        self.exits = exits or {}
        self.specs = []

    def __call__(self, spec, out):
        self.specs.append(spec)
        role = spec["role"]
        margins = {"timing": ts.pattern(self.ship_base, 10), "ship": ts.pattern(self.ship_base, 24),
                   "candidate": ts.pattern(self.cand_base, 24)}[role]
        late = {"timing": self.timing_late, "ship": (5, 1000), "candidate": self.cand_late}[role]
        ts.write_cell(Path(out), FREEZE, role, margins, late=late, sha=SHA)
        return self.exits.get(role, 0)


class Clock:
    def __init__(self):
        self.t = 1_800_000_000.0

    def __call__(self):
        self.t += 600.0
        return self.t


def play(tmp, fake, **kwargs):
    return run.run_block(FREEZE, SHA, Path(tmp) / "out", fake, clock=Clock(), host={"id": "host-a"},
                         cpu_groups=GROUPS, **kwargs)


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.plan = run.plan(FREEZE, "/data/out", cpu_groups=GROUPS)

    def test_the_dry_run_argv_arrays_are_exact_and_in_the_fixed_order(self):
        self.assertEqual([c["role"] for c in self.plan], ["timing", "ship", "candidate"])
        ship, cand = FREEZE["arms"]["ship"]["weights"], FREEZE["arms"]["candidate"]["weights"]
        expected = {
            "timing": (13166, 10, ship, "T-S-Thunder2021"), "ship": (13165, 24, ship, "R-S-Thunder2021"),
            "candidate": (13165, 24, cand, "R-K-Thunder2021")}
        for spec in self.plan:
            seed, games, weights, name = expected[spec["role"]]
            self.assertEqual(spec["argv"], [
                ".venv/bin/python", "tools/eval_bridge.py", "--port", str(spec["port"]), "--checkpoint-dir",
                f"/data/out/ck/{name}", "--seed", str(seed), "--games", str(games), "--c1", "ZEN", "--c2", "ZEN",
                "--rounds", "3", "--round-frames", "3600", "--weights", weights, "--search", "3,4,16",
                "--honest", "4", "--search-threads", "2", "--search-lead", "1", "--no-input-sync",
                "--opponents", "Thunder2021"])

    def test_every_cell_has_its_own_tree_port_and_checkpoint_directory_and_pinned_cores(self):
        self.assertEqual(len({c["port"] for c in self.plan}), 3)
        self.assertEqual(len({c["tree"] for c in self.plan}), 3)
        self.assertEqual(len({c["argv"][c["argv"].index("--checkpoint-dir") + 1] for c in self.plan}), 3)
        for spec in self.plan:
            self.assertEqual((spec["agent_cpus"], spec["jvm_cpus"]), ("0,1,2,3", "4,5,6,7"))
            self.assertTrue(spec["tree"].startswith("/root/cells/"))

    def test_only_thunder2021_the_frozen_ship_and_candidate_are_planned(self):
        for spec in self.plan:
            self.assertEqual(spec["argv"].count("--opponents"), 1)
            self.assertEqual(spec["argv"][spec["argv"].index("--opponents") + 1], "Thunder2021")
            self.assertNotIn("BlackMamba", " ".join(spec["argv"]))
            self.assertNotIn("--opponent-weights", spec["argv"])

    def test_a_freeze_for_another_seat_is_refused(self):
        other = json.loads(json.dumps(FREEZE))
        other["backend"]["seat"] = 1
        with self.assertRaises(run.DriverRefused):
            run.plan(other, "/data/out")

    def test_check_files_refuses_a_missing_or_different_checkpoint_and_jar(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(run.DriverRefused):
                run.check_files(FREEZE, tmp)
            root = Path(tmp)
            freeze = json.loads(json.dumps(FREEZE))
            for name in ("ship", "candidate"):
                weights = root / f"{name}.bin"
                weights.write_bytes(name.encode())
                weights.with_suffix(".json").write_text("{}")
                freeze["arms"][name].update(weights=f"{name}.bin", weights_sha256=run.sha256_file(weights),
                                            sidecar_sha256=run.sha256_file(weights.with_suffix(".json")))
            with self.assertRaises(run.DriverRefused):  # the jar is still missing
                run.check_files(freeze, root)
            jar = root / run.JAR
            jar.parent.mkdir(parents=True)
            jar.write_bytes(b"not thunder")
            with self.assertRaises(run.DriverRefused):
                run.check_files(freeze, root)
            freeze["opponent"]["jar_sha256"] = run.sha256_file(jar)
            run.check_files(freeze, root)
            (root / "ship.bin").write_bytes(b"changed")
            with self.assertRaises(run.DriverRefused):
                run.check_files(freeze, root)


class BlockTests(unittest.TestCase):
    def test_a_complete_block_plays_in_order_writes_the_records_and_forwards_the_scorer_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Fake(cand_base=-600)
            result = play(tmp, fake)
            out = Path(tmp) / "out"
            self.assertEqual([s["role"] for s in fake.specs], ["timing", "ship", "candidate"])
            self.assertEqual(result["played"], ["T-S-Thunder2021", "R-S-Thunder2021", "R-K-Thunder2021"])
            self.assertIsNone(result["aborted"])
            self.assertEqual(result["status"], "STOP")
            direct = ts.score.score_block(FREEZE, out, SHA)
            self.assertEqual(result["candidate_minus_ship"], direct["candidate_minus_ship"])
            self.assertEqual(json.loads((out / "score.json").read_text())["status"], "STOP")
            record = json.loads((out / "cells" / "R-K-Thunder2021.json").read_text())
            self.assertEqual((record["manifest_sha256"], record["exit"], record["host"]), (SHA, 0, {"id": "host-a"}))
            self.assertRegex(record["start_utc"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
            self.assertEqual(record["elapsed_s"], 600.0)
            self.assertEqual(record["argv"], fake.specs[2]["argv"])
            self.assertTrue((out / "driver.log").read_text().count("exit 0") == 3)
            self.assertEqual(json.loads((out / "host.json").read_text())["id"], "host-a")

    def test_an_advancing_block_is_forwarded_too(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(play(tmp, Fake())["status"], "ADVANCE")

    def test_a_late_ship_timing_check_stops_dispatch_and_is_invalid_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Fake(timing_late=(2, 1000))
            result = play(tmp, fake)
            self.assertEqual([s["role"] for s in fake.specs], ["timing"])
            self.assertEqual(result["status"], "INVALID_TIMING")
            self.assertIn("timing check", result["aborted"])
            self.assertFalse((Path(tmp) / "out" / "cells" / "R-S-Thunder2021.json").exists())

    def test_a_failing_cell_aborts_the_block_and_its_evidence_is_kept(self):
        for failing, count in (("timing", 1), ("ship", 2), ("candidate", 3)):
            with self.subTest(failing), tempfile.TemporaryDirectory() as tmp:
                fake = Fake(exits={failing: 3})
                result = play(tmp, fake)
                out = Path(tmp) / "out"
                self.assertEqual(len(fake.specs), count)
                self.assertEqual(result["status"], "PARTIAL")
                self.assertIn(f"exited 3", result["aborted"])
                record = json.loads((out / "cells" / f"{fake.specs[-1]['name']}.json").read_text())
                self.assertEqual(record["exit"], 3)
                self.assertTrue((out / "ck" / fake.specs[-1]["name"] / "Thunder2021.jsonl").is_file())
                self.assertTrue((out / "reports" / f"{fake.specs[-1]['name']}.json").is_file())

    def test_an_output_directory_with_anything_in_it_is_refused_and_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            out.mkdir()
            (out / "old.txt").write_text("keep")
            fake = Fake()
            with self.assertRaises(run.DriverRefused):
                run.run_block(FREEZE, SHA, out, fake, clock=Clock(), host={"id": "h"}, cpu_groups=GROUPS)
            self.assertEqual(fake.specs, [])
            self.assertEqual([p.name for p in out.iterdir()], ["old.txt"])
            empty = Path(tmp) / "empty"
            empty.mkdir()
            run.run_block(FREEZE, SHA, empty, Fake(), clock=Clock(), host={"id": "h"}, cpu_groups=GROUPS)

    def test_a_launcher_that_leaves_no_report_gives_a_partial_block_not_a_verdict(self):
        class NoReport(Fake):
            def __call__(self, spec, out):
                rc = super().__call__(spec, out)
                if spec["role"] == "candidate":
                    (Path(out) / "reports" / f"{spec['name']}.json").unlink()
                return rc
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(play(tmp, NoReport())["status"], "PARTIAL")


class CliTests(unittest.TestCase):
    def call(self, *argv):
        buf, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            code = run.main(list(argv))
        return code, buf.getvalue(), err.getvalue()

    def test_the_dry_run_prints_every_argv_and_plays_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            freeze = Path(tmp) / "freeze.json"
            freeze.write_text(json.dumps(FREEZE))
            code, out, _ = self.call(str(freeze), "--out", str(Path(tmp) / "o"), "--dry-run")
            self.assertEqual(code, 0)
            self.assertEqual(sum(1 for line in out.splitlines() if line.startswith("{")), 3)
            self.assertIn("fixture True", out)
            self.assertFalse((Path(tmp) / "o").exists())

    def test_a_measured_invocation_needs_launch_and_a_real_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            freeze = Path(tmp) / "freeze.json"
            freeze.write_text(json.dumps(FREEZE))
            code, _, err = self.call(str(freeze), "--out", str(Path(tmp) / "o"))
            self.assertEqual(code, 1)
            self.assertIn("--launch", err)
            code, _, err = self.call(str(freeze), "--out", str(Path(tmp) / "o"), "--launch")
            self.assertEqual(code, 1)
            self.assertIn("fabricated", err)
            self.assertFalse((Path(tmp) / "o").exists())


if __name__ == "__main__":
    unittest.main()
