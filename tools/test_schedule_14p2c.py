"""14P.2c prep. The limits are frozen, and the scorer does not launch."""
import json
import tempfile
import unittest
from pathlib import Path

import gzip
import hashlib

from tools.schedule_compare import (
    SHIP_SHA, frozen_limits, parse_log, prepare, run_session, score_records,
)

FIXTURE = Path(__file__).resolve().parent / "fixtures" / "14p2c"


def _row(session, workload, pool, repeat, seconds, digest="same", lag=1):
    return {
        "session": session, "workload": workload, "pool": pool, "repeat": repeat,
        "exit": 0, "seconds": seconds, "digest": digest, "requested": 12, "completed": 12,
        "rss_mb": 1000, "useful_s": 10, "wait_s": 1, "search_served": 0 if workload == "plain" else 100,
        "async_lag_updates": lag, "schedule_steals": 0 if pool == 0 else 50,
        "schedule_steps": 1000, "schedule_off_home": 0 if pool == 0 else 40, "frames": 12,
    }


def _session(name, *, half=(100, 80), plain=(50, 51), full=(200, 202)):
    rows = []
    for repeat, off_s, pool_s in (
            (0, half[0], half[1]), (1, half[0] + 1, half[1] + 1)):
        rows.append(_row(name, "half", 0, repeat, off_s))
        rows.append(_row(name, "half", 1, repeat, pool_s))
    for workload, pair in (("plain", plain), ("full", full)):
        for repeat in (0, 1):
            rows.append(_row(name, workload, 0, repeat, pair[0]))
            rows.append(_row(name, workload, 1, repeat, pair[1]))
    return rows


class ScheduleCompareTest(unittest.TestCase):
    def test_prepare_launches_nothing_and_keeps_the_frozen_counts(self):
        plan = prepare()
        self.assertFalse(plan["launch"])
        self.assertEqual(plan["limits"], {
            "half_min_median_speedup": 1.05,
            "plain_max_wall_ratio": 1.05,
            "full_max_wall_ratio": 1.05,
            "sessions_required": 2,
            "repeats": 2,
        })
        by_id = {arm["id"]: arm for arm in plan["arms"]}
        self.assertEqual(by_id["plain-pool0"]["updates"], 60)
        self.assertEqual(by_id["half-pool1"]["updates"], 12)
        half = " ".join(by_id["half-pool1"]["argv"])
        self.assertIn("--selfplay.frozen_search=3,4,16,4,1", half)
        self.assertIn("--selfplay.frozen_search_share=0.5", half)
        self.assertIn("--vec.hist_policy_percent=1.0", half)
        self.assertTrue(by_id["half-pool0"]["argv"][-2].endswith("<resolved on the box>"))
        self.assertTrue(by_id["half-pool1"]["argv"][-1].endswith(SHIP_SHA))
        full = " ".join(by_id["full-pool1"]["argv"])
        self.assertIn("--selfplay.frozen_search=3,4,16,4,1", full)
        self.assertNotIn("frozen_search_share", full)
        self.assertEqual(plan["frozen_run"], "s41c-ctl-d14-s101@99614720")
        self.assertEqual(plan["frozen_sha256"], SHIP_SHA)
        self.assertEqual(frozen_limits()["sessions_required"], 2)

    def test_two_sessions_with_a_half_gain_adopt(self):
        rows = _session("A") + _session("B")
        result = score_records(rows)
        self.assertEqual(result["verdict"], "adopt")
        half = result["sessions"]["A"]["half"]
        self.assertGreater(half["speedup"], 1.05)
        self.assertLess(half["pool_slowest_s"], half["off_fastest_s"])
        self.assertAlmostEqual(result["sessions"]["A"]["half"]["pool_report"]["off_home_share"], 0.04)

    def test_a_plain_regression_retains_today(self):
        rows = _session("A", plain=(50, 60)) + _session("B", plain=(50, 60))
        result = score_records(rows)
        self.assertEqual(result["verdict"], "retain")
        self.assertIn("plain", result["reason"])

    def test_one_session_does_not_adopt(self):
        result = score_records(_session("A"))
        self.assertEqual(result["verdict"], "retain")
        self.assertIn("session", result["reason"])

    def test_a_digest_mismatch_retains_today(self):
        rows = _session("A") + _session("B")
        rows[0]["digest"] = "other"
        result = score_records(rows)
        self.assertEqual(result["verdict"], "retain")
        self.assertIn("digest", result["reason"])

    def _ini(self, schedule_steps):
        rows = [
            "# PufferLib log v1", "", "[base]", "async = 1", "", "[metrics]",
            "perf/buffer_useful_sum = 5000,5000",
            "perf/buffer_ready_sum = 1000,1000",
            "perf/buffer_barrier_ms = 100,100",
            "perf/schedule_steals = 80,80",
            "perf/schedule_off_home = 40,40",
            "perf/schedule_waits = 3,3",
            "perf/buffer_frames = 12,12",
        ]
        if schedule_steps is not None:
            rows.append(f"perf/schedule_steps = {schedule_steps},{schedule_steps}")
        return "\n".join(rows) + "\n"

    def _console(self, *, envs=2048, seats="1024/1024", served="1.000", fail=0, updates=4):
        batch = 8192 * 64
        lines = [
            f"frozen_search on 3,4,16,4,1 envs {envs} seats {seats} owner sha {SHIP_SHA}",
            f"frozen_search searches=4 warmup=0 locked=0 fail={fail} rollouts=4 "
            f"served={served} honest_misses=0 mean_ms=1.00 p99_ms=1.00",
            "VmHWM: 16777216 kB",
        ]
        for update in range(1, updates + 1):
            lines.append(f"Steps {update * batch}")
        return "".join(f"{float(i):.1f} {line}\n" for i, line in enumerate(lines, start=1))

    def test_a_log_becomes_a_structural_digest(self):
        console = self._console()
        record = parse_log(console, self._ini(100), workload="half", pool=1, updates=4)
        self.assertIsNone(record["reason"])
        self.assertEqual(record["seconds"], 2.0)
        self.assertEqual(record["searched_counts"], [1024, 1024, 0, 0])
        self.assertEqual(record["async_lag_updates"], 1)
        self.assertEqual(record["schedule_steps"], 100)
        self.assertEqual(record["steals_per_frame"], 80 / 12)
        self.assertIn("update 3", record["unit"])
        other = parse_log(console.replace("mean_ms=1.00", "mean_ms=9.00"), self._ini(100),
                          workload="half", pool=1, updates=4)
        self.assertEqual(record["digest"], other["digest"])
        changed = parse_log(self._console(envs=4096, seats="2048/2048"), self._ini(100),
                            workload="half", pool=1, updates=4)
        self.assertNotEqual(record["digest"], changed["digest"])
        leaked = parse_log(console, self._ini(1), workload="half", pool=0, updates=4)
        self.assertIn("schedule_steps", leaked["reason"])
        zero = parse_log(console, self._ini(0), workload="half", pool=0, updates=4)
        self.assertIsNone(zero["reason"])
        missed = parse_log(self._console(served="0.500"), self._ini(100),
                           workload="half", pool=1, updates=4)
        self.assertIn("served", missed["reason"])

    def test_the_real_console_and_metrics_ini_parse(self):
        console = gzip.open(FIXTURE / "full-auto-r0.log.gz", "rt", encoding="utf-8").read()
        stamped = "".join(f"{index * 10:.3f} {line}\n" for index, line in enumerate(console.splitlines()))
        off_ini = (FIXTURE / "off.ini").read_text(encoding="utf-8")
        pool_ini = (FIXTURE / "pool.ini").read_text(encoding="utf-8")
        off = parse_log(stamped, off_ini, workload="full", pool=0, updates=12)
        pool = parse_log(stamped, pool_ini, workload="full", pool=1, updates=12)
        self.assertIsNone(off["reason"])
        self.assertIsNone(pool["reason"])
        self.assertEqual(off["searched_counts"], [1024, 1024, 1024, 1024])
        self.assertEqual(pool["searched_counts"], [1024, 1024, 1024, 1024])
        self.assertEqual(pool["schedule_steps"], 1000)
        self.assertEqual(pool["steals_per_frame"], 5)
        self.assertEqual(off["async_lag_updates"], 1)
        self.assertGreater(off["seconds"], 0)
        refused = parse_log(stamped, off_ini, workload="full", pool=1, updates=12)
        self.assertIn("schedule_steps", refused["reason"])

    def test_run_refuses_without_a_gpu_or_a_bad_checkpoint(self):
        plan = prepare()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(SystemExit) as missing:
                run_session(plan, root, "A", gpu_present=lambda: False)
            self.assertIn("GPU", str(missing.exception))
            with self.assertRaises(SystemExit) as unresolved:
                run_session(plan, root, "A", gpu_present=lambda: True, frozen_path=None)
            self.assertIn("unresolved", str(unresolved.exception))
            blob = root / "ship.bin"
            blob.write_bytes(b"not-the-ship")
            with self.assertRaises(SystemExit) as mismatch:
                run_session(plan, root, "A", gpu_present=lambda: True, frozen_path=str(blob))
            self.assertIn("sha", str(mismatch.exception))
            plan = dict(plan, frozen_sha256=hashlib.sha256(b"not-the-ship").hexdigest())
            seen = []

            def runner(arm, repeat, log):
                seen.append((arm["id"], repeat))
                log.write_text("x\n", encoding="utf-8")
                steps = None if arm["pool"] == 0 else 10
                console = self._console(updates=arm["updates"])
                return 0, console, 3.0, 4.0, self._ini(steps)

            run_session(plan, root, "A", gpu_present=lambda: True,
                        frozen_path=str(blob), runner=runner)
            self.assertEqual(seen[:4], [
                ("plain-pool0", 0), ("plain-pool1", 0),
                ("plain-pool0", 1), ("plain-pool1", 1),
            ])
            saved = json.loads((root / "records" / "A-half-pool1-r0.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["searched_counts"], [1024, 1024, 0, 0])
            # Reviewer: the path stays inside its flag (a bare path was refused on the box).
            self.assertIn(f"--selfplay.frozen_path={Path(blob).resolve()}", saved["argv"])
            self.assertFalse(any(item == str(Path(blob).resolve()) for item in saved["argv"]))
            self.assertIsNone(saved["reason"])

    def test_prepare_writes_a_plan(self):
        with tempfile.TemporaryDirectory() as tmp:
            from tools.schedule_compare import main
            self.assertEqual(main(["--prepare", tmp]), 0)
            payload = json.loads((Path(tmp) / "plan.json").read_text(encoding="utf-8"))
            self.assertFalse(payload["launch"])
            self.assertEqual(len(payload["arms"]), 6)

    def test_trainer_runs_from_the_pufferlib_root(self):
        # Reviewer: ./puffer and logs/fice/<run_id>.ini live under the PufferLib root.
        import tools.schedule_compare as sc
        self.assertEqual(sc.TRAINER_CWD, sc.ROOT / "third_party" / "PufferLib")
        seen = {}

        class Proc:
            pid = 0
            stdout = iter(["1 line\n"])

            def wait(self):
                return 0

        def fake_popen(argv, **kwargs):
            seen.update(kwargs)
            return Proc()

        with tempfile.TemporaryDirectory() as tmp:
            original = sc.subprocess.Popen
            sc.subprocess.Popen = fake_popen
            try:
                sc._stream(["./puffer"], Path(tmp) / "x.log")
            finally:
                sc.subprocess.Popen = original
        self.assertEqual(seen["cwd"], sc.TRAINER_CWD)


if __name__ == "__main__":
    unittest.main()
