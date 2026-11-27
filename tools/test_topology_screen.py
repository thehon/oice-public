"""14P.1a. Plan, commands, cap, schedule and scorer. No trainer is launched."""
import configparser
import json
import tempfile
import unittest
from pathlib import Path

from tools.topology_screen import (
    BATCH, BLAS, cap_seconds, effective_capacity, effective_threads, factor_arms, fits,
    physical_groups, prepare, quota_cores, round_to_buffers, run_plan, schedule, score,
    steady_sps, thread_settings, trainer_argv, trainer_overrides, trainer_samples,
)

LSCPU = "\n".join(f"{cpu},{cpu // 2}" for cpu in range(32)) + "\n"
NO_OMP = {"identified": False}
NO_NUMA = {"supported": False, "nodes": 1, "tool": None}


def _ini_keys() -> set[str]:
    keys = set()
    for path in ("third_party/PufferLib/config/default.ini", "env/config/fice.ini"):
        parser = configparser.ConfigParser(interpolation=None, strict=False)
        parser.read(path)
        for section in parser.sections():
            keys.update(f"{section}.{key}" for key in parser[section])
    return keys


class TopologyScreenTest(unittest.TestCase):
    def test_quota_cannot_add_cpus_outside_the_affinity_mask(self):
        physical = physical_groups(LSCPU, set(range(32)))
        wide = effective_capacity(list(range(8)), quota=20, physical=physical)
        self.assertEqual(wide["logical_ids"], list(range(8)))
        self.assertEqual(wide["physical_count"], 4)
        tight = effective_capacity(list(range(32)), quota=6, physical=physical)
        self.assertEqual(tight["logical_count"], 6)
        self.assertEqual(effective_threads(tight["logical_count"]), 4)
        # Siblings i and i+16 (the 14P.1a box numbering): a quota of 6 still
        # finds 6 physical cores, not 0.
        split = "\n".join(f"{cpu},{cpu % 16}" for cpu in range(32)) + "\n"
        quota6 = effective_capacity(list(range(32)), quota=6,
                                    physical=physical_groups(split, set(range(32))))
        self.assertEqual(quota6["physical_count"], 6)
        self.assertIsNone(quota_cores(cpu_max="max 100000"))
        self.assertEqual(quota_cores(cpu_max="800000 100000"), 8)

    def test_today_auto_is_its_own_arm_and_oversubscription_is_flagged(self):
        # Affinity 8 CPUs on a 32-CPU host with no quota: sweep's auto says 28.
        capacity = effective_capacity(list(range(8)), None, physical_groups(LSCPU, set(range(32))))
        plain = thread_settings(capacity, 28, plain=True)
        names = [item["name"] for item in plain]
        self.assertEqual(names[0], "auto")
        self.assertEqual(plain[0]["threads"], 28)
        self.assertTrue(plain[0]["oversubscribed"])
        effective = next(item for item in plain if item["name"] == "effective")
        self.assertEqual(effective["threads"], 4)
        # logical 8 and small 8 are one arm with an alias, not two runs.
        logical = next(item for item in plain if item["name"] == "logical")
        self.assertIn("small", logical["aliases"])
        self.assertNotIn("small", names)
        for item in plain:
            self.assertEqual(item["threads"] % 4, 0)
        self.assertEqual(round_to_buffers(1), 4)
        self.assertNotIn("small", [item["name"] for item in thread_settings(capacity, 28, plain=False)])

    def test_each_factor_changes_exactly_one_thing(self):
        capacity = effective_capacity(list(range(8)), None, [[0, 1], [2, 3], [4, 5], [6, 7]])
        arms = factor_arms(capacity, {"identified": True, "name": "libgomp"},
                           {"supported": True, "tool": "/usr/bin/numactl", "nodes": 2})
        self.assertEqual([arm["factor"] for arm in arms],
                         ["baseline", "process-bind", "thread-bind", "numa", "omp-wait"])
        base = arms[0]
        for arm in arms[1:]:
            changed = (arm["prefix"] != base["prefix"]) + (arm["env"] != base["env"])
            self.assertEqual(changed, 1, arm)
        self.assertEqual(arms[1]["prefix"], ["taskset", "-c", "0,1,2,3,4,5,6,7"])
        self.assertEqual(arms[2]["env"], {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"})
        self.assertEqual(arms[4]["env"], {"OMP_WAIT_POLICY": "passive"})
        quiet = factor_arms(capacity, NO_OMP, NO_NUMA)
        self.assertEqual([arm["factor"] for arm in quiet], ["baseline", "process-bind", "thread-bind"])
        self.assertEqual(BLAS["MKL_NUM_THREADS"], "1")

    def test_trainer_commands_use_real_keys_and_the_resolved_frozen_path(self):
        keys = _ini_keys()
        frozen = {"path": "/tmp/oice-frozen/x/0000000099614720.bin", "sha256": "ab" * 32}
        for workload in ("plain", "full", "half"):
            overrides = trainer_overrides(workload, 12)
            argv = trainer_argv(f"14P1a-{workload}", overrides,
                                frozen if workload != "plain" else None)
            self.assertEqual(argv[:2], ["./puffer", "train"])
            flags = dict(arg[2:].split("=", 1) for arg in argv[2:])
            for key in flags:
                self.assertIn(key, keys, f"{workload}: --{key} is not a trainer key")
            self.assertNotIn("selfplay.frozen_run", flags)
            self.assertEqual(flags["vec.num_threads"], "12")
            self.assertEqual(flags["selfplay.eval_bot_games"], "0")
            if workload == "plain":
                self.assertEqual(flags["train.total_timesteps"], str(60 * BATCH))
                self.assertNotIn("selfplay.frozen_search", flags)
            else:
                self.assertEqual(flags["train.total_timesteps"], str(12 * BATCH))
                self.assertEqual(flags["selfplay.frozen_path"], frozen["path"])
                self.assertEqual(flags["selfplay.frozen_sha256"], frozen["sha256"])
                self.assertEqual(flags["vec.hist_policy_percent"], "1.0")
        self.assertEqual(trainer_overrides("full", 4)["selfplay.frozen_search"], "3,4,16,4,1")
        # ./puffer is relative: the trainer must start in the PufferLib root.
        from tools.topology_screen import TRAINER_CWD
        self.assertEqual(TRAINER_CWD, Path("third_party/PufferLib").resolve())
        self.assertTrue((TRAINER_CWD / "build.sh").is_file())
        self.assertEqual(trainer_overrides("half", 4)["selfplay.frozen_search"], "3,4,8,4,1")

    def test_plan_and_schedule(self):
        plan = prepare(list(range(16)), 32, LSCPU, omp=NO_OMP, numa=NO_NUMA, auto=28)
        self.assertFalse(plan["launch"])
        self.assertEqual(plan["cap"], {"hours": 3, "dollars": 6})
        self.assertTrue(plan["auto"]["oversubscribed"])
        ids = [arm["id"] for arm in plan["arms"]]
        self.assertEqual(ids[:2], ["search-t1", "search-t2"])
        self.assertIn("full-auto-thread-bind", ids)
        self.assertEqual(ids[-1], "pipeline")
        cells = plan["arms"][-1]["manifest"]["cells"]
        self.assertEqual([cell["games"] for cell in cells], [5, 5])
        order = schedule(plan["arms"])
        plain = [(arm["id"], rep) for arm, rep in order if arm["workload"] == "plain"]
        forward = [item for item in plain if item[1] == 0]
        backward = [item for item in plain if item[1] == 1]
        self.assertEqual([a for a, _ in forward], [a for a, _ in reversed(backward)])
        search = [(arm["id"], rep) for arm, rep in order if arm["workload"] == "search"]
        self.assertEqual(len(search), 6)
        workloads = [arm["workload"] for arm, _ in order]
        self.assertEqual(workloads.index("plain"), 6)

    def test_cap_arithmetic(self):
        self.assertEqual(cap_seconds(3, 6, 1.0), 3 * 3600)
        self.assertEqual(cap_seconds(3, 6, 4.0), 1.5 * 3600)
        self.assertEqual(cap_seconds(3, 6, 4.0, spent_hours=0.5), 3600)
        self.assertTrue(fits(3000, 600, 3600))
        self.assertFalse(fits(3100, 600, 3600))

    def test_steady_rate_skips_warmup_and_the_ladder(self):
        lines = [(0.0, "│ Steps 0.5M\n"), (1.0, "│ Steps 1.0M\n"), (2.0, "│ Steps 2.0M\n"),
                 (4.0, "│ Steps 4.0M\n"), (5.0, "bot_eval policy=0 games=1 perf=1\n"),
                 (9.0, "│ Steps 9.0M\n")]
        samples = trainer_samples(lines)
        self.assertEqual(len(samples), 4)
        self.assertAlmostEqual(steady_sps(samples, 1_000_000), 1_000_000.0)
        self.assertIsNone(steady_sps(samples[:1], 0))

    def _fake_plan(self):
        plan = prepare(list(range(16)), None, LSCPU, omp=NO_OMP, numa=NO_NUMA, auto=20)
        keep = {"plain-auto", "plain-effective", "plain-auto-thread-bind"}
        plan["arms"] = [arm for arm in plan["arms"] if arm["id"] in keep]
        return plan

    def test_run_resumes_stops_at_the_cap_and_scores_by_the_rule(self):
        speeds = {"plain-auto": [100.0, 102.0], "plain-effective": [110.0, 111.0],
                  "plain-auto-thread-bind": [103.0, 99.0]}
        calls = []

        def runner(arm, log):
            calls.append(arm["id"])
            value = speeds[arm["id"]][sum(c == arm["id"] for c in calls) - 1]
            return {"exit": 0, "seconds": 600.0, "requested": 60, "completed": 60,
                    "metric": value, "unit": "steps/s"}

        plan = self._fake_plan()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            # $6 at $3.6/h is 6000 s: 10 runs of 600 s would pass it, 6 fit.
            summary = run_plan(plan, out, rate=3.6, runner=runner)
            self.assertEqual(summary["ran"], 6)
            self.assertEqual(summary["skipped"], [])
            again = run_plan(plan, out, rate=3.6, runner=runner)
            self.assertEqual(again["ran"], 0)
            self.assertEqual(again["resumed"], 6)
            result = score(out)
            verdict = result["verdicts"]["plain"]
            self.assertEqual(verdict["verdict"], "adopt")
            self.assertEqual(verdict["arm"], "plain-effective")
            rows = {row["arm"]: row for row in result["matrix"]}
            self.assertTrue(rows["plain-auto-thread-bind"]["scored"])
            self.assertEqual(result["verdicts"]["full"]["verdict"], "no-change")

        with tempfile.TemporaryDirectory() as tmp:
            calls.clear()
            summary = run_plan(plan, Path(tmp), rate=3.0, spent_hours=1.25, runner=runner)  # 2700 s
            self.assertEqual(summary["ran"], 4)
            self.assertEqual(len(summary["skipped"]), 2)
            result = score(Path(tmp))
            self.assertEqual(result["verdicts"]["plain"]["verdict"], "no-change")

    def test_a_small_gain_or_an_overlap_is_no_change(self):
        speeds = {"plain-auto": [100.0, 104.0], "plain-effective": [103.0, 112.0],
                  "plain-auto-thread-bind": [104.5, 104.6]}
        seen = []

        def runner(arm, log):
            seen.append(arm["id"])
            return {"exit": 0, "seconds": 1.0, "requested": 60, "completed": 60,
                    "metric": speeds[arm["id"]][seen.count(arm["id"]) - 1]}

        with tempfile.TemporaryDirectory() as tmp:
            run_plan(self._fake_plan(), Path(tmp), rate=1.0, runner=runner)
            self.assertEqual(score(Path(tmp))["verdicts"]["plain"]["verdict"], "no-change")

    def test_smoke_runs_the_search_arm_and_refuses_the_trainer(self):
        from tools.topology_screen import smoke
        smoke()


if __name__ == "__main__":
    unittest.main()
