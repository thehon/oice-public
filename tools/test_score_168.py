"""16.8. The scorer on fabricated cells: m2's three items each failing alone, PARTIAL, and m1's late-decision report."""
from __future__ import annotations

import gzip
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("score168", ROOT / "eval/research/16.8/score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)


def results(path: Path, level, n=100, outcome="win"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps({"hp_diff_sum": float(level + (i % 7) - 3), "match_outcome": outcome}) + "\n"
                            for i in range(n)))


def rep(root: Path, cell, late):
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports" / f"{cell}.json").write_text(json.dumps(
        {"latency": {"n": 10000, "over_16_67_ms": int(10000 * late), "p99_ms": 9.0, "p50_ms": 4.0, "max_ms": 30.0}}))


def sim_cell(root: Path, arm, fam, seat, level, cut=None):
    cell = root / "ck" / f"M2sim-{arm}-{fam}-{seat}"
    cell.mkdir(parents=True)
    (cell / "checkpoint.jsonl").write_text("".join(json.dumps({"hp_diff_sum": level + (i % 5)}) + "\n" for i in range(200)))
    header = {"seat": 0}
    if cut:
        header["search_deadline"] = {"decisions": 1000, "cut": cut, "none": 0, "rounds": 3000}
    (cell / "header.json").write_text(json.dumps(header))


class M2(unittest.TestCase):
    def build(self, tmp: Path, t_gap=0, t_quiet_late=0.001, t_loaded_late=0.004, s_loaded_late=0.03, sim_gap=0,
              drop=False):
        rt, sim = tmp / "rt", tmp / "sim"
        for mode in ("quiet", "loaded"):
            for bot in score.BOTS:
                for arm in ("S", "T"):
                    cell = f"M2-{mode}-{arm}-{bot}"
                    level = 100 + (t_gap if arm == "T" else 0)
                    results(rt / "ck" / cell / f"{bot}.jsonl", level)
                    late = {("quiet", "S"): 0.01, ("quiet", "T"): t_quiet_late,
                            ("loaded", "S"): s_loaded_late, ("loaded", "T"): t_loaded_late}[(mode, arm)]
                    if not (drop and cell == "M2-loaded-T-ERHEA_PI"):
                        rep(rt, cell, late)
        for arm in ("S", "T"):
            for fam in score.FAMS:
                for seat in ("p1", "p2"):
                    sim_cell(sim, arm, fam, seat, 50 + (sim_gap if arm == "T" else 0), cut=40 if arm == "T" else None)
        return rt, sim

    def run_case(self, **kw):
        with tempfile.TemporaryDirectory() as d:
            rt, sim = self.build(Path(d), **kw)
            return score.m2(rt, sim)

    def test_adopt(self):
        out = self.run_case()
        self.assertEqual(out["verdict"], "ADOPT T")
        self.assertAlmostEqual(out["items"]["3 simulator"]["cut_share"], 0.04)

    def test_each_item_fails_alone(self):
        self.assertIn("1 quiet bots", self.run_case(t_gap=-80)["verdict"])
        self.assertIn("1 quiet bots", self.run_case(t_quiet_late=0.01)["verdict"])
        self.assertIn("2 loaded bots", self.run_case(t_loaded_late=0.02)["verdict"])
        self.assertIn("2 loaded bots", self.run_case(t_loaded_late=0.004, s_loaded_late=0.003)["verdict"])  # not below S
        self.assertIn("3 simulator", self.run_case(sim_gap=-80)["verdict"])

    def test_partial(self):
        self.assertTrue(self.run_case(drop=True)["verdict"].startswith("PARTIAL"))


def timing_row(game, rnd, tick, late, rollout=5.0, me=0, opp=0, begin=True):
    return {"game": game, "round": rnd, "tick": tick, "fn": tick - 14, "pre_ns": 200_000, "decide_ns": 8_000_000,
            "post_ns": 300_000, "total_ns": 18_000_000 if late else 9_000_000, "late": int(late),
            "begin": {"pre_ns": 250_000, "call_ns": 100_000} if begin else None,
            "buckets": {"total": 20.0 if late else 9.0, "live": 0.3, "belief": 0.4, "rebuild": 1.0,
                        "rollout_wall": rollout, "forward": 3.0, "self": 0.0, "opp": 0.0, "step": 1.0, "bind": 0.5,
                        "rounds": 16, "candidates": 4, "cut": 0, "fallback": 0},
            "state": {"me": me, "opp": opp, "distance": 90, "projectiles": 0, "energy": [0, 0], "frames_left": 100}}


class M1(unittest.TestCase):
    def test_late_decisions_and_D(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for bot in ("BlackMamba", "Thunder2021"):
                for place in ("a", "b"):
                    cell = f"M1-{bot}-{place}"
                    results(root / "ck" / cell / f"{bot}.jsonl", -100)
                    rep(root, cell, 0.01)
                    rows = []
                    for k in range(400):
                        late = k % 20 == 0
                        rows.append(timing_row(0, 0, 16 + 4 * k, late, rollout=14.0 if late else 5.0,
                                               me=2 if late else 0))
                    (root / "timing").mkdir(exist_ok=True)
                    with gzip.open(root / "timing" / f"{cell}.jsonl.gz", "wt") as handle:
                        handle.write("".join(json.dumps(r) + "\n" for r in rows))
            out = score.m1(root)
        cell = out["cells"]["M1-BlackMamba-a"]
        self.assertEqual(cell["late_decisions"], 20)
        self.assertEqual(cell["largest_excess"], "rollout_wall")
        self.assertIn("AIR/STAND", cell["late_by_state"])
        self.assertEqual(cell["decision_gaps"], {4: 399})
        self.assertAlmostEqual(cell["overhead_ms"]["p99_9"], 0.55)
        self.assertEqual(cell["D_from_this_cell"], 15)  # floor(16.67 - 0.55 - 1)
        self.assertEqual(out["D_from_pooled"], 15)
        self.assertEqual(out["partial"], [])


if __name__ == "__main__":
    unittest.main()
