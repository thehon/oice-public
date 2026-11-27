"""16.11a. The short Thunder2021 scorer on fixture blocks: status order, interval hand-checks, and every identity,
count, timing and host refusal. Fixtures only; no verdict."""
from __future__ import annotations

import copy
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("score1611", ROOT / "eval/research/16.11/score.py")
score = importlib.util.module_from_spec(spec)
spec.loader.exec_module(score)
FREEZE = json.loads((ROOT / "eval/research/16.11/freeze.example.json").read_text())
FREEZE_SHA = "f" * 64
SD = 102  # per-game total = base +/- 102, so every round margin is an integer


def pattern(base, n):
    return [base + (SD if i % 2 == 0 else -SD) for i in range(n)]


def game_row(total, seat=0, rounds=3, with_sum=True):
    out = []
    for k in range(rounds):
        hp = [0, 0]
        hp[seat], hp[1 - seat] = 200 + total // rounds, 200
        out.append({"round_index": k, "remaining_hps": hp, "elapsed_frames": 1800})
    row = {"self_index": seat, "round_results": out}
    if with_sum:
        row["hp_diff_sum"] = float(total)
    return row


def write_cell(root, freeze, role, margins, *, late=(2, 1000), host="host-a", sha=FREEZE_SHA, mods=None):
    """One cell exactly as the driver leaves it. `mods` edits the pieces before they are written."""
    cell, backend = freeze["cells"][role], freeze["backend"]
    arm = freeze["arms"][cell["arm"]]
    name = cell["name"]
    setup = {k: backend[k] for k in ("action_repeat", "delay", "honest", "round_frames", "rounds", "search",
                                     "search_lead", "search_threads")}
    report = {
        "policy": {"weights_sha256": arm["weights_sha256"], "sidecar_sha256": arm["sidecar_sha256"],
                   "seeds": [cell["seed"]]},
        "opponent": {"jar_ai": "Thunder2021", "jar_sha256": freeze["opponent"]["jar_sha256"]},
        "run": {"input_sync": False, "seat": backend["seat"], "seed": cell["seed"]},
        "setup": dict(setup, episodes=cell["games"], c1="ZEN", c2="ZEN", seeds=[cell["seed"]]),
        "latency": {"n": late[1], "over_16_67_ms": late[0], "p50_ms": 0.5, "p99_ms": 12.0, "max_ms": 90.0}}
    manifest = {"fingerprint": {"setup": dict(setup, c1="ZEN", c2="ZEN", input_sync=False, seat=backend["seat"],
                                              seed=cell["seed"])}}
    record = {"cell": name, "manifest_sha256": sha, "exit": 0, "start_utc": "2026-11-20T10:00:00Z",
              "end_utc": "2026-11-20T10:30:00Z", "elapsed_s": 1800.0, "host": {"id": host}}
    rows = [game_row(m, backend["seat"]) for m in margins]
    parts = {"report": report, "manifest": manifest, "record": record, "rows": rows}
    if mods:
        mods(parts)
    (root / "reports").mkdir(exist_ok=True)
    (root / "cells").mkdir(exist_ok=True)
    (root / "ck" / name).mkdir(parents=True, exist_ok=True)
    if parts["report"] is not None:
        (root / "reports" / f"{name}.json").write_text(json.dumps(parts["report"]))
    if parts["manifest"] is not None:
        (root / "ck" / name / "Thunder2021.manifest.json").write_text(json.dumps(parts["manifest"]))
    if parts["record"] is not None:
        (root / "cells" / f"{name}.json").write_text(json.dumps(parts["record"]))
    if parts["rows"] is not None:
        (root / "ck" / name / "Thunder2021.jsonl").write_text("".join(json.dumps(r) + "\n" for r in parts["rows"]))


def block(tmp, *, cand_base=48, ship_base=300, cand_late=(5, 1000), ship_late=(5, 1000), timing_late=(0, 1000),
          timing=True, ship=True, candidate=True, mods=None, freeze=FREEZE):
    root = Path(tmp)
    mods = mods or {}
    if timing:
        write_cell(root, freeze, "timing", pattern(ship_base, 10), late=timing_late, mods=mods.get("timing"))
    if ship:
        write_cell(root, freeze, "ship", pattern(ship_base, 24), late=ship_late, mods=mods.get("ship"))
    if candidate:
        write_cell(root, freeze, "candidate", pattern(cand_base, 24), late=cand_late, mods=mods.get("candidate"))
    return root


def run(root, freeze=FREEZE):
    return score.score_block(freeze, root, FREEZE_SHA)


class StatusTests(unittest.TestCase):
    def test_a_large_collapse_stops(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = run(block(tmp, cand_base=-600))
        self.assertEqual(out["status"], "STOP")
        self.assertTrue(out["fixture"])
        self.assertLess(out["candidate_minus_ship"]["upper_one_sided"], -200)

    def test_the_interval_is_the_hand_computed_welch_and_the_bound_is_strict_either_side(self):
        # Both arms are base +/- 102 over 24 games: variance 24*102^2/23, se^2 = variance/12, df = 46, and the
        # critical t values at 46 df are 1.67866 (one-sided 95%) and 2.01290 (two-sided 95%).
        variance = 24 * SD ** 2 / 23
        se = math.sqrt(variance / 12)
        for cand_base, status in ((48, "STOP"), (51, "ADVANCE")):
            with self.subTest(cand_base=cand_base), tempfile.TemporaryDirectory() as tmp:
                out = run(block(tmp, cand_base=cand_base))
            diff = cand_base - 300
            bounds = out["candidate_minus_ship"]
            self.assertAlmostEqual(bounds["diff"], diff)
            self.assertAlmostEqual(bounds["se"], se, places=6)
            self.assertAlmostEqual(bounds["df"], 46.0, places=6)
            self.assertAlmostEqual(bounds["upper_one_sided"], diff + 1.67866 * se, places=2)
            self.assertAlmostEqual(bounds["lower_two_sided"], diff - 2.01290 * se, places=2)
            self.assertAlmostEqual(bounds["upper_two_sided"], diff + 2.01290 * se, places=2)
            self.assertEqual(out["status"], status)
        self.assertLess(-252 + 1.67866 * se, -200)
        self.assertGreater(-249 + 1.67866 * se, -200)

    def test_a_candidate_that_matches_the_ship_advances_and_reports_the_arms(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = run(block(tmp, cand_base=300))
        self.assertEqual(out["status"], "ADVANCE")
        cand = out["cells"]["candidate"]
        self.assertEqual((cand["games"], cand["M"]), (24, 300.0))
        self.assertEqual(cand["round_majority"], {"wins": 24, "losses": 0, "draws": 0})
        self.assertEqual((cand["late_numerator"], cand["late_denominator"]), (5, 1000))
        self.assertEqual(cand["latency_ms"]["p99_ms"], 12.0)
        self.assertEqual(cand["record"]["start_utc"], "2026-11-20T10:00:00Z")

    def test_zero_variance_in_both_arms_uses_the_difference_itself(self):
        def flat(total):
            def edit(parts):
                parts["rows"] = [game_row(total) for _ in range(24)]
            return edit
        with tempfile.TemporaryDirectory() as tmp:
            out = run(block(tmp, mods={"ship": flat(300), "candidate": flat(60)}))
            self.assertEqual(out["candidate_minus_ship"]["upper_one_sided"], -240)
            self.assertEqual(out["status"], "STOP")
        with tempfile.TemporaryDirectory() as tmp:
            out = run(block(tmp, mods={"ship": flat(300), "candidate": flat(120)}))
            self.assertEqual((out["candidate_minus_ship"]["se"], out["status"]), (0.0, "ADVANCE"))


class TimingTests(unittest.TestCase):
    def test_the_ship_timing_check_outside_its_bound_is_invalid_even_when_the_scored_cells_were_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = run(block(tmp, timing_late=(2, 1000), ship=False, candidate=False))
        self.assertEqual(out["status"], "INVALID_TIMING")
        self.assertIn("timing", out["reasons"][0])
        self.assertFalse(out["timing"]["timing"]["within"])

    def test_the_bound_itself_is_within_and_one_late_frame_more_is_not(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run(block(tmp, timing_late=(1, 1000), cand_base=300))["status"], "ADVANCE")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run(block(tmp, timing_late=(2, 1000)))["status"], "INVALID_TIMING")

    def test_a_scored_arm_over_one_percent_is_invalid_and_outranks_a_collapse(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = run(block(tmp, cand_late=(11, 1000), cand_base=-600))
        self.assertEqual(out["status"], "INVALID_TIMING")
        self.assertIn("candidate", out["reasons"][0])
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run(block(tmp, ship_late=(11, 1000)))["status"], "INVALID_TIMING")
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(run(block(tmp, cand_late=(10, 1000), cand_base=300))["status"], "ADVANCE")

    def test_empty_or_unusable_latency_is_partial_never_zero_percent(self):
        for late in ((0, 0), (5, 3), (-1, 10)):
            with self.subTest(late=late), tempfile.TemporaryDirectory() as tmp:
                out = run(block(tmp, cand_late=late))
            self.assertEqual(out["status"], "PARTIAL")
            self.assertIn("latency", " ".join(out["reasons"]))

        def drop(parts):
            del parts["report"]["latency"]
        with tempfile.TemporaryDirectory() as tmp:
            out = run(block(tmp, mods={"candidate": drop}))
        self.assertEqual(out["status"], "PARTIAL")


class PartialTests(unittest.TestCase):
    def partial(self, mods=None, **kwargs):
        with tempfile.TemporaryDirectory() as tmp:
            out = run(block(tmp, mods=mods, **kwargs))
        self.assertEqual(out["status"], "PARTIAL", out.get("reasons"))
        return out

    def test_absent_cells_are_partial(self):
        self.partial(candidate=False)
        self.partial(ship=False)
        out = self.partial(timing=False)
        self.assertIn("timing", out["reasons"][0])
        self.partial(timing=False, ship=False, candidate=False)

    def test_a_short_cell_is_partial_and_not_scored(self):
        def short(parts):
            parts["rows"] = parts["rows"][:23]
        out = self.partial({"candidate": short})
        self.assertIn("23 of 24", out["reasons"][0])
        self.assertNotIn("candidate_minus_ship", out)

    def test_wrong_identity_hash_seed_seat_setup_and_input_sync_are_rejected(self):
        def report(path, value):
            def edit(parts):
                node = parts["report"]
                for key in path[:-1]:
                    node = node[key]
                node[path[-1]] = value
            return edit
        cases = {
            "checkpoint hash": report(("policy", "weights_sha256"), FREEZE["arms"]["ship"]["weights_sha256"]),
            "sidecar hash": report(("policy", "sidecar_sha256"), "0" * 64),
            "jar hash": report(("opponent", "jar_sha256"), "0" * 64),
            "opponent": report(("opponent", "jar_ai"), "MctsAi23i"),
            "input sync": report(("run", "input_sync"), True),
            "report seat": report(("run", "seat"), 1),
            "seed": report(("run", "seed"), 1),
            "search": report(("setup", "search"), "3,4,32"),
            "episodes": report(("setup", "episodes"), 100),
            "rounds": report(("setup", "rounds"), 1),
        }
        for name, edit in cases.items():
            with self.subTest(name):
                self.partial({"candidate": edit})

    def test_a_game_played_from_the_wrong_seat_or_with_a_wrong_round_count_is_rejected(self):
        def seat(parts):
            parts["rows"][3] = game_row(300, seat=1)

        def rounds(parts):
            parts["rows"][3] = game_row(300, rounds=2)

        def forged(parts):
            parts["rows"][3]["hp_diff_sum"] = 9999.0
        for name, edit in (("seat", seat), ("rounds", rounds), ("forged sum", forged)):
            with self.subTest(name):
                out = self.partial({"ship": edit})
                self.assertIn("game 3", " ".join(out["reasons"]))

    def test_the_manifest_fingerprint_must_agree_with_the_freeze(self):
        def edit(parts):
            parts["manifest"]["fingerprint"]["setup"]["seat"] = 1
        self.partial({"candidate": edit})

    def test_absent_timestamps_a_wrong_manifest_hash_a_failed_exit_and_a_new_host_are_partial(self):
        def drop(key):
            def edit(parts):
                del parts["record"][key]
            return edit

        def put(key, value):
            def edit(parts):
                parts["record"][key] = value
            return edit
        cases = {
            "no start": drop("start_utc"), "no end": drop("end_utc"), "no elapsed": drop("elapsed_s"),
            "bad timestamp": put("start_utc", "yesterday"), "manifest hash": put("manifest_sha256", "1" * 64),
            "exit": put("exit", 1), "no host": put("host", {}), "other cell": put("cell", "R-X-Thunder2021"),
            "different host": put("host", {"id": "host-b"}),
        }
        for name, edit in cases.items():
            with self.subTest(name):
                self.partial({"candidate": edit})

    def test_a_missing_cell_record_or_report_is_partial(self):
        for key in ("record", "report", "manifest", "rows"):
            def drop(parts, key=key):
                parts[key] = None
            with self.subTest(key):
                self.partial({"ship": drop})

    def test_timing_check_that_is_incomplete_cannot_clear_the_block(self):
        def short(parts):
            parts["rows"] = parts["rows"][:9]
        self.partial({"timing": short})


class FreezeTests(unittest.TestCase):
    def test_the_example_is_a_valid_fixture_freeze(self):
        self.assertEqual(score.check_freeze(copy.deepcopy(FREEZE)), FREEZE)
        self.assertTrue(FREEZE["fabricated"])
        self.assertEqual({r: (c["games"], c["max_late_share"]) for r, c in FREEZE["cells"].items()},
                         {"timing": (10, 0.001), "ship": (24, 0.01), "candidate": (24, 0.01)})
        self.assertEqual(FREEZE["stop"], {"one_sided_level": 0.95, "upper_bound_below": -200.0})

    def test_a_malformed_freeze_is_refused(self):
        bad = {
            "unknown key": lambda f: f.update(extra=1),
            "other opponent": lambda f: f["opponent"].update(jar_ai="ERHEA_PI"),
            "input synced": lambda f: f["backend"].update(input_sync=True),
            "same checkpoint": lambda f: f["arms"]["candidate"].update(
                weights_sha256=f["arms"]["ship"]["weights_sha256"]),
            "bad hash": lambda f: f["opponent"].update(jar_sha256="xyz"),
            "unequal arms": lambda f: f["cells"]["candidate"].update(games=12),
            "unequal seeds": lambda f: f["cells"]["candidate"].update(seed=1),
            "same cell name": lambda f: f["cells"]["candidate"].update(name=f["cells"]["ship"]["name"]),
            "timing arm": lambda f: f["cells"]["timing"].update(arm="candidate"),
            "one game": lambda f: f["cells"]["timing"].update(games=1),
            "stop level": lambda f: f["stop"].update(one_sided_level=0.9),
        }
        for name, change in bad.items():
            freeze = copy.deepcopy(FREEZE)
            change(freeze)
            with self.subTest(name), self.assertRaises(score.FreezeRefused):
                score.check_freeze(freeze)

    def test_the_cli_prints_the_status_and_exits_by_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            freeze_path = Path(tmp) / "freeze.json"
            freeze_path.write_text(json.dumps(FREEZE))
            (Path(tmp) / "a").mkdir()
            root = block(Path(tmp) / "a", cand_base=300)
            sha = score.freeze_hash(freeze_path)
            # the fixture cells carry FREEZE_SHA; rewrite their records with the file's real hash
            for record in (root / "cells").glob("*.json"):
                data = json.loads(record.read_text())
                data["manifest_sha256"] = sha
                record.write_text(json.dumps(data))
            self.assertEqual(score.main([str(freeze_path), str(root)]), 0)
            (root / "cells" / "R-K-Thunder2021.json").unlink()
            self.assertEqual(score.main([str(freeze_path), str(root)]), 2)
            self.assertEqual(score.main([str(freeze_path), str(Path(tmp) / "nothing")]), 2)


if __name__ == "__main__":
    unittest.main()
