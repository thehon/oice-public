"""Task 16.0b. Guard wrapper: off is identical, the log is present, the readers."""
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from tools import guard_mismatch as gm

ROOT = Path(__file__).resolve().parent.parent
BIN = ROOT / "engine/build/env_eval"
SHIP = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
S32 = ROOT / "eval/bridge_checkpoints/s32-exp-ship-s94/0000000099614720.bin"
ENV = os.environ | {"LD_LIBRARY_PATH": str(ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib")}


def play(*extra, episodes=2, search=False):
    argv = [str(BIN), "--policy", "checkpoint", "--weights", str(SHIP), "--opponent-weights", str(S32),
            "--episodes", str(episodes), "--seed", "7", "--seat", "0", "--rounds", "1",
            "--round-frames", "240", "--delay", "14", "--print-rounds"]
    if search:
        argv += ["--search", "3,4,16", "--honest", "4", "--search-threads", "1", "--search-lead", "1"]
    result = subprocess.run(argv + list(extra), cwd=ROOT, text=True, capture_output=True, env=ENV,
                            check=False)
    return result


def scrub(text):
    # search wall times differ run to run: the LEAD line and the last field of
    # an episode line (milliseconds per decision). Every other byte must match.
    out = []
    for line in text.splitlines():
        if line.startswith(("LEAD ", "THREAT ")):
            continue
        if line[:1].isdigit():
            line = " ".join(line.split()[:-1])
        out.append(line)
    return "\n".join(out)


@unittest.skipUnless(BIN.is_file() and SHIP.is_file() and S32.is_file(), "needs env_eval and the checkpoints")
class OffIsIdenticalTest(unittest.TestCase):
    def _compare(self, search):
        base = play(search=search)
        self.assertEqual(base.returncode, 0, base.stderr[-300:])
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "g.jsonl"
            g0 = play("--guard-wrapper", "G0", "--guard-log", str(log), search=search)
            self.assertEqual(g0.returncode, 0, g0.stderr[-300:])
            self.assertEqual(scrub(g0.stdout), scrub(base.stdout))
            rows = gm.read_log(log)
        self.assertTrue(rows)
        self.assertFalse(any(r["override"] for r in rows))
        self.assertEqual({r["hold"] for r in rows}, {-1})
        self.assertEqual({r["info"] for r in rows}, {0})

    def test_g0_with_the_log_on_matches_no_flag_plain(self):
        self._compare(False)

    def test_g0_with_the_log_on_matches_no_flag_searched(self):
        self._compare(True)

    def test_a_wrapper_without_a_log_or_a_log_without_a_wrapper_is_refused(self):
        self.assertEqual(play("--guard-wrapper", "G1").returncode, 2)
        self.assertEqual(play("--guard-log", "/tmp/never.jsonl").returncode, 2)
        self.assertEqual(play("--guard-range-margin", "40").returncode, 2)
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(play("--guard-wrapper", "G0", "--guard-range-margin", "40",
                                  "--guard-log", f"{tmp}/g").returncode, 2)
            self.assertEqual(play("--guard-wrapper", "G3", "--guard-log", f"{tmp}/g").returncode, 2)
            self.assertEqual(play("--guard-wrapper", "G1", "--guard-range-margin", "401",
                                  "--guard-log", f"{tmp}/g").returncode, 2)

    def test_g1_and_g2_write_one_record_per_decision_and_hold_a_key(self):
        with tempfile.TemporaryDirectory() as tmp:
            for mode in ("G1", "G2"):
                log = Path(tmp) / f"{mode}.jsonl"
                result = play("--guard-wrapper", mode, "--guard-range-margin", "400",
                              "--guard-log", str(log))
                self.assertEqual(result.returncode, 0, result.stderr[-300:])
                rows = gm.read_log(log)
                self.assertEqual(len(rows), 2 * 240 // 4)
                self.assertEqual(set(rows[0]), {"episode", "tick", "game_tick", "intended", "info",
                                                "override", "hold", "control", "resolved"})
                held = [r for r in rows if r["override"]]
                self.assertTrue(held, mode)
                self.assertTrue(all(r["hold"] in (16 | 32, 16 | 64, 32, 64) for r in held))
                self.assertTrue(all(len(r["resolved"]) <= 6 for r in rows))

    def test_the_wrapped_and_the_plain_run_differ(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = play()
            wrapped = play("--guard-wrapper", "G2", "--guard-range-margin", "400",
                           "--guard-log", f"{tmp}/g.jsonl")
        self.assertNotEqual(scrub(base.stdout), scrub(wrapped.stdout))

    def test_a_wrapped_searched_run_completes_with_the_catch_up_self_consistent(self):
        # search_catch-up misses or clock mismatches make env_eval exit 1
        with tempfile.TemporaryDirectory() as tmp:
            result = play("--guard-wrapper", "G2", "--guard-range-margin", "40",
                          "--guard-log", f"{tmp}/g.jsonl", search=True)
        self.assertEqual(result.returncode, 0, result.stderr[-400:])


class ConstantTest(unittest.TestCase):
    def test_the_compiled_contact_range_is_the_measured_one(self):
        header = (ROOT / "engine/fice_guard.h").read_text(encoding="utf-8")
        compiled = int(re.search(r"#define FICE_GUARD_POKE_CONTACT (\d+)", header).group(1))
        measured = json.loads((ROOT / "eval/research/16.0a/contact_range.json").read_text())["poke_contact"]
        self.assertEqual(compiled, measured)


class MismatchTest(unittest.TestCase):
    STAND_B = gm.ISSUABLE.index("STAND_B")

    def _row(self, tick, intended, override=False, resolved=None, control=1):
        return {"episode": 0, "tick": tick, "game_tick": tick, "intended": intended,
                "info": 8 if override else 0, "override": override, "hold": 48 if override else -1,
                "control": control, "resolved": resolved}

    def test_table_matches_the_engine(self):
        self.assertEqual(len(gm.ISSUABLE), 42)
        self.assertEqual(gm.ISSUABLE[self.STAND_B], "STAND_B")
        self.assertEqual(gm.NOMINAL[self.STAND_B], gm.ACTION_ID["STAND_B"])

    def test_executed_and_resolved_elsewhere(self):
        ok = [1, 1, gm.ACTION_ID["STAND_B"], gm.ACTION_ID["STAND_B"], 1, 1]
        bad = [1, 1, gm.ACTION_ID["STAND_D_DB_BA"], 1, 1, 1]
        rows = [self._row(0, self.STAND_B, resolved=ok), self._row(4, self.STAND_B, resolved=bad)]
        out = gm.mismatch(rows)
        self.assertEqual((out["passed_considered"], out["mismatch"]), (2, 1))
        self.assertEqual(out["by_intended"], {"STAND_B": [2, 1]})

    def test_overridden_neutral_uncontrolled_and_incomplete_are_left_out(self):
        win = [1] * 6
        rows = [
            self._row(0, self.STAND_B, override=True, resolved=win),
            self._row(4, 0, resolved=win),
            self._row(8, self.STAND_B, resolved=win, control=0),
            self._row(12, self.STAND_B, resolved=[None] * 6),
        ]
        out = gm.mismatch(rows)
        self.assertEqual((out["overridden"], out["passed"], out["passed_considered"]), (1, 3, 0))
        self.assertEqual(out["incomplete"], 1)

    def test_the_after_hold_channel_is_the_decision_after_an_override(self):
        wrong = [1] * 6
        rows = [
            self._row(0, 0, override=True, resolved=wrong),
            self._row(4, self.STAND_B, resolved=wrong),
            self._row(8, self.STAND_B, resolved=wrong),
        ]
        out = gm.mismatch(rows)
        self.assertEqual((out["after_hold_considered"], out["after_hold_mismatch"]), (1, 1))
        self.assertEqual((out["passed_considered"], out["mismatch"]), (2, 2))
        shown = gm.rates(out)
        self.assertEqual(shown["after_hold_mismatch_rate"], 1.0)

    def test_bridge_rows_use_game_round_tick(self):
        row = {"game": 1, "round": 0, "tick": 4, "intended": self.STAND_B, "info": 0,
               "override": False, "hold": None, "control": 1,
               "resolved": [gm.ACTION_ID["STAND_B"]] * 6}
        self.assertEqual(gm.mismatch([row])["mismatch"], 0)

    def test_merge_adds_counts(self):
        a = gm.mismatch([self._row(0, self.STAND_B, resolved=[1] * 6)])
        total = gm.merge([a, a])
        self.assertEqual(total["mismatch"], 2)
        self.assertEqual(total["by_intended"]["STAND_B"], [2, 2])


class PlumbingTest(unittest.TestCase):
    def test_eval_cell_command_carries_the_flags_only_when_asked(self):
        import sys
        sys.path.insert(0, str(ROOT / "tools"))
        import eval_cell
        base = eval_cell.command(Path("b"), Path("w"), Path("o"), 2, 1, 0, None, None, None, None)
        self.assertNotIn("--guard-wrapper", base)
        wrapped = eval_cell.command(Path("b"), Path("w"), Path("o"), 2, 1, 0, None, None, None, None,
                                    None, "G1", 40, Path("g.jsonl"))
        self.assertEqual(wrapped[wrapped.index("--guard-wrapper") + 1], "G1")
        self.assertEqual(wrapped[wrapped.index("--guard-range-margin") + 1], "40")
        self.assertEqual(wrapped[:len(base)], base)

    def test_the_bridge_fingerprint_changes_only_when_wrapped(self):
        from tools.eval_bridge import experiment_fingerprint
        kw = dict(opponent="Thunder2021", weights=None, opponent_weights=None, jar_sha256="x",
                  c1="ZEN", c2="ZEN", rounds=3, round_frames=3600, action_repeat=4, delay=14,
                  seat=0, seed=1, search=None, opponent_search=None, honest=None,
                  search_threads=None, search_lead=None, input_sync=True, opponent_state=None)
        off = experiment_fingerprint(**kw)
        self.assertEqual(off, experiment_fingerprint(**kw, guard_wrapper=None, guard_margin=0))
        self.assertNotIn("guard_wrapper", off["setup"])
        on = experiment_fingerprint(**kw, guard_wrapper="G2", guard_margin=40)
        self.assertEqual((on["setup"]["guard_wrapper"], on["setup"]["guard_margin"]), ("G2", 40))
        self.assertNotEqual(off, on)


if __name__ == "__main__":
    unittest.main()
