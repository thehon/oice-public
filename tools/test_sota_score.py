import copy
import importlib.util
import json
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tools/fixtures/sota"
sys.path.insert(0, str(ROOT))


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


S = load("eval/research/18.0/sota_score.py", "sota_score")
REAL = json.loads((FIX / "R-S-Thunder2021.json").read_text())


def report(bot, wr=0.97, m=300.0, over=10, decisions=500000, n=100):
    r = copy.deepcopy(REAL)
    r["opponent"]["jar_ai"] = bot
    r["results"]["match_win_rate"].update(value=wr, n=n)
    r["results"]["hp_differential"]["mean"] = m
    r["latency"].update(over_16_67_ms=over, n=decisions)
    return r


def suite(**over):
    out = {b: report(b) for b in S.HELD_IN_BOTS}
    for b, kw in over.items():
        out[b] = report(b, **kw)
    return out


class Base(unittest.TestCase):
    def dir(self, reports, names=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for i, (bot, rep) in enumerate(reports.items()):
            (Path(tmp.name) / (names[bot] if names else f"R-S-cell{i}.json")).write_text(json.dumps(rep))
        return tmp.name

    def run_score(self, reports, **kw):
        return S.score(self.dir(reports), **kw)


class Verdicts(Base):
    def test_passing_suite_is_confirmed(self):
        out = self.run_score(suite())
        self.assertEqual(out["verdict"], "CONFIRMED", out["reasons"])

    def test_relative_minus_50_rule_is_retired(self):
        base = self.dir(suite(Thunder2021=dict(m=453.0, wr=0.98)))
        out = S.score(self.dir(suite(Thunder2021=dict(m=230.0, wr=0.91))), base_dir=base)
        self.assertEqual(out["verdict"], "CONFIRMED", out["reasons"])
        self.assertAlmostEqual(out["cand_minus_base"]["Thunder2021"]["M"], -223.0)

    def test_tier_a_floor_failures_name_the_bot(self):
        for kw in (dict(m=180.0), dict(wr=0.85)):
            out = self.run_score(suite(Thunder2021=kw))
            self.assertEqual(out["verdict"], "NOT CONFIRMED")
            self.assertTrue(any("Tier A floor Thunder2021" in r for r in out["reasons"]))

    def test_tier_b_win_rate_names_the_bot(self):
        out = self.run_score(suite(JayBot_GM=dict(wr=0.92)))
        self.assertEqual(out["verdict"], "NOT CONFIRMED")
        self.assertTrue(any("JayBot_GM" in r and "Tier B" in r for r in out["reasons"]))

    def test_late_share_names_latency(self):
        out = self.run_score(suite(RHEA_PI=dict(over=4000)))
        self.assertEqual(out["verdict"], "NOT CONFIRMED")
        self.assertTrue(any(r.startswith("latency RHEA_PI") for r in out["reasons"]))

    def test_missing_bot_or_short_cell_is_partial(self):
        reports = suite()
        del reports["MctsAi23i"]
        self.assertEqual(self.run_score(reports)["verdict"], "PARTIAL")
        self.assertEqual(self.run_score(suite(TeraThunder=dict(n=49)))["verdict"], "PARTIAL")

    def test_two_reports_for_one_bot_refused(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for i in range(2):
            (Path(tmp.name) / f"c{i}.json").write_text(json.dumps(report("RHEA_PI")))
        with self.assertRaises(SystemExit):
            S.score(tmp.name)

    def test_bot_comes_from_the_report_not_the_file_name(self):
        reports = suite()
        names = {b: f"{i}-R-S-Thunder2021.json" for i, b in enumerate(reports)}
        out = S.score(self.dir(reports, names))
        self.assertEqual(out["verdict"], "CONFIRMED")


class RealFixture(Base):
    def test_paths_on_a_real_16_12_report(self):
        c = S.cell(REAL)
        self.assertEqual((c["n"], c["match_win_rate"], c["M"]), (100, 0.98, 453.43))
        self.assertAlmostEqual(c["late_share"], 97 / 483973)

    def test_m_equals_the_16_12_scorer_helper(self):
        base = load("eval/research/16.10/score.py", "score1610")
        games = base.jar(FIX / "R-S-Thunder2021.games.jsonl", 0)
        self.assertAlmostEqual(S.cell(REAL)["M"], statistics.fmean(games), places=6)


class Refusals(Base):
    def test_blackmamba_in_report_is_refused(self):
        reports = suite()
        reports["Thunder2021"]["opponent"]["jar_ai"] = "BlackMamba"
        with self.assertRaises(SystemExit) as cm:
            self.run_score(reports)
        self.assertEqual(cm.exception.code, 2)

    def test_cli_exits_nonzero_for_blackmamba(self):
        cmd = [sys.executable, str(ROOT / "eval/research/18.0/sota_score.py"), "--out", "/dev/null"]
        for extra in (["--cand-dir", "x/BlackMamba"], ["--cand-dir", "x", "--base-dir", "blackmamba"]):
            p = subprocess.run(cmd + extra, capture_output=True, text=True)
            self.assertEqual(p.returncode, 2)
            self.assertIn("BlackMamba", p.stderr)

    def test_cli_end_to_end(self):
        d = self.dir(suite())
        out = Path(d) / "o" / "out.json"
        out.parent.mkdir()
        p = subprocess.run([sys.executable, str(ROOT / "eval/research/18.0/sota_score.py"), "--cand-dir", d,
                            "--out", str(out)], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(json.loads(out.read_text())["verdict"], "CONFIRMED")
        self.assertIn("| Thunder2021 |", p.stdout)


class Extras(Base):
    def test_exploit_paired_and_welch(self):
        rows = lambda ms: [{"seed": i, "attacker_M_seat0": m, "attacker_M_seat1": m + 10} for i, m in enumerate(ms)]
        tmp = Path(self.dir({}))
        c, b = tmp / "c.json", tmp / "b.json"
        c.write_text(json.dumps(rows([100, 120, 90])))
        b.write_text(json.dumps(rows([200, 230, 150])))
        out = self.run_score(suite(), exploit=str(c), base_exploit=str(b))["exploitability"]
        self.assertEqual(out["cand_minus_base"]["method"], "paired by seed")
        self.assertAlmostEqual(out["cand_minus_base"]["mean_ci"][0], -90.0)
        self.assertAlmostEqual(out["cand_max"], 125.0)
        b.write_text(json.dumps(rows([200, 230, 150, 160])))
        out = self.run_score(suite(), exploit=str(c), base_exploit=str(b))["exploitability"]
        self.assertEqual(out["cand_minus_base"]["method"], "Welch")

    def test_predict_record_schema_and_hash(self):
        tmp = Path(self.dir({}))
        p = tmp / "p.json"
        p.write_text(json.dumps({"candidate": "a", "baseline": "b", "predicted_winner": "a", "basis": "x"}))
        out = self.run_score(suite(), predict=str(p))["prediction"]
        self.assertEqual(len(out["sha256"]), 64)
        p.write_text(json.dumps({"candidate": "a"}))
        with self.assertRaises(SystemExit):
            self.run_score(suite(), predict=str(p))

    def test_h2h_is_reported_never_gating(self):
        tmp = Path(self.dir({}))
        h = tmp / "h.json"
        h.write_text(json.dumps({"vs_s41c": -999}))
        out = self.run_score(suite(), h2h=str(h))
        self.assertEqual(out["verdict"], "CONFIRMED")
        self.assertEqual(out["h2h_reported_not_gating"], {"vs_s41c": -999})


if __name__ == "__main__":
    unittest.main()
