"""17.6a: the qualification scorer on fixture rows, the style sweep, and the game-counting helpers."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


q = load("qualify176", "eval/research/17.6/qualify.py")
cs = load("count_style176", "eval/research/17.6/count_style.py")
AG = {"ship": "ship", "sibs": ["sa", "sb", "sc"], "styles": ["x1", "x2", "x3", "x4"]}
MIX = {"ship": {"A": 50, "B": 30, "C": 20}, "sa": {"A": 48, "B": 32, "C": 20}, "sb": {"A": 52, "B": 28, "C": 20},
       "sc": {"A": 50, "B": 31, "C": 19},
       "x1": {"A": 20, "B": 30, "C": 50},          # far from everything
       "x2": {"A": 52, "B": 28, "C": 20},          # a sibling-like style: not distinct
       "x3": {"A": 5, "B": 10, "C": 20, "D": 65},  # distinct but loses badly
       "x4": {"E": 70, "A": 10, "B": 10, "C": 10}}  # distinct from the ship and from every style
MARGIN = {"ship": 0, "sa": 10, "sb": -20, "sc": 5, "x1": -50, "x2": -10, "x3": -600, "x4": -80}


def write_rows(root, games=3, drop=None, mix=MIX):
    for agent, starts in mix.items():
        folder = Path(root) / agent
        folder.mkdir(parents=True)
        for seat in (0, 1):
            for g in range(games):
                if drop == agent and seat == 1 and g == 0:
                    continue
                (folder / f"p{seat + 1}-{530000 + 1000 * g}.json").write_text(json.dumps({
                    "agent": agent, "seat": seat, "seed": 530000 + 1000 * g, "margin": MARGIN[agent] + 20 * (g - 1),
                    "starts": starts, "ship": {"starts": 10, "interrupted": 4 if agent == "x1" else 1,
                                               "dealt60": 300, "frames": 5000}}))


def freeze(rows, **extra):
    return {"rows": str(rows), "games": 3, "ship": "ship", "siblings": AG["sibs"], "styles": AG["styles"], "salt": "s", **extra}


class Qualify(unittest.TestCase):
    def test_tv_and_distribution(self):
        self.assertAlmostEqual(q.tv({"A": 1.0}, {"B": 1.0}), 1.0)
        self.assertAlmostEqual(q.tv({"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.5}), 0.0)
        d = q.distribution([{"starts": {"A": 2, "B": 2}}, {"starts": {"A": 4}}])
        self.assertAlmostEqual(d["A"], 0.75)
        self.assertAlmostEqual(sum(d.values()), 1.0)

    def test_no_thresholds_means_numbers_but_no_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_rows(tmp)
            out = q.score(freeze(tmp), Path(tmp))
        self.assertTrue(out["verdict"].startswith("NO VERDICT"))
        self.assertIsNotNone(out["sibling_tv"]["suggested_tv_min"])
        self.assertEqual(set(out["styles"]), set(AG["styles"]))

    def test_the_rule_distinct_and_not_weak_and_the_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_rows(tmp)
            out = q.score(freeze(tmp, tv_min=0.15, margin_floor=-200), Path(tmp))
        s = out["styles"]
        self.assertTrue(s["x1"]["qualified"])
        self.assertFalse(s["x2"]["distinct"])                       # a sibling-like style
        self.assertTrue(s["x3"]["distinct"] and not s["x3"]["not_weak"])  # loses by 600
        self.assertTrue(s["x4"]["qualified"])
        self.assertEqual(out["qualified"], ["x1", "x4"])
        sp = out["split"]
        self.assertEqual(sorted(sp["reserved"] + sp["train"]), sorted(out["qualified"]))
        self.assertEqual(len(sp["reserved"]), len(out["qualified"]) // 2)
        # the stuffed share is reported, not gated
        self.assertAlmostEqual(s["x1"]["ship_dbbb"]["stuffed_share"], 0.4)

    def test_distance_is_to_every_other_style_not_only_the_ship(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_rows(tmp, mix=dict(MIX, x4={"D": 62, "A": 8, "B": 10, "C": 20}))
            out = q.score(freeze(tmp, tv_min=0.15, margin_floor=-1000), Path(tmp))
        # x3 and x4 are both far from the ship but close to each other (TV 0.03): below tv_min, so neither is distinct
        self.assertLess(out["styles"]["x3"]["tv_to"]["x4"], 0.15)
        self.assertFalse(out["styles"]["x3"]["distinct"])
        self.assertFalse(out["styles"]["x4"]["distinct"])

    def test_a_lone_qualified_style_cannot_be_split_and_the_split_is_deterministic(self):
        self.assertEqual(q.split(["x1"], "s")["train"], ["x1"])
        self.assertIn("nothing to split", q.split(["x1"], "s")["note"])
        a = q.split(["x1", "x2", "x3", "x4"], "salt")
        self.assertEqual(a, q.split(["x4", "x3", "x2", "x1"], "salt"))
        self.assertEqual(len(a["reserved"]), 2)

    def test_a_short_agent_is_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_rows(tmp, drop="x1")
            out = q.score(freeze(tmp, tv_min=0.15, margin_floor=-200), Path(tmp))
        self.assertTrue(out["verdict"].startswith("PARTIAL"))
        self.assertNotIn("qualified", out)


class Helpers(unittest.TestCase):
    def test_action_starts_and_margin(self):
        def f(a, b):
            return {"P1": {"action": a, "hp": 400}, "P2": {"action": b, "hp": 400}}
        frames = [f("N", "N"), f("A", "N"), f("A", "N"), f("N", "B"), f("A", "B")]
        self.assertEqual(cs.action_starts([frames], 0), {"A": 2, "N": 1})
        self.assertEqual(cs.action_starts([frames], 1), {"B": 1})
        self.assertEqual(cs.margin_of("ROUNDS 100 40 1 20 50 0", 0), (100 - 40) + (20 - 50))
        self.assertEqual(cs.margin_of("ROUNDS 100 40 1 20 50 0", 1), (40 - 100) + (50 - 20))


class Sweep(unittest.TestCase):
    def test_s53_is_four_style_arms_from_one_parent_and_does_not_launch(self):
        s = json.loads((ROOT / "sweeps/s53.json").read_text())
        self.assertFalse(s["launch_allowed"])
        self.assertEqual(len(s["arms"]), 4)
        sweep = load("sweep176", "tools/sweep.py")
        sweep.refuse_before_build(json.loads(json.dumps(s["arms"])), False, s["base_commit"])
        keys = set()
        for a in s["arms"]:
            o = a["overrides"]
            self.assertEqual(o["train.init_run"], "s39d-gen2-d14-s77@299892736")
            self.assertIn("s41c-ctl-d14-s101@99614720", o["selfplay.frozen_runs"].split(","))
            self.assertLessEqual(len(o["selfplay.frozen_runs"].split(",")), 8)
            self.assertNotIn("selfplay.population_runs", o)
            self.assertEqual(o["train.total_timesteps"], "100000000")
            keys |= {k for k in o if k.startswith("env.style_")}
        self.assertEqual(keys, {"env.style_dealt", "env.style_taken", "env.style_time", "env.style_dist", "env.style_dist_pref"})
        # no arm differs from another except the seed and its style keys
        base = {k: v for k, v in s["arms"][0]["overrides"].items() if not k.startswith("env.style_") and k != "base.seed"}
        for a in s["arms"][1:]:
            self.assertEqual({k: v for k, v in a["overrides"].items() if not k.startswith("env.style_") and k != "base.seed"}, base)
        seeds = {int(a["overrides"]["base.seed"]) for a in s["arms"]}
        self.assertEqual(len(seeds), 4)
        used = set()
        for f in (ROOT / "sweeps").glob("s*.json"):
            if f.name in ("s53.json", "s54.json", "s57.json"):   # s54's seeds 1301-1305 (17.1b) and s57's 2001-2003 (18.2d) were frozen by the reviewer
                continue
            try:
                used |= {int(a["overrides"]["base.seed"]) for a in json.loads(f.read_text()).get("arms", [])
                         if str(a.get("overrides", {}).get("base.seed", "")).isdigit()}
            except (ValueError, AttributeError):
                pass
        self.assertTrue(all(abs(x - u) >= 1000 for x in seeds for u in used), "style seeds are 1000 away from any earlier seed")
        # 17.6a-env landed: every style key exists in the ini and is off by default
        ini = (ROOT / "env/config/fice.ini").read_text()
        for key, default in (("style_dealt", "0"), ("style_taken", "0"), ("style_time", "0"), ("style_dist", "0"),
                             ("style_dist_pref", "200")):
            self.assertRegex(ini, rf"(?m)^{key} = {default}$")


if __name__ == "__main__":
    unittest.main()
