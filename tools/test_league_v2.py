"""18.3c. The league mix: up to 16 population members, each a checkpoint or a C bot; own-snapshot PFSP slots with no frozen anchor;
live self-play from vec.hist_policy_percent below 1; the epoch-0 census. `make patch-check` proves tools/puffer_league_v2.patch
applies. engine/population.h's layout arithmetic, which the trainer's layout loop uses, is compiled and run here; the trainer
itself (CUDA) is the reviewer's box leg (eval/research/18.3/box_league.sh)."""
import json
import subprocess
import subprocess as sp
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import sweep  # noqa: E402

PATCH = ROOT / "tools/puffer_league_v2.patch"
BOX = ROOT / "eval/research/18.3/box_league.sh"

C_SOURCE = r'''
#include <stdio.h>
#include <stdlib.h>
#include "population.h"
int main(int argc, char **argv) {
    LeagueLayout l;
    float dummy[1] = {0};
    if (argc < 6) return 2;
    population_slot_credit(1, dummy, 0.0f);
    int env = atoi(argv[1]), pop_n = atoi(argv[4]), frozen_n = atoi(argv[5]), rc, i;
    float pct = (float)atof(argv[2]), share = (float)atof(argv[3]);
    rc = league_layout(env, pct, share, pop_n, frozen_n, &l);
    printf("{\"rc\": %d, \"envs\": %d, \"live\": %d, \"hist\": %d, \"population\": %d, \"recipe\": %d, \"learner_rows\": %d, \"rows\": %d",
           rc, l.envs, l.live, l.hist, l.population, l.recipe, l.learner_rows, l.rows);
    printf(", \"slot_envs\": [");
    for (i = 0; i < LEAGUE_SLOTS_MAX; ++i) printf("%s%d", i ? "," : "", l.slot_envs[i]);
    printf("], \"slot_seat0\": [");
    for (i = 0; i < LEAGUE_SLOTS_MAX; ++i) printf("%s%d", i ? "," : "", l.slot_seat0[i]);
    printf("], \"slot_seat1\": [");
    for (i = 0; i < LEAGUE_SLOTS_MAX; ++i) printf("%s%d", i ? "," : "", l.slot_seat1[i]);
    printf("], \"member_envs\": [");
    for (i = 0; i < POPULATION_MAX; ++i) printf("%s%d", i ? "," : "", l.member_envs[i]);
    printf("], \"member_seat0\": [");
    for (i = 0; i < POPULATION_MAX; ++i) printf("%s%d", i ? "," : "", l.member_seat0[i]);
    printf("], \"member_seat1\": [");
    for (i = 0; i < POPULATION_MAX; ++i) printf("%s%d", i ? "," : "", l.member_seat1[i]);
    printf("], \"max\": %d}\n", POPULATION_MAX);
    return 0;
}
'''


def legacy_assign(hist_index, pop_count, pop_n, frozen_n):
    """engine/population.h's population_assign as it was before 18.3c, restated."""
    if pop_count > 0 and pop_n > 0 and hist_index < pop_count:
        return {"population": 1, "member": (hist_index // 2) % pop_n, "seat": hist_index % 2, "slot": 0}
    recipe = hist_index - (pop_count if pop_count > 0 else 0)
    return {"population": 0, "member": -1, "seat": recipe % 2, "slot": 1 + (recipe // 2) % frozen_n}


class Layout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        src = Path(cls.tmp.name) / "layout.c"
        src.write_text(C_SOURCE)
        cls.exe = Path(cls.tmp.name) / "layout"
        sp.run(["cc", "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", f"-I{ROOT / 'engine'}", str(src), "-o", str(cls.exe)],
               check=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def layout(self, envs, pct, share, pop_n, frozen_n):
        out = sp.run([str(self.exe), str(envs), str(pct), str(share), str(pop_n), str(frozen_n)], capture_output=True,
                     text=True, check=True).stdout
        return json.loads(out)

    def test_the_capacity_is_sixteen(self):
        self.assertEqual(self.layout(480, 0.75, 0.3333, 6, 4)["max"], 16)
        self.assertEqual(sweep.POPULATION_MAX_MEMBERS, 16)

    def test_one_to_sixteen_members_split_evenly_and_seat_balanced(self):
        for members in range(1, 17):
            envs = 14 * members                   # 6 * members population envs (3 pairs a member), 8 * members for two slots
            hist_pct = 1.0
            share = 6.0 / 14.0
            lay = self.layout(envs, hist_pct, share, members, 2)
            self.assertEqual(lay["rc"], 0, (members, lay))
            self.assertEqual(lay["population"], 2 * members * 3)
            self.assertEqual(lay["member_envs"][:members], [6] * members)
            self.assertEqual(lay["member_envs"][members:], [0] * (16 - members))
            self.assertEqual(lay["member_seat0"][:members], [3] * members)   # both seats, 50/50, per member
            self.assertEqual(lay["member_seat1"][:members], [3] * members)

    def test_seventeen_members_do_not_fit_the_arrays(self):
        self.assertEqual(sweep.POPULATION_MAX_MEMBERS, 16)
        self.assertIn("takes 1 to 16", sweep.population_override_problem({
            "selfplay.population_share": "0.25", "vec.total_agents": "512", "vec.num_buffers": "1",
            "selfplay.population_runs": ",".join(["bot:154"] * 17)}) or "")

    def test_hist_075_leaves_a_quarter_of_the_envs_to_live_selfplay_with_both_seats_learner_rows(self):
        lay = self.layout(480, 0.75, 0.3333, 6, 4)
        self.assertEqual((lay["rc"], lay["envs"], lay["live"], lay["hist"]), (0, 480, 120, 360))
        # the starter pool: 25% live, 25% population (six bots), 50% own-snapshot PFSP over four slots
        self.assertEqual(lay["population"], 120)
        self.assertEqual(lay["recipe"], 240)
        self.assertEqual(lay["slot_envs"][:4], [60, 60, 60, 60])
        self.assertEqual(lay["slot_seat0"][:4], [30] * 4)
        self.assertEqual(lay["slot_seat1"][:4], [30] * 4)
        self.assertEqual(lay["member_envs"][:6], [20] * 6)
        self.assertEqual(lay["member_seat0"][:6], [10] * 6)
        self.assertEqual(lay["member_seat1"][:6], [10] * 6)
        # a live env has two learner rows, a hist env one: (2 * 120 + 360) / 960
        self.assertEqual((lay["learner_rows"], lay["rows"]), (600, 960))
        self.assertAlmostEqual(lay["learner_rows"] / lay["rows"], 0.625)

    def test_refusals_match_the_trainers(self):
        # 100 hist envs into 6 slots: not a multiple of 12
        self.assertEqual(self.layout(100, 1.0, 0.0, 0, 6)["rc"], -1)
        # a population of 5 envs for 2 members: not a multiple of 4
        self.assertEqual(self.layout(100, 1.0, 0.05, 2, 2)["rc"], -2)

    def test_off_is_identical_with_hist_one_a_frozen_list_and_at_most_four_members(self):
        for envs, frozen_n, pop_n, share in ((64, 8, 0, 0.0), (64, 4, 2, 0.25), (128, 8, 4, 0.5), (96, 3, 0, 0.0),
                                             (128, 2, 1, 0.25)):
            lay = self.layout(envs, 1.0, share, pop_n, frozen_n)
            self.assertEqual(lay["rc"], 0, (envs, frozen_n, pop_n, share))
            self.assertEqual(lay["live"], 0)
            pop = lay["population"]
            slots, seats0 = [0] * 8, [0] * 8
            members = [0] * 16
            for i in range(envs):
                want = legacy_assign(i, pop, pop_n, frozen_n)
                if want["population"]:
                    members[want["member"]] += 1
                else:
                    slots[want["slot"] - 1] += 1
                    seats0[want["slot"] - 1] += 1 if want["seat"] == 0 else 0
            self.assertEqual(lay["slot_envs"], slots)
            self.assertEqual(lay["slot_seat0"], seats0)
            self.assertEqual(lay["member_envs"], members)

    def test_population_assign_is_unchanged_in_the_header(self):
        old = subprocess.run(["git", "show", "bedbbefcee:engine/population.h"], cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(old.returncode, 0)
        new = (ROOT / "engine/population.h").read_text()
        for fn in ("static int population_envs(", "static void population_assign(", "static void population_slot_credit("):
            body_old = old.stdout[old.stdout.index(fn):]
            body_old = body_old[:body_old.index("\n}\n") + 3]
            self.assertIn(body_old, new, fn)


class Validators(unittest.TestCase):
    GOOD_SPLIT = None

    def test_all_bot_and_mixed_tokens_parse(self):
        self.assertEqual(sweep.parse_frozen_runs("bot:154,bot:155,bot:159"), ["bot:154", "bot:155", "bot:159"])
        for token in ("bot:154", "bot:159"):
            self.assertEqual(sweep.parse_frozen_entry(token)["kind"], "bot")
        for bad in ("bot:160", "bot:", "bot:x"):
            with self.assertRaises(SystemExit):
                sweep.parse_frozen_entry(bad)

    def population(self, members, share="0.3333"):
        return {"selfplay.population_share": share, "selfplay.population_runs": ",".join(members),
                "vec.total_agents": "3840", "vec.num_buffers": "4", "vec.hist_policy_percent": "0.75"}

    def test_a_population_of_bots_and_a_mixed_one_are_accepted(self):
        bots = [f"bot:{154 + i}" for i in range(6)]
        self.assertIsNone(sweep.population_override_problem(self.population(bots)))
        train_split = next(r for r, kind in sweep.POPULATION_SPLIT.items() if kind == "train")
        mixed = self.population([f"{train_split}@99614720"] + bots[:5])
        self.assertIsNone(sweep.population_override_problem(mixed))
        self.assertIn("reserved", sweep.population_override_problem(self.population(["s43x-reserved@1"] + bots[:5])) or "")

    def test_empty_frozen_runs_with_grow_and_pool_slots_is_accepted(self):
        own = {"selfplay.pool_mode": "grow", "selfplay.pool_slots": "4", "vec.total_agents": "3840", "vec.num_buffers": "4",
               "vec.hist_policy_percent": "0.75", "selfplay.population_share": "0.3333"}
        self.assertIsNone(sweep.frozen_override_problem(own))
        self.assertIn("needs selfplay.frozen_runs or selfplay.pool_slots",
                      sweep.frozen_override_problem({"selfplay.pool_mode": "grow"}) or "")
        self.assertIn("needs selfplay.pool_mode grow", sweep.frozen_override_problem(dict(own, **{"selfplay.pool_mode": "frozen"})) or "")
        self.assertIn("empty selfplay.frozen_runs", sweep.frozen_override_problem(dict(
            own, **{"selfplay.frozen_runs": "s6-exp-s75-s92@99614720"})) or "")
        self.assertIn("1 to 8", sweep.frozen_override_problem(dict(own, **{"selfplay.pool_slots": "9"})) or "")
        # four slots over 240 recipe envs: fine; five over 240 is not a multiple of 10
        self.assertIsNotNone(sweep.frozen_override_problem(dict(own, **{"selfplay.pool_slots": "7"})))

    def test_a_pool_of_own_snapshots_makes_pool_slots_plus_one_policies(self):
        text = (ROOT / "tools/sweep.py").read_text()
        self.assertIn("frozen_policies = int(pool_slots_raw) + 1 + (len(population) if isinstance(population, list) else 0)", text)
        self.assertIn('population_path = ",".join(frozen_path_token(item) for item in population)', text)


class Cadence(unittest.TestCase):
    """18.3c.1. A frozen, population, init or anchor checkpoint must play at the run's cadence."""

    def side(self, **kw):
        return dict({"obs_spec": 3, "obs_size": 264, "hidden_size": 256, "num_layers": 4}, **kw)

    def test_each_key_is_refused_in_both_directions_with_the_trainers_wording(self):
        check = sweep.member_cadence_problem
        cases = (
            (self.side(), "cc", 0, "has cadence_mode repeat, this run's env.cadence_mode is cc"),
            (self.side(cadence_mode="cc"), "repeat", 0, "has cadence_mode cc, this run's env.cadence_mode is repeat"),
            (self.side(cadence_mode="cc", use_live_control=False), "cc", 1,
             "has use_live_control 0, this run's env.use_live_control is 1"),
            (self.side(cadence_mode="cc", use_live_control=True), "cc", 0,
             "has use_live_control 1, this run's env.use_live_control is 0"),
            (self.side(use_live_control=True), "repeat", 0, "has use_live_control 1, this run's env.use_live_control is 0"),
        )
        for side, cadence, live, tail in cases:
            problem = check("selfplay.frozen_runs", "s41c@99614720", side, cadence, live)
            self.assertEqual(problem, f"selfplay.frozen_runs: s41c@99614720 {tail}", side)

    def test_absent_keys_and_a_matching_run_are_accepted(self):
        check = sweep.member_cadence_problem
        self.assertIsNone(check("selfplay.frozen_runs", "x@1", self.side(), "repeat", 0))
        self.assertIsNone(check("selfplay.frozen_runs", "x@1", self.side(cadence_mode="repeat", use_live_control=False), "repeat", 0))
        self.assertIsNone(check("train.init_run", "x@1", self.side(cadence_mode="cc", use_live_control=True), "cc", 1))
        self.assertIsNone(check("train.anchor_run", "x@1", self.side(cadence_mode="cc", use_live_control=False), "cc", 0))
        self.assertIn("not a string", check("a", "b", self.side(cadence_mode=1), "cc", 0) or "")
        self.assertIn("not true or false", check("a", "b", self.side(use_live_control="yes"), "repeat", 0) or "")

    def test_the_run_cadence_is_the_override_else_the_ini_else_repeat(self):
        self.assertEqual(sweep.arm_run_cadence({}), ("repeat", 0))
        self.assertEqual(sweep.arm_run_cadence({"env.cadence_mode": "cc", "env.use_live_control": "1"}), ("cc", 1))
        self.assertEqual(sweep.arm_run_cadence({"env.cadence_mode": "cc"}), ("cc", 0))

    def test_the_validators_that_open_a_member_apply_it(self):
        sides = {"s41c-x-s1": self.side(obs_spec=3, obs_size=264, hidden_size=256, num_layers=4)}
        reader = lambda run, step: sides[run]   # noqa: E731
        own = {"train.init_run": "s41c-x-s1@99614720", "env.cadence_mode": "cc", "env.use_live_control": "1"}
        problem = sweep.init_run_problem(own, "", reader)
        self.assertIn("has cadence_mode repeat, this run's env.cadence_mode is cc", problem or "")
        sides["s41c-x-s1"] = self.side(cadence_mode="cc", use_live_control=True)
        self.assertNotIn("cadence_mode", sweep.init_run_problem(own, "", reader) or "")
        anchor = {"train.anchor_run": "s41c-x-s1@99614720"}   # a repeat run against a cc, live-control checkpoint
        self.assertIn("has cadence_mode cc, this run's env.cadence_mode is repeat", sweep.anchor_run_problem(anchor, "", reader) or "")
        grow = {"selfplay.pool_mode": "grow", "selfplay.frozen_runs": "s41c-x-s1@99614720"}
        self.assertIn("has cadence_mode cc, this run's env.cadence_mode is repeat", sweep.grow_obs_problem(grow, "", reader) or "")

    def test_the_trainers_check_sits_in_the_three_loaders(self):
        patch = PATCH.read_text()
        self.assertIn("static void sidecar_cadence_check(Ini* ini, const char* what, const char* text, const char* side) {", patch)
        self.assertIn("has cadence_mode %s, this run's env.cadence_mode is %s", patch)
        self.assertIn("has use_live_control %d, this run's env.use_live_control is %d", patch)
        # the real function bodies, from the pinned trainer with every patch applied
        pin = next(line.split("=", 1)[1] for line in (ROOT / "third_party/fetch.sh").read_text().splitlines()
                   if line.startswith("puffer_commit="))
        listing = (ROOT / "tools/patch_check.sh").read_text()
        patches = [ROOT / name for name in __import__("re").findall(r"tools/puffer_[a-z0-9_]*\.patch", listing.split("patches=(")[1].split("\n)")[0])]
        with tempfile.TemporaryDirectory() as tmp:
            tar = subprocess.run(["git", "-C", str(ROOT / "third_party/PufferLib"), "archive", pin, "--", "src/pufferl.cu",
                                  "src/algo.cu", "build.sh"], capture_output=True, check=True).stdout
            subprocess.run(["tar", "-C", tmp, "-x"], input=tar, check=True)
            for patch_file in patches:
                subprocess.run(["patch", "--forward", "--batch", "--fuzz=0", "-p1", "-d", tmp, "-i", str(patch_file)],
                               capture_output=True, check=True)
            source = (Path(tmp) / "src/pufferl.cu").read_text()
        for name, what in (("static void frozen_opponent_check(", "selfplay.frozen_path"),
                           ("static void init_model_check(", "train.init_model_path"),
                           ("static int anchor_check(", "train.anchor_model_path")):
            start = source.index(name, source.index(name) + 1) if source.count(name) > 1 else source.index(name)
            body = source[start:source.index("\n}\n", start)]
            self.assertIn(f'sidecar_cadence_check(ini, "{what}", text, side);', body, name)


class Wiring(unittest.TestCase):
    def setUp(self):
        self.patch = PATCH.read_text()

    def test_patch_check_applies_it_with_and_without(self):
        text = (ROOT / "tools/patch_check.sh").read_text()
        self.assertIn('"$root/tools/puffer_resmlp.patch"\n  "$root/tools/puffer_league_v2.patch"\n)', text)
        self.assertIn("noleague", text)
        self.assertIn("FICE_NO_LEAGUE_V2_PATCH=1", text)
        self.assertIn("*puffer_resmlp.patch|*puffer_league_v2.patch", text)   # skipped with the patches it builds on

    def test_build_env_applies_it_last_behind_its_flag_with_a_marker_the_patch_adds(self):
        build = (ROOT / "tools/build_env.sh").read_text()
        self.assertIn("FICE_NO_LEAGUE_V2_PATCH", build)
        self.assertIn('apply_cu_patch "18.3c. Own-snapshot PFSP slots" "$root/tools/puffer_league_v2.patch"', build)
        self.assertLess(build.index("puffer_resmlp.patch"), build.index("puffer_league_v2.patch"))
        self.assertRegex(self.patch, r"(?m)^\+.*18\.3c\. Own-snapshot PFSP slots")

    def test_the_trainer_takes_sixteen_members_and_bot_members(self):
        for needle in ("int population_member_envs[16];", "int population_bot[16];",
                       "selfplay.population_runs needs 1 to %d members", "vec->population_bot[i] = bot_id;",
                       "puf_set_bot_seat(eptr, 1 - learner_seat, vec->population_bot[member]);",
                       "if (!pop_is_bot[i]) {", "char pop_paths[POPULATION_MAX][SELFPLAY_PATH_MAX];"):
            self.assertIn(needle, self.patch)
        self.assertNotIn("selfplay.population_runs is plain checkpoints, not a bot", "\n".join(
            line for line in self.patch.splitlines() if line.startswith("+")))

    def test_own_snapshot_slots_and_all_bot_lists(self):
        for needle in ("selfplay.pool_slots %d needs 1 to 8 slots and an empty selfplay.frozen_path",
                       "selfplay.pool_mode grow needs selfplay.frozen_path or selfplay.pool_slots",
                       "selfplay_add_checkpoint(&selfplay, initial_checkpoint);",
                       "selfplay.pinned = own_pool ? 0 : selfplay.pool_size;",
                       "(frozen_weight ? frozen_weight : initial_checkpoint)"):
            self.assertIn(needle, self.patch)
        self.assertNotIn("selfplay.frozen_path: all-bot list", "\n".join(
            line for line in self.patch.splitlines() if line.startswith("+")))
        # the sweep and the trainer say the same thing
        text = (ROOT / "tools/sweep.py").read_text()
        self.assertIn("selfplay.pool_mode grow needs selfplay.frozen_runs or selfplay.pool_slots", text)

    def test_the_census_line_names_what_the_ticket_asks_for(self):
        for needle in ("league census: envs=%d live_selfplay=%d pfsp_slots=%d (%d slots) bot_slots=%d (%d slots) ",
                       "population_slots=%d [%s] (%d bot members) learner_row_frac=%.4f"):
            self.assertIn(needle, self.patch)

    def test_the_layout_loop_is_only_added_to(self):
        removed = [line for line in self.patch.splitlines() if line.startswith("-") and not line.startswith("---")]
        # every removed line is one the patch rewrites to widen a limit or to accept a bot; none is part of the assignment
        for line in removed:
            self.assertNotIn("population_assign(", line)
            self.assertNotIn("frozen_agent_policy(", line)
            self.assertNotIn("hist_agent_policy(", line)

    def test_the_ini_key_defaults_off(self):
        section, keys = None, {}
        for line in (ROOT / "env/config/fice.ini").read_text().splitlines():
            if line.startswith("["):
                section = line.strip("[]")
            elif "=" in line and not line.startswith("#"):
                name, _, value = line.partition("=")
                keys[(section, name.strip())] = value.strip()
        self.assertEqual(keys[("selfplay", "pool_slots")], "0")


class BoxScript(unittest.TestCase):
    def test_dry_lists_every_leg(self):
        out = subprocess.run(["bash", str(BOX), "dry"], capture_output=True, text=True, check=True).stdout
        for needle in ("FICE_NO_LEAGUE_V2_PATCH=1", "--base.cudagraphs=-1", "fails if old != old2, or new != old",
                       "league census:", "bot:154", "--selfplay.pool_slots=4", "--vec.hist_policy_percent=0.75",
                       "check_league_smoke.py", "agree.py"):
            self.assertIn(needle, out)
        src = BOX.read_text()
        self.assertIn('"${sha[old]}" != "${sha[old2]}"', src)
        self.assertNotEqual(subprocess.run(["bash", str(BOX), "nope"], capture_output=True).returncode, 0)

    def test_the_smoke_checker_reads_fabricated_consoles(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("check183", ROOT / "eval/research/18.3/check_league_smoke.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        good = ("league census: envs=480 live_selfplay=120 pfsp_slots=240 (4 slots) bot_slots=0 (0 slots) population_slots=120 "
                "[0:20,1:20,2:20,3:20,4:20,5:20] (6 bot members) learner_row_frac=0.6250\n")
        self.assertEqual(mod.check(good, expect_live=120, expect_pfsp=240, expect_pop=120), [])
        self.assertTrue(mod.check(good.replace("live_selfplay=120", "live_selfplay=0"), 120, 240, 120))
        self.assertTrue(mod.check("no census here\n", 120, 240, 120))
        self.assertTrue(mod.check(good + "nan\n", 120, 240, 120))


if __name__ == "__main__":
    unittest.main()
