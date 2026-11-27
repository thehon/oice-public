"""Task 15.3a.1. The decision-probe manifest validator and dry run."""
import copy
import ctypes
import gzip
import hashlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from tools import threat_probe as tp
from tools.research14_manifest import ManifestRefused

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "eval/research/15.3a/manifest.example.json"


def sha(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def example():
    return json.loads(EXAMPLE.read_text(encoding="utf-8"))


def real_manifest():
    """The example with real hashes and a chosen contrast bot: nothing fabricated, nothing open."""
    doc = example()
    doc["fabricated"] = False
    for holder in [doc["actor"]] + [f["opponent"] for f in doc["families"] if f["opponent"]["kind"] == "checkpoint"]:
        holder["weights_sha256"] = sha(holder["weights"])
        holder["sidecar_sha256"] = sha(holder["sidecar"])
    for fam in doc["families"]:
        if fam["opponent"]["kind"] == "open":
            fam["opponent"] = {"kind": "bot", "level": 8}
    return doc


class ManifestTests(unittest.TestCase):
    def refused(self, doc, text):
        with self.assertRaises(ManifestRefused) as ctx:
            tp.validate(doc)
        self.assertIn(text, str(ctx.exception))

    def test_example_is_valid_and_unlaunchable(self):
        reasons = tp.validate(example())
        self.assertIn("fabricated values", reasons)
        self.assertTrue(any("open choice" in r for r in reasons))
        with self.assertRaises(ManifestRefused):
            tp.validate(example(), launch=True)

    def test_real_manifest_has_no_reasons(self):
        self.assertEqual(tp.validate(real_manifest()), [])

    def test_real_hash_mismatch_refused(self):
        doc = real_manifest()
        doc["actor"]["weights_sha256"] = "0" * 64
        self.refused(doc, "hash")

    def test_dry_run_is_deterministic_and_opens_no_engine(self):
        before = set(sys.modules)
        a, b = tp.dry_run(example()), tp.dry_run(copy.deepcopy(example()))
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))
        self.assertEqual(tp.render(a), tp.render(b))
        self.assertNotIn("bridge.fice", set(sys.modules) - before)
        self.assertEqual(a["state"], "NOT READY")
        self.assertFalse(a["games_played"])
        self.assertEqual(sum(len(s["games"]) for s in a["splits"].values()), len(example()["games"]))
        self.assertEqual(tp.dry_run(real_manifest())["state"], "READY")

    def test_missing_field_refused(self):
        for key in ("seeds", "candidates", "thresholds", "records", "horizons"):
            doc = example()
            del doc[key]
            self.refused(doc, key)
        doc = example()
        del doc["games"][0]["seed"]
        self.refused(doc, "seed")

    def test_unknown_field_refused(self):
        doc = example()
        doc["extra"] = 1
        self.refused(doc, "extra")

    def test_duplicate_game_id(self):
        doc = example()
        doc["games"][1]["game_id"] = doc["games"][0]["game_id"]
        self.refused(doc, "duplicate game id")

    def test_unknown_family_and_empty_split(self):
        doc = example()
        doc["games"][0]["family"] = "nope"
        self.refused(doc, "unknown family")
        doc = example()
        doc["games"] = [g for g in doc["games"] if g["family"] != "exp2"]
        self.refused(doc, "exp2")

    def test_family_cannot_sit_in_two_splits(self):
        doc = example()
        doc["families"].append(dict(doc["families"][0], split="calibration"))
        self.refused(doc, "duplicate family")

    def test_reserved_s43_is_evaluation_only(self):
        doc = example()
        next(f for f in doc["families"] if f["id"] == "s43a")["split"] = "fitting"
        self.refused(doc, "evaluation only")
        doc = example()
        next(f for f in doc["families"] if f["id"] == "s43a")["line14_reserved"] = False
        self.refused(doc, "reserved s43")

    def test_blackmamba_refused_in_every_role(self):
        for path in (("families", 0, "id"), ("games", 0, "game_id"), ("strata", 0, "rule")):
            doc = example()
            holder = doc
            for step in path[:-1]:
                holder = holder[step]
            holder[path[-1]] = "BlackMamba"
            self.refused(doc, "BlackMamba")
        doc = example()
        doc["families"][3]["opponent"] = {"kind": "bot", "level": 8, "name": "blackmamba"}
        self.refused(doc, "BlackMamba")
        digest = sorted(tp.blackmamba_hashes())[0]
        doc = example()
        doc["actor"]["weights_sha256"] = digest
        self.refused(doc, "BlackMamba")

    def test_seed_domains(self):
        doc = example()
        doc["seeds"]["judge"][0] = doc["seeds"]["selection"][0]
        self.refused(doc, "overlap")
        doc = example()
        doc["seeds"]["judge"].append(doc["seeds"]["judge"][0])
        self.refused(doc, "repeats")

    def test_candidates(self):
        doc = example()
        doc["candidates"][0]["id"] = "STAND_A"
        self.refused(doc, "does not name macro")
        doc = example()
        doc["candidates"] = [c for c in doc["candidates"] if c["id"] != "STAND_D_DB_BB"]
        self.refused(doc, "STAND_D_DB_BB")
        doc = example()
        doc["candidates"].append(dict(doc["candidates"][0]))
        self.refused(doc, "duplicate candidate")
        doc = example()
        doc["candidates"][0] = {"id": "X", "macro": 99}
        self.refused(doc, "not an issuable")

    def test_records_are_distinct_and_legal_input_is_clean(self):
        doc = example()
        doc["records"]["outcome"]["fields"].append("mask")
        self.refused(doc, "is in both")
        doc = example()
        doc["records"]["legal_input"]["fields"].append("net_hp_after")
        self.refused(doc, "not available at the cutoff")
        doc = example()
        doc["records"]["branch_label"]["fields"].remove("seat")
        self.refused(doc, "join key")

    def test_decision_identity_and_cutoff(self):
        doc = example()
        doc["decision_identity"]["fields"] = ["game_id", "seat"]
        self.refused(doc, "decision_identity.fields")
        doc = example()
        del doc["decision_identity"]["consumed_at"]
        self.refused(doc, "consumed_at")

    def test_decisions(self):
        doc = example()
        game = doc["games"][0]
        row = {"game_id": game["game_id"], "seat": game["seat"], "round_index": 0, "decision_tick": 400,
               "cutoff_frame": 386, "stratum": "approach"}
        doc["decisions"] = [row]
        self.assertTrue(tp.validate(doc))
        doc["decisions"] = [row, dict(row, stratum="wakeup")]
        self.refused(doc, "duplicate decision")
        doc["decisions"] = [dict(row, cutoff_frame=401)]
        self.refused(doc, "after the tick")
        doc["decisions"] = [dict(row, decision_tick=402)]
        self.refused(doc, "not a decision frame")
        doc["decisions"] = [dict(row, seat=1 - game["seat"])]
        self.refused(doc, "seat does not match")
        doc["decisions"] = [dict(row, game_id="missing")]
        self.refused(doc, "unknown game")
        self.assertEqual(tp.decision_key("g", 0, 1, 8), "g|0|1|8")

    def test_one_stratum_is_the_earlier_decision(self):
        doc = example()
        for s in doc["strata"]:
            s["earliest"] = False
        self.refused(doc, "earlier eligible")

    def test_backend_contract(self):
        doc = example()
        doc["backend"]["delay"] = 8
        self.refused(doc, "delay-14")
        doc = example()
        doc["backend"]["search_lead"] = 0
        self.refused(doc, "search_lead")

    def test_existing_output_refused(self):
        doc = example()
        doc["outputs"] = ["tools/threat_probe.py"]
        self.refused(doc, "already exists")

    def test_games_played_must_be_false(self):
        doc = example()
        doc["games_played"] = True
        self.refused(doc, "games_played")

    def test_macro_table_matches_engine_names(self):
        names = tp.issuable_names()
        self.assertEqual((names[3], names[14], names[15], names[34]),
                         ("BACK_STEP", "STAND_B", "CROUCH_A", "STAND_D_DB_BB"))


FIXTURES = ROOT / "eval/research/15.3a/fixtures"
SHIP = ROOT / "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
needs_engine = unittest.skipUnless(
    SHIP.is_file() and (ROOT / "engine/build/libfice.so").is_file(),
    "needs the ship checkpoint and engine/build/libfice.so (make -C engine lib)")


def _argmax(values):
    return max(range(len(values)), key=values.__getitem__)


def _trace(seat):
    return json.loads(gzip.open(FIXTURES / f"seat{seat}/sim_trace.json.gz", "rt").read())


def _copy_with_trace(trace, tmp, seat=0):
    shutil.copy(FIXTURES / f"seat{seat}/capture.json", tmp)
    with gzip.open(Path(tmp) / "sim_trace.json.gz", "wt") as handle:
        json.dump(trace, handle)


@needs_engine
class ExtractTests(unittest.TestCase):
    """15.3a.2 and 15.3a.2b. Legal inputs and the actual decision from two frozen simulator captures (delay 14,
    repeat 4, search 3,4,16, honest 4, lead 1; ship against bot 8; 2 rounds of 96 frames; seeds 1501 and 1502),
    each recorded with env_eval --trace-search 1, so the search diagnostic is in the trace and nothing is replayed."""

    @classmethod
    def setUpClass(cls):
        cls.out = {seat: tp.extract_game(FIXTURES / f"seat{seat}") for seat in (0, 1)}

    def test_both_seats_and_a_round_reset(self):
        for seat in (0, 1):
            rows = self.out[seat]["rows"]
            self.assertTrue(rows)
            self.assertEqual({r["legal_input"]["seat"] for r in rows}, {seat})
            self.assertEqual({r["legal_input"]["round_index"] for r in rows}, {0, 1})
            first = [r for r in rows if r["legal_input"]["round_index"] == 1][0]["legal_input"]
            # The round-1 history holds only round-1 decisions: the controller and net reset at the round start.
            self.assertLessEqual(len(first["controller_history"]["macros"]), 3)
            self.assertLess(first["decision_tick"], 96)

    def test_every_decision_carries_a_search_record_that_matches_the_trace(self):
        # 48/48 at lead 1, no stale rows: the diagnostic is the trace's own, not a replay.
        for seat in (0, 1):
            owner = "P1" if seat == 0 else "P2"
            checked = 0
            for frames in _trace(seat)["rounds"]:
                for frame in frames:
                    decision = frame.get("_decision")
                    if decision is None or "_search" not in decision:
                        continue
                    found = decision["_search"]
                    checked += 1
                    self.assertEqual(found["chosen_action"], decision[owner])
                    self.assertEqual(found["lead"], 1)
                    self.assertTrue(0 <= found["plain_action"] < len(tp.issuable_names()))
                    if found["k"]:
                        self.assertEqual(found["candidate"][found["chosen_index"]], found["chosen_action"])
            self.assertEqual(checked, 48)
            cov = self.out[seat]["coverage"]
            self.assertEqual((cov["decisions"], cov["absent"]), (48, 0))
            self.assertEqual(cov["ok"], cov["eligible"])
            self.assertNotIn("stale", cov)

    def test_checkpoint_opponent_capture_is_verified_on_every_decision(self):
        # 15.3a.2b rework: --trace-search 1 in milestone mode (the ship against itself as a checkpoint opponent,
        # seat 1, lead 1, 2 rounds). Only the searched seat has a _search record; the opponent is never searched.
        directory = FIXTURES / "seat1_selfplay"
        capture = json.loads((directory / "capture.json").read_text())
        self.assertEqual(capture["opponent"]["kind"], "checkpoint")
        trace = json.loads(gzip.open(directory / "sim_trace.json.gz", "rt").read())
        checked = 0
        for frames in trace["rounds"]:
            for frame in frames:
                decision = frame.get("_decision")
                if decision is None or "_search" not in decision:
                    continue
                found = decision["_search"]
                checked += 1
                self.assertEqual(found["chosen_action"], decision["P2"])
                self.assertIsInstance(decision["P1"], int)
                self.assertEqual(found["lead"], 1)
                if found["k"]:
                    self.assertEqual(found["candidate"][found["chosen_index"]], found["chosen_action"])
        self.assertEqual(checked, 48)
        result = tp.extract_game(directory)
        cov = result["coverage"]
        self.assertEqual((cov["decisions"], cov["absent"], cov["ok"]), (48, 0, cov["eligible"]))
        self.assertNotIn("stale", cov)
        self.assertEqual({r["legal_input"]["seat"] for r in result["rows"]}, {1})
        self.assertEqual({r["legal_input"]["round_index"] for r in result["rows"]}, {0, 1})
        self.assertTrue(all(r["legal_input"]["search_status"] == "ok" for r in result["rows"]))

    def test_executed_action_is_the_trace_and_the_row_carries_the_diagnostic(self):
        for seat in (0, 1):
            owner = "P1" if seat == 0 else "P2"
            trace = _trace(seat)
            for row in self.out[seat]["rows"]:
                o, legal = row["outcome"], row["legal_input"]
                frame = trace["rounds"][o["round_index"]][o["decision_tick"]]
                self.assertEqual(o["executed_action"], frame["_decision"][owner])
                self.assertEqual(o["search_chosen"], o["executed_action"])
                self.assertEqual(legal["search_status"], "ok")
                found = frame["_decision"]["_search"]
                self.assertEqual(legal["candidate_ids"], found["candidate"])
                self.assertEqual(legal["plain_action"], found["plain_action"])
                self.assertEqual(len(legal["candidate_q"]), len(legal["candidate_ids"]))

    def test_the_sampled_plain_proposal_is_a_recorded_action_that_differs_from_the_executed_one(self):
        differ = 0
        for seat in (0, 1):
            self.assertGreater(self.out[seat]["coverage"]["plain_differs"], 0)
            for row in self.out[seat]["rows"]:
                plain = row["legal_input"]["plain_action"]
                self.assertTrue(0 <= plain < len(row["legal_input"]["mask"]))
                differ += plain != row["outcome"]["executed_action"]
        self.assertGreater(differ, 0)

    def test_actor_proposal_differs_from_the_executed_action(self):
        differ_eligible = 0
        for seat in (0, 1):
            self.assertGreater(self.out[seat]["coverage"]["proposal_differs"], 0)
            for row in self.out[seat]["rows"]:
                if _argmax(row["legal_input"]["proposal_probs"]) != row["outcome"]["executed_action"]:
                    differ_eligible += 1
        self.assertGreater(differ_eligible, 0)

    def test_special_legal_but_not_executed_and_strata_are_tagged(self):
        rows = [r for s in (0, 1) for r in self.out[s]["rows"]]
        self.assertTrue(all(r["legal_input"]["special_legal"] for r in rows))
        self.assertTrue(any(r["outcome"]["executed_action"] != 34 for r in rows))
        strata = {r["legal_input"]["stratum"] for r in rows}
        self.assertIn("early_spacing", strata)
        self.assertTrue(strata <= set(tp.STRATA_IDS))
        self.assertEqual(set(example_ids()) <= set(tp.STRATA_IDS), True)

    def test_legal_record_has_no_outcome_field_and_records_are_disjoint(self):
        row = self.out[1]["rows"][0]
        legal, outcome = set(row["legal_input"]), set(row["outcome"])
        self.assertEqual(legal & outcome, set(tp.IDENTITY))
        self.assertFalse([f for f in legal if any(bad in f for bad in tp.FORBIDDEN_LEGAL)])
        self.assertEqual(legal, set(example()["records"]["legal_input"]["fields"]))
        self.assertEqual(outcome, set(example()["records"]["outcome"]["fields"]))

    def test_prefix_replay_reproduces_the_legal_input(self):
        for seat in (0, 1):
            rows = self.out[seat]["rows"]
            picks = [rows[0], rows[len(rows) // 2], rows[-1]]
            self.assertIn(1, {r["legal_input"]["round_index"] for r in picks})
            for row in picks:
                self.assertTrue(tp.prefix_matches(FIXTURES / f"seat{seat}", row))

    def test_altering_the_future_leaves_the_legal_record_identical(self):
        seat, cut = 1, (0, 72)
        trace = _trace(seat)
        for round_index, frames in enumerate(trace["rounds"]):
            for tick, frame in enumerate(frames):
                if (round_index, tick) > cut and round_index == 0:
                    for owner in ("P1", "P2"):
                        for key in ("key_a", "key_b", "key_c", "key_up", "key_down", "key_left", "key_right"):
                            frame[owner][key] = not frame[owner][key]
                        frame[owner]["hp"] = 1
                    frame["_decision"] = {"P1": 3, "P2": 3}
        with tempfile.TemporaryDirectory() as tmp:
            _copy_with_trace(trace, tmp, seat)
            changed = tp.extract_game(tmp, until=cut)
        before = [r for r in self.out[seat]["rows"]
                  if (r["legal_input"]["round_index"], r["legal_input"]["decision_tick"]) <= cut]
        self.assertTrue(before)
        self.assertEqual([r["legal_input"] for r in changed["rows"]], [r["legal_input"] for r in before])

    def test_a_capture_without_the_search_record_reports_absent_and_changes_nothing_else(self):
        trace = _trace(0)
        for frames in trace["rounds"]:
            for frame in frames:
                if "_decision" in frame:
                    frame["_decision"].pop("_search", None)
        with tempfile.TemporaryDirectory() as tmp:
            _copy_with_trace(trace, tmp)
            plain = tp.extract_game(tmp)
        self.assertEqual(plain["coverage"]["absent"], len(plain["rows"]))
        self.assertEqual(plain["coverage"]["ok"], 0)
        skip = ("candidate_ids", "candidate_priors", "candidate_q", "plain_action", "search_status")
        self.assertEqual(len(plain["rows"]), len(self.out[0]["rows"]))
        for a, b in zip(plain["rows"], self.out[0]["rows"]):
            self.assertEqual((a["legal_input"]["search_status"], a["legal_input"]["candidate_ids"],
                              a["legal_input"]["plain_action"]), ("absent", [], None))
            self.assertEqual({k: v for k, v in a["legal_input"].items() if k not in skip},
                             {k: v for k, v in b["legal_input"].items() if k not in skip})

    def test_a_warmup_search_record_with_no_candidates_has_its_own_status(self):
        trace = _trace(0)
        frame = trace["rounds"][0][68]  # an eligible decision of the seat-0 fixture
        found = frame["_decision"]["_search"]
        found.update(k=0, chosen_index=-1, candidate=[], prior=[], q=[])
        with tempfile.TemporaryDirectory() as tmp:
            _copy_with_trace(trace, tmp)
            result = tp.extract_game(tmp)
        rows = {(r["legal_input"]["round_index"], r["legal_input"]["decision_tick"]): r for r in result["rows"]}
        warm = rows[(0, 68)]["legal_input"]
        self.assertEqual((warm["search_status"], warm["candidate_ids"]), ("no_candidates", []))
        self.assertEqual(result["coverage"]["no_candidates"], 1)
        self.assertEqual(result["coverage"]["ok"], result["coverage"]["eligible"] - 1)

    def test_a_searched_action_replaced_by_neutral_is_marked_substituted_not_refused(self):
        # env_eval plays neutral (0) when the chosen macro is illegal at the consuming tick (a lead-1 projection that
        # no longer holds). 1 of 3,745 searched decisions in the smoke run.
        trace = _trace(0)
        tick = next(r["legal_input"]["decision_tick"] for r in self.out[0]["rows"]
                    if r["legal_input"]["round_index"] == 0 and r["outcome"]["executed_action"] != 0)
        trace["rounds"][0][tick]["_decision"]["P1"] = 0
        with tempfile.TemporaryDirectory() as tmp:
            _copy_with_trace(trace, tmp)
            result = tp.extract_game(tmp)
        rows = {(r["legal_input"]["round_index"], r["legal_input"]["decision_tick"]): r for r in result["rows"]}
        self.assertEqual(rows[(0, tick)]["legal_input"]["search_status"], "substituted")
        self.assertEqual(rows[(0, tick)]["outcome"]["executed_action"], 0)
        self.assertEqual(result["coverage"]["substituted"], 1)
        kept = tp.sample_quota(result["rows"], 100)
        self.assertNotIn((0, tick), {(r["legal_input"]["round_index"], r["legal_input"]["decision_tick"])
                                     for r in kept})

    def test_quota_sampling_is_deterministic_per_stratum_and_ignores_the_outcome(self):
        rows = self.out[1]["rows"]
        one = tp.sample_quota(rows, 2)
        self.assertEqual([r["legal_input"]["decision_tick"] for r in one],
                         [r["legal_input"]["decision_tick"] for r in tp.sample_quota(rows, 2)])
        for stratum in {r["legal_input"]["stratum"] for r in rows}:
            self.assertLessEqual(sum(r["legal_input"]["stratum"] == stratum for r in one), 2)
        changed = copy.deepcopy(rows)
        for r in changed:
            r["outcome"]["executed_action"] = 41
        self.assertEqual([r["legal_input"]["decision_tick"] for r in tp.sample_quota(changed, 2)],
                         [r["legal_input"]["decision_tick"] for r in one])
        self.assertEqual(len(tp.sample_quota(rows, 1000)), len(rows))

    def test_a_search_record_that_disagrees_with_the_trace_is_refused(self):
        def tampered(edit):
            trace = _trace(0)
            for frames in trace["rounds"]:
                for frame in frames:
                    found = (frame.get("_decision") or {}).get("_search")
                    if found is not None and found["k"] > 1:
                        edit(found)
                        return trace
            raise AssertionError("no searched decision")
        cases = {
            "chosen action": lambda f: f.update(chosen_action=(f["chosen_action"] + 1) % 42),
            "chosen index": lambda f: f.update(chosen_index=(f["chosen_index"] + 1) % f["k"]),
            "array length": lambda f: f["q"].pop(),
            "extra key": lambda f: f.update(extra=1),
        }
        for name, edit in cases.items():
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                _copy_with_trace(tampered(edit), tmp)
                with self.assertRaises(ManifestRefused):
                    tp.extract_game(tmp)

    def test_write_records_and_a_bad_checkpoint_hash(self):
        with tempfile.TemporaryDirectory() as tmp:
            tp.write_records(self.out[0], tmp)
            lines = (Path(tmp) / "legal_input.jsonl").read_text().splitlines()
            self.assertEqual(len(lines), len(self.out[0]["rows"]))
            self.assertTrue((Path(tmp) / "outcome.jsonl").is_file() and (Path(tmp) / "coverage.json").is_file())
            self.assertNotIn("executed_action", lines[0])
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copy(FIXTURES / "seat0/sim_trace.json.gz", tmp)
            manifest = json.loads((FIXTURES / "seat0/capture.json").read_text())
            manifest["checkpoint"]["sha256"] = "0" * 64
            Path(tmp, "capture.json").write_text(json.dumps(manifest))
            with self.assertRaises(ManifestRefused):
                tp.extract_game(tmp)


CONTACT = FIXTURES / "contact_seat0"
TICKS = {116, 140, 184, 248}  # 116: 14 beats the executed 15; 140: BACK_STEP wins; 184, 248: the selection pick loses
CANDIDATES = [14, 15, 3, 34, 41]  # 41 is never legal in this fixture: the masked-candidate refusal
SEEDS = {"selection": [9101, 9102], "judge": [9201, 9202]}


def _synthetic(selection, judge, executed=1, prefix=("h", "s")):
    """Labels for one decision from {action: [net per rollout]} per domain; rollout r is shared by every action."""
    labels = []
    for domain, table in (("selection", selection), ("judge", judge)):
        for action, nets in table.items():
            for r, net in enumerate(nets):
                labels.append({"game_id": "g", "seat": 0, "round_index": 0, "decision_tick": 8, "action": action,
                               "seed_domain": domain, "rollout_index": r, "first_loss_seat": "none",
                               "first_loss_frame": -1, "net_hp": float(net), "interval_end": "horizon",
                               "prefix_history_id": prefix[0], "prefix_state_id": prefix[1]})
    return labels


class BranchSummaryTests(unittest.TestCase):
    """15.3a.4. The best tested action is chosen on selection returns, its gain is read on judge returns."""

    def test_selection_picks_the_action_and_judge_scores_it_even_when_the_gain_is_negative(self):
        labels = _synthetic({1: [0, 0], 2: [30, 10], 3: [5, 5]}, {1: [10, 10], 2: [0, 4], 3: [50, 50]})
        summary = tp.decision_summary(labels, executed=1)
        self.assertEqual(summary["best_action"], 2)  # selection mean 20, not the judge's favourite (3)
        self.assertEqual(summary["gain_judge"], -8.0)  # judge: 2 minus 1, paired by rollout, negative kept
        self.assertEqual(summary["gain_rollouts"], 2)

    def test_changing_judge_returns_never_changes_the_choice_and_selection_never_changes_the_gain_basis(self):
        base = _synthetic({1: [0, 0], 2: [30, 10]}, {1: [10, 10], 2: [20, 20]})
        shifted_judge = _synthetic({1: [0, 0], 2: [30, 10]}, {1: [10, 10], 2: [-90, -90]})
        shifted_selection = _synthetic({1: [0, 0], 2: [-30, -10]}, {1: [10, 10], 2: [20, 20]})
        a, b, c = (tp.decision_summary(x, executed=1) for x in (base, shifted_judge, shifted_selection))
        self.assertEqual((a["best_action"], b["best_action"], c["best_action"]), (2, 2, 1))
        self.assertEqual((a["gain_judge"], b["gain_judge"], c["gain_judge"]), (10.0, -100.0, 0.0))

    def test_ties_go_to_the_executed_action(self):
        labels = _synthetic({1: [5, 5], 2: [5, 5]}, {1: [0, 0], 2: [9, 9]})
        self.assertEqual(tp.decision_summary(labels, executed=2)["best_action"], 2)
        self.assertEqual(tp.decision_summary(labels, executed=1)["best_action"], 1)

    def test_a_decision_without_the_executed_action_in_both_domains_is_refused(self):
        with self.assertRaises(ManifestRefused):
            tp.decision_summary(_synthetic({2: [1]}, {1: [1], 2: [1]}), executed=1)
        with self.assertRaises(ManifestRefused):
            tp.decision_summary(_synthetic({1: [1], 2: [1]}, {2: [1]}), executed=1)


def _rows_for(*ticks):
    return [{"legal_input": {"game_id": "g", "seat": 0, "round_index": 0, "decision_tick": t, "history_id": "h",
                             "state_id": "s", "search_status": "ok", "stratum": "contact"},
             "outcome": {"executed_action": 1}} for t in ticks]


class BranchCheckTests(unittest.TestCase):
    """15.3a.4. Missing, duplicated and misjoined branches are refused."""

    def _good(self):
        labels = []
        for domain, seeds in SEEDS.items():
            for action in (1, 5):
                for r in range(2 * len(seeds)):
                    labels.append({"game_id": "g", "seat": 0, "round_index": 0, "decision_tick": 8, "action": action,
                                   "seed_domain": domain, "rollout_index": r, "first_loss_seat": "none",
                                   "first_loss_frame": -1, "net_hp": 0.0, "interval_end": "horizon",
                                   "prefix_history_id": "h", "prefix_state_id": "s"})
        return labels

    def check(self, labels, rows=None, refusals=()):
        return tp.check_branches(labels, rows or _rows_for(8), candidates=[5], seeds=SEEDS, rollouts=2,
                                 refusals=refusals)

    def test_a_complete_set_passes(self):
        self.assertTrue(self.check(self._good()))

    def test_missing_duplicate_and_misjoined_branches_are_refused(self):
        good = self._good()
        cases = {
            "missing": good[:-1],
            "duplicate": good + [dict(good[0])],
            "wrong prefix": [dict(good[0], prefix_state_id="other")] + good[1:],
            "untested action": [dict(good[0], action=9)] + good[1:],
            "unknown decision": good + [dict(good[0], decision_tick=12)],
            "rollout out of range": [dict(good[0], rollout_index=99)] + good[1:],
            "unknown domain": [dict(good[0], seed_domain="train")] + good[1:],
        }
        for name, labels in cases.items():
            with self.subTest(name), self.assertRaises(ManifestRefused):
                self.check(labels)

    def test_a_refused_action_is_a_refusal_row_not_a_gap_and_a_silent_decision_is_refused(self):
        good = [l for l in self._good() if l["action"] == 1]
        refusal = {"game_id": "g", "seat": 0, "round_index": 0, "decision_tick": 8, "action": 5,
                   "reason": "masked_candidate", "detail": ""}
        self.assertTrue(self.check(good, refusals=[refusal]))
        with self.assertRaises(ManifestRefused):
            self.check(good)
        with self.assertRaises(ManifestRefused):  # a second decision with neither labels nor a refusal
            self.check(self._good(), rows=_rows_for(8, 12), refusals=[])


@needs_engine
class BranchGenerateTests(unittest.TestCase):
    """15.3a.4 on the contact fixture: the ship against bot 8 for one 480-frame round (seed 1601), true restored
    state, plain-ship continuation, the bot as the opponent."""

    @classmethod
    def setUpClass(cls):
        extracted = tp.extract_game(CONTACT)
        cls.rows = [r for r in extracted["rows"] if r["legal_input"]["decision_tick"] in TICKS]
        cls.result = {"rows": cls.rows, "coverage": extracted["coverage"]}
        cls.out = tp.generate_branches(CONTACT, cls.result, family="fx", candidates=CANDIDATES, seeds=SEEDS)

    def by_tick(self, tick):
        return [l for l in self.out["labels"] if l["decision_tick"] == tick]

    def test_every_decision_is_labeled_and_the_masked_candidate_is_a_refusal_row(self):
        self.assertEqual({r["legal_input"]["decision_tick"] for r in self.rows}, TICKS)
        self.assertTrue(tp.check_branches(self.out["labels"], self.rows, candidates=CANDIDATES, seeds=SEEDS,
                                          rollouts=4, refusals=self.out["refusals"]))
        self.assertEqual({(r["decision_tick"], r["action"], r["reason"]) for r in self.out["refusals"]},
                         {(t, 41, "masked_candidate") for t in TICKS})
        self.assertEqual(len(self.out["summaries"]), len(TICKS))
        for label in self.out["labels"]:
            self.assertNotEqual(label["action"], 41)
            self.assertEqual(label["interval_end"] in tp.INTERVAL_ENDS, True)
            self.assertIn(label["first_loss_seat"], tp.FIRST_LOSS_SEATS)

    def test_label_fields_are_the_example_manifests_and_disjoint_from_the_other_records(self):
        fields = set(example()["records"]["branch_label"]["fields"])
        self.assertEqual(set(self.out["labels"][0]), fields)
        self.assertEqual(fields & set(self.rows[0]["legal_input"]), set(tp.IDENTITY))
        self.assertEqual(fields & set(self.rows[0]["outcome"]), set(tp.IDENTITY))

    def test_repeatable_and_every_branch_starts_from_the_same_restored_prefix(self):
        again = tp.generate_branches(CONTACT, self.result, family="fx", candidates=CANDIDATES, seeds=SEEDS)
        self.assertEqual(again["labels"], self.out["labels"])
        for row in self.rows:
            legal = row["legal_input"]
            ids = {(l["prefix_history_id"], l["prefix_state_id"]) for l in self.by_tick(legal["decision_tick"])}
            self.assertEqual(ids, {(legal["history_id"], legal["state_id"])})

    def test_a_known_improvement_is_paired_by_rollout_and_better_on_the_judge_domain(self):
        # Tick 116: the executed CROUCH_A (15); STAND_B (14) deals 5 HP more from the same state and rollout stream.
        by = {}
        for l in self.by_tick(116):
            if l["seed_domain"] == "judge":
                by.setdefault(l["rollout_index"], {})[l["action"]] = l["net_hp"]
        self.assertEqual(len(by), 8)
        self.assertTrue(all(r[14] >= r[15] for r in by.values()))
        self.assertTrue(any(r[14] > r[15] for r in by.values()))
        summary = [s for s in self.out["summaries"] if s["decision_tick"] == 116][0]
        self.assertEqual((summary["executed_action"], summary["best_action"]), (15, 14))
        self.assertGreater(summary["gain_judge"], 0)

    def test_selection_and_judge_rankings_differ_and_the_reported_gain_can_be_negative(self):
        summaries = {s["decision_tick"]: s for s in self.out["summaries"]}
        negative = [s for s in summaries.values() if s["gain_judge"] < 0]
        self.assertTrue(negative)
        differ = 0
        for s in summaries.values():
            sel, judge = s["selection_means"], s["judge_means"]
            order = sorted(sel, key=lambda a: (-sel[a], int(a) != s["executed_action"], int(a)))
            self.assertEqual(s["best_action"], int(order[0]))
            differ += max(sel, key=sel.get) != max(judge, key=judge.get)
        self.assertGreater(differ, 0)

    def test_a_row_whose_prefix_does_not_rebuild_is_a_refusal_not_a_label(self):
        bad = copy.deepcopy(self.rows[0])
        bad["legal_input"]["state_id"] = "0" * 64
        out = tp.generate_branches(CONTACT, {"rows": [bad], "coverage": {}}, family="fx", candidates=[14],
                                   seeds=SEEDS)
        self.assertEqual(out["labels"], [])
        self.assertEqual([r["reason"] for r in out["refusals"]], ["prefix_mismatch"])
        cell = out["coverage"]["by_family_stratum"]["fx/" + bad["legal_input"]["stratum"]]
        self.assertEqual(cell["refused_decisions"], 1)

    def test_an_executed_action_that_cannot_run_and_a_warmup_decision_are_refusals(self):
        impossible = copy.deepcopy(self.rows[0])
        impossible["outcome"]["executed_action"] = 41
        warm = copy.deepcopy(self.rows[1])
        warm["legal_input"]["search_status"] = "no_candidates"
        out = tp.generate_branches(CONTACT, {"rows": [impossible, warm], "coverage": {}}, family="fx",
                                   candidates=[14], seeds=SEEDS)
        self.assertEqual(out["labels"], [])
        reasons = {r["reason"] for r in out["refusals"]}
        self.assertTrue({"rollout_unavailable", "no_candidates"} <= reasons)
        cell = out["coverage"]["by_family_stratum"]
        self.assertEqual(sum(c["no_candidates"] for c in cell.values()), 1)

    def test_coverage_counts_decisions_by_family_and_stratum(self):
        cells = self.out["coverage"]["by_family_stratum"]
        self.assertTrue(all(k.startswith("fx/") for k in cells))
        self.assertEqual(sum(c["decisions"] for c in cells.values()), len(TICKS))
        self.assertEqual(sum(c["labeled"] for c in cells.values()), len(TICKS))
        self.assertEqual(sum(c["branches"] for c in cells.values()), len(self.out["labels"]))
        self.assertEqual(sum(c["refused_masked_candidate"] for c in cells.values()), len(TICKS))

    def test_unfrozen_budgets_and_overlapping_domains_are_refused(self):
        for kwargs in ({"horizon": 60}, {"horizon": 16}, {"rollouts": 5},
                       {"seeds": {"selection": [1, 2], "judge": [2, 3]}}, {"seeds": {"selection": [1], "judge": []}}):
            with self.subTest(**kwargs), self.assertRaises(ManifestRefused):
                tp.generate_branches(CONTACT, self.result, **{**dict(family="fx", candidates=[14], seeds=SEEDS),
                                                              **kwargs})

    def test_a_checkpoint_opponent_is_continued_as_that_checkpoint(self):
        directory = FIXTURES / "seat1_selfplay"
        extracted = tp.extract_game(directory)
        sub = {"rows": extracted["rows"][-1:], "coverage": extracted["coverage"]}
        out = tp.generate_branches(directory, sub, family="selfplay", candidates=[14, 15, 3], seeds=SEEDS)
        self.assertTrue(out["labels"])
        self.assertTrue(tp.check_branches(out["labels"], sub["rows"], candidates=[14, 15, 3], seeds=SEEDS,
                                          rollouts=4, refusals=out["refusals"]))


REAL = ROOT / "eval/research/15.3a/manifest.json"


class RealManifestTests(unittest.TestCase):
    """15.3a.6a. The frozen manifest and the driver's refusals. No engine, no game."""

    @classmethod
    def setUpClass(cls):
        cls.document = json.loads(REAL.read_text(encoding="utf-8"))
        # After the measured run its output directory exists, and validate refuses an existing output: the output
        # check is the driver's refusal to overwrite, not part of what these tests pin, so point it at a free path.
        cls.checkable = dict(cls.document, outputs=["eval/research/15.3a/run-test-free/score"])

    def test_the_manifest_validates_for_launch_and_matches_the_freeze(self):
        self.assertEqual(tp.validate(self.checkable, launch=True), [])
        self.assertEqual(self.document["outputs"], ["eval/research/15.3a/run/score"])
        doc = self.document
        self.assertFalse(doc["fabricated"])
        self.assertEqual(len(doc["games"]), 240)
        split = {f["id"]: (f["split"], f["role"], f["line14_reserved"]) for f in doc["families"]}
        self.assertEqual(split, {
            "exp1": ("fitting", "pressure", False), "s42c": ("fitting", "contrast", False),
            "exp2": ("calibration", "pressure", False), "s42b": ("calibration", "contrast", False),
            "s43a": ("evaluation", "pressure", True), "s43c": ("evaluation", "pressure", True),
            "s43e": ("evaluation", "pressure", True), "s43g": ("evaluation", "pressure", True),
            "self": ("evaluation", "contrast", False), "s42a": ("evaluation", "contrast", False)})
        counts = {}
        for game in doc["games"]:
            counts.setdefault(game["family"], {0: 0, 1: 0})[game["seat"]] += 1
        self.assertEqual({f: sum(c.values()) for f, c in counts.items()},
                         {"exp1": 40, "s42c": 40, "exp2": 20, "s42b": 20, "s43a": 20, "s43c": 20, "s43e": 20,
                          "s43g": 20, "self": 20, "s42a": 20})
        self.assertTrue(all(c[0] == c[1] for c in counts.values()))
        for fid in ("exp1", "s43a", "s42b"):
            seeds = sorted({g["seed"] for g in doc["games"] if g["family"] == fid})
            self.assertEqual(seeds, [170000 + 1000 * i for i in range(len(seeds))])
        self.assertEqual({g["seed"] for g in doc["games"] if g["family"] == "exp1"} >=
                         {g["seed"] for g in doc["games"] if g["family"] == "s43a"}, True)

    def test_backend_quota_thresholds_and_the_self_family_follow_the_freeze(self):
        doc = self.document
        self.assertEqual((doc["backend"]["rounds"], doc["backend"]["round_frames"], doc["backend"]["search"],
                          doc["backend"]["honest"], doc["backend"]["search_threads"], doc["backend"]["search_lead"]),
                         (1, 3600, "3,4,16", 4, 2, 1))
        self.assertEqual(doc["quota"], {"per_stratum_per_game": 6})
        self.assertEqual(doc["thresholds"], {"min_gain_hp": 10.0, "false_switch_tolerance": 0.05,
                                             "min_decisions_per_family": 100})
        self.assertEqual(doc["seeds"], {"selection": [9101, 9102, 9103], "judge": [9201, 9202, 9203]})
        self_family = next(f for f in doc["families"] if f["id"] == "self")
        self.assertEqual(self_family["opponent"]["weights"], doc["actor"]["weights"])
        self.assertEqual(doc["scoring"]["bootstrap"], {"resamples": 1000, "seed": 20261120, "level": 0.95})
        self.assertEqual(doc["scoring"]["controls"], {"shuffle_seed": 17, "shuffles": 12})

    def test_the_dry_run_lists_every_game_and_the_smoke_plan_is_one_per_family(self):
        text = tp.render(tp.dry_run(self.checkable))
        self.assertEqual(sum(1 for line in text.splitlines() if line.startswith("  sim-")), 240)
        self.assertIn("READY", text.splitlines()[0])
        jobs = tp.game_jobs(self.document, smoke=True)
        self.assertEqual([j["family"] for j in jobs], [f["id"] for f in self.document["families"]])
        self.assertEqual({j["seat"] for j in jobs}, {0})
        self.assertEqual(len(tp.game_jobs(self.document)), 240)

    def test_the_capture_record_for_a_planned_game_is_one_the_extractor_reads(self):
        record = tp.capture_record(self.document, "sim-s43c-seat1-seed171000")
        self.assertEqual((record["seat"], record["seed"], record["rounds"], record["round_frames"]),
                         (1, 171000, 1, 3600))
        self.assertEqual(record["search"], {"k": 3, "n": 4, "h": 16, "honest": 4, "threads": 2, "lead": 1,
                                            "seed": 171000})
        self.assertEqual(set(record), set(tp.CAPTURE_KEYS))
        self.assertIn("s43c-atk-ship_searched", record["opponent"]["path"])

    def test_run_sh_refuses_a_manifest_whose_hash_is_not_the_frozen_one(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            changed = self.document.copy()
            changed["quota"] = {"per_stratum_per_game": 7}
            (Path(tmp) / "manifest.json").write_text(json.dumps(changed, indent=1) + "\n")
            shutil.copy(ROOT / "eval/research/15.3a/manifest.sha256", Path(tmp) / "manifest.sha256")
            out = Path(tmp) / "out"
            run = subprocess.run(["bash", str(ROOT / "eval/research/15.3a/run.sh")], capture_output=True, text=True,
                                 env={"PATH": "/usr/bin:/bin", "MANIFEST": str(Path(tmp) / "manifest.json"),
                                      "OUT": str(out), "SMOKE": "1"})
            self.assertEqual(run.returncode, 3)
            self.assertIn("REFUSED", run.stderr)
            self.assertFalse(out.exists())  # nothing was created, no game was played
            (Path(tmp) / "manifest.sha256").unlink()
            run = subprocess.run(["bash", str(ROOT / "eval/research/15.3a/run.sh")], capture_output=True, text=True,
                                 env={"PATH": "/usr/bin:/bin", "MANIFEST": str(Path(tmp) / "manifest.json"),
                                      "OUT": str(out), "SMOKE": "1"})
            self.assertEqual(run.returncode, 3)

    def test_the_committed_hash_is_the_manifests(self):
        recorded = (ROOT / "eval/research/15.3a/manifest.sha256").read_text().split()[0]
        self.assertEqual(recorded, hashlib.sha256(REAL.read_bytes()).hexdigest())


def _attack():
    from types import SimpleNamespace as N
    return N(empty_flag=True, current_hit_area=N(left=0, right=0, top=0, bottom=0), speed_x=0, speed_y=0, active=0,
             current_frame=-1, hit_damage=0, attack_type=0)


def _fighter():
    from types import SimpleNamespace as N
    return N(hp=400, energy=300, left=40, right=80, top=160, bottom=200, speed_x=0, speed_y=0, remaining_frame=0,
             hit_count=0, state=0, action=0, front=True, control=True, hit_confirm=False, attack_data=_attack(),
             projectile_attack=[_attack(), _attack(), _attack()])


@needs_engine
class BranchProbeTests(unittest.TestCase):
    """15.3a.3. fice_probe_run_branches: the list probe plus per-branch damage timing. The damage accounting is
    fixtured in engine/tests/test_distil.c (no damage, each seat, simultaneous, round end, game end, both seats on a
    real rollout, a short round); these tests cover the library boundary."""

    def _probe(self, engine, seat):
        from types import SimpleNamespace as N
        weights = ROOT / "eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin"
        frozen = ROOT / "eval/bridge_checkpoints/s3-obsv3-d8-s75/0000000099614720.bin"
        chars = tp.ROOT / "third_party/FightingICE7.1/data/characters"
        probe = engine.probe_create(str(weights), str(frozen), str(chars), "ZEN", "ZEN", seat, 41, 2, 1, 8)
        engine.probe_set_match(probe, 1, 40)
        engine.probe_round_start(probe, 0)
        ctrl = engine.ctrl(0, 0, 0, 4, False)
        for index in range(20):
            frame = N(empty_flag=False, current_frame_number=index, character_data=[_fighter(), _fighter()])
            engine.probe_observe(probe, engine.pack(frame, 40), ctrl.key if ctrl.valid else 0, ctrl)
            engine.probe_step_keys(probe, 0, 0)
            engine.probe_set_action(probe, 0)
            ctrl = engine.ctrl(0, 0, index % 4, 4, True)
        return probe

    def test_branch_record_extends_the_list_probe_and_checks_its_buffer(self):
        from bridge import fice
        engine = fice.Engine()
        for seat in (0, 1):
            probe = self._probe(engine, seat)
            try:
                union = engine.probe_run(probe, 3, 4, 16, 1, fice.PROBE_STATE_TRUE, fice.PROBE_OPP_LIVE,
                                         None, None, None, 41)
                cands = [union.candidate[i] for i in range(union.core.k)]
                for state in (fice.PROBE_STATE_TRUE, fice.PROBE_STATE_HONEST):
                    for opp in (fice.PROBE_OPP_LIVE, fice.PROBE_OPP_SCRIPTED):
                        plain = engine.probe_run_list(probe, 3, 4, 16, 1, state, opp, cands, None, None, 41, crn=1)
                        branch = engine.probe_run_branches(probe, 3, 4, 16, 1, state, opp, cands, None, None, 41,
                                                           crn=1)
                        self.assertEqual((branch.version, branch.size), (fice.PROBE_BRANCH_VERSION,
                                                                         ctypes.sizeof(branch)))
                        self.assertEqual(bytes(branch.base), bytes(plain))
                        again = engine.probe_run_branches(probe, 3, 4, 16, 1, state, opp, cands, None, None, 41,
                                                          crn=1)
                        self.assertEqual(bytes(again), bytes(branch))
                        for i in range(plain.core.k):
                            for j in range(plain.core.n):
                                first, loser = branch.first_loss_frame[i][j], branch.loser[i][j]
                                self.assertEqual(first == fice.BRANCH_NO_LOSS, loser == 0)
                                own, opp_loss = branch.own_loss[i][j], branch.opp_loss[i][j]
                                self.assertEqual(branch.net[i][j], opp_loss - own)
                                self.assertTrue(1 <= branch.frames[i][j] <= 16)
                                if branch.end_kind[i][j] == fice.BRANCH_END_HORIZON:
                                    self.assertEqual(branch.net[i][j], plain.returns[i][j])
                for size in (0, ctypes.sizeof(fice.FiceProbeBranchDiag) - 1, ctypes.sizeof(fice.FiceProbeDiag)):
                    with self.assertRaises(ValueError):
                        engine.probe_run_branches(probe, 3, 4, 16, 1, fice.PROBE_STATE_TRUE, fice.PROBE_OPP_LIVE,
                                                  cands, None, None, 41, buffer_size=size)
                with self.assertRaises(ValueError):  # a masked or duplicate candidate is still refused
                    engine.probe_run_branches(probe, 3, 4, 16, 1, fice.PROBE_STATE_TRUE, fice.PROBE_OPP_LIVE,
                                              [cands[0], cands[0]], None, None, 41)
            finally:
                engine.probe_free(probe)


def example_ids():
    return [s["id"] for s in example()["strata"]]


if __name__ == "__main__":
    unittest.main()
