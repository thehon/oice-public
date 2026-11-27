"""Line 14.1a. Corpus plan, tags, branching and behaviour. No capture."""
import json
import unittest
from copy import deepcopy

from tools.position_archive import TAGS
from tools.research14_probe import (
    ORDINARY, REQUIRED_CHECKPOINTS, SEARCH_LEAD, TV_FLOOR, ProbeRefused, _echo_slow,
    _probe_tables, _search_choice, _search_within_row, _total_variation, approach_measures,
    behaviour_counts, factor_report, search_axis, states_per_minute,
    behaviour_report, behaviour_table, build_plan, capture, capture_cells, coverage,
    deployment_features, entry_identities, ordered_map, probe_actions,
    refuse_reserved_lineage, sample_decisions, score_capture, tag_decisions, validate_plan,
)
from tools.local_data import needs_local_data


def _fighter(**over):
    fighter = {
        "control": 1, "state": "STAND", "cx": 100, "sx": 0, "sy": 0,
        "action": "STAND", "rem": 10, "hp": 400, "attacking": False,
    }
    fighter.update(over)
    return fighter


def _tables():
    table = {"jump_in": 80, "recovery_frames": {}, "down_frames": {}}
    return (table, table)


def _decision(fighters, actions, tag="ordinary", **extra):
    row = {
        "p": fighters, "actions": actions, "tables": _tables(), "jump_in": 80,
        "seat": 0, "source_game": "g1", "checkpoint": "s41c", "family": "s32",
        "round": 0, "frame": 10, "tag": tag, "stratum": "plain", "split": "train",
    }
    row.update(extra)
    return row


@needs_local_data
class PlanTest(unittest.TestCase):
    def test_plan_requires_three_checkpoints_and_blocks_capture(self):
        plan = build_plan()
        self.assertEqual([item["id"] for item in plan["source_checkpoints"]], list(REQUIRED_CHECKPOINTS))
        self.assertEqual(plan["tags"], list(TAGS))
        self.assertTrue(plan["ordinary_control"])
        self.assertTrue(plan["quotas"]["frozen"])
        self.assertEqual(plan["quotas"]["games"], 600)
        self.assertEqual(plan["quotas"]["decisions"], 1440)
        self.assertEqual(plan["quotas"]["per_tag"]["approach"], 240)
        splits = {item["id"]: item["split"] for item in plan["opponents"]}
        self.assertEqual(splits, {
            "s32": "train", "s40a2": "train", "EXP1": "calibration",
            "EXP2": "calibration", "s39b2": "reserved",
        })
        self.assertFalse(plan["collection_authorized"])
        cells = capture_cells()
        self.assertEqual(len(cells), 60)
        self.assertEqual(sum(cell["games"] for cell in cells), 600)
        with self.assertRaises(ProbeRefused) as dirty:
            validate_plan(plan, launch=True)
        self.assertIn("clean commit", str(dirty.exception))
        plan["code_pin"]["git"] = plan["code_pin"]["git"].split("-dirty")[0]
        with self.assertRaises(ProbeRefused) as missing:
            capture(plan, [])
        self.assertIn("checkpoint", str(missing.exception))

    def test_reserved_lineage_overlap_is_refused(self):
        plan = build_plan()
        extra = deepcopy(plan["opponents"][1])
        extra["id"] = "EXP2"
        extra["split"] = "reserved"
        extra["lineage"] = {
            "run_id": "s40b2-exp-picksearch-fromexp1-s99",
            "parent_run": plan["opponents"][1]["lineage"]["run_id"],
            "training_target": "s39d-gen2-d14-s77",
        }
        with self.assertRaises(ProbeRefused) as caught:
            refuse_reserved_lineage(plan["opponents"] + [extra])
        self.assertIn("parent_run", str(caught.exception))

    def test_held_out_source_is_refused(self):
        plan = build_plan()
        plan["source_games"] = [{"id": "s6-exp-s75-s93", "opponent": "s6-exp-s75-s93", "split": "train"}]
        with self.assertRaises(ProbeRefused) as caught:
            validate_plan(plan)
        self.assertIn("held-out", str(caught.exception))


@needs_local_data
class CorpusTest(unittest.TestCase):
    def test_ordinary_does_not_fill_a_neutral_quota(self):
        far = [_fighter(cx=0), _fighter(cx=900)]
        near = [_fighter(cx=100, sx=5), _fighter(cx=200, sx=0)]
        tables = _tables()
        tagged = tag_decisions(
            [
                _decision(far, ["STAND", "STAND"], frame=1),
                _decision(near, ["STAND", "STAND"], frame=80),
            ],
            tables, poke=80,
        )
        labels = [row["tag"] for row in tagged]
        self.assertIn(ORDINARY, labels)
        self.assertIn("approach", labels)
        plan = build_plan()
        plan["code_pin"]["git"] = plan["code_pin"]["git"].split("-dirty")[0]
        plan["quotas"] = {
            "frozen": True, "games": 1, "decisions": 1,
            "per_tag": {tag: 1 for tag in TAGS},
        }
        entries = []
        for checkpoint in REQUIRED_CHECKPOINTS:
            entries.append(_decision(far, ["STAND", "STAND"], checkpoint=checkpoint, tag=ORDINARY))
        before = deepcopy(plan["quotas"])
        with self.assertRaises(ProbeRefused) as caught:
            capture(plan, entries)
        self.assertIn("shortfall", str(caught.exception))
        self.assertEqual(plan["quotas"], before)

    def test_repeated_identities_and_no_game_leakage(self):
        one = _decision([_fighter(), _fighter(cx=200)], ["STAND", "STAND"], frame=10)
        two = _decision([_fighter(), _fighter(cx=200)], ["STAND", "STAND"], frame=11)
        self.assertEqual(entry_identities([one, two]), entry_identities([one, two]))
        leaked = [
            dict(one, split="train", checkpoint="s41c"),
            dict(two, split="reserved", checkpoint="s42a"),
            dict(one, split="train", checkpoint="pick", frame=12),
        ]
        plan = build_plan()
        plan["code_pin"]["git"] = plan["code_pin"]["git"].split("-dirty")[0]
        plan["quotas"] = {"frozen": True, "games": 1, "decisions": 1, "per_tag": {tag: 0 for tag in TAGS}}
        with self.assertRaises(ProbeRefused) as caught:
            capture(plan, leaked)
        self.assertIn("leakage", str(caught.exception))

    def test_coverage_keeps_checkpoint_seat_and_stratum(self):
        rows = [
            _decision([_fighter(), _fighter()], ["STAND", "STAND"], checkpoint=name, stratum=stratum)
            for name in REQUIRED_CHECKPOINTS for stratum in ("plain", "search")
        ]
        report = coverage(rows)
        self.assertEqual(set(report["checkpoint"]), set(REQUIRED_CHECKPOINTS))
        self.assertEqual(set(report["stratum"]), {"plain", "search"})
        self.assertIn("0", report["seat"])


class BehaviourTest(unittest.TestCase):
    def test_definitions_and_separate_probe(self):
        distance, closing = approach_measures([_fighter(cx=100, sx=5), _fighter(cx=200, sx=0)])
        self.assertEqual(distance, 100)
        self.assertGreater(closing, 0)
        fighters = [_fighter(cx=100), _fighter(cx=160)]
        committed = [
            _fighter(cx=100, action="STAND_F_D_DFB"),
            _fighter(cx=160, hp=360, action="STAND_A"),
        ]
        guarded = [
            _fighter(cx=100, hp=390, action="STAND_GUARD"),
            _fighter(cx=160, hp=360, action="STAND_B"),
        ]
        sequence = [
            _decision(fighters, [3, 7], round=0),
            _decision(committed, [1, 4], round=0),
            _decision(guarded, [0, 2], round=0),
        ]
        counts = behaviour_counts(sequence, 0, poke=80, jump_in=80, tables=_tables())
        self.assertEqual(counts["slow_commitment"], 1)
        self.assertEqual(counts["slow_opportunities"], 3)
        self.assertEqual(counts["guard_opportunity"], 2)
        self.assertEqual(counts["guard_action"], 1)
        self.assertEqual(counts["opener_damage"], 40)
        clear = [_fighter(cx=0, hp=400), _fighter(cx=900, hp=300)]
        later = [_fighter(cx=0, hp=390), _fighter(cx=900, hp=300)]
        window = [
            _decision([_fighter(cx=0, hp=400), _fighter(cx=900, hp=400)], [0, 0], round=0, frame=1),
            _decision(clear, [0, 0], round=0, frame=2),
            _decision(later, [0, 0], round=0, frame=3),
        ]
        closed = behaviour_counts(window, 0, poke=80, jump_in=80, tables=_tables())
        self.assertEqual(closed["opener_damage"], 100)
        self.assertEqual(closed["subsequent_hp_cost"], 0)
        report = behaviour_report(
            [("g1", sequence), ("g2", sequence)], 0, 80, 80, _tables(),
        )
        self.assertEqual(report["slow_commitment"]["denominator"], "slow_opportunities")
        self.assertEqual(report["slow_commitment"]["n_games"], 2)
        self.assertEqual(report["n_games"], 2)
        visited = {
            ("s41c", 0, "plain"): [_decision(fighters, ["STAND", "STAND"], tag="approach")],
            ("s42a", 0, "plain"): [_decision(fighters, ["STAND", "STAND"], tag="neutral_close")],
        }
        table = behaviour_table(visited)
        self.assertFalse(table["occupancy_is_action_quality"])
        self.assertEqual(table["occupancy"][0]["stratum"], "plain")
        probes = probe_actions({"state-a": {"s41c": 3, "s42a": 3, "pick": 7}})
        self.assertTrue(probes[0]["action_difference"])
        self.assertEqual(probes[0]["kind"], "restored_probe")

    def test_truth_state_is_not_a_deployment_feature(self):
        deployment_features({"history": [1]})
        with self.assertRaises(ProbeRefused) as caught:
            deployment_features({"history": [1], "truth": {"hp": 1}})
        self.assertIn("truth-state", str(caught.exception))

    def test_sample_keeps_the_cap_and_a_shortfall_does_not_lower_it(self):
        thin = []
        for source in REQUIRED_CHECKPOINTS:
            for stratum in ("plain", "search"):
                thin.append({
                    "checkpoint": source, "stratum": stratum, "tag": "approach",
                    "source_game": f"{source}-{stratum}", "frame": 1,
                })
        with self.assertRaises(ProbeRefused) as short:
            sample_decisions(thin, per_tag=40, cap=3, seed=14102)
        self.assertIn("frozen", str(short.exception))
        self.assertIn("anti_air", str(short.exception))
        rows = []
        for source in REQUIRED_CHECKPOINTS:
            for stratum in ("plain", "search"):
                for tag in ("neutral_close", "approach", "anti_air", "pre_punish", "wakeup", ORDINARY):
                    for game in range(14):
                        for frame in range(3):
                            rows.append({
                                "checkpoint": source, "stratum": stratum, "tag": tag,
                                "source_game": f"{source}-{stratum}-{tag}-{game}", "frame": frame,
                            })
        chosen = sample_decisions(rows, per_tag=40, cap=3, seed=14102)
        self.assertEqual(len(chosen), 1440)
        per_game = {}
        for row in chosen:
            key = (row["checkpoint"], row["stratum"], row["tag"], row["source_game"])
            per_game[key] = per_game.get(key, 0) + 1
        self.assertLessEqual(max(per_game.values()), 3)

    def test_a_partial_capture_is_refused(self):
        import tempfile
        from pathlib import Path
        cells = capture_cells()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for cell in cells[:-1]:
                path = root / cell["name"]
                path.mkdir()
                (path / "game.jsonl").write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ProbeRefused) as caught:
                score_capture(root, cells)
            self.assertIn("partial", str(caught.exception))
            last = root / cells[-1]["name"]
            last.mkdir()
            (last / "game.jsonl").write_text("{}\n", encoding="utf-8")
            report = score_capture(root, cells)
        self.assertEqual(report["cells"], 60)
        self.assertEqual(report["games"], 600)
        self.assertEqual(report["repeat_seeds"], [14105, 14106, 14107])


@needs_local_data
class EngineRestoreTest(unittest.TestCase):
    def test_restored_state_matches_the_log_and_a_branch_does_not_change_it(self):
        import json
        import os
        import subprocess
        import tempfile
        from pathlib import Path

        from tools.position_archive import (
            CHARS, frames_exact, learned_player, load_game, play_game, restore_state, sha256_file,
        )

        binary = Path("engine/build/fice_archive")
        self.assertTrue(binary.is_file(), "engine/build/fice_archive is missing")
        lib = "third_party/PufferLib/raylib-5.5_linux_amd64/lib"
        previous = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = lib if not previous else lib + ":" + previous
        policy = learned_player("s41c-ctl-d14-s101", "0000000099614720.bin")
        opponent = learned_player("s32-exp-ship-s94", "0000000099614720.bin")
        engine_sha = sha256_file(binary)

        def points(decisions):
            rounds = {}
            for index, row in enumerate(decisions):
                rounds.setdefault(row["round"], []).append(index)
            ordered = sorted(rounds)
            self.assertGreaterEqual(len(ordered), 2)
            first, second = ordered[0], ordered[1]
            self.assertGreaterEqual(len(rounds[first]), 3)
            mid = rounds[first][len(rounds[first]) // 2]
            return [rounds[first][0], mid, rounds[first][-1], rounds[second][0]]

        def frame(number, snaps):
            def one(fighter):
                return {
                    "hp": fighter["hp"], "x": fighter["x"], "y": fighter["y"],
                    "state_id": fighter["state"], "action_id": fighter["action"],
                    "remaining_frames": fighter["rem"],
                }
            return {"current_frame": number, "P1": one(snaps[0]), "P2": one(snaps[1])}

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for seat in (0, 1):
                path = root / f"seat{seat}.jsonl"
                play_game(
                    binary, CHARS, f"probe-seat{seat}", 141, policy, opponent, seat, path,
                    engine_sha, round_frames=240, rounds=2,
                )
                header, decisions = load_game(path)
                self.assertIsInstance(decisions[0]["actions"][0], int)
                self.assertIsInstance(decisions[0]["actions"][1], int)
                for index in points(decisions):
                    target = decisions[index]
                    entry = {
                        "c1": header["c1"], "c2": header["c2"], "seed": header["seed"],
                        "rounds": header["rounds"], "round_frames": header["round_frames"],
                        "delay": header["delay"], "action_repeat": header["action_repeat"],
                        "java_round_start": header["java_round_start"],
                        "mirror_spawn": header["mirror_spawn"],
                        "policy_cadence": header["policy_cadence"],
                        "engine_sha256": header["engine_sha256"],
                        "actions": [row["actions"] for row in decisions[:index]],
                        "state_hash": target["hash"],
                    }
                    restored = restore_state(binary, entry, CHARS)
                    self.assertEqual(restored["hash"], target["hash"])
                    self.assertEqual(restored["p"], target["p"])
                    self.assertTrue(frames_exact(
                        [frame(target["frame"], target["p"])],
                        [frame(restored["frame"], restored["p"])],
                    ))
                counts = behaviour_counts(decisions, seat, poke=80, jump_in=120, tables=_tables())
                self.assertGreaterEqual(counts["guard_opportunities"], 0)
            plain = root / "plain.jsonl"
            branched = root / "branched.jsonl"
            play_game(
                binary, CHARS, "probe-branch", 141, policy, opponent, 0, plain,
                engine_sha, round_frames=240, rounds=2,
            )
            cmd = [
                str(binary), "play", "--chars", str(CHARS), "--c1", "ZEN", "--c2", "ZEN",
                "--source", "probe-branch", "--seed", "141", "--seat", "0",
                "--java-round-start", "1", "--mirror-spawn", "0",
                "--policy-cadence", "frame", "--engine-sha", engine_sha,
                "--rounds", "2", "--round-frames", "240", "--delay", "14", "--action-repeat", "4",
                "--policy-weights", policy["weights"], "--policy-id", policy["id"],
                "--opponent-weights", opponent["weights"], "--opponent-id", opponent["id"],
                "--out", str(branched),
                "--branch-at", "3", "--rollout-seed", "14104", "--repeat-seed", "14105",
            ]
            result = subprocess.run(cmd, check=False, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("branch ", result.stderr)
            self.assertEqual(plain.read_bytes(), branched.read_bytes())
            logged = json.loads(plain.read_text(encoding="utf-8").splitlines()[0])
            self.assertNotEqual(logged["policy_rng"], 14104)
            self.assertNotEqual(logged["opponent_rng"], 14105)
            self.assertNotEqual(logged["env_rng"], 14104)


@needs_local_data
class RoundBoundaryTest(unittest.TestCase):
    def test_probs_and_search_restore_after_a_cut_round(self):
        import json
        import os
        import subprocess
        import tempfile
        from pathlib import Path

        from tools.position_archive import (
            CHARS, config_block, learned_player, load_game, play_game, restore_state, sha256_file,
        )

        binary = Path("engine/build/fice_archive")
        self.assertTrue(binary.is_file())
        lib = "third_party/PufferLib/raylib-5.5_linux_amd64/lib"
        previous = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = lib if not previous else lib + ":" + previous
        policy = learned_player("s41c-ctl-d14-s101", "0000000099614720.bin")
        opponent = learned_player("s32-exp-ship-s94", "0000000099614720.bin")
        engine_sha = sha256_file(binary)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "ko.jsonl"
            play_game(
                binary, CHARS, "round-boundary", 141, policy, opponent, 0, path,
                engine_sha, round_frames=18, rounds=3,
            )
            header, decisions = load_game(path)
            by_round = {}
            for row in decisions:
                by_round.setdefault(row["round"], []).append(row)
            ordered = sorted(by_round)
            self.assertGreaterEqual(len(ordered), 3)
            self.assertTrue(
                any(len(row["keys"]) < header["action_repeat"] for row in decisions),
                "no action window was cut by a round end")
            for rnd in ordered[1:3]:
                target = by_round[rnd][len(by_round[rnd]) // 2]
                index = decisions.index(target)
                entry = {
                    "c1": header["c1"], "c2": header["c2"], "seed": header["seed"],
                    "rounds": header["rounds"], "round_frames": header["round_frames"],
                    "delay": header["delay"], "action_repeat": header["action_repeat"],
                    "java_round_start": header["java_round_start"],
                    "mirror_spawn": header["mirror_spawn"],
                    "policy_cadence": header["policy_cadence"],
                    "engine_sha256": header["engine_sha256"],
                    "actions": [row["actions"] for row in decisions[:index]],
                    "state_hash": target["hash"],
                }
                restored = restore_state(binary, entry, CHARS)
                self.assertEqual(restored["hash"], target["hash"], f"round {rnd}")
                prefix = config_block(entry)
                prefix += "".join(f"{pair[0]} {pair[1]}\n" for pair in entry["actions"])
                probed = subprocess.run(
                    [str(binary), "probs", "--chars", str(CHARS), "--c1", "ZEN", "--c2", "ZEN",
                     "--seed", str(header["seed"]), "--seat", "0",
                     "--rounds", str(header["rounds"]),
                     "--round-frames", str(header["round_frames"]),
                     "--delay", str(header["delay"]),
                     "--action-repeat", str(header["action_repeat"]),
                     "--java-round-start", "1", "--mirror-spawn", "0",
                     "--policy-cadence", "frame", "--engine-sha", engine_sha,
                     "--policy-weights", policy["weights"]],
                    input=prefix, text=True, capture_output=True, check=False,
                )
                self.assertEqual(probed.returncode, 0, probed.stderr)
                self.assertEqual(json.loads(probed.stdout)["hash"], target["hash"], f"round {rnd}")
            env = dict(os.environ)
            env["PYTHONPATH"] = "."
            capture = root / "bridge" / "captures" / "g0" / "game"
            capture.mkdir(parents=True)
            played = subprocess.run(
                [".venv/bin/python", "tools/eval_bridge.py", "--games", "1", "--seed", "141",
                 "--rounds", "3", "--round-frames", "18", "--port", "35151",
                 "--c1", "ZEN", "--c2", "ZEN", "--weights", policy["weights"],
                 "--opponent-weights", opponent["weights"], "--capture-dir", str(capture)],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(played.returncode, 0, played.stderr[-400:] + played.stdout[-400:])
            sealed = subprocess.run(
                [".venv/bin/python", "tools/research14_probe.py", "--seal", str(capture),
                 "--game-id", "round-boundary", "--source", "s41c", "--stratum", "plain",
                 "--seat", "0", "--opponent", "s32", "--split", "train", "--seed", "141",
                 "--rounds", "3", "--round-frames", "18",
                 "--weights", policy["weights"], "--opponent-weights", opponent["weights"]],
                env=env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(sealed.returncode, 0, sealed.stderr)
            from tools.research14_probe import _load_confirmed
            rows = _load_confirmed(root / "bridge")
            self.assertEqual(len(rows), 1)
            bridge_decisions = rows[0][2]
            manifest = rows[0][0]
            rounds = {}
            for row in bridge_decisions:
                rounds.setdefault(row["round"], []).append(row)
            ordered_bridge = sorted(rounds)
            self.assertGreaterEqual(len(ordered_bridge), 3)
            record = capture / "p1.json"
            for rnd in ordered_bridge[1:3]:
                sample = rounds[rnd][len(rounds[rnd]) // 2]
                choice = _search_choice(
                    record, manifest, Path(policy["weights"]), 0, 14104, 14105,
                    sample["round"], sample["frame"])
                self.assertIsInstance(choice, int)
            # The two capture states named in rework 6 are not in this tree.
            # This sealed game is the same prefix search. One thread is the
            # reference; 200 repeats at 2 and 4 threads must match it.
            sample = rounds[ordered_bridge[1]][len(rounds[ordered_bridge[1]]) // 2]
            one = _search_choice(
                record, manifest, Path(policy["weights"]), 0, 14104, 14105,
                sample["round"], sample["frame"], threads=1)
            for threads in (2, 4):
                for _rep in range(200):
                    got = _search_choice(
                        record, manifest, Path(policy["weights"]), 0, 14104, 14105,
                        sample["round"], sample["frame"], threads=threads)
                    self.assertEqual(got, one)


def _abort_worker(task):
    import os
    os.abort()


class ProbeTableTest(unittest.TestCase):
    def test_total_variation_floor_and_job_order(self):
        self.assertAlmostEqual(_total_variation([1.0, 0.0], [0.0, 1.0]), 1.0)
        self.assertAlmostEqual(_total_variation([0.6, 0.4], [0.5, 0.5]), 0.1)
        self.assertLess(0.1, TV_FLOOR)
        self.assertGreaterEqual(0.2, TV_FLOOR)
        values = [2, 0, 5, 1, 4, 3]
        tasks = list(enumerate(values))
        serial = ordered_map(tasks, 1, _echo_slow)
        pooled = ordered_map(tasks, 3, _echo_slow)
        self.assertEqual(serial, values)
        self.assertEqual(pooled, values)
        with self.assertRaises(ProbeRefused):
            ordered_map(tasks, 0, _echo_slow)

    def test_a_dead_worker_is_a_named_failure(self):
        import time
        started = time.perf_counter()
        with self.assertRaises(ProbeRefused) as caught:
            ordered_map([(7, "round-1-frame-4")], 2, _abort_worker, timeout=5)
        self.assertLess(time.perf_counter() - started, 8)
        self.assertIn("7", str(caught.exception))
        self.assertIn("round-1-frame-4", str(caught.exception))

    def test_search_within_state_rate_is_at_least_the_per_source_rate(self):
        one = _search_within_row("ordinary", [(1, 3)])
        self.assertAlmostEqual(one["rate"], 1 / 3)
        self.assertEqual(one["state_rate"], 1.0)
        self.assertGreaterEqual(one["state_rate"], one["rate"])
        two = _search_within_row("ordinary", [(1, 3), (0, 3)])
        self.assertAlmostEqual(two["rate"], 1 / 6)
        self.assertEqual(two["state_rate"], 0.5)
        self.assertGreaterEqual(two["state_rate"], two["rate"])
        quiet = _search_within_row("ordinary", [(0, 3), (0, 3)])
        self.assertEqual(quiet["rate"], 0.0)
        self.assertEqual(quiet["state_rate"], 0.0)


@needs_local_data
class BridgeCaptureTest(unittest.TestCase):
    def test_plain_and_search_cells_score_three_tables(self):
        import os
        import subprocess
        import tempfile
        from pathlib import Path

        binary = Path("engine/build/fice_archive")
        replay = Path("engine/build/fice_replay")
        self.assertTrue(binary.is_file() and replay.is_file())
        lib = "third_party/PufferLib/raylib-5.5_linux_amd64/lib"
        env = dict(os.environ)
        env["LD_LIBRARY_PATH"] = lib if "LD_LIBRARY_PATH" not in env else lib + ":" + env["LD_LIBRARY_PATH"]
        env["PYTHONPATH"] = "."
        source = "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
        opponent = "eval/bridge_checkpoints/s32-exp-ship-s94/0000000099614720.bin"
        search = ["--honest", "4", "--search-threads", "2", "--search-lead", "1"]
        cells = []
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            specs = (
                ("plain", [], "35141", 0, source, opponent),
                ("search", ["--search", "3,4,16", *search], "35142", 0, source, opponent),
                ("search", ["--opponent-search", "3,4,16", *search], "35143", 1, opponent, source),
            )
            for stratum, extra, port, seat, weights, opp_w in specs:
                name = f"s41c-{stratum}-s32-s{seat}"
                capture = root / name / "captures" / "g0" / "game"
                capture.mkdir(parents=True)
                proc = subprocess.run(
                    [".venv/bin/python", "tools/eval_bridge.py", "--games", "1", "--seed", "141",
                     "--rounds", "1", "--round-frames", "48", "--port", port,
                     "--c1", "ZEN", "--c2", "ZEN", "--weights", weights,
                     "--opponent-weights", opp_w, "--capture-dir", str(capture), *extra],
                    env=env, capture_output=True, text=True, check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr[-500:] + proc.stdout[-500:])
                self.assertIn("exit 0 game 0", proc.stdout)
                sealed = subprocess.run(
                    [".venv/bin/python", "tools/research14_probe.py", "--seal", str(capture),
                     "--game-id", name, "--source", "s41c", "--stratum", stratum, "--seat", str(seat),
                     "--opponent", "s32", "--split", "train", "--seed", "141",
                     "--rounds", "1", "--round-frames", "48",
                     "--weights", weights, "--opponent-weights", opp_w],
                    env=env, capture_output=True, text=True, check=False,
                )
                self.assertEqual(sealed.returncode, 0, sealed.stderr)
                cells.append({
                    "name": name, "source": "s41c", "stratum": stratum, "seat": seat,
                    "opponent": "s32", "split": "train", "games": 1,
                })
            report = score_capture(root, cells, require_quota=False, probe_limit=3, jobs=1)
            again = score_capture(root, cells, require_quota=False, probe_limit=3, jobs=2)
            from tools.research14_probe import _load_confirmed
            bits = set()
            loaded = {}
            for cell in cells:
                for manifest_row, _capture, rows in _load_confirmed(root / cell["name"]):
                    loaded[cell["name"]] = rows
                    for row in rows:
                        bits.add(row["p"][0]["control"])
                        bits.add(row["p"][1]["control"])
            self.assertEqual(bits, {0, 1})
            plain_rows = loaded["s41c-plain-s32-s0"]
            plain_game = root / "s41c-plain-s32-s0" / "captures" / "g0" / "game"
            plain_manifest = json.loads((plain_game / "manifest.json").read_text(encoding="utf-8"))
            drawn_at = next(row for row in plain_rows if row["frame"] >= 4)
            drawn_index = plain_rows.index(drawn_at)
            from tools.research14_probe import plain_distribution
            drawn = plain_distribution(
                plain_manifest, [row["actions"] for row in plain_rows[:drawn_index]],
                Path(source), 0)
            self.assertEqual(drawn["draw"], drawn_at["actions"][0])
            seat1 = root / "s41c-search-s32-s1" / "captures" / "g0" / "game"
            manifest = json.loads((seat1 / "manifest.json").read_text(encoding="utf-8"))
            decisions = loaded["s41c-search-s32-s1"]
            from tools.position_archive import (
                CHARS, load_json_auto, matchup_tables, snap_from_log, tags_for_seat,
            )
            java = load_json_auto(seat1 / manifest["files"]["java_log"])
            by_frame = {
                (index, frame["current_frame"]): frame
                for index, frames in enumerate(java["rounds"]) for frame in frames
            }
            tables = matchup_tables(CHARS, "ZEN", "ZEN")
            poke = max(tables[0]["poke"], tables[1]["poke"])
            for row in decisions:
                frame = by_frame[(row["round"], row["frame"])]
                logged, replayed = [], []
                for name, snap in zip(("P1", "P2"), row["p"]):
                    body = dict(frame[name])
                    body["_extra"] = {"control": bool(snap["control"])}
                    logged.append(snap_from_log(body))
                    bare = dict(frame[name])
                    bare.pop("_extra", None)
                    replayed.append(snap_from_log(bare, snap["control"]))
                for seat in (0, 1):
                    self.assertEqual(
                        tags_for_seat(logged, seat, tables, poke),
                        tags_for_seat(replayed, seat, tables, poke))
            weights = Path(source)
            compared = []
            for row in decisions:
                if row["frame"] < 4:
                    continue
                prefix_choice = _search_choice(
                    seat1 / "p2.json", manifest, weights, 1, 14104, 14105,
                    row["round"], row["frame"], lead="prefix")
                target_choice = _search_choice(
                    seat1 / "p2.json", manifest, weights, 1, 14104, 14105,
                    row["round"], row["frame"], lead="target")
                compared.append((row["frame"], prefix_choice, target_choice))
            labelled = []
            for row in decisions:
                copied = dict(row)
                copied["source_game"] = manifest["game_id"]
                labelled.append(copied)
            seat1_sample = next(row for row in labelled if row["frame"] >= 4)
            seat1_sample = dict(seat1_sample, tag="ordinary", seat=1, checkpoint="s41c")
            _seat1_table, seat1_rows = _probe_tables(
                [seat1_sample], {manifest["game_id"]: (manifest, seat1, labelled)}, jobs=1)
            import time
            axis = None
            plain_choice = None
            compared_row = None
            default_rate = 0.0
            for item in decisions:
                if item["frame"] < 4:
                    continue
                choice = _search_choice(
                    seat1 / "p2.json", manifest, weights, 1, 14104, 14105,
                    item["round"], item["frame"])
                started = time.perf_counter()
                probed = search_axis(
                    seat1 / "p2.json", manifest, weights, 1, 14104, 14105,
                    item["round"], item["frame"])
                if probed["k"] < 1:
                    self.assertEqual(probed["action"], choice)
                    continue
                axis = probed
                plain_choice = choice
                compared_row = item
                default_rate = states_per_minute(1, time.perf_counter() - started)
                break
            self.assertIsNotNone(axis)
            started = time.perf_counter()
            wide = search_axis(
                seat1 / "p2.json", manifest, weights, 1, 14104, 14105,
                compared_row["round"], compared_row["frame"], candidates="all")
            all_rate = states_per_minute(1, time.perf_counter() - started)
            horizon_rates = {}
            for horizon in (32, 64):
                started = time.perf_counter()
                search_axis(
                    seat1 / "p2.json", manifest, weights, 1, 14104, 14105,
                    compared_row["round"], compared_row["frame"], horizon=horizon)
                horizon_rates[horizon] = states_per_minute(1, time.perf_counter() - started)
        self.assertEqual(axis["action"], plain_choice)
        self.assertEqual(axis["candidates"], "top3")
        self.assertEqual(axis["horizon"], 16)
        self.assertFalse(axis["oracle"])
        self.assertGreaterEqual(axis["k"], 1)
        self.assertGreater(default_rate, 0)
        self.assertGreater(all_rate, 0)
        self.assertGreaterEqual(wide["k"], axis["k"])
        shaped = {
            "source_game": manifest["game_id"], "split": "train", "frame": compared_row["frame"],
            "seat": 1, "repeat": 14105, "candidates": "top3", "horizon": 16, "model": "self",
            "oracle": False, "action": axis["action"], "plain_action": axis["action"],
            "q": axis["q"], "candidate": axis["candidate"], "k": axis["k"],
            "chosen_index": axis["chosen_index"], "chosen_return": axis["chosen_return"],
            "legal": axis["legal"], "ms": axis["ms"],
        }
        shaped_report = factor_report([shaped])
        self.assertIsNone(shaped_report["verdict"])
        self.assertEqual(shaped_report["oracle_excluded"], 0)
        self.assertGreater(horizon_rates[32], 0)
        self.assertGreater(horizon_rates[64], 0)
        print(
            f"14.1b fixture states/min default {default_rate:.1f} "
            f"all-legal {all_rate:.1f} "
            f"h32 {horizon_rates[32]:.1f} h64 {horizon_rates[64]:.1f}")
        self.assertTrue(report["occupancy"]["decisions"] > 0)
        self.assertEqual(len(report["behaviour"]), 3)
        self.assertIn(1, {row["seat"] for row in report["behaviour"]})
        self.assertIn("slow_commitment", report["behaviour"][0]["rates"])
        self.assertTrue(report["probe"])
        kinds = {row["stratum"] for row in report["probe"]}
        self.assertEqual(kinds, {"plain", "search", "search_within"})
        plain_row = next(row for row in report["probe"] if row["stratum"] == "plain")
        self.assertEqual(plain_row["tv_floor"], 0.2)
        self.assertIn("mean_pairwise_total_variation", plain_row)
        self.assertIn("argmax_disagreement_rate", plain_row)
        within_rows = [row for row in report["probe"] if row["stratum"] == "search_within"]
        self.assertTrue(within_rows)
        for within in within_rows:
            self.assertIsNotNone(within["rate"])
            self.assertIsNotNone(within["state_rate"])
            self.assertGreaterEqual(within["state_rate"], within["rate"])
        self.assertTrue(report["probe_rows"])
        stored = report["probe_rows"][0]["plain"]["s41c"]
        self.assertEqual(len(report["probe_rows"][0]["plain"]), 3)
        self.assertAlmostEqual(sum(stored["probs"]), 1.0, places=4)
        self.assertIn("action", stored)
        self.assertEqual(len(report["probe_rows"][0]["search"]), 3)
        self.assertGreater(report["states_per_minute"], 0)
        self.assertEqual(report["probe"], again["probe"])
        self.assertEqual(report["probe_rows"], again["probe_rows"])
        self.assertEqual(seat1_rows[0]["seat"], 1)
        self.assertIn("probs", seat1_rows[0]["plain"]["s41c"])
        seat1_within = next(row for row in _seat1_table if row["stratum"] == "search_within")
        self.assertGreaterEqual(seat1_within["state_rate"], seat1_within["rate"])
        self.assertTrue(compared)
        self.assertTrue(
            all(left == right for _frame, left, right in compared),
            compared)
        self.assertEqual(SEARCH_LEAD, "prefix")
        self.assertIn("honest_rebuild", report["search_prefix_reason"])


class ControlTagTest(unittest.TestCase):
    def _fighter(self, **over):
        fighter = {
            "state": "STAND", "action": "STAND", "front": True,
            "x": 100, "y": 335, "left": 80, "right": 120, "top": 400, "bottom": 640,
            "speed_x": 0, "speed_y": 0, "remaining_frames": 10, "hp": 400,
        }
        fighter.update(over)
        return fighter

    def test_missing_control_is_refused(self):
        from tools.position_archive import ArchiveRefused, snap_from_log
        with self.assertRaises(ArchiveRefused):
            snap_from_log(self._fighter())
        with self.assertRaises(ArchiveRefused):
            snap_from_log(self._fighter(_extra={}))

    def test_replayed_control_tags_neutral_close_and_pre_punish(self):
        from tools.position_archive import (
            CHARS, decisions_from_rounds, matchup_tables, tags_for_seat,
        )
        close_opp = self._fighter(left=200, right=240, x=220)
        recovery = self._fighter(action="STAND_RECOV", state="STAND", remaining_frames=8)
        free = self._fighter(left=400, right=440, x=420)
        rounds = [[
            {"current_frame": 4, "P1": self._fighter(), "P2": close_opp,
             "_decision": {"P1": 0, "P2": 0}},
            {"current_frame": 8, "P1": recovery, "P2": free,
             "_decision": {"P1": 0, "P2": 0}},
        ]]
        controls = {(0, 4): (1, 1), (0, 8): (0, 1)}
        decisions = decisions_from_rounds(rounds, controls)
        tables = matchup_tables(CHARS, "ZEN", "ZEN")
        poke = max(tables[0]["poke"], tables[1]["poke"])
        self.assertIn("neutral_close", tags_for_seat(decisions[0]["p"], 0, tables, poke))
        self.assertIn("pre_punish", tags_for_seat(decisions[1]["p"], 0, tables, poke))
        self.assertEqual(decisions[0]["p"][0]["control"], 1)
        self.assertEqual(decisions[1]["p"][0]["control"], 0)
        self.assertEqual(decisions[1]["p"][1]["control"], 1)

    def test_replay_matches_logged_extra_on_decision_frames(self):
        import json
        from pathlib import Path
        from tools.position_archive import CHARS, controls_from_rounds, replay_log, snap_from_log
        binary = Path("engine/build/fice_replay")
        self.assertTrue(binary.is_file())
        # Same fice_log writer as a 14.3a env_eval game. Collection-1 logs are not in this tree.
        log = json.loads(Path(
            "eval/research/8.10d/short/seat0-seed1/env_eval_trace.json").read_text(encoding="utf-8"))
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            exact, detail, replayed = replay_log(
                binary, CHARS, log, "ZEN", "ZEN", 1, 400, Path(tmp))
        self.assertTrue(exact, detail)
        controls = controls_from_rounds(replayed["rounds"])
        seen = set()
        for round_index, frames in enumerate(log["rounds"]):
            for frame in frames:
                if frame["current_frame"] % 4 != 0:
                    continue
                bits = controls[(round_index, frame["current_frame"])]
                for name, bit in zip(("P1", "P2"), bits):
                    logged = snap_from_log(frame[name])
                    bare = dict(frame[name])
                    bare.pop("_extra", None)
                    replayed_snap = snap_from_log(bare, bit)
                    self.assertEqual(logged["control"], replayed_snap["control"])
                    seen.add(logged["control"])
        self.assertEqual(seen, {0, 1})


if __name__ == "__main__":
    unittest.main()
