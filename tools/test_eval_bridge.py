"""TrackingAgent round collection and bridge reports. No Java match."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bridge.agent import PufferAgent, _merge_threat_actions
from tools.bridge_scoring import score_rounds
from tools.eval_bridge import (
    SCHEMA, UNAVAILABLE, abi_version, build_report, check_loaded_obs_spec, main,
    port_is_free, wait_for_port,
    experiment_fingerprint, parse_search_opponent_models, robust_override_error,
    parse_search_opponent_posterior, search_opponent_models_error,
    search_opponent_posterior_error, search_threat_error,
    mean_interval, obs_spec_version, prepare_resume, resume_manifest_path,
    run_baseline, seat_order, wilson_interval, TrackingAgent,
)


# P1 then P2 remaining HP, then elapsed frames. The last round's HP is negative.
_ROUNDS = ((300, 100, 10), (200, 50, 20), (-5, 40, 30))


def _callback(p1_hp, p2_hp, frames):
    return SimpleNamespace(remaining_hps=[p1_hp, p2_hp], elapsed_frame=frames)


class TrackingAgentTest(unittest.TestCase):
    def setUp(self):
        self.parent_calls = []

        def initialize(agent, game_data, player_number):
            del game_data
            self.parent_calls.append(("initialize", player_number))
            # Java's player_number is True for P1. PufferAgent stores that bool.
            agent._player = bool(player_number)

        def round_end(agent, round_result):
            del agent, round_result
            self.parent_calls.append(("round_end",))

        def game_end(agent):
            del agent
            self.parent_calls.append(("game_end",))

        self._original = (
            PufferAgent.initialize, PufferAgent.round_end, PufferAgent.game_end)
        PufferAgent.initialize = initialize
        PufferAgent.round_end = round_end
        PufferAgent.game_end = game_end

    def tearDown(self):
        PufferAgent.initialize, PufferAgent.round_end, PufferAgent.game_end = self._original

    def _agent(self, **kwargs):
        return TrackingAgent(SimpleNamespace(), engine=object(), **kwargs)

    def _play(self, agent, player_number, rounds=_ROUNDS):
        agent.initialize(SimpleNamespace(), player_number)
        for spec in rounds:
            agent.round_end(_callback(*spec))
        agent.game_end()

    def test_each_seat_collects_rounds_and_keeps_legacy_values(self):
        # Hand values of the pre-change formulas, not a second call into the agent.
        # Seat 0 margins are +200, +150, -45. Seat 1 is the negation.
        expected = {
            True: {
                "self_index": 0,
                "perf": 0.0,
                "hp_diff": -45,
                "hp_diff_sum": 305.0,
                "episode_length": 60.0,
                "mean_distance": 0.0,
                "time_cornered": 0.0,
                "hp_lost": 705.0,
                "hp_diff_final": -45,
                "round_wins": 2,
                "round_losses": 1,
                "round_draws": 0,
                "match_outcome": "win",
                "match_score": 1.0,
                "final_round_score": 0.0,
            },
            False: {
                "self_index": 1,
                "perf": 1.0,
                "hp_diff": 45,
                "hp_diff_sum": -305.0,
                "episode_length": 60.0,
                "mean_distance": 0.0,
                "time_cornered": 0.0,
                "hp_lost": 1010.0,
                "hp_diff_final": 45,
                "round_wins": 1,
                "round_losses": 2,
                "round_draws": 0,
                "match_outcome": "loss",
                "match_score": 0.0,
                "final_round_score": 1.0,
            },
        }
        for player_number, legacy in expected.items():
            with self.subTest(player_number=player_number):
                self.parent_calls.clear()
                agent = self._agent(rounds=3)
                self._play(agent, player_number)
                self.assertEqual(
                    [name for name, *_rest in self.parent_calls],
                    ["initialize", "round_end", "round_end", "round_end", "game_end"],
                )
                self.assertEqual(len(agent.results), 1)
                result = agent.results[0]
                for key, value in legacy.items():
                    self.assertEqual(result[key], value, key)
                self.assertEqual(
                    result["round_results"],
                    [
                        {"round_index": 0, "remaining_hps": [300, 100], "elapsed_frames": 10},
                        {"round_index": 1, "remaining_hps": [200, 50], "elapsed_frames": 20},
                        {"round_index": 2, "remaining_hps": [-5, 40], "elapsed_frames": 30},
                    ],
                )
                scored = score_rounds(
                    result["round_results"], self_index=result["self_index"], expected_rounds=3)
                self.assertEqual(result["hp_diff_sum"], scored["hp_diff_sum"])
                self.assertEqual(result["hp_diff"], scored["hp_diff_final"])
                self.assertEqual(result["episode_length"], scored["episode_length"])
                self.assertEqual(result["perf"], scored["final_round_score"])
                self.assertEqual(result["match_outcome"], scored["match_outcome"])
                self.assertEqual(result["match_score"], scored["match_score"])
                self.assertNotIn("robust", result)

    def test_robust_counts_are_on_the_game_row_only_when_enabled(self):
        engine = SimpleNamespace(search_robust_stats=lambda handle: {
            "decisions": 4, "overrides": 1, "abstain_no_gain": 2,
            "abstain_incomplete": 1, "a0_outside_top3": 3, "rollouts": 48,
        })
        agent = self._agent(rounds=3)
        agent.engine = engine
        agent._robust_override = True
        agent._search = object()
        self._play(agent, True)
        self.assertEqual(agent.results[0]["robust"], {
            "decisions": 4, "overrides": 1, "abstain_no_gain": 2,
            "abstain_incomplete": 1, "a0_outside_top3": 3, "rollouts": 48,
        })

    def test_opponent_robust_counts_land_on_the_row(self):
        engine = SimpleNamespace(search_robust_stats=lambda handle: {
            "decisions": 6, "overrides": 2, "abstain_no_gain": 3,
            "abstain_incomplete": 1, "a0_outside_top3": 4, "rollouts": 72,
        })
        peer = self._agent(rounds=3)
        peer.engine = engine
        peer._robust_override = True
        peer._search = object()
        agent = self._agent(rounds=3)
        agent._robust_peer = peer
        self._play(agent, True)
        self.assertNotIn("robust", agent.results[0])
        self.assertEqual(agent.results[0]["opponent_robust"], {
            "decisions": 6, "overrides": 2, "abstain_no_gain": 3,
            "abstain_incomplete": 1, "a0_outside_top3": 4, "rollouts": 72,
        })

    def test_opponent_robust_refusals_and_fingerprint(self):
        self.assertIsNone(robust_override_error("3,4,16", "self:1", False, opponent=True))
        self.assertEqual(
            robust_override_error(None, "self:1", True, opponent=True),
            "--opponent-robust-override requires --opponent-search")
        self.assertEqual(
            robust_override_error("3,4,16", None, True, opponent=True),
            "--opponent-robust-override requires --opponent-search-opponent-models")
        self.assertIsNone(robust_override_error(
            "3,4,16", "self:1", True, opponent=True))
        base = _resume_fields(opponent_search="3,4,16")
        plain = experiment_fingerprint(**base)
        self.assertNotIn("opponent_robust_override", plain["opponent"])
        armed = experiment_fingerprint(**{
            **base, "opponent_robust_override": True, "opponent_robust_budget": "equal"})
        self.assertNotEqual(plain, armed)
        self.assertEqual(armed["opponent"]["opponent_robust_override"], "equal")
        full = experiment_fingerprint(**{
            **base, "opponent_robust_override": True, "opponent_robust_budget": "full"})
        self.assertNotEqual(armed, full)
        self.assertEqual(full["opponent"]["opponent_robust_override"], "full")

    def _point_dir(self, games):
        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for k, rows in enumerate(games):
            (root / f"HPMode_PufferAgent_X_2026.11.13-22.00.{10 + k:02d}.csv").write_text(
                "".join(f"{r},{a},{b},{f}\n" for r, (a, b, f) in enumerate(rows, 1)))
        return root

    def _lost_game(self, agent, rounds_delivered):
        agent.initialize(SimpleNamespace(), True)
        for spec in _ROUNDS[:rounds_delivered]:
            agent.round_end(_callback(*spec))
        # GAME_END never arrives.

    def test_lost_game_end_is_recovered_from_the_java_log_at_next_initialize(self):
        from tools.eval_bridge import new_point_files
        root = self._point_dir([_ROUNDS, _ROUNDS])
        agent = self._agent(rounds=3)
        agent._point_files = lambda: new_point_files(set(), root)
        self._play(agent, True)
        # Game 2 delivers rounds 1-2 and loses round 3 with the game end.
        self._lost_game(agent, 2)
        self.assertEqual(len(agent.results), 1)
        agent.initialize(SimpleNamespace(), True)   # next game's initialize finishes game 2
        self.assertEqual(len(agent.results), 2)
        self.assertEqual(agent.results[1]["round_results"], agent.results[0]["round_results"])
        self.assertTrue(agent.results[1]["java_log_recovered"])
        self.assertNotIn("java_log_recovered", agent.results[0])
        self.assertEqual(agent._recovered_games, [2])

    def test_last_game_lost_is_recovered_by_finish_batch_and_counts_match(self):
        from tools.eval_bridge import new_point_files
        root = self._point_dir([_ROUNDS])
        agent = self._agent(rounds=3)
        agent._point_files = lambda: new_point_files(set(), root)
        self._lost_game(agent, 2)
        agent.finish_batch(1)
        self.assertEqual(len(agent.results), 1)
        self.assertEqual(agent.results[0]["hp_diff"], -45)

    def test_recovery_refuses_to_guess(self):
        from tools.eval_bridge import new_point_files
        # More Java logs than games started: another writer, or a log we cannot attribute.
        root = self._point_dir([_ROUNDS, _ROUNDS])
        agent = self._agent(rounds=3)
        agent._point_files = lambda: new_point_files(set(), root)
        self._lost_game(agent, 2)
        with self.assertRaises(SystemExit):
            agent.finish_batch(1)
        # A callback round that disagrees with Java's log.
        bad = self._point_dir([((300, 100, 10), (201, 50, 20), (-5, 40, 30))])
        agent = self._agent(rounds=3)
        agent._point_files = lambda: new_point_files(set(), bad)
        self._lost_game(agent, 2)
        with self.assertRaises(SystemExit):
            agent.finish_batch(1)
        # No Java log source at all.
        agent = self._agent(rounds=3)
        self._lost_game(agent, 2)
        with self.assertRaises(SystemExit):
            agent.finish_batch(1)

    def test_finish_batch_fails_loudly_when_java_played_more_than_recorded(self):
        from tools.eval_bridge import new_point_files
        root = self._point_dir([_ROUNDS, _ROUNDS])
        agent = self._agent(rounds=3)
        agent._point_files = lambda: new_point_files(set(), root)
        self._play(agent, True)
        with self.assertRaises(SystemExit) as caught:
            agent.finish_batch(2)
        self.assertIn("Java played and logged 2 games", str(caught.exception))

    def test_clean_batch_passes_finish_batch(self):
        from tools.eval_bridge import new_point_files
        root = self._point_dir([_ROUNDS, _ROUNDS])
        agent = self._agent(rounds=3)
        agent._point_files = lambda: new_point_files(set(), root)
        self._play(agent, True)
        self._play(agent, True)
        agent.finish_batch(2)
        self.assertEqual(agent._recovered_games, [])

    def test_reinitialize_clears_rounds_and_keeps_completed_results(self):
        agent = self._agent(rounds=3)
        self._play(agent, True)
        kept = agent.results[0]["round_results"]
        self.parent_calls.clear()
        agent.initialize(SimpleNamespace(), False)
        self.assertEqual([name for name, *_rest in self.parent_calls], ["initialize"])
        self.assertEqual(agent._round_results, [])
        self.assertEqual(agent._self_index, 1)
        self.assertEqual(len(agent.results), 1)
        self.assertEqual(len(kept), 3)
        self.assertEqual(kept[0]["remaining_hps"], [300, 100])
        agent.round_end(_callback(1, 0, 4))
        self.assertEqual(len(agent._round_results), 1)
        self.assertEqual(agent._round_results[0]["round_index"], 0)
        self.assertEqual(len(agent.results), 1)

    def test_partial_game_never_appends(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "games.jsonl"
            agent = self._agent(rounds=3, checkpoint_path=path)
            agent.initialize(SimpleNamespace(), True)
            agent.round_end(_callback(300, 100, 10))
            agent.round_end(_callback(200, 50, 20))
            self.parent_calls.clear()
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                agent.game_end()
            self.assertEqual([name for name, *_rest in self.parent_calls], ["game_end"])
            self.assertEqual(agent.results, [])
            self.assertFalse(path.exists())
            self.assertIn("incomplete game", stderr.getvalue())
            self.assertIn("not counted", stderr.getvalue())
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                agent.game_end()
            self.assertEqual(self.parent_calls, [("game_end",)])
            self.assertEqual(agent.results, [])
            self.assertIn("duplicate game_end", stderr.getvalue())

    def test_duplicate_game_end_does_not_append_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "games.jsonl"
            agent = self._agent(rounds=3, checkpoint_path=path)
            self._play(agent, False)
            self.assertEqual(len(agent.results), 1)
            self.parent_calls.clear()
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                agent.game_end()
            self.assertEqual(self.parent_calls, [])
            self.assertEqual(len(agent.results), 1)
            self.assertEqual(len(path.read_text(encoding="utf-8").splitlines()), 1)
            self.assertIn("duplicate game_end", stderr.getvalue())

    def test_configured_round_count_and_jsonl_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "games.jsonl"
            short = self._agent(rounds=3, checkpoint_path=path)
            short.initialize(SimpleNamespace(), True)
            short.round_end(_callback(300, 100, 10))
            with contextlib.redirect_stderr(io.StringIO()):
                short.game_end()
            self.assertEqual(short.results, [])

            agent = self._agent(rounds=1, checkpoint_path=path)
            agent.initialize(SimpleNamespace(), False)
            agent.round_end(_callback(300, 100, 10))
            agent.game_end()
            self.assertEqual(len(agent.results), 1)
            row = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(row["self_index"], 1)
            self.assertEqual(row["perf"], 0.0)
            self.assertEqual(row["hp_diff"], -200)
            self.assertEqual(row["hp_diff_sum"], -200.0)
            self.assertEqual(row["episode_length"], 10.0)
            self.assertEqual(row["hp_lost"], 300.0)
            self.assertEqual(row["round_results"], [
                {"round_index": 0, "remaining_hps": [300, 100], "elapsed_frames": 10},
            ])
            scored = score_rounds(row["round_results"], self_index=1, expected_rounds=1)
            self.assertEqual(row["match_outcome"], scored["match_outcome"])
            self.assertEqual(row["match_outcome"], "loss")
            self.assertEqual(row["match_score"], 0.0)
            self.assertEqual(row["final_round_score"], 0.0)
            self.assertEqual(row["hp_diff_final"], -200)
            self.assertEqual(row["round_wins"], 0)
            self.assertEqual(row["round_losses"], 1)
            self.assertEqual(row["round_draws"], 0)


def _row(margins, self_index=0):
    records = []
    for index, margin in enumerate(margins):
        hps = [margin, 0] if self_index == 0 else [0, margin]
        records.append({
            "round_index": index,
            "remaining_hps": hps,
            "elapsed_frames": 10 + index,
        })
    scored = score_rounds(records, self_index=self_index, expected_rounds=len(margins))
    return {
        "perf": scored["final_round_score"],
        "hp_diff": scored["hp_diff_final"],
        "hp_diff_sum": float(scored["hp_diff_sum"]),
        "episode_length": float(scored["episode_length"]),
        "mean_distance": 0.0,
        "time_cornered": 0.0,
        "hp_lost": 0.0,
        "round_results": records,
        "self_index": self_index,
        "hp_diff_final": scored["hp_diff_final"],
        "round_wins": scored["round_wins"],
        "round_losses": scored["round_losses"],
        "round_draws": scored["round_draws"],
        "match_outcome": scored["match_outcome"],
        "match_score": scored["match_score"],
        "final_round_score": scored["final_round_score"],
    }


def _legacy(perf, hp_diff, hp_sum, length):
    return {
        "perf": perf,
        "hp_diff": hp_diff,
        "hp_diff_sum": float(hp_sum),
        "episode_length": float(length),
        "mean_distance": 1.0,
        "time_cornered": 0.25,
        "hp_lost": 10.0,
    }


def _report(games, rounds=3, **kwargs):
    return build_report("Opp", 1, "ZEN", "ZEN", rounds, 3600, games, **kwargs)


def _rate(count, n):
    proportion = count / n
    low, high = wilson_interval(proportion, n)
    return {"value": proportion, "low": low, "high": high, "n": n}


class ReportScoreTest(unittest.TestCase):
    def test_same_final_round_average_different_match_outcomes(self):
        # Both sets average final-round perf to 0.5. One is two match wins.
        match_wins = [_row((10, 10, -1)), _row((10, 10, 1))]
        match_losses = [_row((-10, -10, 1)), _row((-10, -10, -1))]
        won = _report(match_wins)
        lost = _report(match_losses)
        self.assertEqual(won["schema"], 1)
        self.assertEqual(won["scoring_contract"], {
            "version": 2,
            "match_rule": "round_majority",
            "legacy_win_rate": "final_round_mean_score",
        })
        self.assertEqual(won["results"]["win_rate"]["value"], 0.5)
        self.assertEqual(lost["results"]["win_rate"]["value"], 0.5)
        self.assertEqual(won["results"]["win_rate"], _rate(1, 2))
        self.assertEqual(won["results"]["final_round_mean_score"]["mean"], 0.5)
        self.assertEqual(lost["results"]["final_round_mean_score"]["mean"], 0.5)
        final_values = [0.0, 1.0]
        mean, low, high = mean_interval(final_values)
        self.assertEqual(won["results"]["final_round_mean_score"],
                         {"mean": mean, "low": low, "high": high, "n": 2})
        self.assertEqual(won["results"]["match_win_rate"], _rate(2, 2))
        self.assertEqual(lost["results"]["match_win_rate"], _rate(0, 2))
        self.assertEqual(won["results"]["match_loss_rate"], _rate(0, 2))
        self.assertEqual(lost["results"]["match_loss_rate"], _rate(2, 2))
        self.assertEqual(won["results"]["match_draw_rate"], _rate(0, 2))
        self.assertEqual(won["results"]["match_mean_score"]["mean"], 1.0)
        self.assertEqual(lost["results"]["match_mean_score"]["mean"], 0.0)
        self.assertEqual(won["results"]["hp_ahead_rate"], _rate(2, 2))
        self.assertEqual(lost["results"]["hp_ahead_rate"], _rate(0, 2))
        self.assertEqual(won["results"]["hp_differential"]["n"], 2)

    def test_all_draws_differ_from_half_wins_and_half_losses(self):
        drawn = _report([_row((0, 0, 0)), _row((0, 0, 0))])
        split = _report([_row((10,)), _row((-4,))], rounds=1)
        self.assertEqual(drawn["results"]["match_mean_score"]["mean"], 0.5)
        self.assertEqual(split["results"]["match_mean_score"]["mean"], 0.5)
        self.assertEqual(drawn["results"]["match_draw_rate"], _rate(2, 2))
        self.assertEqual(drawn["results"]["match_win_rate"], _rate(0, 2))
        self.assertEqual(drawn["results"]["match_loss_rate"], _rate(0, 2))
        self.assertEqual(drawn["results"]["hp_ahead_rate"], _rate(0, 2))
        self.assertEqual(split["results"]["match_win_rate"], _rate(1, 2))
        self.assertEqual(split["results"]["match_loss_rate"], _rate(1, 2))
        self.assertEqual(split["results"]["match_draw_rate"], _rate(0, 2))
        self.assertEqual(split["results"]["hp_ahead_rate"], _rate(1, 2))
        mean, low, high = mean_interval([1.0, 0.0])
        self.assertEqual(split["results"]["match_mean_score"],
                         {"mean": mean, "low": low, "high": high, "n": 2})

    def test_mixed_and_legacy_rows(self):
        legacy = [_legacy(1.0, 10, 30, 100), _legacy(0.0, -5, -10, 50)]
        with self.assertRaises(ValueError):
            _report([legacy[0], _row((10,))], rounds=1)
        report = _report(legacy)
        self.assertEqual(report["schema"], 1)
        self.assertNotIn("match_win_rate", report["results"])
        self.assertNotIn("match_mean_score", report["results"])
        self.assertEqual(report["results"]["win_rate"], _rate(1, 2))
        self.assertEqual(report["results"]["win_rate"]["value"], 0.5)
        mean, low, high = mean_interval([30.0, -10.0])
        self.assertEqual(report["results"]["hp_differential"],
                         {"mean": mean, "low": low, "high": high, "n": 2})
        final_mean, final_low, final_high = mean_interval([10.0, -5.0])
        self.assertEqual(report["results"]["hp_differential_final"],
                         {"mean": final_mean, "low": final_low, "high": final_high, "n": 2})
        length_mean, length_low, length_high = mean_interval([100.0, 50.0])
        self.assertEqual(report["results"]["episode_length"]["mean"], length_mean)
        self.assertEqual(report["results"]["episode_length"]["low"], length_low)
        self.assertEqual(report["results"]["episode_length"]["high"], length_high)
        self.assertIsNone(report["policy"]["obs_spec"])
        self.assertEqual(report["engine"]["obs_spec"], obs_spec_version())
        self.assertEqual(report["engine"]["obs_spec"], 9)
        self.assertNotEqual(report["policy"]["obs_spec"], report["engine"]["obs_spec"])
        self.assertEqual(report["scoring_contract"]["legacy_win_rate"], "final_round_mean_score")

    def test_checkpoint_v3_is_not_the_engine_default(self):
        sidecar = {
            "obs_size": 264,
            "hidden_size": 128,
            "num_layers": 1,
            "act_sizes": [42],
            "obs_spec": 3,
            "abi": 2,
            "sampling": "argmax",
        }
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            older = root / "oldrun"
            newer = root / "newrun"
            older.mkdir()
            newer.mkdir()
            (older / "9999999999999999.bin").write_bytes(b"stale")
            (newer / "0000000000000001.bin").write_bytes(b"low")
            chosen = newer / "0000000000000002.bin"
            chosen.write_bytes(b"high")
            side = chosen.with_suffix(".json")
            side.write_text(json.dumps(sidecar), encoding="utf-8")
            side_bytes = side.read_bytes()
            os.utime(older, (1, 1))
            os.utime(newer, (2, 2))
            report = _report(
                [_legacy(1.0, 1, 1, 1)],
                weights="latest",
                latest_root=root,
                latency=[10, 20, 30],
                search="3,4,16",
                honest=4,
                search_threads=2,
                opponent_search="8,4,16",
                search_lead=0,
                input_sync=False,
                seat=0,
            )
        self.assertEqual(report["policy"]["obs_spec"], 3)
        self.assertEqual(report["engine"]["obs_spec"], 9)
        self.assertEqual(report["engine"]["obs_spec"], obs_spec_version())
        self.assertNotEqual(report["policy"]["obs_spec"], report["engine"]["obs_spec"])
        self.assertEqual(report["policy"]["decoding"], "argmax")
        self.assertEqual(report["policy"]["abi"], 2)
        self.assertEqual(report["engine"]["abi"], abi_version())
        self.assertEqual(report["policy"]["action_repeat"], UNAVAILABLE)
        self.assertEqual(report["setup"]["action_repeat"], 4)
        self.assertEqual(report["policy"]["weights_argument"], "latest")
        self.assertTrue(report["policy"]["weights"].endswith("0000000000000002.bin"))
        self.assertEqual(report["policy"]["weights_sha256"], hashlib.sha256(b"high").hexdigest())
        self.assertNotEqual(
            report["policy"]["weights_sha256"], hashlib.sha256(b"latest").hexdigest())
        self.assertNotEqual(
            report["policy"]["weights_sha256"], hashlib.sha256(b"stale").hexdigest())
        self.assertEqual(report["policy"]["sidecar_sha256"], hashlib.sha256(side_bytes).hexdigest())
        self.assertNotIn("match_win_rate", report["results"])
        self.assertEqual(report["run"]["search"], "3,4,16")
        self.assertEqual(report["run"]["opponent_search"], "8,4,16")
        self.assertEqual(report["run"]["honest"], 4)
        self.assertEqual(report["run"]["search_threads"], 2)
        self.assertEqual(report["run"]["search_lead"], 0)
        self.assertNotIn("search_lead", report["setup"])
        self.assertFalse(report["run"]["input_sync"])
        self.assertEqual(report["run"]["seat"], 0)
        self.assertFalse(report["run"]["independent_per_game_reseed"])
        self.assertIn("not reseeded per game", report["run"]["rng_policy"])
        self.assertEqual(report["run"]["latency_samples"], 3)
        self.assertEqual(report["latency"]["n"], 3)

    def test_missing_sidecar_is_not_filled_from_the_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = Path(tmp) / "policy.bin"
            weights.write_bytes(b"weights")
        with self.assertRaises(FileNotFoundError):
            _report([_legacy(0.0, 0, 0, 1)], weights=str(weights))


_SIDECAR = {
    "obs_size": 264,
    "hidden_size": 128,
    "num_layers": 1,
    "act_sizes": [42],
    "obs_spec": 3,
    "abi": 2,
    "sampling": "argmax",
}

_RESUME = {
    "opponent": "MctsAi",
    "weights": None,
    "opponent_weights": None,
    "jar_sha256": "ab" * 32,
    "c1": "ZEN",
    "c2": "ZEN",
    "rounds": 1,
    "round_frames": 3600,
    "action_repeat": 4,
    "delay": 14,
    "seat": 0,
    "seed": 7,
    "search": None,
    "opponent_search": None,
    "honest": 1,
    "search_threads": 1,
    "search_lead": 0,
    "input_sync": True,
    "opponent_state": None,
}


def _resume_fields(**overrides):
    fields = dict(_RESUME)
    fields.update(overrides)
    return fields


def _write_policy(directory, payload=b"weights-v1", sampling="argmax"):
    weights = directory / "policy.bin"
    weights.write_bytes(payload)
    sidecar = dict(_SIDECAR)
    sidecar["sampling"] = sampling
    weights.with_suffix(".json").write_text(json.dumps(sidecar), encoding="utf-8")
    return weights


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


_REAL_POPEN = subprocess.Popen


def _popen_guard(*args, **kwargs):
    command = args[0] if args else kwargs.get("args")
    rendered = command if isinstance(command, str) else " ".join(str(part) for part in command)
    if "run_java" in rendered:
        raise AssertionError("popen")
    return _REAL_POPEN(*args, **kwargs)


def _contains_key(value, key):
    if isinstance(value, dict):
        if key in value:
            return True
        return any(_contains_key(item, key) for item in value.values())
    if isinstance(value, list):
        return any(_contains_key(item, key) for item in value)
    return False


def _run_resume(checkpoint, games, **overrides):
    fields = _resume_fields(**overrides)
    return run_baseline(
        fields["opponent"], games, fields["seed"], fields["c1"], fields["c2"],
        fields["rounds"], fields["round_frames"], 50051, fields["weights"], checkpoint,
        search=fields["search"], honest=fields["honest"],
        search_threads=fields["search_threads"], search_lead=fields["search_lead"],
        opponent_weights=fields["opponent_weights"],
        opponent_search=fields["opponent_search"], input_sync=fields["input_sync"],
        action_repeat=fields["action_repeat"], jar_sha256=fields["jar_sha256"],
        opponent_state=fields["opponent_state"], seat=fields["seat"], delay=fields["delay"],
        latest_root=fields.get("latest_root"),
    )


def _open_experiment(directory, rows, **overrides):
    path = directory / "MctsAi.jsonl"
    fields = _resume_fields(**overrides)
    fingerprint = experiment_fingerprint(**fields)
    plan = prepare_resume(path, fingerprint, max(len(rows), 1))
    if rows:
        _write_jsonl(path, rows)
    return path


class ResumeContractTest(unittest.TestCase):
    def test_opponent_model_changes_the_resume_fingerprint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = _write_policy(root)
            (root / "other").mkdir()
            other = _write_policy(root / "other")
            base = _resume_fields(weights=str(weights))
            first = experiment_fingerprint(**base)
            second = experiment_fingerprint(
                **{**base, "search_opponent_model": str(other)})
            self.assertNotEqual(first, second)
            # Unset, the fingerprint has no new key, so older manifests still match.
            self.assertNotIn("search_opponent_model", first["opponent"])
            self.assertNotIn("opponent_search_opponent_model", first["opponent"])
            self.assertEqual(
                second["opponent"]["search_opponent_model"]["weights_sha256"],
                __import__("hashlib").sha256(other.read_bytes()).hexdigest())

    def setUp(self):
        self._patches = [
            patch("tools.eval_bridge._begin_java_launch", side_effect=AssertionError("java launch")),
            patch("tools.eval_bridge.Engine", side_effect=AssertionError("engine")),
            patch("tools.eval_bridge.subprocess.Popen", side_effect=_popen_guard),
        ]
        self.launch, self.engine, self.popen = [item.start() for item in self._patches]

    def tearDown(self):
        for item in reversed(self._patches):
            item.stop()

    def _refused(self, checkpoint, games, fragment, **overrides):
        with self.assertRaises(ValueError) as caught:
            _run_resume(checkpoint, games, **overrides)
        message = str(caught.exception)
        self.assertIn(fragment, message)
        self.launch.assert_not_called()
        self.engine.assert_not_called()
        self.assertEqual(self._java_calls(), [])
        return message

    def _java_calls(self):
        found = []
        for call in self.popen.call_args_list:
            command = call.args[0] if call.args else call.kwargs.get("args")
            rendered = command if isinstance(command, str) else " ".join(str(part) for part in command)
            if "run_java" in rendered:
                found.append(call)
        return found

    def test_new_manifest_is_written_before_java(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = _write_policy(root)
            path = root / "MctsAi.jsonl"
            with self.assertRaises(AssertionError) as caught:
                _run_resume(path, 2, weights=str(weights))
            self.assertEqual(str(caught.exception), "java launch")
            self.engine.assert_not_called()
            self.assertEqual(self._java_calls(), [])
            manifest_path = resume_manifest_path(path)
            self.assertEqual(manifest_path.name, "MctsAi.manifest.json")
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["rng_continuation"], "unrecovered")
            self.assertIn("not reseeded per game", manifest["rng_policy"])
            self.assertFalse(manifest["independent_per_game_reseed"])
            self.assertFalse(manifest["fingerprint"]["independent_per_game_reseed"])
            self.assertEqual(manifest["fingerprint"]["rng_continuation"], "unrecovered")
            self.assertFalse(_contains_key(manifest, "games"))
            self.assertEqual(
                manifest["fingerprint"]["checkpoint"]["weights_sha256"],
                hashlib.sha256(b"weights-v1").hexdigest())
            self.assertEqual(manifest["fingerprint"]["checkpoint"]["decoding"], "argmax")
            self.assertEqual(manifest["fingerprint"]["setup"]["delay"], 14)
            self.assertEqual(manifest["fingerprint"]["setup"]["seat"], 0)
            self.assertEqual(manifest["fingerprint"]["setup"]["rounds"], 1)
            self.assertEqual(manifest["fingerprint"]["setup"]["action_repeat"], 4)
            self.assertEqual(manifest["fingerprint"]["opponent"]["jar_sha256"], "ab" * 32)
            self.assertEqual(manifest["scoring_contract"]["version"], 2)
            self.assertFalse(path.exists())

    def test_matching_completed_file_is_reused_without_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = _write_policy(root)
            path = _open_experiment(root, [_row((5,)), _row((-4,))], weights=str(weights))
            manifest_path = resume_manifest_path(path)
            before = manifest_path.read_bytes()
            rows, latency = _run_resume(path, 2, weights=str(weights))
            self.assertEqual(latency, [])
            self.assertEqual([row["match_outcome"] for row in rows], ["win", "loss"])
            fewer, _ = _run_resume(path, 1, weights=str(weights))
            self.assertEqual(len(fewer), 2)
            self.assertEqual(manifest_path.read_bytes(), before)
            self.launch.assert_not_called()
            self.engine.assert_not_called()
            self.assertEqual(self._java_calls(), [])
            report = build_report(
                "MctsAi", 7, "ZEN", "ZEN", 1, 3600, rows, weights=str(weights))
        self.assertEqual(report["schema"], SCHEMA)
        self.assertEqual(report["schema"], 1)
        self.assertEqual(report["results"]["match_win_rate"]["value"], 0.5)
        self.assertEqual(report["results"]["match_win_rate"]["n"], 2)

    def test_changed_checkpoint_bytes_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = _write_policy(root)
            path = _open_experiment(root, [_row((5,))], weights=str(weights))
            weights.write_bytes(b"weights-v2")
            message = self._refused(path, 1, "settings changed", weights=str(weights))
            self.assertIn("weights_sha256", message)

    def test_changed_sidecar_search_seed_and_rounds_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = _write_policy(root)
            path = _open_experiment(root, [_row((5,))], weights=str(weights))
            _write_policy(root, payload=b"weights-v1", sampling="sample")
            sidecar = self._refused(path, 1, "settings changed", weights=str(weights))
            self.assertIn("sidecar_sha256", sidecar)
            self.launch.reset_mock()
            self.engine.reset_mock()
            self.popen.reset_mock()

            search = self._refused(path, 1, "setup.search", weights=str(weights), search="3,4,16")
            self.assertIn("settings changed", search)
            self.launch.reset_mock()

            seed = self._refused(path, 1, "setup.seed", weights=str(weights), seed=8)
            self.assertIn("settings changed", seed)
            self.launch.reset_mock()

            rounds = self._refused(path, 1, "setup.rounds", weights=str(weights), rounds=3)
            self.assertIn("settings changed", rounds)
            self.assertNotIn("corrupt", rounds)

    def test_changed_jar_and_opponent_state_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _open_experiment(root, [_row((5,))], opponent_state="fresh")
            jar = self._refused(path, 1, "jar_sha256", opponent_state="fresh", jar_sha256="cd" * 32)
            self.assertIn("settings changed", jar)
            self.launch.reset_mock()
            state = self._refused(path, 1, "opponent.state", opponent_state="kept")
            self.assertIn("settings changed", state)

    def test_absent_manifest_rejects_nonempty_new_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _open_experiment(root, [_row((5,)), _row((5,))])
            resume_manifest_path(path).unlink()
            self._refused(path, 2, "missing manifest")

    def test_truncated_jsonl_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "MctsAi.jsonl"
            path.write_text('{"perf": 1}\n{"perf":', encoding="utf-8")
            self._refused(path, 1, "truncated or corrupt JSONL")

    def test_mixed_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _open_experiment(root, [_row((5,))])
            _write_jsonl(path, [_legacy(1.0, 10, 30, 100), _row((5,))])
            self._refused(path, 1, "mixed row contracts")

    def test_corrupt_complete_row_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _open_experiment(root, [])
            row = _row((5,))
            row["match_outcome"] = "loss"
            _write_jsonl(path, [row])
            self._refused(path, 1, "corrupt complete row")

    def test_additional_games_are_refused_while_rng_is_unrecovered(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = _open_experiment(root, [_row((5,)), _row((-4,))])
            message = self._refused(path, 3, "RNG position is unrecovered")
            self.assertNotIn("settings changed", message)

    def test_legacy_file_can_be_reported_and_cannot_be_appended(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "MctsAi.jsonl"
            legacy = [_legacy(1.0, 10, 30, 100), _legacy(0.0, -5, -10, 50)]
            _write_jsonl(path, legacy)
            rows, latency = _run_resume(path, 2)
            self.assertEqual(latency, [])
            self.assertEqual(rows, legacy)
            self.assertFalse(resume_manifest_path(path).exists())
            self.launch.assert_not_called()
            self.engine.assert_not_called()
            self.assertEqual(self._java_calls(), [])
            report = build_report("MctsAi", 7, "ZEN", "ZEN", 1, 3600, rows)
            self.assertEqual(report["schema"], 1)
            self.assertNotIn("match_win_rate", report["results"])
            self._refused(path, 3, "legacy JSONL cannot be appended")


class LoadedObsSpecTest(unittest.TestCase):
    def test_sidecar_must_match_the_loaded_policy(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = _write_policy(Path(tmp))
            check_loaded_obs_spec(SimpleNamespace(weights_path=str(weights), obs_spec=3))
            with self.assertRaisesRegex(ValueError, "engine loaded obs_spec 5"):
                check_loaded_obs_spec(SimpleNamespace(weights_path=str(weights), obs_spec=5))


class SearchThreatArgumentTest(unittest.TestCase):
    def test_flag_requires_search_and_honest_and_leaves_the_fingerprint(self):
        self.assertIsNone(search_threat_error(None, None, None))
        self.assertEqual(search_threat_error(None, 4, 1), "--search-threat requires --search")
        self.assertEqual(search_threat_error("3,4,16", None, 1), "--search-threat requires --honest")
        self.assertIn("Q <= P - 1", search_threat_error("3,4,16", 4, 4))
        self.assertIn("Q <= P - 1", search_threat_error("3,4,16", 4, -1))
        self.assertIsNone(search_threat_error("3,4,16", 4, 1))
        self.assertIsNone(search_threat_error("3,4,16", 4, 0))
        base = _resume_fields(search="3,4,16", honest=4)
        plain = experiment_fingerprint(**base)
        zero = experiment_fingerprint(**{**base, "search_threat": 0})
        self.assertEqual(plain, zero)
        self.assertNotIn("search_threat", plain["setup"])
        one = experiment_fingerprint(**{**base, "search_threat": 1})
        self.assertEqual(one["setup"]["search_threat"], 1)
        self.assertNotEqual(plain, one)
        report = _report([_legacy(1.0, 1, 1, 1)], search="3,4,16", honest=4)
        self.assertNotIn("search_threat", report["setup"])
        self.assertNotIn("search_threat", report["run"])
        reported = _report(
            [_legacy(1.0, 1, 1, 1)], search="3,4,16", honest=4, search_threat=1,
            threat_fired=3, threat_none=1, threat_actions="STAND_D_DF_FC 3")
        self.assertEqual(reported["setup"]["search_threat"], 1)
        self.assertEqual(reported["run"]["search_threat"], 1)
        self.assertEqual(reported["run"]["threat_fired"], 3)
        self.assertEqual(reported["run"]["threat_none"], 1)
        self.assertEqual(reported["run"]["threat_actions"], "STAND_D_DF_FC 3")
        held = _report([_legacy(1.0, 1, 1, 1)], search="3,4,16", honest=4, search_threat=1)
        self.assertEqual(held["run"]["search_threat"], 1)
        self.assertNotIn("threat_fired", held["run"])

    def test_agent_refuses_a_bad_q(self):
        with self.assertRaisesRegex(ValueError, "requires search"):
            PufferAgent(SimpleNamespace(), SimpleNamespace(), search_threat=1)
        with self.assertRaisesRegex(ValueError, "Q <= P - 1"):
            PufferAgent(SimpleNamespace(), SimpleNamespace(), search="3,4,16",
                        honest=4, search_threat=4)

    def test_opponent_threat_is_its_own_fingerprint_key(self):
        base = _resume_fields(search="3,4,16", honest=4)
        plain = experiment_fingerprint(**base)
        self.assertEqual(plain, experiment_fingerprint(**{**base, "opponent_search_threat": 0}))
        opp = experiment_fingerprint(**{**base, "opponent_search_threat": 1})
        self.assertEqual(opp["setup"]["opponent_search_threat"], 1)
        self.assertNotEqual(opp, experiment_fingerprint(**{**base, "search_threat": 1}))

    def test_threat_actions_sum_across_agents(self):
        # A fresh-state opponent runs one agent per game; run_baseline sums them.
        merged = _merge_threat_actions("STAND_D_DF_FC 3 STAND_D_DF_FB 1", "STAND_D_DF_FC 2")
        self.assertEqual(merged, "STAND_D_DF_FC 5 STAND_D_DF_FB 1")
        self.assertEqual(_merge_threat_actions("", ""), "")


class SearchOpponentModelsArgumentTest(unittest.TestCase):
    def test_parses_self_and_weights(self):
        self.assertEqual(
            parse_search_opponent_models("self:2,a.bin:1,b.bin:1"),
            [("self", 2.0), ("a.bin", 1.0), ("b.bin", 1.0)])
        self.assertIsNone(parse_search_opponent_models(None))
        with self.assertRaises(ValueError):
            parse_search_opponent_models("self")
        with self.assertRaises(ValueError):
            parse_search_opponent_models("self:0")
        with self.assertRaises(ValueError):
            parse_search_opponent_models("self:1,a:1,b:1,c:1,d:1")

    def test_flag_requires_search_and_is_exclusive_with_the_single_model(self):
        self.assertIsNone(search_opponent_models_error(None, None, None))
        self.assertEqual(
            search_opponent_models_error(None, "self:1", None),
            "--search-opponent-models requires --search")
        self.assertIn(
            "exclusive",
            search_opponent_models_error("3,4,16", "self:1", "other.bin"))
        self.assertIsNone(search_opponent_models_error("3,4,16", "self:1", None))
        with self.assertRaisesRegex(ValueError, "exclusive"):
            PufferAgent(SimpleNamespace(), SimpleNamespace(), search="3,4,16",
                        search_opponent_weights="a.bin",
                        search_opponent_models=[("self", 1.0)])
        with self.assertRaisesRegex(ValueError, "requires search"):
            PufferAgent(SimpleNamespace(), SimpleNamespace(),
                        search_opponent_models=[("self", 1.0)])

    def test_manifest_changes_when_a_member_or_weight_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = _write_policy(root)
            (root / "other").mkdir()
            other = _write_policy(root / "other")
            base = _resume_fields(weights=str(weights), search="3,4,16", honest=4)
            plain = experiment_fingerprint(**base)
            self.assertNotIn("search_opponent_models", plain["opponent"])
            self_only = experiment_fingerprint(
                **{**base, "search_opponent_models": [("self", 1.0)]})
            mixed = experiment_fingerprint(
                **{**base, "search_opponent_models": [("self", 2.0), (str(other), 1.0)]})
            heavier = experiment_fingerprint(
                **{**base, "search_opponent_models": [("self", 1.0), (str(other), 1.0)]})
            self.assertNotEqual(plain, self_only)
            self.assertNotEqual(self_only, mixed)
            self.assertNotEqual(mixed, heavier)
            self.assertEqual(self_only["opponent"]["search_opponent_models"][0]["identity"], "self")
            self.assertEqual(self_only["opponent"]["search_opponent_models"][0]["weight"], 1.0)
            members = mixed["opponent"]["search_opponent_models"]
            self.assertEqual(members[0]["weight"], 2.0 / 3.0)
            self.assertEqual(members[1]["weight"], 1.0 / 3.0)
            self.assertEqual(
                members[1]["weights_sha256"],
                hashlib.sha256(other.read_bytes()).hexdigest())
            report = _report(
                [_legacy(1.0, 1, 1, 1)], search="3,4,16", honest=4, weights=str(weights),
                search_opponent_models=[("self", 1.0), (str(other), 1.0)])
            self.assertEqual(len(report["run"]["search_opponent_models"]), 2)
            self.assertEqual(len(report["setup"]["search_opponent_models"]), 2)


class SearchOpponentPosteriorArgumentTest(unittest.TestCase):
    def test_parses_modes(self):
        self.assertEqual(parse_search_opponent_posterior("off"), 0)
        self.assertEqual(parse_search_opponent_posterior("log"), 1)
        self.assertEqual(parse_search_opponent_posterior("use"), 2)
        self.assertIsNone(parse_search_opponent_posterior(None))
        with self.assertRaises(ValueError):
            parse_search_opponent_posterior("maybe")

    def test_flag_refusals(self):
        self.assertIsNone(search_opponent_posterior_error(None, None, None))
        self.assertEqual(
            search_opponent_posterior_error(None, "self:1,a.bin:1", "log"),
            "--search-opponent-posterior requires --search")
        self.assertEqual(
            search_opponent_posterior_error("3,4,16", None, "log"),
            "--search-opponent-posterior requires --search-opponent-models")
        self.assertEqual(
            search_opponent_posterior_error("3,4,16", "self:1", "use"),
            "--search-opponent-posterior needs at least 2 members")
        self.assertIsNone(
            search_opponent_posterior_error("3,4,16", "self:1,a.bin:1", "log"))
        with self.assertRaisesRegex(ValueError, "requires search"):
            PufferAgent(SimpleNamespace(), SimpleNamespace(),
                        search_opponent_posterior="log")
        with self.assertRaisesRegex(ValueError, "requires search_opponent_models"):
            PufferAgent(SimpleNamespace(), SimpleNamespace(), search="3,4,16",
                        search_opponent_posterior="log")
        with self.assertRaisesRegex(ValueError, "at least 2 members"):
            PufferAgent(SimpleNamespace(), SimpleNamespace(), search="3,4,16",
                        search_opponent_models=[("self", 1.0)],
                        search_opponent_posterior="use")

    def test_manifest_changes_per_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = _write_policy(root)
            (root / "other").mkdir()
            other = _write_policy(root / "other")
            members = [("self", 1.0), (str(other), 1.0)]
            base = _resume_fields(weights=str(weights), search="3,4,16", honest=4,
                                  search_opponent_models=members)
            plain = experiment_fingerprint(**base)
            log = experiment_fingerprint(**{**base, "search_opponent_posterior": 1})
            use = experiment_fingerprint(**{**base, "search_opponent_posterior": 2})
            self.assertNotIn("search_opponent_posterior", plain["opponent"])
            self.assertEqual(log["opponent"]["search_opponent_posterior"], "log")
            self.assertEqual(log["opponent"]["search_opponent_posterior_eps"], 0.05)
            self.assertEqual(use["opponent"]["search_opponent_posterior"], "use")
            self.assertNotEqual(plain, log)
            self.assertNotEqual(log, use)
            report = _report(
                [_legacy(1.0, 1, 1, 1)], search="3,4,16", honest=4, weights=str(weights),
                search_opponent_models=members, search_opponent_posterior=1)
            self.assertEqual(report["run"]["search_opponent_posterior"], "log")
            self.assertEqual(report["setup"]["search_opponent_posterior"], "log")
            self.assertEqual(report["setup"]["search_opponent_posterior_eps"], 0.05)


class PerGameSeedTest(unittest.TestCase):
    def test_legacy_fingerprint_is_unchanged(self):
        base = _resume_fields()
        plain = experiment_fingerprint(**base)
        explicit = experiment_fingerprint(**{**base, "per_game_seed": False})
        self.assertEqual(plain, explicit)
        self.assertNotIn("seeding", plain)
        self.assertFalse(plain["independent_per_game_reseed"])
        marked = experiment_fingerprint(**{**base, "per_game_seed": True})
        self.assertEqual(marked["seeding"], "per_game")
        self.assertTrue(marked["independent_per_game_reseed"])
        self.assertNotEqual(plain, marked)

    def test_per_game_resume_extends_and_refuses_a_mix(self):
        from tools.eval_bridge import prepare_resume
        fields = _resume_fields(per_game_seed=True, rounds=1)
        fingerprint = experiment_fingerprint(**fields)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cell.jsonl"
            path.write_text("", encoding="utf-8")
            prepare_resume(path, fingerprint, 1)
            first = _row([10], self_index=0)
            first["game_index"] = 0
            _write_jsonl(path, [first])
            plan = prepare_resume(path, fingerprint, 2)
            self.assertTrue(plan.launch)
            self.assertEqual(plan.start_index, 1)
            self.assertEqual(plan.rows, [first])
            mixed = dict(first)
            mixed.pop("game_index")
            _write_jsonl(path, [first, mixed])
            with self.assertRaisesRegex(ValueError, "mixed per-game and legacy"):
                prepare_resume(path, fingerprint, 2)
            legacy = experiment_fingerprint(**_resume_fields(rounds=1))
            _write_jsonl(path, [first])
            with self.assertRaisesRegex(ValueError, "mixed per-game and legacy"):
                prepare_resume(path, legacy, 1)


class ShortGameExitTest(unittest.TestCase):
    def test_launch_waits_until_the_port_can_be_bound(self):
        import socket
        import threading
        import time
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.listen(1)
        self.assertFalse(port_is_free(port))

        def release():
            time.sleep(0.4)
            sock.close()

        threading.Thread(target=release, daemon=True).start()
        started = time.monotonic()
        wait_for_port(port, timeout=5)
        self.assertGreaterEqual(time.monotonic() - started, 0.3)
        self.assertTrue(port_is_free(port))

    def test_fewer_games_than_requested_exits_nonzero(self):
        with patch("tools.eval_bridge.run_baseline", return_value=([], [])):
            code = main(["--games", "1", "--opponents", "MctsAi23i",
                         "--rounds", "1", "--round-frames", "18"])
        self.assertEqual(code, 1)


class SeatTwoTest(unittest.TestCase):
    """18.4e: our agent as p2. Fixtures are two real one-round games against MctsAi23i (seed 7, 600 frames, input synced),
    seat 1 and seat 2, each with the row eval_bridge recorded and the Java replay of the same game."""
    FIX = Path(__file__).resolve().parent / "fixtures" / "seat2"

    def _load(self, seat):
        import gzip
        with gzip.open(self.FIX / f"seat{seat}-replay.json.gz", "rt") as handle:
            log = json.load(handle)
        return log, json.loads((self.FIX / f"seat{seat}-row.json").read_text())

    def test_seat_order_puts_our_agent_and_character_in_the_seat(self):
        self.assertEqual(seat_order(0, "us", "them", "ZEN", "GARNET"), (["us", "them"], ["ZEN", "GARNET"]))
        self.assertEqual(seat_order(1, "us", "them", "ZEN", "GARNET"), (["them", "us"], ["GARNET", "ZEN"]))
        with self.assertRaises(ValueError):
            seat_order(2, "us", "them", "ZEN", "ZEN")

    def test_play_registers_the_players_in_seat_order(self):
        import asyncio
        from tools import eval_bridge

        for seat, want in ((0, ["Us", "Jar"]), (1, ["Jar", "Us"])):
            seen = {}

            class FakeGateway:
                def __init__(self, *_):
                    pass

                def register_ai(self, name, agent):
                    seen.setdefault("names", []).append(name)

                async def run_game(self, characters, players, games):
                    seen["players"], seen["characters"] = players, characters
                    return "ok"

                async def close_game(self):
                    pass

            agent = SimpleNamespace(name=lambda: "Us")
            with patch.object(eval_bridge, "Gateway", FakeGateway):
                out = asyncio.run(eval_bridge.play(1, "ZEN", "GARNET", "Jar", 1, agent, seat=seat))
            self.assertEqual(out, "ok")
            self.assertEqual(seen["players"], want)
            self.assertEqual(seen["characters"], ["ZEN", "GARNET"] if seat == 0 else ["GARNET", "ZEN"])

    def test_seat_flag_reaches_run_baseline_and_the_report(self):
        for flag, want in ((None, 0), ("1", 0), ("2", 1)):
            with self.subTest(flag=flag), tempfile.TemporaryDirectory() as tmp:
                seen = {}

                def fake_run(*args, **kwargs):
                    seen.update(kwargs)
                    return [], []

                argv = ["--games", "1", "--opponents", "MctsAi23i", "--rounds", "1", "--round-frames", "18"]
                if flag:
                    argv += ["--seat", flag]
                with patch("tools.eval_bridge.run_baseline", side_effect=fake_run):
                    main(argv)
                self.assertEqual(seen["seat"], want)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["--seat", "3"])

    def test_seat_two_margin_is_the_negative_of_the_p1_view_of_the_same_replay(self):
        from tools import guard_outcomes as go
        for seat in (1, 2):
            log, row = self._load(seat)
            rounds = [r for r in log["rounds"] if r]
            self.assertEqual(row["self_index"], seat - 1)
            p1_view = sum(r[-1]["P1"]["hp"] - r[-1]["P2"]["hp"] for r in rounds)   # p1 minus p2, from the replay alone
            ours = row["hp_diff_sum"]
            self.assertEqual(ours, p1_view if seat == 1 else -p1_view, f"seat {seat}")
            self.assertEqual(row["round_results"][0]["remaining_hps"], [rounds[0][-1]["P1"]["hp"], rounds[0][-1]["P2"]["hp"]])
            # the replay reader agrees from our side: what we dealt is what the other seat took
            dealt, taken = go.damage_per_game(rounds, seat - 1)
            odealt, otaken = go.damage_per_game(rounds, 2 - seat)
            self.assertEqual((dealt, taken), (otaken, odealt))
        _log2, row2 = self._load(2)
        self.assertEqual(row2["hp_lost"], 400 - row2["round_results"][0]["remaining_hps"][1])

    def _dry(self, script, seat, **extra):
        env = {**os.environ, "DRY": "1", "BM_JAR": "x", **extra}
        if seat is not None:
            env["SEAT"] = str(seat)
        root = Path(__file__).resolve().parent.parent
        return subprocess.run(["bash", str(root / "eval/research/18.4" / script)], env=env, capture_output=True, text=True)

    def test_run_scripts_pass_the_seat_and_only_p2_cell_names_change(self):
        for script, first in (("run_bm.sh", "A-sync-18400"), ("run_rt.sh", "F-Thunder2021")):
            old = self._dry(script, None)
            one = self._dry(script, 1)
            two = self._dry(script, 2)
            self.assertEqual(old.returncode, 0, old.stderr)
            self.assertEqual(old.stdout, one.stdout)                      # the default is seat 1, byte for byte
            self.assertTrue(one.stdout.startswith(first + "|"), one.stdout[:80])
            self.assertIn("--seat 1 ", one.stdout)
            self.assertTrue(two.stdout.startswith(first + "-p2|"), two.stdout[:80])
            self.assertIn("--seat 2 ", two.stdout)
            self.assertNotEqual(self._dry(script, 3).returncode, 0)

    def test_score_bm_names_follow_the_seat(self):
        src = (Path(__file__).resolve().parent.parent / "eval/research/18.4/bm/score_bm.py").read_text()
        self.assertIn('sfx = "" if seat == 1 else "-p2"', src)
        self.assertIn("s.SEAT = seat - 1", src)


if __name__ == "__main__":
    unittest.main()
