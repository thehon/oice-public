#!/usr/bin/env python3
"""F5 Task 5: real-game baselines through the bridge.

Runs bridge/policy.py's RandomPolicy -- the same distribution as
engine/fice_bot.c's FICE_BOT_RANDOM, BOTS.md rung 1 -- against the bundled
Java MCTS agents, in the actual jar, and writes a report shaped like
tools/eval.py's (Appendix B).

Per Appendix C, the point is not the number: RandomPolicy is the only thing
that plays both the C bot ladder and the real jar, so this is a consistency
check on the bridge (do episode length, HP differential and cornering rate
look like the same game), not a difficulty ranking. entropy_in_range,
attacks_into_block and fireballs_per_round are not computed here -- they
would need reimplementing engine/fice_bot.c's hit/guard/projectile tracking
against pyftg's protocol data, which this consistency check does not need
(see eval/README.md) -- and are reported as null rather than a fabricated 0.
"""
from __future__ import annotations

import argparse
import asyncio
import datetime
import fcntl
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from pyftg.socket.aio.gateway import Gateway

from bridge.agent import PufferAgent, _merge_threat_actions, per_game_seed
from bridge.fice import Engine
from bridge.policy import CheckpointPolicy, RandomPolicy, resolve_checkpoint

# `python tools/eval_bridge.py` puts tools/ on sys.path. The unittest loader
# imports this module as part of the tools package instead.
if __package__:
    from .bridge_scoring import (
        SCORING_CONTRACT, aggregate_match_counts, claims_round_evidence,
        has_round_evidence, score_rounds,
    )
else:
    from bridge_scoring import (
        SCORING_CONTRACT, aggregate_match_counts, claims_round_evidence,
        has_round_evidence, score_rounds,
    )

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = 1
UNAVAILABLE = "unavailable"
_SIDECAR_FIELDS = (
    "obs_size", "hidden_size", "num_layers", "act_sizes", "obs_spec", "abi", "sampling",
)
_RNG_POLICY = "one continuing stream from the run seed; not reseeded per game"
CORNER_MARGIN = 100  # engine/fice.h's FICE_CORNER_MARGIN
STAGE_W = 960  # engine/fice.h's FICE_STAGE_W


POINT_DIR = ROOT / "third_party/FightingICE7.1/log/point"


def parse_point_csv(path: Path) -> list[tuple[int, int, int]]:
    """One Java HP log: a line per round, `round,p1_hp,p2_hp,frames`. Java
    writes it at the end of every game, whether or not an AI heard about it."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        fields = line.strip().split(",")
        if len(fields) != 4:
            raise SystemExit(f"{path}: not a round,hp1,hp2,frames line: {line!r}")
        rows.append(tuple(int(field) for field in fields))
    return rows


def new_point_files(before: set, point_dir: Path = POINT_DIR) -> list[Path]:
    """Game logs Java wrote since `before`, in game order (the name ends in a timestamp)."""
    found = [path for path in point_dir.glob("*.csv") if path not in before] if point_dir.is_dir() else []
    return sorted(found, key=lambda path: path.name.rsplit("_", 1)[-1])


class TrackingAgent(PufferAgent):
    """PufferAgent plus per-game HP/length/distance/cornering bookkeeping.
    Never touches bridge/agent.py; pyftg calls initialize() once per game
    (verified empirically), so accumulators reset there. A game is appended
    only when every configured round was observed."""

    def __init__(self, *args, checkpoint_path: Path | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.results: list[dict] = []
        self._frame_total = 0.0
        self._distance_sum = 0.0
        self._frames_seen = 0
        self._cornered_frames = 0
        self._last_round = None
        self._hp_diff_sum = 0.0
        # Sum of (limithp - our remaining HP) over rounds. run_java.sh's
        # --limithp is 400. A competition jar that never lands a hit stays 0.
        self._hp_lost = 0.0
        # PHASE7.md Task 4: F5 review M5 already sized the timeout generously
        # (asyncio.wait_for below), but a multi-hour, 200-game run is still
        # one process -- a hang, a kill, or a VM hiccup at game 150 loses
        # everything asyncio.run(play(...)) hasn't returned yet, since
        # self.results only reaches the caller if that call returns
        # normally. Writing each completed game here, flushed immediately,
        # means a crash costs the games since the last write, not the run.
        self._checkpoint_path = checkpoint_path
        self._round_results: list[dict] = []
        self._self_index: int | None = None
        self._game_open = False
        # 14.4d-fix. Set by run_baseline: returns Java's game logs for this launch.
        self._point_files = None
        self._games_started = 0
        self._recovered_games: list[int] = []
        self._recovering = False

    def initialize(self, game_data, player_number):
        if self._game_open:
            # The previous game never delivered its GAME_END (see recover_lost_game).
            self.recover_lost_game(self._games_started)
        self._games_started += 1
        super().initialize(game_data, player_number)
        self._frame_total = 0.0
        self._distance_sum = 0.0
        self._frames_seen = 0
        self._cornered_frames = 0
        self._last_round = None
        self._hp_diff_sum = 0.0
        self._hp_lost = 0.0
        # player_number is True for P1. That is seat 0, matching PufferAgent.
        self._self_index = 0 if self._player else 1
        self._round_results = []
        self._game_open = True

    def get_non_delay_frame_data(self, frame_data):
        super().get_non_delay_frame_data(frame_data)
        if frame_data is None or bool(getattr(frame_data, "empty_flag", True)):
            return
        # F5 review S6: correct today only because PufferAgent is always
        # registered first (self._player is always True); use it explicitly
        # rather than hardcoding which seat is "us".
        me = frame_data.get_character(self._player)
        other = frame_data.get_character(not self._player)
        if me is None or other is None:
            return
        self._distance_sum += abs(int(other.x) - int(me.x))
        self._frames_seen += 1
        if me.x < CORNER_MARGIN or me.x > STAGE_W - CORNER_MARGIN:
            self._cornered_frames += 1

    def round_end(self, round_result):
        super().round_end(round_result)
        if not self._game_open:
            return
        self._frame_total += round_result.elapsed_frame
        self._last_round = round_result
        # PHASE7.md Task 2, same fix as env_eval.c's hp_diff_sum: every round's
        # own margin, not just the last one's.
        p1_hp, p2_hp = round_result.remaining_hps
        my_hp, opp_hp = (p1_hp, p2_hp) if self._player else (p2_hp, p1_hp)
        self._hp_diff_sum += my_hp - opp_hp
        self._hp_lost += 400 - my_hp
        # Keep both seats' HP. self_index, captured at initialize, selects ours.
        record = {
            "round_index": len(self._round_results),
            "remaining_hps": [int(p1_hp), int(p2_hp)],
            "elapsed_frames": int(round_result.elapsed_frame),
        }
        extra = getattr(self, "_last_round_posterior", None)
        if extra:
            record.update(extra)
        self._round_results.append(record)

    def recover_lost_game(self, ordinal: int, wait: float = 0.0) -> None:
        """Finish game `ordinal` (1-based in this launch) whose last round
        result never arrived.

        Cause (jar 7.1, real time only): Java hands a round result to an AI
        thread by setting a flag that the thread reads the next time a frame
        wakes it. `AIController.gameEnd` clears `isFighting` first, and the
        thread leaves its loop on `!isFighting` before it looks at the flag. If
        no frame woke the thread between the last round's result and the game
        end, GAME_END is never sent; the AI thread can be slow in processing()
        or still in a socket read, so a busy search loses it more often. Input
        sync waits for the AI every frame and never loses it. Java still writes
        the game's `round,hp1,hp2,frames` log, so the missing rounds are read
        from there: exactly the values the callback would have carried."""
        if self._point_files is None:
            raise SystemExit(
                f"TrackingAgent: game {ordinal} lost its GAME_END and there is no Java game "
                "log to recover it from; refusing to continue with a missing row")
        deadline = time.monotonic() + wait
        files = self._point_files()
        while len(files) < ordinal and time.monotonic() < deadline:
            time.sleep(0.2)
            files = self._point_files()
        if len(files) != ordinal:
            raise SystemExit(
                f"TrackingAgent: game {ordinal} lost its GAME_END, but Java wrote {len(files)} "
                f"game logs since this launch (expected {ordinal}); another writer shares "
                "log/point or Java stopped. Not guessing which log is this game's.")
        rows = parse_point_csv(files[ordinal - 1])
        got = self._round_results
        if len(rows) != self.rounds or len(got) >= len(rows):
            raise SystemExit(
                f"TrackingAgent: game {ordinal}: Java's log {files[ordinal - 1].name} has "
                f"{len(rows)} rounds, expected {self.rounds}, and {len(got)} arrived by callback")
        for k, record in enumerate(got):
            hp1, hp2, frames = rows[k][1:]
            if (record["remaining_hps"], record["elapsed_frames"]) != ([hp1, hp2], frames):
                raise SystemExit(
                    f"TrackingAgent: game {ordinal} round {k + 1}: callback {record} disagrees "
                    f"with Java's log {files[ordinal - 1].name} {rows[k]}")
        print(f"TrackingAgent: game {ordinal} lost its GAME_END in the jar (round {len(got) + 1} "
              f"of {len(rows)} never delivered); recovered from {files[ordinal - 1].name}",
              file=sys.stderr)
        self._recovering = True
        for _, hp1, hp2, frames in rows[len(got):]:
            self.round_end(SimpleNamespace(remaining_hps=(hp1, hp2), elapsed_frame=frames))
        self.game_end()
        self._recovered_games.append(ordinal)

    def finish_batch(self, expected: int) -> None:
        """After play() returns. A game still open lost its GAME_END; then the
        number of Java game logs must equal the number of recorded games."""
        if self._game_open:
            self.recover_lost_game(self._games_started, wait=10.0)
        if self._point_files is None:
            return
        java = len(self._point_files())
        if java != expected or len(self.results) != expected:
            raise SystemExit(
                f"TrackingAgent: Java played and logged {java} games, this process recorded "
                f"{len(self.results)}, the batch asked for {expected}; not accepting a short row set")

    def game_end(self):
        if not self._game_open:
            print("TrackingAgent: duplicate game_end without initialization; ignored",
                  file=sys.stderr)
            return
        super().game_end()
        self._game_open = False
        if len(self._round_results) != self.rounds or self._last_round is None:
            print(f"TrackingAgent: incomplete game has {len(self._round_results)} rounds, "
                  f"expected {self.rounds}; not counted",
                  file=sys.stderr)
            return
        # remaining_hps is [P1, P2]; pick "mine" the same way as above.
        p1_hp, p2_hp = self._last_round.remaining_hps
        my_hp, opp_hp = (p1_hp, p2_hp) if self._player else (p2_hp, p1_hp)
        score0 = 1.0 if my_hp > opp_hp else (0.5 if my_hp == opp_hp else 0.0)
        scored = score_rounds(
            self._round_results, self_index=self._self_index, expected_rounds=self.rounds)
        result = {
            "perf": score0,
            "hp_diff": my_hp - opp_hp,
            "hp_diff_sum": self._hp_diff_sum,
            "episode_length": self._frame_total,
            "mean_distance": self._distance_sum / self._frames_seen if self._frames_seen else 0.0,
            "time_cornered": self._cornered_frames / self._frames_seen if self._frames_seen else 0.0,
            "hp_lost": self._hp_lost,
            "round_results": [
                {key: record[key] for key in record}
                for record in self._round_results
            ],
            "self_index": self._self_index,
            "hp_diff_final": scored["hp_diff_final"],
            "round_wins": scored["round_wins"],
            "round_losses": scored["round_losses"],
            "round_draws": scored["round_draws"],
            "match_outcome": scored["match_outcome"],
            "match_score": scored["match_score"],
            "final_round_score": scored["final_round_score"],
        }
        if self._per_game_seed:
            result["game_index"] = self._game_index_base + self.reset_count - 1
        if self._recovering:
            result["java_log_recovered"] = True
            self._recovering = False
        robust = self.robust_report()
        if robust is not None:
            result["robust"] = robust
        peer = getattr(self, "_robust_peer", None)
        if peer is not None:
            other = peer.robust_report()
            if other is not None:
                result["opponent_robust"] = other
        self.results.append(result)
        if self._checkpoint_path is not None:
            with self._checkpoint_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(result) + "\n")
                f.flush()


def port_is_free(port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        sock.bind(("127.0.0.1", int(port)))
    except OSError:
        return False
    finally:
        sock.close()
    return True


def wait_for_port(port: int, timeout: float = 30.0) -> None:
    """Wait until this process can bind ``port``. A just-exited JVM often still holds it."""
    deadline = time.monotonic() + timeout
    while True:
        if port_is_free(port):
            return
        if time.monotonic() >= deadline:
            raise SystemExit(f"port {port} was not free within {timeout:.0f} s")
        time.sleep(0.2)


def wait_until_ready(proc, timeout, failed=None):
    ready = threading.Event()
    grpc_failed = threading.Event()

    def pump():
        for line in proc.stderr:
            sys.stderr.write(line)
            if "Waiting to launch a game" in line:
                ready.set()
            if "Fail to start gRPC server" in line:
                grpc_failed.set()
            # The main thread can die on a bad jar while lwjgl threads keep
            # the process up, so poll() never fires. The stack trace is the signal.
            if failed is not None and "Exception in thread" in line:
                failed.set()

    threading.Thread(target=pump, daemon=True).start()
    deadline = time.monotonic() + timeout
    while not ready.wait(0.25):
        if grpc_failed.is_set():
            raise SystemExit("Fail to start gRPC server")
        if proc.poll() is not None:
            raise SystemExit(f"game exited with status {proc.returncode} before it was ready")
        if failed is not None and failed.is_set():
            raise SystemExit("game threw before it was ready")
        if time.monotonic() > deadline:
            raise SystemExit(f"game was not ready within {timeout} s")


def seat_order(seat, ours, theirs, c_ours, c_theirs):
    """(players, characters) in game order, p1 first. seat 0 is our agent as p1 (the default), seat 1 as p2."""
    if seat not in (0, 1):
        raise ValueError(f"seat is 0 (p1) or 1 (p2), got {seat!r}")
    return ([ours, theirs], [c_ours, c_theirs]) if seat == 0 else ([theirs, ours], [c_theirs, c_ours])


async def play(port, c1, c2, opponent, games, agent, opponent_agent=None, proc=None, failed=None, seat=0):
    """c1 is our agent's character and c2 the opponent's, whichever seat we take (18.4e)."""
    gateway = Gateway("127.0.0.1", port)
    gateway.register_ai(agent.name(), agent)
    theirs = opponent
    if opponent_agent is not None:
        gateway.register_ai(opponent_agent.name(), opponent_agent)
        theirs = opponent_agent.name()
    players, characters = seat_order(seat, agent.name(), theirs, c1, c2)

    async def watch_java():
        if proc is None:
            await asyncio.Event().wait()
        while proc.poll() is None and (failed is None or not failed.is_set()):
            await asyncio.sleep(0.5)
        if failed is not None and failed.is_set():
            raise RuntimeError("game threw an exception")
        raise RuntimeError(f"game exited with status {proc.returncode}")

    game = asyncio.create_task(gateway.run_game(characters, players, games))
    watch = asyncio.create_task(watch_java())
    try:
        # F5 review M5: 600s was sized for the old --round-frames 900
        # default. At the ladder-matching 3600, a real Java MCTS opponent
        # (unlike a near-free C bot) makes even a modest game count take
        # much longer; size generously rather than losing an entire batch's
        # results to a timeout with nothing recovered.
        done, pending = await asyncio.wait(
            {game, watch}, timeout=3600 * games, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        for task in pending:
            try:
                await task
            except BaseException:
                pass
        if game not in done:
            error = watch.exception() if watch in done else TimeoutError("game timed out")
            raise error if error is not None else RuntimeError("game exited")
        return game.result()
    finally:
        try:
            await asyncio.wait_for(gateway.close_game(), 10)
        except Exception:
            pass


class ResumePlan:
    """Rows already on disk, and whether Java still has to be started.

    start_index is the next game under per-game seeding. Legacy resumes
    leave it at 0 because a legacy file is never extended.
    """

    def __init__(self, rows: list[dict], launch: bool, start_index: int = 0):
        self.rows = rows
        self.launch = launch
        self.start_index = start_index


def resume_manifest_path(checkpoint_path: Path) -> Path:
    """Sibling of `<opponent>.jsonl`: `<opponent>.manifest.json`."""
    return Path(checkpoint_path).with_suffix(".manifest.json")


def _checkpoint_identity(weights: str | None, latest_root: Path | None) -> dict:
    if not weights:
        return {
            "weights": UNAVAILABLE,
            "weights_sha256": UNAVAILABLE,
            "sidecar": UNAVAILABLE,
            "sidecar_sha256": UNAVAILABLE,
            "obs_spec": UNAVAILABLE,
            "decoding": UNAVAILABLE,
            "abi": UNAVAILABLE,
            "action_repeat": UNAVAILABLE,
        }
    loaded = checkpoint_provenance(weights, latest_root=latest_root)
    return {
        "weights": loaded["weights"],
        "weights_argument": loaded["weights_argument"],
        "weights_sha256": loaded["weights_sha256"],
        "sidecar": loaded["sidecar"],
        "sidecar_sha256": loaded["sidecar_sha256"],
        "obs_spec": loaded["obs_spec"],
        "decoding": loaded["decoding"],
        "abi": loaded["abi"],
        "action_repeat": loaded["action_repeat"],
    }


def parse_search_opponent_models(spec: str | None) -> list[tuple[str, float]] | None:
    """Task 12.10b. `self:2,a.bin:1` → [('self', 2.0), ('a.bin', 1.0)]."""
    if spec is None:
        return None
    text = spec.strip()
    if not text:
        raise ValueError("empty --search-opponent-models")
    members: list[tuple[str, float]] = []
    for part in text.split(","):
        piece = part.strip()
        if not piece:
            raise ValueError(f"empty member in --search-opponent-models {spec!r}")
        path, sep, raw = piece.rpartition(":")
        if not sep or not path:
            raise ValueError(
                f"--search-opponent-models member {piece!r} needs path:weight")
        try:
            weight = float(raw)
        except ValueError as exc:
            raise ValueError(
                f"--search-opponent-models weight {raw!r} is not a number") from exc
        if not (weight > 0.0):
            raise ValueError(
                f"--search-opponent-models weight must be positive, not {weight}")
        members.append((path, weight))
    if not (1 <= len(members) <= 4):
        raise ValueError("--search-opponent-models needs 1 to 4 members")
    return members


def normalize_search_opponent_models(
        members: list[tuple[str, float]]) -> list[tuple[str, float]]:
    total = sum(weight for _, weight in members)
    return [(path, weight / total) for path, weight in members]


def search_opponent_models_error(
        search: str | None, spec: str | None, single: str | None) -> str | None:
    """None means the population flag was not passed or is valid."""
    if spec is None:
        return None
    if search is None:
        return "--search-opponent-models requires --search"
    if single:
        return "--search-opponent-models is exclusive with --search-opponent-model"
    try:
        parse_search_opponent_models(spec)
    except ValueError as exc:
        return str(exc)
    return None


def _model_member_record(path: str, weight: float, *, searcher_weights: str | None,
                         latest_root: Path | None) -> dict:
    if path == "self":
        record = {"identity": "self", "weight": weight}
        if searcher_weights:
            record.update(_checkpoint_identity(searcher_weights, latest_root))
            record["identity"] = "self"
        return record
    record = _checkpoint_identity(path, latest_root)
    record["identity"] = str(path)
    record["weight"] = weight
    return record


def search_opponent_models_records(
        members: list[tuple[str, float]] | None, *, searcher_weights: str | None,
        latest_root: Path | None = None) -> list[dict] | None:
    if not members:
        return None
    return [
        _model_member_record(path, weight, searcher_weights=searcher_weights,
                             latest_root=latest_root)
        for path, weight in normalize_search_opponent_models(members)
    ]


SEARCH_POSTERIOR_EPS = 0.05
_POSTERIOR_NAMES = {"off": 0, "log": 1, "use": 2}


def parse_search_opponent_posterior(spec: str | None) -> int | None:
    """Task 12.10d. `off`/`log`/`use` → 0/1/2. None means the flag was not passed."""
    if spec is None:
        return None
    key = spec.strip().lower()
    if key not in _POSTERIOR_NAMES:
        raise ValueError(f"--search-opponent-posterior must be off, log, or use, not {spec!r}")
    return _POSTERIOR_NAMES[key]


def posterior_name(mode: int | None) -> str | None:
    if mode is None:
        return None
    for name, value in _POSTERIOR_NAMES.items():
        if value == mode:
            return name
    return None


def search_opponent_posterior_error(
        search: str | None, models: str | None, spec: str | None) -> str | None:
    """None means the posterior flag was not passed or is valid."""
    if spec is None:
        return None
    try:
        mode = parse_search_opponent_posterior(spec)
    except ValueError as exc:
        return str(exc)
    if not mode:
        return None
    if search is None:
        return "--search-opponent-posterior requires --search"
    if models is None:
        return "--search-opponent-posterior requires --search-opponent-models"
    try:
        members = parse_search_opponent_models(models)
    except ValueError as exc:
        return str(exc)
    if members is None or len(members) < 2:
        return "--search-opponent-posterior needs at least 2 members"
    return None


def robust_override_error(search: str | None, models: str | None, enabled: bool, *,
                         opponent: bool = False) -> str | None:
    """Refuse robust mode without the search and the model list it scores."""
    if not enabled:
        return None
    flag = "--opponent-robust-override" if opponent else "--robust-override"
    need_search = "--opponent-search" if opponent else "--search"
    need_models = ("--opponent-search-opponent-models" if opponent
                   else "--search-opponent-models")
    if not search:
        return f"{flag} requires {need_search}"
    if not models:
        return f"{flag} requires {need_models}"
    return None


def search_threat_error(search: str | None, honest: int | None, threat: int | None) -> str | None:
    """Task 11.6. None means the flag was not passed."""
    if threat is None:
        return None
    if search is None:
        return "--search-threat requires --search"
    if honest is None:
        return "--search-threat requires --honest"
    if isinstance(threat, bool) or not isinstance(threat, int) or threat < 0 or threat > honest - 1:
        return f"--search-threat {threat} needs --honest P with Q <= P - 1"
    return None


def parse_search_extend(spec: str | None) -> tuple[int, int] | None:
    if spec is None:
        return None
    parts = spec.split(",")
    if len(parts) != 2 or not all(part.isdigit() for part in parts):
        raise ValueError(f"--search-extend needs STEP,CAP, not {spec!r}")
    step, cap = int(parts[0]), int(parts[1])
    if step < 1 or cap < 1:
        raise ValueError(f"--search-extend needs STEP >= 1 and CAP >= 1, not {spec!r}")
    return step, cap


def experiment_fingerprint(
        *, opponent: str, weights: str | None, opponent_weights: str | None,
        jar_sha256: str | None, c1: str, c2: str, rounds: int, round_frames: int,
        action_repeat: int, delay: int, seat: int, seed: int, search: str | None,
        opponent_search: str | None, honest: int | None, search_threads: int | None,
        search_lead: int | None, input_sync: bool, opponent_state: str | None,
        latest_root: Path | None = None, search_opponent_model: str | None = None,
        opponent_search_opponent_model: str | None = None,
        search_opponent_models: list[tuple[str, float]] | None = None,
        opponent_search_opponent_models: list[tuple[str, float]] | None = None,
        search_threat: int | None = None,
        opponent_search_threat: int | None = None,
        search_opponent_posterior: int | None = None,
        opponent_search_opponent_posterior: int | None = None,
        robust_override: bool = False, robust_budget: str = "equal",
        opponent_robust_override: bool = False,
        opponent_robust_budget: str = "equal",
        per_game_seed: bool = False,
        search_extend: tuple[int, int] | None = None,
        opponent_search_extend: tuple[int, int] | None = None,
        guard_wrapper: str | None = None, guard_margin: int = 0,
        search_guard: int = 0, search_crn: int = 0,
        opponent_search_guard: int = 0, opponent_search_crn: int = 0,
        search_deadline_ms: float = 0.0, search_dfb_table_sha: str | None = None,
        opponent_search_deadline_ms: float = 0.0, opponent_search_dfb_table_sha: str | None = None) -> dict:
    """Identity of one eval JSONL. The requested game count is not part of it."""
    return {
        "scoring_contract": dict(SCORING_CONTRACT),
        "rng_continuation": "unrecovered" if not per_game_seed else "per_game",
        "independent_per_game_reseed": bool(per_game_seed),
        **({"seeding": "per_game"} if per_game_seed else {}),
        "checkpoint": _checkpoint_identity(weights, latest_root),
        "opponent": {
            "identity": opponent,
            "jar_sha256": jar_sha256 if jar_sha256 else UNAVAILABLE,
            "state": opponent_state if opponent_state else UNAVAILABLE,
            "checkpoint": _checkpoint_identity(opponent_weights, latest_root),
            # Task 11.2. Only a run that sets a model carries the key, so
            # manifests written before it still match.
            **({"search_opponent_model": _checkpoint_identity(search_opponent_model, latest_root)}
               if search_opponent_model else {}),
            **({"opponent_search_opponent_model": _checkpoint_identity(
                opponent_search_opponent_model, latest_root)}
               if opponent_search_opponent_model else {}),
            **({"search_opponent_models": search_opponent_models_records(
                search_opponent_models, searcher_weights=weights, latest_root=latest_root)}
               if search_opponent_models else {}),
            **({"opponent_search_opponent_models": search_opponent_models_records(
                opponent_search_opponent_models, searcher_weights=opponent_weights,
                latest_root=latest_root)}
               if opponent_search_opponent_models else {}),
            **({"search_opponent_posterior": posterior_name(search_opponent_posterior),
                "search_opponent_posterior_eps": SEARCH_POSTERIOR_EPS}
               if search_opponent_posterior else {}),
            **({"opponent_search_opponent_posterior": posterior_name(
                opponent_search_opponent_posterior),
                "opponent_search_opponent_posterior_eps": SEARCH_POSTERIOR_EPS}
               if opponent_search_opponent_posterior else {}),
            **({"robust_override": robust_budget} if robust_override else {}),
            **({"opponent_robust_override": opponent_robust_budget}
               if opponent_robust_override else {}),
        },
        "setup": {
            "c1": c1,
            "c2": c2,
            "rounds": rounds,
            "round_frames": round_frames,
            "delay": delay,
            "action_repeat": action_repeat,
            "seat": seat,
            "seed": seed,
            "search": search,
            "opponent_search": opponent_search,
            "honest": honest,
            "search_threads": search_threads,
            "search_lead": search_lead,
            "input_sync": bool(input_sync),
            **({"search_extend": list(search_extend)} if search_extend else {}),
            **({"opponent_search_extend": list(opponent_search_extend)}
               if opponent_search_extend else {}),
            # Task 16.5. A run with either flag on carries them; off keeps the old identity.
            **({"search_guard": int(search_guard), "search_crn": int(search_crn)}
               if search_guard or search_crn else {}),
            **({"opponent_search_guard": int(opponent_search_guard), "opponent_search_crn": int(opponent_search_crn)}
               if opponent_search_guard or opponent_search_crn else {}),
            **({"search_deadline_ms": float(search_deadline_ms)} if search_deadline_ms else {}),
            **({"search_dfb_table_sha256": search_dfb_table_sha} if search_dfb_table_sha else {}),
            **({"opponent_search_deadline_ms": float(opponent_search_deadline_ms)}
               if opponent_search_deadline_ms else {}),
            **({"opponent_search_dfb_table_sha256": opponent_search_dfb_table_sha}
               if opponent_search_dfb_table_sha else {}),
            # Task 16.0b. Only a wrapped run carries the keys.
            **({"guard_wrapper": guard_wrapper, "guard_margin": int(guard_margin)}
               if guard_wrapper else {}),
            # Task 11.6. Only a run that turns threat particles on carries
            # the key, so manifests written before it still match.
            **({"search_threat": search_threat} if search_threat else {}),
            **({"opponent_search_threat": opponent_search_threat} if opponent_search_threat else {}),
        },
    }


def _resume_manifest(fingerprint: dict) -> dict:
    per_game = fingerprint.get("seeding") == "per_game"
    return {
        "kind": "eval_bridge_resume",
        "scoring_contract": dict(SCORING_CONTRACT),
        # Legacy mode is one continuing stream, and its position is not saved.
        # Per-game seeding derives each game from the cell seed and its index.
        "rng_continuation": "per_game" if per_game else "unrecovered",
        "rng_policy": (
            "each game is seeded from the cell seed, its index and its seat"
            if per_game else _RNG_POLICY),
        "independent_per_game_reseed": per_game,
        "fingerprint": fingerprint,
    }


def _changed_paths(saved, current, prefix=""):
    if isinstance(saved, dict) and isinstance(current, dict):
        paths = []
        for key in sorted(set(saved) | set(current)):
            child = f"{prefix}.{key}" if prefix else str(key)
            paths.extend(_changed_paths(saved.get(key), current.get(key), child))
        return paths
    if saved != current:
        return [prefix or "<root>"]
    return []


def _write_resume_manifest(path: Path, fingerprint: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _resume_manifest(fingerprint)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _matching_manifest(path: Path, fingerprint: dict) -> None:
    """Write the manifest if this directory has none. A different one is refused."""
    if not path.is_file():
        _write_resume_manifest(path, fingerprint)
        return
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"resume refused: corrupt manifest {path}") from exc
    if saved != _resume_manifest(fingerprint):
        paths = _changed_paths(saved, _resume_manifest(fingerprint))
        raise ValueError("resume refused: settings changed (" + ", ".join(paths) + ")")


def load_checkpoint_rows(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"resume refused: truncated or corrupt JSONL {path} line {line_no}"
            ) from exc
        if not isinstance(row, dict):
            raise ValueError(f"resume refused: corrupt JSONL {path} line {line_no}")
        rows.append(row)
    return rows


def _classify_rows(rows: list[dict]) -> str:
    saw_legacy = False
    saw_new = False
    for row in rows:
        if claims_round_evidence(row):
            if not has_round_evidence(row):
                return "corrupt"
            saw_new = True
        else:
            saw_legacy = True
    if saw_new and saw_legacy:
        return "mixed"
    if saw_new:
        return "new"
    return "legacy"


def _validate_new_rows(rows: list[dict], rounds: int) -> None:
    for index, row in enumerate(rows):
        try:
            scored = score_rounds(
                row["round_results"], self_index=row["self_index"], expected_rounds=rounds)
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"resume refused: corrupt complete row {index}") from exc
        if row.get("match_outcome") != scored["match_outcome"]:
            raise ValueError(f"resume refused: corrupt complete row {index}")
        if row.get("match_score") != scored["match_score"]:
            raise ValueError(f"resume refused: corrupt complete row {index}")
        if row.get("final_round_score") != scored["final_round_score"]:
            raise ValueError(f"resume refused: corrupt complete row {index}")


def _row_seeding(rows: list[dict]) -> str:
    """per_game, legacy, or mixed. A row is per-game when it carries game_index."""
    marked = [isinstance(row.get("game_index"), int) for row in rows]
    if any(marked) and not all(marked):
        return "mixed"
    if marked and marked[0]:
        return "per_game"
    return "legacy"


def _per_game_prefix(rows: list[dict]) -> int | None:
    """Length of a 0..j-1 prefix, or None when an index is missing or repeated."""
    indexes = [int(row["game_index"]) for row in rows]
    if sorted(indexes) != list(range(len(rows))):
        return None
    return len(rows)


def prepare_resume(checkpoint_path: Path, fingerprint: dict, games: int) -> ResumePlan:
    """Decide whether a JSONL can be reported or a new file can be started.

    Does not start Java or construct an Engine. A legacy file is never
    appended to: that RNG position is not recovered. A per-game file may
    be extended from the next missing index.
    """
    checkpoint_path = Path(checkpoint_path)
    manifest = resume_manifest_path(checkpoint_path)
    if games < 0:
        raise ValueError("resume refused: games must be nonnegative")
    if not checkpoint_path.exists() or checkpoint_path.stat().st_size == 0:
        if games == 0:
            return ResumePlan([], False)
        _matching_manifest(manifest, fingerprint)
        return ResumePlan([], True)

    rows = load_checkpoint_rows(checkpoint_path)
    want = "per_game" if fingerprint.get("seeding") == "per_game" else "legacy"
    found = _row_seeding(rows)
    if rows and (found == "mixed" or found != want):
        raise ValueError("resume refused: mixed per-game and legacy rows")
    if not rows:
        if games == 0:
            return ResumePlan([], False)
        _matching_manifest(manifest, fingerprint)
        return ResumePlan([], True)

    kind = _classify_rows(rows)
    if kind == "corrupt":
        raise ValueError(f"resume refused: corrupt complete row in {checkpoint_path}")
    if kind == "mixed":
        raise ValueError(f"resume refused: mixed row contracts in {checkpoint_path}")
    if kind == "legacy":
        if games <= len(rows):
            return ResumePlan(rows, False)
        raise ValueError(
            "resume refused: legacy JSONL cannot be appended as a new-contract experiment"
        )

    if not manifest.is_file():
        raise ValueError(
            f"resume refused: missing manifest for nonempty new rows {checkpoint_path}"
        )
    try:
        saved = json.loads(manifest.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"resume refused: corrupt manifest {manifest}") from exc
    if not isinstance(saved, dict) or saved != _resume_manifest(fingerprint):
        paths = _changed_paths(saved if isinstance(saved, dict) else {}, _resume_manifest(fingerprint))
        raise ValueError("resume refused: settings changed (" + ", ".join(paths) + ")")
    _validate_new_rows(rows, int(fingerprint["setup"]["rounds"]))
    if games <= len(rows):
        return ResumePlan(rows, False)
    if want == "per_game":
        prefix = _per_game_prefix(rows)
        if prefix is None:
            raise ValueError(
                "resume refused: per-game rows are not the prefix 0..n-1")
        return ResumePlan(rows, True, start_index=prefix)
    raise ValueError(
        "resume refused: RNG position is unrecovered; refusing to append "
        f"{len(rows)} games toward {games}"
    )


def _begin_java_launch() -> None:
    """Java, the engine, and the replay lock have not started yet."""
    return None


def check_loaded_obs_spec(policy) -> None:
    """The report's obs_spec comes from the sidecar. Refuse a run where the
    engine loaded the checkpoint as a different spec."""
    sidecar = _read_validated_sidecar(_sidecar_path(policy.weights_path))
    if sidecar["obs_spec"] != policy.obs_spec:
        raise ValueError(
            f"{policy.weights_path}: sidecar obs_spec {sidecar['obs_spec']} but the "
            f"engine loaded obs_spec {policy.obs_spec}")


def run_baseline(opponent, games, seed, c1, c2, rounds, round_frames, port, weights=None,
                  checkpoint_path: Path | None = None, search: str | None = None, honest: int = 1,
                  search_threads: int = 1, search_lead: int = 0, opponent_weights: str | None = None,
                  opponent_search: str | None = None, input_sync: bool = True,
                  keep_opponent_state: bool = False, action_repeat: int = 4, *,
                  jar_sha256: str | None = None, opponent_state: str | None = None,
                  seat: int = 0, delay: int = 14, latest_root: Path | None = None,
                  search_opponent_model: str | None = None,
                  opponent_search_opponent_model: str | None = None,
                  search_opponent_models: list[tuple[str, float]] | None = None,
                  opponent_search_opponent_models: list[tuple[str, float]] | None = None,
                  search_threat: int | None = None,
                  threat_sink: dict | None = None,
                  opponent_search_threat: int | None = None,
                  search_opponent_posterior: int | None = None,
                  opponent_search_opponent_posterior: int | None = None,
                  capture_dir: Path | None = None,
                  robust_override: bool = False,
                  robust_budget: str = "equal",
                  opponent_robust_override: bool = False,
                  opponent_robust_budget: str = "equal",
                  per_game_seed: bool = False,
                  game_index_base: int = 0,
                  search_extend: tuple[int, int] | None = None,
                  opponent_search_extend: tuple[int, int] | None = None,
                  guard_wrapper: str | None = None, guard_margin: int = 0,
                  guard_log: str | None = None, decision_log: str | None = None,
                  search_guard: int = 0, search_crn: int = 0,
                  opponent_search_guard: int = 0, opponent_search_crn: int = 0,
                  read_scope: str = "match",
                  search_deadline_ms: float = 0.0, timing_log: str | None = None,
                  search_dfb_table: str | None = None, opponent_search_deadline_ms: float = 0.0,
                  opponent_search_dfb_table: str | None = None,
                  ) -> tuple[list[dict], list[int]]:
    # A finished compatible JSONL is returned as-is. A nonempty file is not
    # extended: the RNG position from the earlier process was not saved.
    if checkpoint_path is not None:
        fingerprint = experiment_fingerprint(
            opponent=opponent, weights=weights, opponent_weights=opponent_weights,
            jar_sha256=jar_sha256, c1=c1, c2=c2, rounds=rounds, round_frames=round_frames,
            action_repeat=action_repeat, delay=delay, seat=seat, seed=seed, search=search,
            opponent_search=opponent_search, honest=honest, search_threads=search_threads,
            search_lead=search_lead, search_extend=search_extend,
            opponent_search_extend=opponent_search_extend,
            guard_wrapper=guard_wrapper, guard_margin=guard_margin,
            search_guard=search_guard, search_crn=search_crn,
            opponent_search_guard=opponent_search_guard, opponent_search_crn=opponent_search_crn,
            **({"read_scope": read_scope} if read_scope != "match" else {}),
            search_deadline_ms=search_deadline_ms,
            opponent_search_deadline_ms=opponent_search_deadline_ms,
            opponent_search_dfb_table_sha=(hashlib.sha256(Path(opponent_search_dfb_table).read_bytes()).hexdigest()
                                           if opponent_search_dfb_table else None),
            search_dfb_table_sha=(hashlib.sha256(Path(search_dfb_table).read_bytes()).hexdigest()
                                  if search_dfb_table else None),
            input_sync=input_sync, opponent_state=opponent_state,
            latest_root=latest_root, search_opponent_model=search_opponent_model,
            opponent_search_opponent_model=opponent_search_opponent_model,
            search_opponent_models=search_opponent_models,
            opponent_search_opponent_models=opponent_search_opponent_models,
            search_threat=search_threat, opponent_search_threat=opponent_search_threat,
            search_opponent_posterior=search_opponent_posterior,
            opponent_search_opponent_posterior=opponent_search_opponent_posterior,
            robust_override=robust_override, robust_budget=robust_budget,
            opponent_robust_override=opponent_robust_override,
            opponent_robust_budget=opponent_robust_budget,
            per_game_seed=per_game_seed,
        )
        plan = prepare_resume(Path(checkpoint_path), fingerprint, games)
        if not plan.launch:
            return plan.rows, []
        if per_game_seed and plan.start_index:
            game_index_base = plan.start_index
    else:
        plan = None
    existing: list[dict] = plan.rows if plan is not None and per_game_seed else []
    remaining = games - len(existing)
    if capture_dir is not None and games != 1:
        raise ValueError("a frame capture is one game; the caller records each exit")
    replay_dir = ROOT / "third_party/FightingICE7.1/log/replay"
    # Manifest and row checks are done. Java, the engine, and the replay
    # lock have not started. Tests patch this seam.
    _begin_java_launch()

    # Java writes a replay log under third_party/FightingICE7.1/log/replay/
    # for every match regardless of who's watching. fixture_gen.py and
    # bridge_golden.py diff that directory's contents before/after their own
    # runs, so any other Java process writing there concurrently corrupts
    # that diff -- hence the same shared lock, even though this script never
    # reads the replay files itself.
    log_dir = ROOT / "third_party/FightingICE7.1/log"
    log_dir.mkdir(parents=True, exist_ok=True)
    lock_path = log_dir / ".fixture_gen.lock"
    # A fresh ERHEA/RHEA game must not load the model the previous game
    # saved. One JVM per game, with the directory removed first, so the
    # in-memory net is new too. --keep-opponent-state leaves the file and
    # plays the whole batch in one JVM.
    fresh = opponent in LEARNED_STATE and not keep_opponent_state and not opponent_weights
    batches = [1] * remaining if fresh else [remaining]
    played = 0
    agent = None
    latency: list[int] = []
    collected: list[dict] = []
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        engine = Engine()
        policy = CheckpointPolicy(resolve_checkpoint(weights), engine, seed) if weights else RandomPolicy(seed)
        if weights:
            check_loaded_obs_spec(policy)
        opponent_agent = None
        if opponent_weights:
            opp_engine = Engine()
            opp_policy = CheckpointPolicy(resolve_checkpoint(opponent_weights), opp_engine, seed + 1)
            check_loaded_obs_spec(opp_policy)
            opponent_agent = TrackingAgent(
                opp_policy, opp_engine, round_frames, action_repeat=action_repeat,
                search=opponent_search, honest=honest,
                search_threads=search_threads, search_lead=search_lead, search_seed=seed + 1,
                search_extend=opponent_search_extend,
                search_guard=opponent_search_guard, search_crn=opponent_search_crn,
                read_scope=read_scope,
                search_deadline_ms=opponent_search_deadline_ms,
                search_dfb_table=opponent_search_dfb_table,
                rounds=rounds, search_opponent_weights=opponent_search_opponent_model,
                search_opponent_models=opponent_search_opponent_models,
                search_opponent_posterior=opponent_search_opponent_posterior or 0,
                search_threat=opponent_search_threat or 0,
                robust_override=opponent_robust_override,
                robust_budget=opponent_robust_budget,
                per_game_seed=per_game_seed, cell_seed=seed,
                game_index_base=game_index_base + played,
                name="PufferOpponent",
                record=str(capture_dir / f"p{2 - seat}.json") if capture_dir is not None else None,
                record_diag=capture_dir is not None,
                record_max_frames=rounds * round_frames if capture_dir is not None else None,
                record_max_games=1 if capture_dir is not None else None)
        for count in batches:
            if fresh:
                clear_learned_state(opponent)
            cmd = [str(ROOT / "tools/run_java.sh"), "--port", str(port), "--rounds", str(rounds),
                   "--frames", str(round_frames)]
            if not input_sync:
                cmd.append("--no-input-sync")
            before_logs = set(replay_dir.glob("*.json")) if capture_dir is not None and replay_dir.exists() else set()
            before_points = set(POINT_DIR.glob("*.csv")) if POINT_DIR.is_dir() else set()
            proc = None
            for attempt in (1, 2):
                wait_for_port(port)
                proc = subprocess.Popen(cmd, cwd=ROOT, stderr=subprocess.PIPE, text=True)
                try:
                    java_failed = threading.Event()
                    wait_until_ready(proc, 120, java_failed)
                    break
                except SystemExit as exc:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
                    if attempt == 2 or "Fail to start gRPC server" not in str(exc):
                        raise
            agent = TrackingAgent(policy, engine, round_frames, action_repeat=action_repeat,
                                   checkpoint_path=checkpoint_path,
                                   search=search, honest=honest, search_threads=search_threads,
                                   search_lead=search_lead, search_seed=seed, rounds=rounds,
                                   search_extend=search_extend,
                                   search_guard=search_guard, search_crn=search_crn,
                                   read_scope=read_scope,
                                   search_deadline_ms=search_deadline_ms, timing_log=timing_log,
                                   search_dfb_table=search_dfb_table,
                                   guard_wrapper=guard_wrapper, guard_margin=guard_margin,
                                   guard_log=guard_log, decision_log=decision_log,
                                   record=str(capture_dir / f"p{seat + 1}.json") if capture_dir is not None else None,
                                   record_diag=capture_dir is not None,
                                   record_max_frames=rounds * round_frames if capture_dir is not None else None,
                                   record_max_games=1 if capture_dir is not None else None,
                                   search_opponent_weights=search_opponent_model,
                                   search_opponent_models=search_opponent_models,
                                   search_opponent_posterior=0 if search_opponent_posterior is None
                                   else search_opponent_posterior,
                                   search_threat=0 if search_threat is None else search_threat,
                                   robust_override=robust_override,
                                   robust_budget=robust_budget,
                                   per_game_seed=per_game_seed, cell_seed=seed,
                                   game_index_base=game_index_base + played)
            agent._robust_peer = opponent_agent
            agent._point_files = lambda before=before_points: new_point_files(before)
            try:
                for grpc_attempt in (1, 2):
                    try:
                        asyncio.run(play(port, c1, c2, opponent, count, agent, opponent_agent, proc, java_failed, seat))
                        agent.finish_batch(count)
                        break
                    except (Exception, SystemExit) as exc:
                        # A just-exited JVM can still hold the port. Retry the launch once.
                        if (grpc_attempt == 1 and "Fail to start gRPC server" in str(exc)
                                and not agent.results):
                            if proc.poll() is None:
                                proc.kill()
                            proc.wait()
                            wait_for_port(port)
                            proc = subprocess.Popen(cmd, cwd=ROOT, stderr=subprocess.PIPE, text=True)
                            java_failed = threading.Event()
                            wait_until_ready(proc, 120, java_failed)
                            continue
                        # PHASE7.md Task 4: a timeout or crash mid-batch must not
                        # discard the games the checkpoint file already has -- print
                        # and fall through to the merge below instead of re-raising.
                        # SystemExit is the Java process dying or throwing; a jar that
                        # fails to load leaves the JVM up, so kill it here.
                        print(f"run_baseline: {opponent} batch of {count} did not finish cleanly "
                              f"({exc!r}); {len(agent.results)} of those {count} were recorded before it "
                              "stopped. Those rows stay in the JSONL. Another process cannot append: "
                              "the RNG position was not recovered.",
                              file=sys.stderr)
                        if proc.poll() is None:
                            proc.kill()
                        break
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill(); proc.wait()
            finally:
                if proc.poll() is None:
                    proc.kill(); proc.wait()
            collected.extend(agent.results)
            latency.extend(agent._latency_ns)
            played += count
            if capture_dir is not None and len(agent.results) == count:
                found = list(set(replay_dir.glob("*.json")) - before_logs)
                if len(found) != 1:
                    raise RuntimeError(f"expected one Java replay log, found {len(found)}")
                capture_dir.mkdir(parents=True, exist_ok=True)
                found[0].replace(capture_dir / "java_log.json")
                dat = found[0].with_suffix(".dat")
                if dat.exists():
                    dat.unlink()
            # A fresh-state opponent gets one agent per game; sum them all.
            if threat_sink is not None and search_threat:
                totals = agent.threat_totals()
                threat_sink["threat_fired"] = threat_sink.get("threat_fired", 0) + totals["threat_fired"]
                threat_sink["threat_none"] = threat_sink.get("threat_none", 0) + totals["threat_none"]
                threat_sink["threat_actions"] = _merge_threat_actions(
                    threat_sink.get("threat_actions", ""), totals["threat_actions"])
            if len(agent.results) < count:
                break
        fcntl.flock(lock_file, fcntl.LOCK_UN)
    if agent is not None and agent._search_spec is not None:
        print(f"BRIDGE SEARCH seat0 work {agent._search_work} lead {agent._lead_stats}")
    if agent is not None and agent._obs_spec == 8:
        print(f"BRIDGE READ seat0 games {agent._read_games} read_gaps {agent._read_gaps}")
    if agent is not None and agent._dfb_table is not None:
        print(f"BRIDGE DFB seat0 {agent._dfb_stats}")
    if agent is not None and agent._dl_ms:
        print(f"BRIDGE DEADLINE seat0 ms {agent._dl_ms} {agent._deadline_stats}")
    if agent is not None and (agent._search_guard or agent._search_crn):
        print(f"BRIDGE GUARD seat0 guard {agent._search_guard} crn {agent._search_crn} {agent._guard_stats}")
    if opponent_agent is not None and opponent_agent._search_spec is not None:
        print(f"BRIDGE SEARCH seat1 work {opponent_agent._search_work} lead {opponent_agent._lead_stats}")
    if opponent_agent is not None and (opponent_agent._search_guard or opponent_agent._search_crn):
        print(f"BRIDGE GUARD seat1 guard {opponent_agent._search_guard} crn {opponent_agent._search_crn} "
              f"{opponent_agent._guard_stats}")
    return existing + collected, latency


def wilson_interval(p_hat: float, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 1.0
    denom = 1.0 + z * z / n
    centre = p_hat + z * z / (2 * n)
    spread = z * math.sqrt(p_hat * (1 - p_hat) / n + z * z / (4 * n * n))
    low, high = (centre - spread) / denom, (centre + spread) / denom
    return max(0.0, low), min(1.0, high)


def mean_interval(values: list[float], z: float = 1.96) -> tuple[float, float, float]:
    n = len(values)
    mean = sum(values) / n if n else 0.0
    if n < 2:
        return mean, mean, mean
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    stderr = math.sqrt(variance / n)
    return mean, mean - z * stderr, mean + z * stderr


def stat_block(mean: float, low: float, high: float, n: int, key: str = "mean") -> dict:
    return {key: mean, "low": low, "high": high, "n": n}


def git_head() -> str:
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.strip()
    return head + ("-dirty" if status.strip() else "")


def obs_spec_version() -> int:
    text = (ROOT / "engine/OBS_SPEC.md").read_text(encoding="utf-8")
    match = re.search(r"^version:\s*(\d+)", text, re.MULTILINE)
    if not match:
        raise RuntimeError("OBS_SPEC.md has no version: line")
    return int(match.group(1))


def abi_version() -> int:
    text = (ROOT / "engine/fice.h").read_text(encoding="utf-8")
    match = re.search(r"#define FICE_ABI_VERSION (\d+)", text)
    if not match:
        raise RuntimeError("engine/fice.h has no FICE_ABI_VERSION")
    return int(match.group(1))


def bots_md_version() -> int:
    text = (ROOT / "engine/BOTS.md").read_text(encoding="utf-8")
    match = re.search(r"^version:\s*(\d+)", text, re.MULTILINE)
    if not match:
        raise RuntimeError("BOTS.md has no version: line")
    return int(match.group(1))


def percentile_ns(samples: list[int], p: float) -> float:
    """Linear percentile. p is in [0, 1]."""
    ordered = sorted(samples)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * p
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return float(ordered[lo])
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def latency_block(samples: list[int]) -> dict:
    """processing() times. 16.67 ms is one 60 Hz frame."""
    over = sum(1 for sample in samples if sample > 16.67e6)
    if not samples:
        return {"p50_ms": None, "p99_ms": None, "max_ms": None, "over_16_67_ms": 0, "n": 0}
    return {
        "p50_ms": percentile_ns(samples, 0.50) / 1e6,
        "p99_ms": percentile_ns(samples, 0.99) / 1e6,
        "max_ms": max(samples) / 1e6,
        "over_16_67_ms": over,
        "n": len(samples),
    }


AI_DIR = ROOT / "third_party/FightingICE7.1/data/ai"
# Task 9.4d. These two save a model under data/aiData/<name>/ at round end
# and load it the next time they start. The default is a fresh opponent.
LEARNED_STATE = ("ERHEA_PI", "RHEA_PI")
AI_DATA = ROOT / "third_party/FightingICE7.1/data/aiData"


def clear_learned_state(name: str) -> None:
    path = AI_DATA / name
    if path.is_dir():
        shutil.rmtree(path)


def require_opponent_jar(name: str) -> Path:
    """The jar loads data/ai/<name>.jar by that class name. Refuse before Java starts."""
    path = AI_DIR / f"{name}.jar"
    if not path.is_file():
        raise SystemExit(f"no data/ai/{name}.jar for opponent {name}")
    return path


def sha256_file(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _sidecar_path(weights_path: str) -> Path:
    path = Path(weights_path)
    if path.name.endswith(".bin"):
        return path.with_suffix(".json")
    return Path(str(path) + ".json")


def _read_validated_sidecar(path: Path) -> dict:
    """The fields fice_policy_load requires. This does not load weights."""
    if not path.is_file():
        raise FileNotFoundError(f"missing sidecar {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"sidecar {path} is not JSON") from exc
    if not isinstance(data, dict):
        raise ValueError(f"sidecar {path} is not an object")
    missing = [key for key in _SIDECAR_FIELDS if key not in data]
    if missing:
        raise ValueError(f"sidecar {path} is missing {', '.join(missing)}")
    for key in ("obs_size", "hidden_size", "num_layers", "obs_spec", "abi"):
        if not _is_int(data[key]):
            raise ValueError(f"sidecar {path} {key} must be an integer")
    act_sizes = data["act_sizes"]
    if (not isinstance(act_sizes, list) or len(act_sizes) != 1 or not _is_int(act_sizes[0])):
        raise ValueError(f"sidecar {path} act_sizes must be a single-element integer array")
    if data["sampling"] not in ("argmax", "sample"):
        raise ValueError(f"sidecar {path} sampling must be argmax or sample")
    if "action_repeat" in data and not _is_int(data["action_repeat"]):
        raise ValueError(f"sidecar {path} action_repeat must be an integer")
    # 18.1c. Absent is repeat and false, as in fice_policy_load.
    if "cadence_mode" in data and data["cadence_mode"] not in ("repeat", "cc"):
        raise ValueError(f"sidecar {path} cadence_mode must be repeat or cc")
    if "use_live_control" in data and not isinstance(data["use_live_control"], bool):
        raise ValueError(f"sidecar {path} use_live_control must be true or false")
    return data


def _resolve_latest(root: Path) -> str:
    """Same rule as bridge.policy.resolve_checkpoint, against `root`."""
    run_dirs = [path for path in root.iterdir() if path.is_dir()] if root.is_dir() else []
    if not run_dirs:
        raise FileNotFoundError(f"--weights latest: no run directories under {root}")
    latest_run = max(run_dirs, key=lambda path: path.stat().st_mtime)
    checkpoints = sorted(latest_run.glob("*.bin"))
    if not checkpoints:
        raise FileNotFoundError(f"--weights latest: no .bin checkpoints under {latest_run}")
    return str(checkpoints[-1])


def checkpoint_provenance(weights: str, *, latest_root: Path | None = None) -> dict:
    """Hash the resolved checkpoint. `latest` is resolved before any read."""
    if weights == "latest":
        resolved = _resolve_latest(latest_root) if latest_root is not None else resolve_checkpoint(weights)
    else:
        resolved = weights
    weight_path = Path(resolved)
    if not weight_path.is_file():
        raise FileNotFoundError(f"missing checkpoint {weight_path}")
    side_path = _sidecar_path(resolved)
    sidecar = _read_validated_sidecar(side_path)
    return {
        "weights_argument": weights,
        "weights": str(weight_path),
        "weights_sha256": sha256_file(weight_path),
        "sidecar": str(side_path),
        "sidecar_sha256": sha256_file(side_path),
        "obs_spec": sidecar["obs_spec"],
        "decoding": sidecar["sampling"],
        "action_repeat": sidecar["action_repeat"] if "action_repeat" in sidecar else UNAVAILABLE,
        "abi": sidecar["abi"],
        "cadence_mode": sidecar.get("cadence_mode", "repeat"),
        "use_live_control": bool(sidecar.get("use_live_control", False)),
    }


def _rate_block(count: int, n: int) -> dict:
    proportion = count / n if n else 0.0
    low, high = wilson_interval(proportion, n)
    return stat_block(proportion, low, high, n, "value")


def _match_result_blocks(games: list[dict], rounds: int) -> dict:
    if not any(claims_round_evidence(game) for game in games):
        return {}
    if not all(has_round_evidence(game) for game in games):
        raise ValueError(
            "mixed or incomplete round evidence; match metrics are not guessed"
        )
    counts = aggregate_match_counts(games, expected_rounds=rounds)
    n = counts["n"]
    mean_score, score_low, score_high = mean_interval(counts["match_scores"])
    final_mean, final_low, final_high = mean_interval(counts["final_round_scores"])
    return {
        "match_win_rate": _rate_block(counts["match_wins"], n),
        "match_loss_rate": _rate_block(counts["match_losses"], n),
        "match_draw_rate": _rate_block(counts["match_draws"], n),
        "hp_ahead_rate": _rate_block(counts["hp_ahead"], n),
        "match_mean_score": stat_block(mean_score, score_low, score_high, n),
        "final_round_mean_score": stat_block(final_mean, final_low, final_high, n),
    }


def _policy_block(weights: str | None, seed: int, *, latest_root: Path | None) -> dict:
    if not weights:
        return {
            "kind": "random", "weights": None, "seeds": [seed], "commit": git_head(),
            "obs_spec": None, "abi": None, "decoding": UNAVAILABLE,
            "action_repeat": UNAVAILABLE, "sidecar": UNAVAILABLE,
            "weights_sha256": UNAVAILABLE, "sidecar_sha256": UNAVAILABLE,
        }
    loaded = checkpoint_provenance(weights, latest_root=latest_root)
    return {
        "kind": "checkpoint",
        "weights": loaded["weights"],
        "weights_argument": loaded["weights_argument"],
        "weights_sha256": loaded["weights_sha256"],
        "sidecar": loaded["sidecar"],
        "sidecar_sha256": loaded["sidecar_sha256"],
        "seeds": [seed],
        "commit": git_head(),
        # The sidecar's spec, never engine/OBS_SPEC.md.
        "obs_spec": loaded["obs_spec"],
        "abi": loaded["abi"],
        "decoding": loaded["decoding"],
        "action_repeat": loaded["action_repeat"],
        # 18.1c. Only a non-default cadence is written, so every legacy report keeps its exact policy block.
        **({"cadence_mode": loaded["cadence_mode"]} if loaded["cadence_mode"] != "repeat" else {}),
        **({"use_live_control": True} if loaded["use_live_control"] else {}),
    }


def build_report(opponent: str, seed: int, c1: str, c2: str, rounds: int, round_frames: int,
                  games: list[dict], weights: str | None = None, latency: list[int] | None = None,
                  search: str | None = None, honest: int | None = None, search_threads: int | None = None,
                  opponent_weights: str | None = None, opponent_search: str | None = None,
                  search_lead: int = 0, jar_sha256: str | None = None,
                  opponent_state: str | None = None, *,
                  input_sync: bool | None = None, seat: int | None = None,
                  action_repeat: int = 4, latest_root: Path | None = None,
                  search_opponent_model: str | None = None,
                  opponent_search_opponent_model: str | None = None,
                  search_opponent_models: list[tuple[str, float]] | None = None,
                  opponent_search_opponent_models: list[tuple[str, float]] | None = None,
                  search_threat: int | None = None,
                  threat_fired: int | None = None,
                  threat_none: int | None = None,
                  threat_actions: str | None = None,
                  opponent_search_threat: int | None = None,
                  search_opponent_posterior: int | None = None,
                  opponent_search_opponent_posterior: int | None = None) -> dict:
    n = len(games)
    # Legacy win_rate is the mean of final-round perf, still with the old
    # Wilson call. scoring_contract names that key. It is not a match win rate.
    win_mean = sum(g["perf"] for g in games) / n if n else 0.0
    win_low, win_high = wilson_interval(win_mean, n)
    results = {"win_rate": stat_block(win_mean, win_low, win_high, n, "value")}
    # PHASE7.md Task 2: hp_differential is the per-episode sum (every round);
    # hp_differential_final keeps the old final-round-only number, same
    # rename as tools/eval.py's ladder reports.
    for key, out_key in (("hp_diff_sum", "hp_differential"), ("hp_diff", "hp_differential_final"),
                          ("episode_length", "episode_length"),
                          ("mean_distance", "mean_distance"), ("time_cornered", "time_cornered")):
        mean, low, high = mean_interval([float(g[key]) for g in games])
        results[out_key] = stat_block(mean, low, high, n)
    for key in ("entropy_in_range", "attacks_into_block", "fireballs_per_round", "attacks_landed_per_round"):
        results[key] = None  # not computed for the bridge baseline; see eval/README.md
    results.update(_match_result_blocks(games, rounds))
    samples = list(latency or [])
    search_on = bool(search or opponent_search)
    policy = _policy_block(weights, seed, latest_root=latest_root)
    opponent_block = {
        "bot": None, "jar_ai": None if opponent_weights else opponent,
        "jar_sha256": None if opponent_weights else jar_sha256,
        "weights": opponent_weights, "search": opponent_search,
        "bots_md": bots_md_version(), "char": c2,
        # Task 9.4d. "fresh" deletes the learned model before each
        # game. "kept" leaves it. Other opponents have none.
        "state": opponent_state,
    }
    if opponent_weights:
        opponent_loaded = checkpoint_provenance(opponent_weights, latest_root=latest_root)
        opponent_block.update({
            "weights": opponent_loaded["weights"],
            "weights_argument": opponent_loaded["weights_argument"],
            "weights_sha256": opponent_loaded["weights_sha256"],
            "sidecar": opponent_loaded["sidecar"],
            "sidecar_sha256": opponent_loaded["sidecar_sha256"],
            "obs_spec": opponent_loaded["obs_spec"],
            "decoding": opponent_loaded["decoding"],
            "action_repeat": opponent_loaded["action_repeat"],
            "abi": opponent_loaded["abi"],
        })
    return {
        "schema": SCHEMA,
        "harness": "eval_bridge",  # F7 Task 18: which driver produced the report
        "source": "bridge",  # F5 review S7: schema 1 covers two report shapes
        "scoring_contract": dict(SCORING_CONTRACT),
        "policy": policy,
        "engine": {"abi": abi_version(), "obs_spec": obs_spec_version()},
        "opponent": opponent_block,
        "setup": {"episodes": n, "seeds": [seed], "rounds": rounds, "round_frames": round_frames,
                  "delay": 14, "action_repeat": action_repeat, "char_p1": c1, "char_p2": c2,
                  "search": search, "honest": honest, "search_threads": search_threads,
                  "search_opponent_model": search_opponent_model,
                  "opponent_search_opponent_model": opponent_search_opponent_model,
                  **({"search_opponent_models": search_opponent_models_records(
                      search_opponent_models, searcher_weights=weights, latest_root=latest_root)}
                     if search_opponent_models else {}),
                  **({"opponent_search_opponent_models": search_opponent_models_records(
                      opponent_search_opponent_models, searcher_weights=opponent_weights,
                      latest_root=latest_root)}
                     if opponent_search_opponent_models else {}),
                  # Task 8.10e. Only a lead run carries the key, so L = 0 reports are unchanged.
                  **({"search_lead": search_lead} if search_lead else {}),
                  **({"search_threat": search_threat} if search_threat else {}),
                  **({"opponent_search_threat": opponent_search_threat}
                     if opponent_search_threat else {}),
                  **({"search_opponent_posterior": posterior_name(search_opponent_posterior),
                      "search_opponent_posterior_eps": SEARCH_POSTERIOR_EPS}
                     if search_opponent_posterior else {}),
                  **({"opponent_search_opponent_posterior": posterior_name(
                      opponent_search_opponent_posterior),
                      "opponent_search_opponent_posterior_eps": SEARCH_POSTERIOR_EPS}
                     if opponent_search_opponent_posterior else {})},
        "run": {
            "search": search,
            "opponent_search": opponent_search,
            "honest": honest if search_on else UNAVAILABLE,
            "search_threads": search_threads if search_on else UNAVAILABLE,
            "search_lead": search_lead if search_on else UNAVAILABLE,
            **({"search_threat": search_threat} if search_threat else {}),
            **({"threat_fired": threat_fired, "threat_none": threat_none,
                "threat_actions": threat_actions or ""}
               if search_threat and threat_fired is not None else {}),
            "search_opponent_model": search_opponent_model,
            "search_opponent_model_sha256": (
                UNAVAILABLE if not search_opponent_model else
                _checkpoint_identity(search_opponent_model, latest_root)["weights_sha256"]),
            "opponent_search_opponent_model": opponent_search_opponent_model,
            "opponent_search_opponent_model_sha256": (
                UNAVAILABLE if not opponent_search_opponent_model else
                _checkpoint_identity(opponent_search_opponent_model, latest_root)["weights_sha256"]),
            **({"search_opponent_models": search_opponent_models_records(
                search_opponent_models, searcher_weights=weights, latest_root=latest_root)}
               if search_opponent_models else {}),
            **({"opponent_search_opponent_models": search_opponent_models_records(
                opponent_search_opponent_models, searcher_weights=opponent_weights,
                latest_root=latest_root)}
               if opponent_search_opponent_models else {}),
            **({"search_opponent_posterior": posterior_name(search_opponent_posterior),
                "search_opponent_posterior_eps": SEARCH_POSTERIOR_EPS}
               if search_opponent_posterior else {}),
            **({"opponent_search_opponent_posterior": posterior_name(
                opponent_search_opponent_posterior),
                "opponent_search_opponent_posterior_eps": SEARCH_POSTERIOR_EPS}
               if opponent_search_opponent_posterior else {}),
            "input_sync": UNAVAILABLE if input_sync is None else bool(input_sync),
            "seat": UNAVAILABLE if seat is None else seat,
            "seed": seed,
            "rng_policy": _RNG_POLICY,
            "independent_per_game_reseed": False,
            "latency_samples": len(samples),
        },
        "latency": latency_block(samples),
        "results": results,
    }


def write_report(report: dict, label: str) -> Path:
    out_dir = ROOT / "eval/reports"
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"{stamp}-{label}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _search_threads_token(text: str):
    """A positive integer, or auto. Omitted is the argparse default, 1."""
    if text == "auto":
        return "auto"
    if text.isdigit() and int(text) >= 1:
        return int(text)
    raise argparse.ArgumentTypeError("--search-threads is a positive integer or auto")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--opponents", default="MctsAi23i,MctsAiZoning")
    parser.add_argument("--games", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--c1", default="ZEN")
    parser.add_argument("--c2", default="ZEN")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--round-frames", type=int, default=3600)
    parser.add_argument("--port", type=int, default=31421)
    parser.add_argument("--seat", type=int, choices=(1, 2), default=1,
                        help="18.4e: the player seat our agent takes. 1 (default) is p1, 2 is p2; the jar AI or "
                             "--opponent-weights takes the other. --c1 is always our character, --c2 the opponent's.")
    parser.add_argument("--weights", default=None,
                         help='F6 Task 1 point 4: a checkpoint .bin path, or "latest"; '
                              "omit to run RandomPolicy (the default, F5's consistency check)")
    parser.add_argument("--capture-dir", type=Path, default=None,
                         help="One game: write java_log.json plus both seats' diag records. "
                              "Refuses --games other than 1.")
    parser.add_argument("--checkpoint-dir", type=Path, default=None,
                         help="Write per-opponent JSONL here (<opponent>.jsonl) with a sibling "
                              "manifest. A finished file with the same settings is reported "
                              "without new games. Appending to a nonempty file is refused "
                              "because the RNG position is not recovered.")
    parser.add_argument("--search", default=None,
                         help="Task 8.10b: K,N,H for fice_search behind this agent. Requires --weights.")
    parser.add_argument("--honest", type=int, default=1,
                         help="Task 8.10b: particle count P. Must be >= 1 and <= N.")
    parser.add_argument("--search-threads", default=1, type=_search_threads_token,
                        help="Omit to keep 1. auto is 2 when this process has a spare "
                             "core. An explicit count is not lowered.")
    parser.add_argument("--search-lead", type=int, default=0,
                        help="Task 8.10e: start the search this many frames before the decision.")
    parser.add_argument("--search-extend", default=None,
                        help="14.4c: STEP,CAP continuation after the horizon. Off when omitted.")
    parser.add_argument("--search-deadline-ms", type=float, default=0.0,
                        help="16.8: anytime deadline per search in ms, from the frame that starts it. 0 is off.")
    parser.add_argument("--search-dfb-table", default=None,
                        help="16.9: --search-dfb with this file of 96 probabilities (tools/dfb_context.py).")
    parser.add_argument("--opponent-search-dfb-table", default=None,
                        help="16.9: --search-dfb-table for the --opponent-search seat.")
    parser.add_argument("--opponent-search-deadline-ms", type=float, default=0.0,
                        help="16.8: --search-deadline-ms for the --opponent-search seat.")
    parser.add_argument("--timing-log", default=None,
                        help="16.8: gzipped JSONL, one line per searched decision, with the time buckets.")
    parser.add_argument("--search-guard", type=int, choices=(0, 1), default=0,
                        help="16.5: add the guard hold as one more search candidate. Off by default.")
    parser.add_argument("--read-scope", choices=("match", "round"), default="match",
                        help="17.4b1: the v8 opponent-reading block starts again with each round (round) or runs on (match, default).")
    parser.add_argument("--search-crn", type=int, choices=(0, 1), default=0,
                        help="16.5: every candidate's rollout n shares one seed. Off by default.")
    parser.add_argument("--opponent-search-guard", type=int, choices=(0, 1), default=0,
                        help="16.5: --search-guard for the --opponent-search seat.")
    parser.add_argument("--opponent-search-crn", type=int, choices=(0, 1), default=0,
                        help="16.5: --search-crn for the --opponent-search seat.")
    parser.add_argument("--opponent-search-extend", default=None,
                        help="14.4c: --search-extend for the --opponent-search seat.")
    parser.add_argument("--guard-wrapper", choices=("G0", "G1", "G2"), default=None,
                        help="16.0b: hold a guard key on every frame of a decision in range. Off by default.")
    parser.add_argument("--guard-range-margin", type=int, default=0,
                        help="16.0b: margin M added to the contact range (145).")
    parser.add_argument("--decision-log", default=None,
                        help="16.7: one JSONL line per searched decision of our seat (game, round, tick, action, "
                             "guard macros legal, guard candidate offered and chosen). Changes nothing played.")
    parser.add_argument("--guard-log", default=None,
                        help="16.0b: mismatch log JSONL. Required with --guard-wrapper.")
    parser.add_argument("--search-threat", type=int, default=None,
                         help="Task 11.6: how many honest particles assume the opponent's "
                              "biggest affordable move in the hidden frames. Requires --search "
                              "and --honest with Q <= P - 1.")
    parser.add_argument("--opponent-search-threat", type=int, default=None,
                         help="--search-threat for the --opponent-search seat (11.7 guard).")
    parser.add_argument("--opponent-weights", default=None,
                         help="Task 8.10b: a second checkpoint plays seat 2 instead of a jar AI.")
    parser.add_argument("--opponent-search", default=None,
                         help="Task 8.10b: K,N,H for the opponent checkpoint. Requires --opponent-weights.")
    parser.add_argument("--search-opponent-model", default=None,
                         help="Task 11.2: opponent-model weights for our searching side.")
    parser.add_argument("--opponent-search-opponent-model", default=None,
                         help="Task 11.2: opponent-model weights for the searching opponent.")
    parser.add_argument("--robust-override", action="store_true",
                        help="14.2a: override only when every loaded model prefers it")
    parser.add_argument("--robust-budget", choices=("equal", "full"), default="equal",
                        help="14.2a: equal matches shipped rollout count; full is the extra-budget diagnostic")
    parser.add_argument("--opponent-robust-override", action="store_true",
                        help="14.2a: --robust-override for the --opponent-search seat")
    parser.add_argument("--opponent-robust-budget", choices=("equal", "full"), default="equal",
                        help="14.2a: --robust-budget for the --opponent-search seat")
    parser.add_argument("--per-game-seed", action="store_true",
                        help="14P.0d: seed game i from the cell seed, i and the seat. "
                             "Legacy mode is one continuing stream.")
    parser.add_argument("--game-index", type=int, default=0,
                        help="14P.0d: first game index under --per-game-seed")
    parser.add_argument("--search-opponent-models", default=None,
                         help="Task 12.10b: population opponent model, `self:2,a.bin:1`. "
                              "Exclusive with --search-opponent-model.")
    parser.add_argument("--opponent-search-opponent-models", default=None,
                         help="Task 12.10b: --search-opponent-models for a searching opponent.")
    parser.add_argument("--search-opponent-posterior", default=None,
                         choices=("off", "log", "use"),
                         help="Task 12.10d: re-weight opponent models from observed play. "
                              "Requires --search-opponent-models with at least two members.")
    parser.add_argument("--opponent-search-opponent-posterior", default=None,
                         choices=("off", "log", "use"),
                         help="Task 12.10d: --search-opponent-posterior for a searching opponent.")
    parser.add_argument("--no-input-sync", action="store_true",
                         help="Task 8.10b2: real time. The jar does not wait for the AI.")
    parser.add_argument("--keep-opponent-state", action="store_true",
                         help="Task 9.4d: leave data/aiData/ERHEA_PI and RHEA_PI in place "
                              "so the opponent keeps the model it trained. The default "
                              "deletes that directory before each game.")
    args = parser.parse_args(argv)
    if args.search and not args.weights:
        parser.error("--search requires --weights")
    if args.opponent_search and not args.opponent_weights:
        parser.error("--opponent-search requires --opponent-weights")
    try:
        if args.search_extend and not args.search:
            parser.error("--search-extend requires --search")
        if args.opponent_search_dfb_table and not args.opponent_search:
            parser.error("--opponent-search-dfb-table requires --opponent-search")
        if args.opponent_search_deadline_ms and not args.opponent_search:
            parser.error("--opponent-search-deadline-ms requires --opponent-search")
        if args.search_dfb_table and not args.search:
            parser.error("--search-dfb-table requires --search")
        if (args.search_deadline_ms or args.timing_log) and not args.search:
            parser.error("--search-deadline-ms and --timing-log require --search")
        if (args.search_guard or args.search_crn) and not args.search:
            parser.error("--search-guard and --search-crn require --search")
        if (args.opponent_search_guard or args.opponent_search_crn) and not args.opponent_search:
            parser.error("--opponent-search-guard and --opponent-search-crn require --opponent-search")
        if args.opponent_search_extend and not args.opponent_search:
            parser.error("--opponent-search-extend requires --opponent-search")
        parse_search_extend(args.search_extend)
        parse_search_extend(args.opponent_search_extend)
        if args.guard_wrapper and not args.guard_log:
            parser.error("--guard-wrapper requires --guard-log")
        if not args.guard_wrapper and (args.guard_log or args.guard_range_margin):
            parser.error("--guard-log and --guard-range-margin require --guard-wrapper")
        if args.guard_wrapper in (None, "G0") and args.guard_range_margin:
            parser.error("--guard-range-margin requires G1 or G2")
        if not 0 <= args.guard_range_margin <= 400:
            parser.error("--guard-range-margin must be 0..400")
    except ValueError as exc:
        parser.error(str(exc))
    for opponent_side, search_arg, models_arg, enabled in (
            (False, args.search, args.search_opponent_models, args.robust_override),
            (True, args.opponent_search, args.opponent_search_opponent_models,
             args.opponent_robust_override),
    ):
        robust_error = robust_override_error(
            search_arg, models_arg, enabled, opponent=opponent_side)
        if robust_error:
            parser.error(robust_error)
    if args.search_opponent_model and not args.search:
        parser.error("--search-opponent-model requires --search")
    if args.opponent_search_opponent_model and not args.opponent_search:
        parser.error("--opponent-search-opponent-model requires --opponent-search")
    models_error = search_opponent_models_error(
        args.search, args.search_opponent_models, args.search_opponent_model)
    if models_error:
        parser.error(models_error)
    models_error = search_opponent_models_error(
        args.opponent_search, args.opponent_search_opponent_models,
        args.opponent_search_opponent_model)
    if models_error:
        parser.error(models_error.replace("--search", "--opponent-search"))
    threat_error = search_threat_error(args.search, args.honest, args.search_threat)
    if threat_error:
        parser.error(threat_error)
    threat_error = search_threat_error(args.opponent_search, args.honest, args.opponent_search_threat)
    if threat_error:
        parser.error(threat_error.replace("--search", "--opponent-search"))
    post_error = search_opponent_posterior_error(
        args.search, args.search_opponent_models, args.search_opponent_posterior)
    if post_error:
        parser.error(post_error)
    post_error = search_opponent_posterior_error(
        args.opponent_search, args.opponent_search_opponent_models,
        args.opponent_search_opponent_posterior)
    if post_error:
        parser.error(post_error.replace("--search", "--opponent-search"))

    if args.game_index and not args.per_game_seed:
        parser.error("--game-index requires --per-game-seed")
    if args.game_index < 0:
        parser.error("--game-index must be >= 0")
    if args.games < 200:
        print(f"warning: {args.games} games is below the 200 D4 asks for; "
              "intervals will be wide.", file=sys.stderr)

    label = "checkpoint" if args.weights else "random"
    if args.search:
        label = f"{label}-search"
    opponents = ["checkpoint"] if args.opponent_weights else [name for name in args.opponents.split(",") if name]
    jar_sha = {}
    if not args.opponent_weights:
        for opponent in opponents:
            jar_sha[opponent] = sha256_file(require_opponent_jar(opponent))
    # Resolve "latest" once, so the games, the resume manifest and the
    # report all name the same checkpoint even if a new run lands meanwhile.
    if args.weights:
        args.weights = resolve_checkpoint(args.weights)
    if args.opponent_weights:
        args.opponent_weights = resolve_checkpoint(args.opponent_weights)
    if args.search_opponent_model:
        args.search_opponent_model = resolve_checkpoint(args.search_opponent_model)
    if args.opponent_search_opponent_model:
        args.opponent_search_opponent_model = resolve_checkpoint(args.opponent_search_opponent_model)

    def _resolve_members(spec):
        parsed = parse_search_opponent_models(spec)
        if parsed is None:
            return None
        resolved = []
        for path, weight in parsed:
            if path == "self":
                resolved.append(("self", weight))
            else:
                found = resolve_checkpoint(path)
                checkpoint_provenance(found)
                resolved.append((found, weight))
        return resolved

    if args.search_threads == "auto" and not (args.search or args.opponent_search):
        parser.error("--search-threads auto requires --search or --opponent-search")
    if (args.search or args.opponent_search) and args.search_threads != 1:
        # 14P.1b rework 1. Omitted stays 1. auto resolves against this
        # process's affinity and quota; the report records that count.
        tools_dir = str(Path(__file__).resolve().parent)
        if tools_dir not in sys.path:
            sys.path.insert(0, tools_dir)
        import sweep
        args.search_threads = sweep.cli_search_threads(
            args.search_threads, sweep.effective_cpu_count())
    search_models = _resolve_members(args.search_opponent_models)
    opponent_search_models = _resolve_members(args.opponent_search_opponent_models)
    search_posterior = parse_search_opponent_posterior(args.search_opponent_posterior)
    opponent_search_posterior = parse_search_opponent_posterior(
        args.opponent_search_opponent_posterior)
    for opponent in opponents:
        checkpoint_path = (args.checkpoint_dir / f"{opponent}.jsonl") if args.checkpoint_dir else None
        if checkpoint_path is not None:
            args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        action_repeat = 4
        if opponent in LEARNED_STATE and not args.opponent_weights:
            opponent_state = "kept" if args.keep_opponent_state else "fresh"
        else:
            opponent_state = None
        threat_sink: dict = {}
        games, latency = run_baseline(
            opponent, args.games, args.seed, args.c1, args.c2, args.rounds, args.round_frames,
            args.port, args.weights, checkpoint_path, search=args.search, honest=args.honest,
            search_threads=args.search_threads, search_lead=args.search_lead,
            opponent_weights=args.opponent_weights,
            opponent_search=args.opponent_search, input_sync=not args.no_input_sync,
            keep_opponent_state=args.keep_opponent_state, action_repeat=action_repeat,
            jar_sha256=None if args.opponent_weights else jar_sha[opponent],
            opponent_state=opponent_state, seat=args.seat - 1, delay=14,
            search_opponent_model=args.search_opponent_model,
            opponent_search_opponent_model=args.opponent_search_opponent_model,
            search_opponent_models=search_models,
            opponent_search_opponent_models=opponent_search_models,
            search_threat=args.search_threat,
            robust_override=args.robust_override, robust_budget=args.robust_budget,
            opponent_robust_override=args.opponent_robust_override,
            opponent_robust_budget=args.opponent_robust_budget,
            per_game_seed=args.per_game_seed, game_index_base=args.game_index,
            search_extend=parse_search_extend(args.search_extend),
            opponent_search_extend=parse_search_extend(args.opponent_search_extend),
            guard_wrapper=args.guard_wrapper, guard_margin=args.guard_range_margin,
            guard_log=args.guard_log, decision_log=args.decision_log,
            search_guard=args.search_guard, search_crn=args.search_crn, read_scope=args.read_scope,
            search_deadline_ms=args.search_deadline_ms, timing_log=args.timing_log,
            search_dfb_table=args.search_dfb_table, opponent_search_deadline_ms=args.opponent_search_deadline_ms,
            opponent_search_dfb_table=args.opponent_search_dfb_table,
            opponent_search_guard=args.opponent_search_guard, opponent_search_crn=args.opponent_search_crn,
            threat_sink=threat_sink if args.search_threat else None,
            opponent_search_threat=args.opponent_search_threat,
            search_opponent_posterior=search_posterior,
            opponent_search_opponent_posterior=opponent_search_posterior,
            capture_dir=args.capture_dir)
        if len(games) < args.games:
            print(f"played {len(games)} of {args.games} games", file=sys.stderr)
            return 1
        if args.capture_dir is not None and not (args.capture_dir / "java_log.json").is_file():
            print("capture wrote no Java log", file=sys.stderr)
            return 1
        if args.capture_dir is not None:
            print("exit 0 game 0")
        report = build_report(
            opponent, args.seed, args.c1, args.c2, args.rounds, args.round_frames, games,
            args.weights, latency, args.search, args.honest if args.search or args.opponent_search else None,
            args.search_threads if args.search or args.opponent_search else None,
            args.opponent_weights, args.opponent_search, args.search_lead,
            None if args.opponent_weights else jar_sha[opponent],
            opponent_state, input_sync=not args.no_input_sync, seat=args.seat - 1,
            action_repeat=action_repeat,
            search_opponent_model=args.search_opponent_model,
            opponent_search_opponent_model=args.opponent_search_opponent_model,
            search_opponent_models=search_models,
            opponent_search_opponent_models=opponent_search_models,
            search_threat=args.search_threat,
            threat_fired=threat_sink.get("threat_fired"),
            threat_none=threat_sink.get("threat_none"),
            threat_actions=threat_sink.get("threat_actions"),
            opponent_search_threat=args.opponent_search_threat,
            search_opponent_posterior=search_posterior,
            opponent_search_opponent_posterior=opponent_search_posterior)
        versus = "checkpoint" if args.opponent_weights else opponent
        path = write_report(report, f"bridge-{label}-vs-{versus}")
        hp_lost = sum(float(g.get("hp_lost", 0.0)) for g in games)
        print(f"EVAL BRIDGE {versus}: {len(games)} games hp_lost={hp_lost:g} -> {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
