#!/usr/bin/env python3
"""TAL-01 teacher probe. Replay a frozen capture, or dry-run the corpus.

Replay rebuilds recurrent state by running the checkpoint under test forward
from the last round reset. It uses fice_policy_observe and fice_policy_store_probs.
It does not sample, and it does not store or copy recurrent bytes.

dry-run prints the 120 simulator games and 12 bridge games and does not launch them.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import json
import resource
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.bridge_record import sha256_file, validate_manifest
from tools.panel import probe_forbidden

CHARS_DIR = ROOT / "third_party/FightingICE7.1/data/characters"
CORPUS_VERSION = "tal-probe-v1"
FIXTURE = ROOT / "eval/research/tal-probe-v1/fixture-10.1e"
PROBE_ROOT = ROOT / "eval/research/tal-probe-v1"
CORPUS_ROOTS = {
    "tal-probe-v1": PROBE_ROOT,
    "tal-probe-v2": ROOT / "eval/research/tal-probe-v2",
}
NATURAL_LIMIT = 32
DISCOVERY_SEEDS = (41, 42, 43)
VALIDATION_SEEDS = (44, 45)
SEEDS = DISCOVERY_SEEDS + VALIDATION_SEEDS
S30C_RUN = "s30c-warm100m-d8-s75"
S30C_FINAL_STEP = 99614720
BEHAVIORS = (
    {"id": "ship", "run": "s23-gen2-d8-s77", "step": 299892736},
    {"id": "distilled", "run": "s30b-warm-distil-h32e8o-100m-d8-s75", "step": 99614720},
    {"id": "plain", "run": S30C_RUN, "step": S30C_FINAL_STEP},
)
OPPONENTS = (
    {"id": "bot8", "kind": "bot", "level": 8},
    {"id": "bot9", "kind": "bot", "level": 9},
    {"id": "s3-obsv3-d8-s75", "kind": "checkpoint", "run": "s3-obsv3-d8-s75", "step": 99614720},
    {"id": "s6-exp-s75-s91", "kind": "checkpoint", "run": "s6-exp-s75-s91", "step": 99614720},
)
BRIDGE_OPPONENT_ID = "s3-obsv3-d8-s75"
_KEY_BITS = (("key_a", 1), ("key_b", 2), ("key_c", 4), ("key_up", 8),
             ("key_down", 16), ("key_left", 32), ("key_right", 64))


def parse_sha256sums(text: str) -> dict[str, str]:
    found = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[0]) == 64 and all(ch in "0123456789abcdef" for ch in parts[0]):
            found[Path(parts[-1]).name] = parts[0]
    return found


def live_steps(sums: dict[str, str]) -> list[int]:
    steps = []
    for name in sums:
        stem = Path(name).stem
        if name.endswith(".bin") and not name.endswith(".ema.bin") and stem.isdigit():
            steps.append(int(stem))
    return sorted(steps)


def check_forbidden(name: str, forbidden: frozenset[str] | None = None) -> None:
    banned = probe_forbidden() if forbidden is None else forbidden
    if name in banned:
        raise ValueError(f"forbidden opponent {name}")


def select_natural(game_id: str, frames: list[int], limit: int = NATURAL_LIMIT) -> list[int]:
    """Up to `limit` decision frames. The rank is sha256(game_id:frame)."""
    ranked = sorted(int(frame) for frame in frames)
    ranked.sort(key=lambda frame: hashlib.sha256(f"{game_id}:{frame}".encode()).hexdigest())
    return sorted(ranked[:limit])


def rows_for_game(game_id: str, seed: int, decision_frames: list[int],
                  event_frames: list[int] | None = None) -> dict:
    if seed in DISCOVERY_SEEDS:
        split = "discovery"
    elif seed in VALIDATION_SEEDS:
        split = "validation"
    else:
        raise ValueError(f"seed {seed} is outside corpus {CORPUS_VERSION}")
    natural = [{"game_id": game_id, "frame": frame, "tag": "natural", "split": split}
               for frame in select_natural(game_id, decision_frames)]
    event = [{"game_id": game_id, "frame": int(frame), "tag": "event", "split": split}
             for frame in (event_frames or [])]
    return {"natural": natural, "event": event}


def require_unique(games: list[dict]) -> None:
    ids = [game["game_id"] for game in games]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate game id")


def assert_no_split_leak(games: list[dict]) -> None:
    require_unique(games)
    discovery = {game["game_id"] for game in games if game["split"] == "discovery"}
    validation = {game["game_id"] for game in games if game["split"] == "validation"}
    if discovery & validation:
        raise ValueError("split leak: a game is in discovery and validation")
    for game in games:
        expect = "discovery" if game["seed"] in DISCOVERY_SEEDS else "validation"
        if game["split"] != expect:
            raise ValueError(f"split leak on {game['game_id']}")


def iter_games() -> list[dict]:
    games = []
    opponents = {item["id"]: item for item in OPPONENTS}
    for behavior in BEHAVIORS:
        for opponent in OPPONENTS:
            for seat in (0, 1):
                for seed in SEEDS:
                    games.append(_game("sim", behavior, opponent, seat, seed))
    bridge_opponent = opponents[BRIDGE_OPPONENT_ID]
    for behavior in BEHAVIORS:
        if behavior["id"] not in ("ship", "distilled"):
            continue
        for seat in (0, 1):
            for seed in DISCOVERY_SEEDS:
                games.append(_game("bridge", behavior, bridge_opponent, seat, seed))
    return games


def _game(kind: str, behavior: dict, opponent: dict, seat: int, seed: int) -> dict:
    split = "discovery" if seed in DISCOVERY_SEEDS else "validation"
    return {
        "kind": kind,
        "game_id": f"{kind}-{behavior['id']}-{opponent['id']}-seat{seat}-seed{seed}",
        "split": split,
        "seed": seed,
        "seat": seat,
        "behavior_id": behavior["id"],
        "run": behavior["run"],
        "step": behavior["step"],
        "opponent_id": opponent["id"],
        "opponent": opponent,
    }


def _staged(root: Path, run: str, step: int) -> Path:
    return root / run / f"{step:016d}.bin"


def _verify_file(path: Path, sums: dict[str, str]) -> str:
    if not path.is_file():
        raise ValueError(f"missing checkpoint {path}")
    if path.name not in sums:
        raise ValueError(f"missing checksum for {path.name}")
    got = sha256_file(path)
    if got != sums[path.name]:
        raise ValueError(f"sha256 mismatch for {path}: {got} != {sums[path.name]}")
    return got


def _command(game: dict, checkpoints: Path) -> str:
    weights = _staged(checkpoints, game["run"], game["step"])
    out = f"eval/research/tal-probe-v1/captures/{game['game_id']}"
    argv = [
        sys.executable, "tools/bridge_record.py",
        "--out", out, "--seat", str(game["seat"]), "--seeds", str(game["seed"]),
        "--weights", str(weights), "--rounds", "3", "--round-frames", "3600",
        "--delay", "14", "--action-repeat", "4", "--behavior-decoding", "sample",
        "--no-search", "--game-id", game["game_id"],
    ]
    if game["kind"] == "sim":
        argv.insert(2, "--capture-sim")
    opponent = game["opponent"]
    if opponent["kind"] == "bot":
        argv += ["--bot", str(opponent["level"])]
    else:
        argv += ["--opponent-weights", str(_staged(checkpoints, opponent["run"], opponent["step"]))]
    return shlex.join(argv)


def dry_run(*, checkpoints: Path, sums_by_run: dict[str, str], commit: str = "DRY-RUN") -> dict:
    """Resolve the corpus and print nothing. The caller prints commands.

    This function does not spawn a process. Checksums come from `sums_by_run`,
    the text of each run's SHA256SUMS. Event rows are empty: the games are unplayed.
    """
    games = iter_games()
    assert_no_split_leak(games)
    if sum(1 for game in games if game["kind"] == "sim") != 120:
        raise RuntimeError("simulator cell count is not 120")
    if sum(1 for game in games if game["kind"] == "bridge") != 12:
        raise RuntimeError("bridge cell count is not 12")
    forbidden = probe_forbidden()
    for game in games:
        check_forbidden(game["opponent_id"], forbidden)
        opponent = game["opponent"]
        if opponent["kind"] == "checkpoint":
            check_forbidden(opponent["run"], forbidden)
    parsed = {run: parse_sha256sums(text) for run, text in sums_by_run.items()}
    plain_steps = live_steps(parsed.get(S30C_RUN, {}))
    if not plain_steps or plain_steps[-1] != S30C_FINAL_STEP:
        seen = plain_steps[-1] if plain_steps else "missing"
        raise ValueError(f"s30c final step is {seen}, expected {S30C_FINAL_STEP}")
    commands = []
    verified = []
    for game in games:
        sums = parsed.get(game["run"])
        if sums is None:
            raise ValueError(f"missing checksums for {game['run']}")
        path = _staged(checkpoints, game["run"], game["step"])
        digest = _verify_file(path, sums)
        side = path.with_suffix(".json")
        if not side.is_file():
            raise ValueError(f"missing checkpoint {side}")
        side_digest = sha256_file(side)
        if side.name in sums and sums[side.name] != side_digest:
            raise ValueError(f"sha256 mismatch for {side}")
        opponent = game["opponent"]
        if opponent["kind"] == "checkpoint":
            opp_sums = parsed.get(opponent["run"])
            if opp_sums is None:
                raise ValueError(f"missing checksums for {opponent['run']}")
            _verify_file(_staged(checkpoints, opponent["run"], opponent["step"]), opp_sums)
        if game["run"] == S30C_RUN and game["step"] != S30C_FINAL_STEP:
            raise ValueError(f"s30c cell step {game['step']} is not the final step")
        game["sha256"] = digest
        game["sidecar_sha256"] = side_digest
        game["command"] = _command(game, checkpoints)
        commands.append(game["command"])
        verified.append({"run": game["run"], "step": game["step"], "sha256": digest})
    free = shutil.disk_usage(checkpoints if checkpoints.exists() else Path(".")).free
    return {
        "corpus_version": CORPUS_VERSION,
        "behavior_decoding": "sample",
        "simulator_cells": 120,
        "bridge_cells": 12,
        "games": games,
        "commands": commands,
        "disk_free_bytes": free,
        "event_rows": [],
        "event_count": None,
        "natural_row_limit": NATURAL_LIMIT,
        "s30c_final_step": S30C_FINAL_STEP,
        "commit": commit,
        "verified": verified,
        "selection": "lowest 32 sha256(game_id:frame) decision frames; event rows stay a separate tag",
    }


def render_dry_run(plan: dict) -> str:
    lines = [
        f"corpus {plan['corpus_version']} behavior_decoding {plan['behavior_decoding']}",
        f"simulator cells {plan['simulator_cells']}",
        f"bridge cells {plan['bridge_cells']}",
        f"s30c final step {plan['s30c_final_step']}",
        f"disk free bytes {plan['disk_free_bytes']}",
        f"natural row limit {plan['natural_row_limit']}",
        "event rows empty (unplayed; not merged into the natural sample)",
        plan["selection"],
        "commands are not launched",
    ]
    lines.extend(plan["commands"])
    return "\n".join(lines) + "\n"


def git_sums(run_id: str) -> str:
    rel = f"eval/runs/{run_id}/SHA256SUMS"
    for ref in (f"origin/run/{run_id}", f"run/{run_id}"):
        proc = subprocess.run(["git", "show", f"{ref}:{rel}"], cwd=ROOT, capture_output=True, text=True)
        if proc.returncode == 0:
            return proc.stdout
    raise ValueError(f"no SHA256SUMS on the run branch for {run_id}")


def _read_json(path: Path):
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(path.read_text(encoding="utf-8"))


def _history_id(round_index: int, tick: int, keys: list[int]) -> str:
    payload = json.dumps(
        {"round_index": round_index, "tick": tick, "keys": keys},
        separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _state_id(policy) -> str:
    return hashlib.sha256(policy.state_bytes()).hexdigest()


def _attack_ns(raw: dict):
    area = raw.get("current_hit_area") or {"left": 0, "right": 0, "top": 0, "bottom": 0}
    return SimpleNamespace(
        empty_flag=bool(raw.get("empty_flag", True)),
        current_hit_area=SimpleNamespace(**{k: int(area.get(k, 0)) for k in ("left", "right", "top", "bottom")}),
        speed_x=int(raw.get("speed_x", 0)), speed_y=int(raw.get("speed_y", 0)),
        active=int(raw.get("active", 0)), current_frame=int(raw.get("current_frame", -1)),
        hit_damage=int(raw.get("hit_damage", 0)), attack_type=int(raw.get("attack_type", 0)),
    )


def _frame_from_delayed(delayed: dict):
    if not delayed or delayed.get("empty", True):
        number = -1 if not delayed else int(delayed.get("frame", -1))
        return SimpleNamespace(empty_flag=True, current_frame_number=number)
    fighters = []
    for name in ("P1", "P2"):
        raw = delayed["characters"][name]
        fighter = SimpleNamespace(
            hp=int(raw["hp"]), energy=int(raw["energy"]), left=int(raw["left"]), right=int(raw["right"]),
            top=int(raw["top"]), bottom=int(raw["bottom"]), speed_x=int(raw["speed_x"]),
            speed_y=int(raw["speed_y"]), remaining_frame=int(raw["remaining_frame"]),
            hit_count=int(raw["hit_count"]), state=int(raw["state"]), action=int(raw["action"]),
            front=bool(raw["front"]), control=bool(raw["control"]), hit_confirm=bool(raw["hit_confirm"]),
            attack_data=_attack_ns(raw["attack_data"]),
            projectile_attack=[_attack_ns(item) for item in raw.get("projectile_attack", [])],
        )
        fighters.append(fighter)
    return SimpleNamespace(empty_flag=False, current_frame_number=int(delayed["frame"]), character_data=fighters)


def _key_byte(fighter: dict) -> int:
    value = 0
    for name, bit in _KEY_BITS:
        if fighter.get(name):
            value |= bit
    return value


def _recorded_action(frame: dict, owner: str, round_index: int, tick: int) -> int:
    decision = frame.get("_decision")
    where = f"round {round_index} tick {tick}"
    if not isinstance(decision, dict) or owner not in decision:
        raise ValueError(f"missing history: {where} has no _decision")
    action = decision[owner]
    if isinstance(action, bool) or not isinstance(action, int):
        raise ValueError(f"missing history: {where} has no _decision")
    return action


def replay(capture: Path, frame_ids: list[str], engine=None, *,
           want_state: bool = False, seat: int | None = None,
           weights: Path | None = None, obs_spec: int | None = None) -> dict:
    """Probabilities, masks, and history identity at the requested round:tick ids.

    The forward walks every frame, including non-decisions. Recurrent state is
    rebuilt from the last round reset of this checkpoint. A missing frame, a
    missing wire, or an obs-spec mismatch is an error. The policy RNG is not read.
    """
    from bridge.policy import CheckpointPolicy

    capture = Path(capture)
    manifest = json.loads((capture / "manifest.json").read_text(encoding="utf-8"))
    validate_manifest(manifest)
    if engine is None:
        from bridge.fice import Engine
        engine = Engine()
    checkpoint_path = Path(weights) if weights is not None else Path(manifest["checkpoint"]["path"])
    policy = CheckpointPolicy(str(checkpoint_path), engine, seed=int(manifest["seed"]))
    want_spec = int(obs_spec) if obs_spec is not None else int(manifest["checkpoint"]["obs_spec"])
    if policy.obs_spec != want_spec:
        raise ValueError(
            f"spec mismatch: loaded obs_spec {policy.obs_spec}, "
            f"expected {want_spec}")
    if policy.obs_spec in (5, 6):
        engine.proj_load(str(CHARS_DIR), manifest["characters"][0], manifest["characters"][1])
    rng_before = int(policy._rng.value)
    wanted = set(frame_ids)
    if manifest["producer"] == "bridge_record":
        rows = _replay_bridge(capture, manifest, policy, engine, wanted, want_state, seat)
    elif manifest["producer"] == "env_eval":
        rows = _replay_sim(capture, manifest, policy, engine, wanted, want_state, seat)
    else:
        raise ValueError(f"unknown producer {manifest['producer']!r}")
    if wanted:
        raise ValueError(f"missing history: frames {sorted(wanted)} are not in the capture")
    rng_after = int(policy._rng.value)
    if rng_after != rng_before:
        raise RuntimeError("probe consumed policy rng")
    return {"frames": rows, "rng_before": rng_before, "rng_after": rng_after,
            "checkpoint": {"path": str(checkpoint_path),
                           "sha256": (sha256_file(checkpoint_path) if weights is not None
                                       else manifest["checkpoint"].get("sha256")),
                           "obs_spec": policy.obs_spec}}


def _emit(wanted: set[str], rows: list[dict], frame_id: str, policy, mask: list[int],
          round_index: int, tick: int, keys: list[int], want_state: bool = False) -> None:
    if frame_id not in wanted:
        return
    wanted.remove(frame_id)
    row = {
        "frame_id": frame_id,
        "round_index": round_index,
        "tick": tick,
        "probabilities": policy.last_probs(),
        "mask": "".join("1" if bit else "0" for bit in mask),
        "history_id": _history_id(round_index, tick, keys),
        "state_id": _state_id(policy),
    }
    if want_state:
        row["state"] = policy.state_bytes()
    rows.append(row)


def _observe(policy, engine, wire: bytes, seat: int, ctrl, pending, super_cost: int,
             spec: int, own_keys: list[int], delay: int) -> list[int]:
    obs = engine.obs(wire, seat, ctrl, pending, super_cost, spec=spec, own_keys=own_keys, delay=delay)
    mask = [int(bit) for bit in engine.mask(wire, seat, super_cost)]
    policy.observe(list(obs), mask)
    policy.store_probs(mask)
    return mask


def replay_state(capture: Path, frame_id: str, *, engine=None, seat: int | None = None,
                 weights: Path | None = None, obs_spec: int | None = None) -> dict:
    """Raw after-row recurrent bytes, checkpoint identity, and state_id."""
    report = replay(capture, [frame_id], engine=engine, want_state=True, seat=seat,
                    weights=weights, obs_spec=obs_spec)
    matches = [row for row in report["frames"] if row.get("frame_id") == frame_id]
    if len(matches) != 1 or "state" not in matches[0]:
        raise ValueError(f"missing history: no state at {frame_id}")
    return {"state": matches[0]["state"], "state_id": matches[0]["state_id"],
            "checkpoint": report["checkpoint"]}

def _replay_bridge(capture: Path, manifest: dict, policy, engine, wanted: set[str],
                   want_state: bool = False, seat_override: int | None = None) -> list[dict]:
    agent_name = manifest["files"].get("agent")
    if not agent_name:
        raise ValueError("missing history: manifest has no agent file")
    agent_path = capture / agent_name
    if not agent_path.is_file():
        raise ValueError(f"missing history: {agent_path}")
    payload = _read_json(agent_path)
    diag = payload.get("diag") or {}
    if "super_cost" not in diag:
        raise ValueError("missing history: diag has no super_cost")
    super_cost = int(diag["super_cost"])
    delay = int(manifest["delay"])
    seat = int(manifest["seat"])
    if seat_override is not None and int(seat_override) != seat:
        raise ValueError("missing history: bridge record has no opponent-own history")
    spec = int(policy.obs_spec)
    calls = payload.get("calls")
    if not isinstance(calls, list) or not calls:
        raise ValueError("missing history: no calls")
    rows = []
    hist_keys: list[int] = []
    hist_macros: list[int] = []
    proj: list[int] = []
    expected_tick = 0
    round_index = 0
    policy.reset()
    for row in calls:
        if row.get("round_end"):
            if int(row.get("round_index", -1)) != round_index:
                raise ValueError("missing history: round_end round_index does not match the prefix")
            policy.reset()
            hist_keys, hist_macros, proj = [], [], []
            expected_tick = 0
            round_index += 1
            continue
        if row.get("wire") is None:
            raise ValueError(f"missing history: call {row.get('call')} has no wire")
        if int(row.get("round_index", -1)) != round_index or int(row.get("tick", -1)) != expected_tick:
            raise ValueError(
                f"missing history: expected round {round_index} tick {expected_tick}, "
                f"found {row.get('round_index')}:{row.get('tick')}")
        wire = base64.b64decode(row["wire"])
        ctrl_row = row["ctrl"]
        ctrl = engine.ctrl(
            int(ctrl_row["action"]), int(ctrl_row["key"]), int(ctrl_row["phase"]),
            int(ctrl_row["action_repeat"]), bool(ctrl_row["valid"]))
        pending = engine.pending(hist_keys, hist_macros)
        mask = _observe(policy, engine, wire, seat, ctrl, pending, super_cost, spec, proj, delay)
        key = int(row["key"])
        keys_so_far = list(hist_keys)
        _emit(wanted, rows, f"{round_index}:{expected_tick}", policy, mask, round_index,
              expected_tick, keys_so_far, want_state)
        hist_keys.append(key)
        if len(hist_keys) > 12:
            del hist_keys[0]
        proj.append(key)
        if len(proj) > 30 + 14:
            del proj[0]
        if expected_tick % int(manifest["action_repeat"]) == 0 and row.get("action") is not None:
            hist_macros.append(int(row["action"]))
            if len(hist_macros) > 3:
                del hist_macros[0]
        expected_tick += 1
    return rows


def _replay_sim(capture: Path, manifest: dict, policy, engine, wanted: set[str],
                want_state: bool = False, seat_override: int | None = None) -> list[dict]:
    trace_name = manifest["files"].get("sim_trace")
    if not trace_name:
        raise ValueError("missing history: manifest has no sim_trace")
    if not str(trace_name).endswith(".gz"):
        raise ValueError("missing history: simulator readers accept only a .gz trace")
    trace_path = capture / trace_name
    if not trace_path.is_file():
        raise ValueError(f"missing history: {trace_path}")
    trace = _read_json(trace_path)
    seat = int(manifest["seat"]) if seat_override is None else int(seat_override)
    delay = int(manifest["delay"])
    if delay != 14:
        raise ValueError(
            "missing history: simulator replay reads the 14-frame delayed view, "
            f"manifest delay is {delay}")
    spec = int(policy.obs_spec)
    repeat = int(manifest["action_repeat"])
    super_cost = engine.super_cost(str(CHARS_DIR), manifest["characters"][seat])
    if super_cost < 0:
        raise ValueError(f"missing history: no super cost for {manifest['characters'][seat]!r}")
    owner = "P1" if seat == 0 else "P2"
    rows = []
    rounds = trace.get("rounds")
    if not isinstance(rounds, list) or not rounds:
        raise ValueError("missing history: sim trace has no rounds")
    for round_index, frames in enumerate(rounds):
        policy.reset()
        hist_keys = []
        hist_macros = []
        proj = []
        ctrl_state = {"valid": False, "action": 0, "key": 0, "phase": 0}
        if not isinstance(frames, list):
            raise ValueError("missing history: a round is not a frame list")
        for tick, frame in enumerate(frames):
            if int(frame.get("current_frame", -1)) != tick:
                raise ValueError(f"missing history: round {round_index} skips frame {tick}")
            delayed = frame.get("_delayed") or {"empty": True, "frame": -1}
            wire = engine.pack(_frame_from_delayed(delayed), int(manifest["round_frames"]))
            ctrl = engine.ctrl(
                ctrl_state["action"], ctrl_state["key"], ctrl_state["phase"], repeat, ctrl_state["valid"])
            pending = engine.pending(hist_keys, hist_macros)
            mask = _observe(
                policy, engine, wire, seat, ctrl, pending, super_cost, spec, proj, delay)
            keys_so_far = list(hist_keys)
            _emit(wanted, rows, f"{round_index}:{tick}", policy, mask, round_index, tick,
                  keys_so_far, want_state)
            # Java applies this call's key on the next logged frame.
            if tick + 1 < len(frames):
                key = _key_byte(frames[tick + 1][owner])
            else:
                key = 0
            empty = bool(delayed.get("empty", True))
            front = engine.empty_front(seat) if empty else bool(delayed["characters"][owner]["front"])
            if tick % repeat == 0:
                action = _recorded_action(frame, owner, round_index, tick)
                if action < 0 or action >= len(mask) or not mask[action]:
                    raise ValueError(
                        f"missing history: round {round_index} tick {tick} "
                        f"action {action} is illegal")
                if tick + 1 < len(frames):
                    issued = _key_byte(frames[tick + 1][owner])
                    produced = engine.keys(action, front)
                    first = produced[0] if produced else 0
                    if first != issued:
                        raise ValueError(
                            f"missing history: round {round_index} tick {tick} "
                            f"action {action} keys disagree with issued {issued}")
                ctrl_state["action"] = action
                hist_macros.append(action)
                if len(hist_macros) > 3:
                    del hist_macros[0]
            ctrl_state["valid"] = True
            ctrl_state["key"] = key
            ctrl_state["phase"] = tick % repeat
            hist_keys.append(key)
            if len(hist_keys) > 12:
                del hist_keys[0]
            proj.append(key)
            if len(proj) > 30 + 14:
                del proj[0]
    return rows


# ---------------------------------------------------------------------------
# Task 10.2c5. Bounded comparison orchestrator. It wires the accepted probe
# adapter; it does not add a teacher algorithm.
# ---------------------------------------------------------------------------

EXPENSIVE_PREFIX = "tal-probe-v1-expensive:"
EXPENSIVE_LIMIT = 256
EXPENSIVE_PER_CELL = 64
EXPENSIVE_BEHAVIORS = ("ship", "distilled")
PROBE_WIDE_ROWS = 4


class ProbeUnavailable(RuntimeError):
    """The row cannot answer this arm without inventing state or weights."""


def behavior_id(row: dict) -> str | None:
    game_id = str(row.get("game_id", ""))
    for name in ("ship", "distilled", "plain"):
        if f"-{name}-" in game_id:
            return name
    return None


def select_expensive(rows: list[dict], *, limit: int = EXPENSIVE_LIMIT,
                     per_cell: int = EXPENSIVE_PER_CELL,
                     behaviors: tuple[str, ...] = EXPENSIVE_BEHAVIORS,
                     hash_prefix: str = EXPENSIVE_PREFIX) -> dict:
    """Deterministic 64-per-(seat, behaviour) subset, validation rows first."""
    if limit < 1 or per_cell < 1:
        raise ValueError("limit and per_cell must be positive")
    cells: dict[str, list[dict]] = {}
    for row in rows:
        behaviour = behavior_id(row)
        if behaviour is None or behaviour not in behaviors:
            continue
        seat = row.get("seat")
        if seat not in (0, 1):
            raise ValueError(f"row {row.get('game_id')} has invalid seat {seat!r}")
        key = f"{seat}:{behaviour}"
        cells.setdefault(key, []).append(row)
    chosen: list[dict] = []
    per: dict[str, list[dict]] = {}
    for key in sorted(cells):
        ranked = sorted(
            cells[key],
            key=lambda row: (
                0 if row.get("split") == "validation" else 1,
                hashlib.sha256(
                    f"{hash_prefix}{row['game_id']}:{row['frame_id']}".encode()).hexdigest(),
            ))
        take = ranked[:per_cell]
        per[key] = take
        chosen.extend(take)
    chosen = chosen[:limit]
    seen = set()
    for row in chosen:
        ident = (row["game_id"], row["frame_id"])
        if ident in seen:
            raise ValueError(f"duplicate expensive row {ident}")
        seen.add(ident)
    return {
        "version": 1,
        "hash": hash_prefix,
        "limit": limit,
        "per_cell": per_cell,
        "behaviors": list(behaviors),
        "cells": {key: [dict(game_id=row["game_id"], frame_id=row["frame_id"])
                        for row in value] for key, value in per.items()},
        "rows": chosen,
        "count": len(chosen),
    }


def write_expensive(path: Path, selection: dict) -> None:
    """Refuse to overwrite a frozen subset."""
    path = Path(path)
    if path.exists():
        raise ValueError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(selection, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_expensive(path: Path) -> list[dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("rows")
    if not isinstance(rows, list) or len(rows) != payload.get("count"):
        raise ValueError("expensive subset is malformed")
    return rows


# The training teacher s30b actually ran: K3/N4, distil_horizon 32 (its run
# ini on run/s30b-warm-distil-h32e8o-100m-d8-s75), q_scale 40, true state,
# reset memory, live-learner opponent.
_PROBE_BASE = {
    "k": 3, "n": 4, "h": 32, "candidates": "topk",
    "state": "true", "memory": "reset", "opponent": "live",
    "seed": "cheap", "crn": 0,
}


def foreign_corpus(path, version: str) -> str | None:
    resolved = Path(path).resolve()
    for name, root in CORPUS_ROOTS.items():
        if name != version and root.resolve() in resolved.parents:
            return name
    return None


def probe_arms(version: int = 1) -> list[dict]:
    """Matched arms. Every child changes one factor from its parent; the
    repeat/reference/seed2 arms change only the seed stream."""
    if version == 2:
        base = dict(_PROBE_BASE)
        base["crn"] = 1
        built_v2: list[dict] = []

        def v2_arm(name, parent, **changes):
            config = dict(base) if parent is None else dict(
                next(item for item in built_v2 if item["id"] == parent)["config"])
            config.update(changes)
            item = {"id": name, "parent": parent, "config": config, "delta": changes}
            built_v2.append(item)
            return item

        v2_arm("exact", None)
        v2_arm("union", "exact", candidates="union")
        v2_arm("k8", "union", k=8)
        v2_arm("exact-seed2", "exact", seed="cheap2")
        reference = dict(base)
        reference.update({"k": 8, "n": 32, "candidates": "union", "seed": "reference"})
        built_v2.append({"id": "n32-reference", "parent": None,
                         "config": reference, "delta": {}})
        return built_v2

    built: list[dict] = []

    def arm(name, parent, **changes):
        if parent is None:
            config = dict(_PROBE_BASE)
        else:
            config = dict(next(item for item in built if item["id"] == parent)["config"])
        config.update(changes)
        item = {"id": name, "parent": parent, "config": config, "delta": changes}
        built.append(item)
        return item

    arms = [arm("exact", None)]
    arms.append(arm("union", "exact", candidates="union"))
    arms.append(arm("k8", "union", k=8))
    arms.append(arm("h16", "exact", h=16))
    arms.append(arm("h64", "exact", h=64))
    arms.append(arm("honest", "exact", state="honest"))
    arms.append(arm("prefix", "exact", memory="prefix"))
    arms.append(arm("frozen", "prefix", opponent="frozen"))
    arms.append(arm("reference", "union", seed="reference"))
    arms.append(arm("n32-cheap", "k8", n=32))
    arms.append(arm("n32-reference", "n32-cheap", seed="reference"))
    for index in range(1, 5):
        arms.append(arm(f"repeat{index}", "union", seed=f"repeat{index}"))
    return arms

SEED_STREAMS = ("cheap", "cheap2", "reference", "repeat1", "repeat2", "repeat3", "repeat4")


def row_ident(row: dict) -> str:
    return f"{row['game_id']}:{row['frame_id']}"


def arm_seed(kind: str, ident) -> int:
    """Reviewer R2-prep. A seed per (stream, row identity), independent of the
    row's position in any list, so subsets and reruns reproduce each row."""
    if kind not in SEED_STREAMS:
        raise ValueError(f"unknown seed stream {kind!r}")
    digest = hashlib.sha256(f"tal-probe-v1-seed:{kind}:{ident}".encode()).digest()
    return int.from_bytes(digest[:4], "little")


def _row_strata(row: dict) -> dict:
    return {
        "split": row.get("split"),
        "tag": row.get("tag", "natural"),
        "behavior": behavior_id(row) or ("plain" if "-plain-" in str(row.get("game_id")) else None),
        "opponent_kind": (row.get("opponent") or {}).get("kind"),
        "producer": row.get("producer"),
    }


def _record_dict(diag) -> dict:
    return {
        "core": {
            "version": diag.core.version, "size": diag.core.size,
            "k": diag.core.k, "n": diag.core.n, "starts": diag.core.starts,
            "horizon": diag.core.horizon, "seed": diag.core.seed,
            "initial_memory": diag.core.initial_memory,
            "informative": diag.core.informative,
            "chosen_action": diag.core.chosen_action,
            "chosen_index": diag.core.chosen_index,
            "particles": diag.core.particles, "lead": diag.core.lead,
            "has_bonus": diag.core.has_bonus,
            "qbar": diag.core.qbar, "q_scale": diag.core.q_scale,
        },
        "state_mode": diag.state_mode,
        "opponent_mode": diag.opponent_mode,
        "crn": diag.crn,
        "candidates": [diag.candidate[i] for i in range(diag.core.k)],
        "prior": [diag.prior[i] for i in range(diag.core.k)],
        "q": [diag.q[i] for i in range(diag.core.k)],
        "returns": [[diag.returns[i][j] for j in range(diag.core.n)]
                    for i in range(diag.core.k)],
        "start": [[diag.start[i][j] for j in range(diag.core.n)]
                  for i in range(diag.core.k)],
        "bonus": [diag.bonus[i] for i in range(42)],
    }


def _probe_mode(state: str) -> tuple[int, int]:
    from bridge.fice import PROBE_STATE_HONEST, PROBE_STATE_TRUE
    if state == "true":
        return PROBE_STATE_TRUE, 0
    if state == "honest":
        return PROBE_STATE_HONEST, 0
    raise ValueError(f"unknown state mode {state!r}")


def _opponent_mode(opponent: str) -> int:
    from bridge.fice import PROBE_OPP_FROZEN, PROBE_OPP_LIVE, PROBE_OPP_SCRIPTED
    return {"live": PROBE_OPP_LIVE, "frozen": PROBE_OPP_FROZEN,
            "scripted": PROBE_OPP_SCRIPTED}[opponent]


def _run_probe_arm(engine, handle, config: dict, memory: int, state_mode: int,
                   opponent_mode: int, self_state, opp_state, seed: int):
    """Union discovers the ordered top-K. A topk arm then evaluates exactly
    those candidates, so qbar/bonuses/chosen are the deployed arm's own.
    An explicit list freezes the reference action set across matched arms."""
    explicit = config.get("explicit_candidates")
    if explicit:
        try:
            return engine.probe_run_list(
                handle, int(config["k"]), int(config["n"]), int(config["h"]),
                memory, state_mode, opponent_mode, list(explicit),
                self_state, opp_state, seed, crn=int(config.get("crn", 0)))
        except ValueError:
            # Reviewer R2: an inherited candidate set can be illegal under
            # this arm's own mask (honest reconstruction near a round start),
            # or the honest reconstruction may not be ready. Either way the
            # matched comparison does not exist at this row; say which.
            try:
                engine.probe_run(handle, int(config["k"]), int(config["n"]),
                                 int(config["h"]), memory, state_mode, opponent_mode,
                                 self_state, opp_state, None, seed,
                                 crn=int(config.get("crn", 0)))
            except ValueError:
                raise ProbeUnavailable("this arm's state is not available at the row")
            raise ProbeUnavailable("inherited candidates are illegal under this arm's mask")
    diag = engine.probe_run(handle, int(config["k"]), int(config["n"]), int(config["h"]),
                            memory, state_mode, opponent_mode,
                            self_state, opp_state, None, seed, crn=int(config.get("crn", 0)))
    if config["candidates"] == "topk":
        candidates = [diag.candidate[i] for i in range(min(int(config["k"]), diag.core.k))]
        diag = engine.probe_run_list(handle, int(config["k"]), int(config["n"]), int(config["h"]),
                                     memory, state_mode, opponent_mode, candidates,
                                     self_state, opp_state, seed, crn=int(config.get("crn", 0)))
    return diag


def _probe_fixture_row(row: dict, arm: dict, *, row_index: int = 0,
                       fixture: Path | None = None) -> dict:
    """Smoke runner on the committed fixture-10.1e. Only true-state arms are
    available: the fixture has five frames per round, shorter than delay 14."""
    from bridge.fice import Engine

    if arm["config"]["state"] != "true":
        raise ProbeUnavailable("fixture is shorter than the honest delay")
    if arm["config"]["memory"] != "reset":
        raise ProbeUnavailable("fixture rows have no prefix state")
    fixture = FIXTURE if fixture is None else Path(fixture)
    manifest = json.loads((fixture / "manifest.json").read_text(encoding="utf-8"))
    with gzip.open(fixture / manifest["files"]["sim_trace"], "rt", encoding="utf-8") as handle:
        trace = json.load(handle)
    weights = ROOT / manifest["checkpoint"]["path"]
    if not weights.is_file():
        raise ProbeUnavailable(f"missing checkpoint {weights}")
    opponent = manifest["opponent"]
    opp_weights = None
    opponent_mode = "scripted"
    bot = int(opponent.get("level", 0)) if opponent.get("kind") == "bot" else 0
    if opponent.get("kind") == "checkpoint":
        opp_weights = ROOT / opponent["path"]
        opponent_mode = arm["config"]["opponent"] if arm["config"]["opponent"] in (
            "live", "frozen") else "frozen"
    elif arm["config"]["opponent"] == "frozen":
        raise ProbeUnavailable("fixture opponent is scripted, not frozen")
    seat = int(row["seat"])
    engine = Engine()
    replay_started = time.perf_counter()
    handle = engine.probe_create(str(weights), None if opp_weights is None else str(opp_weights),
                                 str(CHARS_DIR), manifest["characters"][0],
                                 manifest["characters"][1], seat, int(manifest["seed"]),
                                 1, 1, bot)
    try:
        engine.probe_set_match(handle, int(manifest["rounds"]), int(manifest["round_frames"]))
        truth = _probe_replay_sim(engine, handle, manifest, trace, row)
        config = arm["config"]
        state_mode, _ = _probe_mode(config["state"])
        opp_mode = _opponent_mode(opponent_mode)
        seed = arm_seed(config["seed"], row_ident(row))
        replay_s = time.perf_counter() - replay_started
        diag = _run_probe_arm(engine, handle, config, 1, state_mode, opp_mode,
                              None, None, seed)
        return dict(_record_dict(diag), replay_s=round(replay_s, 4), **truth)
    finally:
        engine.probe_free(handle)



def _find_capture(capture_root: Path, game_id: str) -> Path:
    root = Path(capture_root) / game_id
    if (root / "manifest.json").is_file():
        return root
    matches = list(root.glob("*/manifest.json"))
    if len(matches) == 1:
        return matches[0].parent
    if not matches:
        raise ProbeUnavailable(f"missing capture {root}")
    raise ValueError(f"ambiguous capture {root}: {len(matches)} manifests")


class ProbeTruthMismatch(RuntimeError):
    """The truth replay's observation differs from the recorded game's."""


def _probe_replay_sim(engine, handle, manifest: dict, trace: dict, row: dict) -> dict:
    """Replay a simulator row into the probe: truth keys for both seats, each
    seat's recorded controller context, and the behaviour seat's bridge-visible
    history for the honest reconstruction. At the row, the truth observation of
    every seat with a full decision record must equal the observation the
    bridge path builds from the recorded delayed view; otherwise raise."""
    from tools.teacher_probe import _frame_from_delayed, _key_byte
    seat = int(row["seat"])
    repeat = int(manifest["action_repeat"])
    owners = ("P1", "P2")
    target_round, target_tick = (int(part) for part in row["frame_id"].split(":"))
    super_cost = [engine.super_cost(str(CHARS_DIR), manifest["characters"][s]) for s in (0, 1)]
    for round_index, frames in enumerate(trace["rounds"]):
        if round_index > target_round:
            break
        engine.probe_round_start(handle, round_index)
        ctrl_state = [{"action": 0, "key": 0, "phase": 0, "valid": False} for _ in (0, 1)]
        hist_keys: list[list[int]] = [[], []]
        hist_macros: list[list[int]] = [[], []]
        decided = [True, True]
        for tick, frame in enumerate(frames):
            if round_index == target_round and tick > target_tick:
                break
            engine.probe_step_keys(handle, _key_byte(frame["P1"]), _key_byte(frame["P2"]))
            for s in (0, 1):
                c = ctrl_state[s]
                engine.probe_set_context(handle, s, c["action"], c["key"], c["phase"], c["valid"],
                                         hist_keys[s], hist_macros[s])
            delayed = frame.get("_delayed") or {"empty": True, "frame": -1}
            wire = engine.pack(_frame_from_delayed(delayed), int(manifest["round_frames"]))
            own = ctrl_state[seat]
            ctrl = engine.ctrl(own["action"], own["key"], own["phase"], repeat, own["valid"])
            own_key = own["key"] if own["valid"] else 0
            engine.probe_observe(handle, wire, own_key, ctrl)
            if round_index == target_round and tick == target_tick:
                checked = []
                for s in (0, 1):
                    if not decided[s]:
                        continue
                    c = ctrl_state[s]
                    want = list(engine.obs(
                        wire, s, engine.ctrl(c["action"], c["key"], c["phase"], repeat, c["valid"]),
                        engine.pending(hist_keys[s], hist_macros[s]), super_cost[s], spec=3))
                    got = engine.probe_truth_obs(handle, s)
                    width = min(len(want), len(got), 516)
                    diff = [i for i in range(width) if abs(want[i] - got[i]) > 1e-6]
                    if diff:
                        raise ProbeTruthMismatch(
                            f"{row['game_id']} {row['frame_id']} seat {s}: truth obs differs "
                            f"at {len(diff)} entries, first {diff[:8]}")
                    checked.append(s)
                return {"truth_obs_checked": checked}
            decision = tick % repeat == 0
            for s in (0, 1):
                action = (frame.get("_decision") or {}).get(owners[s]) if decision else None
                if decision and not isinstance(action, int):
                    decided[s] = False
                key = _key_byte(frames[tick + 1][owners[s]]) if tick + 1 < len(frames) else 0
                c = ctrl_state[s]
                if decision and isinstance(action, int):
                    c["action"] = action
                    hist_macros[s].append(action)
                    del hist_macros[s][:-3]
                c["key"] = key
                c["phase"] = tick % repeat
                c["valid"] = True
                hist_keys[s].append(key)
                del hist_keys[s][:-12]
    raise ProbeUnavailable(f"row {row['frame_id']} is not in the capture")


def _probe_replay_bridge(engine, handle, manifest: dict, capture: Path, row: dict) -> None:
    agent_name = manifest["files"].get("agent")
    if not agent_name:
        raise ProbeUnavailable("bridge capture has no agent record")
    with gzip.open(capture / agent_name, "rt", encoding="utf-8") as handle_in:
        agent = json.load(handle_in)
    target_round, target_tick = (int(part) for part in row["frame_id"].split(":"))
    current_round = None
    for call in agent.get("calls", []):
        if call.get("round_end"):
            continue
        round_index = int(call.get("round_index", 0))
        tick = int(call["tick"])
        if round_index > target_round:
            break
        if round_index != current_round:
            engine.probe_round_start(handle, round_index)
            current_round = round_index
        wire = base64.b64decode(call["wire"]) if call.get("wire") else b""
        if not wire:
            raise ProbeUnavailable(f"row {row['frame_id']} has no wire at {round_index}:{tick}")
        seen = call["ctrl"]
        ctrl = engine.ctrl(seen["action"], seen["key"], seen["phase"],
                           int(call.get("action_repeat", manifest["action_repeat"])),
                           bool(seen["valid"]))
        engine.probe_observe(handle, wire, int(call.get("own_key", 0)), ctrl)
        if call.get("decision") and isinstance(call.get("action"), int):
            engine.probe_set_action(handle, call["action"])
        if (round_index, tick) == (target_round, target_tick):
            return
    raise ProbeUnavailable(f"row {row['frame_id']} is not in the capture")


def probe_row(row: dict, arm: dict, *, row_index: int = 0,
              capture_root: Path | None = None) -> dict:
    """Run one accepted adapter arm on one frozen row. Bridge rows have no
    oracle state and are refused for true-mode arms."""
    from bridge.fice import Engine
    capture_root = ROOT / "eval/research/tal-probe-v1/captures" if capture_root is None else Path(capture_root)
    capture = _find_capture(capture_root, str(row["game_id"]))
    manifest = json.loads((capture / "manifest.json").read_text(encoding="utf-8"))
    producer = manifest.get("producer")
    if row.get("producer") not in (None, producer):
        raise ValueError(f"row producer {row.get('producer')} != manifest {producer}")
    config = arm["config"]
    if producer == "bridge_record" and config["state"] == "true":
        raise ProbeUnavailable("bridge rows have no oracle state")
    behavior = Path(row.get("behavior", manifest["checkpoint"]["path"]))
    if not behavior.is_absolute():
        behavior = ROOT / behavior
    if not behavior.is_file():
        raise ProbeUnavailable(f"missing behavior checkpoint {behavior}")
    opponent = manifest.get("opponent") or {}
    if int(manifest["checkpoint"]["obs_spec"]) == 5 or opponent.get("obs_spec") == 5:
        raise ProbeUnavailable("the truth check covers entries 0-515; spec 5 is not checked")
    opp_weights = None
    bot = 0
    if opponent.get("kind") == "bot":
        bot = int(opponent.get("level", 0))
        opponent_mode = "scripted"
        if config["opponent"] == "frozen":
            raise ProbeUnavailable("bot rows stay scripted; frozen is unavailable")
    else:
        opp_path = Path(opponent.get("path", ""))
        if not opp_path.is_absolute():
            opp_path = ROOT / opp_path
        if not opp_path.is_file():
            raise ProbeUnavailable(f"missing opponent checkpoint {opp_path}")
        opp_weights = opp_path
        opponent_mode = "frozen" if config["opponent"] == "frozen" else "live"
    self_state = None
    opp_state = None
    memory = 1
    if config["memory"] == "prefix":
        memory = 2
        self_state = replay_state(capture, row["frame_id"], seat=int(row["seat"]))
        expected_sha = manifest["checkpoint"].get("sha256")
        if row.get("state_id") is not None and self_state["state_id"] != row["state_id"]:
            raise ProbeUnavailable("prefix state_id does not match the frozen row")
        if expected_sha is not None and self_state["checkpoint"].get("sha256") != expected_sha:
            raise ProbeUnavailable("prefix checkpoint identity does not match the manifest")
        if opp_weights is not None:
            if producer == "bridge_record":
                raise ProbeUnavailable("bridge record has no opponent-own history")
            # The rollout opponent's own memory: the live learner (the
            # behaviour checkpoint) or the frozen opponent, each replayed over
            # the opponent seat's observations. Never one model's bytes in the
            # other.
            if opponent_mode == "live":
                opp_model = behavior
                opp_spec = int(manifest["checkpoint"]["obs_spec"])
                opp_sha = sha256_file(behavior)
            else:
                opp_model = opp_path
                opp_spec = opponent.get("obs_spec")
                opp_sha = opponent.get("sha256")
            opp_state = replay_state(capture, row["frame_id"], seat=1 - int(row["seat"]),
                                     weights=opp_model, obs_spec=opp_spec)
            if opp_sha is not None and opp_state["checkpoint"].get("sha256") != opp_sha:
                raise ProbeUnavailable("opponent prefix checkpoint identity does not match")
    engine = Engine()
    replay_started = time.perf_counter()
    handle = engine.probe_create(str(behavior), None if opp_weights is None else str(opp_weights),
                                 str(CHARS_DIR), manifest["characters"][0],
                                 manifest["characters"][1], int(row["seat"]),
                                 int(manifest["seed"]), 4, 1, bot)
    try:
        engine.probe_set_match(handle, int(manifest["rounds"]), int(manifest["round_frames"]))
        if producer == "env_eval":
            trace_name = manifest["files"].get("sim_trace")
            if not trace_name:
                raise ProbeUnavailable("sim capture has no trace")
            trace = _read_json(capture / trace_name)
            truth = _probe_replay_sim(engine, handle, manifest, trace, row)
        else:
            _probe_replay_bridge(engine, handle, manifest, capture, row)
            truth = {"truth_obs_checked": []}
        replay_s = time.perf_counter() - replay_started
        state_mode, _ = _probe_mode(config["state"])
        seed = arm_seed(config["seed"], row_ident(row))
        diag = _run_probe_arm(engine, handle, config, memory, state_mode,
                              _opponent_mode(opponent_mode),
                              self_state["state"] if self_state else None,
                              opp_state["state"] if opp_state else None, seed)
        record = dict(_record_dict(diag), replay_s=round(replay_s, 4), **truth)
        if opp_state is not None:
            record["opp_state_checkpoint"] = opp_state["checkpoint"]
        return record
    finally:
        engine.probe_free(handle)


def _run_row(row: dict, arms: list[dict], row_index: int, runner) -> list[dict]:
    records: dict[str, dict] = {}
    unavailable: set[str] = set()
    lines: list[dict] = []
    for arm in arms:
        config = dict(arm["config"])
        explicit = None
        parent = arm["parent"]
        delta = arm["delta"]
        # Bridge rows have no oracle parent; their honest arm still runs,
        # on its own top-K, and is labelled unmatched.
        own_candidates = (parent is not None and parent in unavailable
                          and arm["config"].get("state") == "honest"
                          and row.get("producer") == "bridge_record")
        if parent is not None and parent in unavailable and not own_candidates:
            base = {
                "game_id": row.get("game_id"), "frame_id": row.get("frame_id"),
                "seat": row.get("seat"), "producer": row.get("producer"),
                "arm": arm["id"], "parent": parent,
                "config": config, "delta": delta,
                "explicit_candidates": None,
                "seed": arm_seed(arm["config"]["seed"], row_ident(row)),
                "record": None,
                "unavailable": f"parent {parent} unavailable",
                "matched": False,
            }
            base.update(_row_strata(row))
            lines.append(base)
            unavailable.add(arm["id"])
            continue
        if parent is not None and "candidates" not in delta and "k" not in delta:
            parent_record = records.get(parent)
            if parent_record is not None:
                explicit = list(parent_record["candidates"])
                config["explicit_candidates"] = explicit
        run_arm = {"id": arm["id"], "parent": parent,
                   "config": config, "delta": delta}
        base = {
            "game_id": row.get("game_id"), "frame_id": row.get("frame_id"),
            "seat": row.get("seat"), "producer": row.get("producer"),
            "arm": arm["id"], "parent": parent,
            "config": config, "delta": delta,
            "explicit_candidates": explicit,
            "seed": arm_seed(arm["config"]["seed"], row_ident(row)),
            "matched": not own_candidates,
        }
        base.update(_row_strata(row))
        started = time.perf_counter()
        cpu_started = time.process_time()
        try:
            record = runner(row, run_arm, row_index=row_index)
            base["record"] = record
            base["unavailable"] = None
            records[arm["id"]] = record
        except ProbeUnavailable as exc:
            base["record"] = None
            base["unavailable"] = str(exc)
            unavailable.add(arm["id"])
        except Exception as exc:  # noqa: BLE001 - one row must not lose a run
            base["record"] = None
            base["unavailable"] = f"error: {exc!r}"
            base["error"] = True
            unavailable.add(arm["id"])
        # Reviewer R2-prep: 10.2d's CPU summary reads these. They include
        # the row's replay, which every arm repeats.
        base["elapsed_s"] = round(time.perf_counter() - started, 4)
        base["cpu_s"] = round(time.process_time() - cpu_started, 4)
        lines.append(base)
    return lines


def _row_job(args):
    row, arms, row_index, runner = args
    return _run_row(row, arms, row_index, runner)


def run_probe_matrix(rows: list[dict], *, output_dir: Path, label: str,
                     arms: list[dict] | None = None, runner=None,
                     max_rows: int = EXPENSIVE_LIMIT, jobs: int = 1,
                     input_hashes: dict | None = None,
                     probe_version: int = 1) -> dict:
    """Write one JSONL line per (row, arm) and a config file. Refuses an
    existing output directory. A short or unavailable run is labelled."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"refusing to overwrite {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    arms = probe_arms() if arms is None else arms
    runner = probe_row if runner is None else runner
    chosen = rows[:max_rows]
    tasks = [(row, arms, index, runner) for index, row in enumerate(chosen)]
    if jobs <= 1:
        per_row = [_run_row(*task) for task in tasks]
    else:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=jobs) as pool:
            per_row = list(pool.map(_row_job, tasks))
    lines = [line for row_lines in per_row for line in row_lines]
    complete = len(chosen) == len(rows) and all(
        line.get("unavailable") is None for line in lines)
    errors = sum(1 for line in lines if line.get("error"))
    with (output_dir / "rows.jsonl").open("w", encoding="utf-8") as handle:
        for line in lines:
            handle.write(json.dumps(line, sort_keys=True) + "\n")
    config = {
        "label": label,
        "version": probe_version,
        "input_rows": len(rows),
        "ran_rows": len(chosen),
        "max_rows": max_rows,
        "jobs": jobs,
        "errors": errors,
        "arms": arms,
        "seed_streams": {
            name: f"sha256('tal-probe-v1-seed:{name}:' + game_id + ':' + frame_id)[:4] LE"
            for name in SEED_STREAMS},
        "complete": complete,
        "peak_rss_kb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "input_hashes": input_hashes or {},
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return {"rows": len(chosen), "lines": len(lines), "complete": complete,
            "output_dir": str(output_dir)}



def _checksum_map(path: Path) -> dict[str, str]:
    found = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split(None, 1)
        if len(parts) != 2 or len(parts[0]) != 64:
            continue
        if all(ch in "0123456789abcdef" for ch in parts[0].lower()):
            found[parts[1].strip()] = parts[0].lower()
    return found


def verify_captures(root: Path = PROBE_ROOT) -> dict:
    """Every capture file must match SHA256SUMS before a row runs."""
    root = Path(root)
    sums = _checksum_map(root / "SHA256SUMS")
    verified = 0
    for path in sorted((root / "captures").rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root).as_posix()
        expected = sums.get(relative)
        if expected is None:
            raise ValueError(f"missing checksum for {relative}")
        actual = sha256_file(path)
        if actual != expected:
            raise ValueError(f"sha256 mismatch for {relative}")
        verified += 1
    for relative in sums:
        if not (root / relative).is_file():
            raise ValueError(f"checksum names missing file {relative}")
    return {"capture_files": verified,
            "sha256sums_sha256": sha256_file(root / "SHA256SUMS")}


def validate_probe_inputs(*, rows_path: Path, expensive_path: Path,
                          verify: bool = True, expected_expensive: int | None = None,
                          corpus_root: Path = PROBE_ROOT,
                          expect_rows: str | None = None,
                          expect_expensive: str | None = None
                          ) -> tuple[list[dict], list[dict], dict]:
    rows = read_rows_file(Path(rows_path))
    expensive = read_rows_file(Path(expensive_path))
    if expected_expensive is not None and len(expensive) != expected_expensive:
        raise ValueError(f"expensive subset has {len(expensive)} rows, expected {expected_expensive}")
    index = {(row["game_id"], row["frame_id"], int(row["seat"])):
             row.get("state_id") for row in rows}
    seen = set()
    for row in expensive:
        key = (row["game_id"], row["frame_id"], int(row["seat"]))
        if key in seen:
            raise ValueError(f"duplicate expensive row {key}")
        seen.add(key)
        if key not in index:
            raise ValueError(f"expensive row {key} is not in rows.jsonl")
        expected = index[key]
        if row.get("state_id") is not None and expected is not None \
                and row["state_id"] != expected:
            raise ValueError(f"expensive row {key} state_id does not match rows.jsonl")
    rows_sha = sha256_file(Path(rows_path))
    expensive_sha = sha256_file(Path(expensive_path))
    if expect_rows is not None and rows_sha != expect_rows:
        raise ValueError("rows.jsonl sha256 does not match the expected frozen hash")
    if expect_expensive is not None and expensive_sha != expect_expensive:
        raise ValueError("expensive_rows.json sha256 does not match the expected frozen hash")
    frozen = Path(corpus_root) / "probe_hashes.json"
    if frozen.is_file():
        expected = json.loads(frozen.read_text(encoding="utf-8"))
        if expected.get("rows_sha256") not in (None, rows_sha):
            raise ValueError("rows.jsonl sha256 does not match probe_hashes.json")
        if expected.get("expensive_sha256") not in (None, expensive_sha):
            raise ValueError("expensive_rows.json sha256 does not match probe_hashes.json")
    hashes = {
        "rows_path": str(rows_path), "rows_sha256": rows_sha,
        "rows_count": len(rows),
        "expensive_path": str(expensive_path),
        "expensive_sha256": expensive_sha,
        "expensive_count": len(expensive),
    }
    if verify:
        hashes.update(verify_captures(corpus_root))
    return rows, expensive, hashes


def read_rows_file(path: Path) -> list[dict]:
    text = Path(path).read_text(encoding="utf-8")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    if isinstance(payload, dict):
        rows = payload.get("rows")
        if isinstance(rows, list):
            return rows
        if "game_id" in payload and "frame_id" in payload:
            return [payload]
    raise ValueError(f"{path} has no rows list")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    dry = sub.add_parser("dry-run", help="print the corpus commands without launching them")
    dry.add_argument("--checkpoints", type=Path, default=ROOT / "eval/bridge_checkpoints")
    dry.add_argument("--sums", type=Path, default=None,
                     help="directory of <run>.sha256 files. Default reads the run branch.")
    dry.add_argument("--commit", default="DRY-RUN")
    show = sub.add_parser("replay", help="probabilities at round:tick frame ids")
    show.add_argument("capture", type=Path)
    show.add_argument("--frame", action="append", required=True, dest="frames")
    pick = sub.add_parser("probe-select", help="freeze the balanced expensive subset")
    pick.add_argument("--corpus-version", choices=sorted(CORPUS_ROOTS), default="tal-probe-v1")
    pick.add_argument("--rows", type=Path, default=None)
    pick.add_argument("--out", type=Path, default=None)
    pick.add_argument("--limit", type=int, default=None)
    pick.add_argument("--per-cell", type=int, default=None)
    run = sub.add_parser("probe-run", help="run the matched comparison matrix")
    run.add_argument("--corpus-version", choices=sorted(CORPUS_ROOTS), default="tal-probe-v1")
    run.add_argument("--rows", type=Path, default=None)
    run.add_argument("--output-dir", type=Path, default=None)
    run.add_argument("--label", required=True)
    run.add_argument("--max-rows", type=int, default=EXPENSIVE_LIMIT)
    run.add_argument("--jobs", type=int, default=1)
    run.add_argument("--smoke", action="store_true", help="cap at four rows")
    run.add_argument("--baseline", action="store_true",
                     help="exact arm over all frozen rows")
    run.add_argument("--matrix", action="store_true",
                     help="all arms over the frozen expensive subset")
    run.add_argument("--fixture-smoke", action="store_true",
                     help="use the committed fixture-10.1e as the input rows")
    run.add_argument("--no-verify", action="store_true",
                     help="skip capture SHA256SUMS verification (fixtures only)")
    run.add_argument("--expect-rows", default=None,
                     help="refuse unless rows.jsonl has this sha256")
    run.add_argument("--expect-expensive", default=None,
                     help="refuse unless expensive_rows.json has this sha256")
    run.add_argument("--arm", action="append", dest="arms", default=None)
    run.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.cmd == "dry-run":
        if args.sums is None:
            runs = {game["run"] for game in iter_games()}
            runs.update(item["run"] for item in OPPONENTS if item["kind"] == "checkpoint")
            sums = {run: git_sums(run) for run in sorted(runs)}
        else:
            sums = {path.stem: path.read_text(encoding="utf-8") for path in sorted(args.sums.glob("*.sha256"))}
        plan = dry_run(checkpoints=args.checkpoints, sums_by_run=sums, commit=args.commit)
        sys.stdout.write(render_dry_run(plan))
        return
    if args.cmd == "probe-select":
        root = CORPUS_ROOTS[args.corpus_version]
        rows_path = args.rows or (root / "rows.jsonl")
        out_path = args.out or (root / "expensive_rows.json")
        other = foreign_corpus(rows_path, args.corpus_version)
        if other is not None:
            raise SystemExit(f"rows path belongs to {other}")
        other = foreign_corpus(out_path, args.corpus_version)
        if other is not None:
            raise SystemExit(f"out path belongs to {other}")
        v2 = args.corpus_version == "tal-probe-v2"
        behaviors = ("ship", "distilled", "plain") if v2 else EXPENSIVE_BEHAVIORS
        limit = args.limit if args.limit is not None else (480 if v2 else EXPENSIVE_LIMIT)
        per_cell = args.per_cell if args.per_cell is not None else (80 if v2 else EXPENSIVE_PER_CELL)
        rows = read_rows_file(rows_path)
        selection = select_expensive(rows, limit=limit, per_cell=per_cell,
                                     behaviors=behaviors,
                                     hash_prefix="tal-probe-v2:" if v2 else EXPENSIVE_PREFIX)
        write_expensive(out_path, selection)
        sys.stdout.write(json.dumps({"count": selection["count"], "out": str(out_path)}) + "\n")
        return
    if args.cmd == "probe-run":
        root = CORPUS_ROOTS[args.corpus_version]
        version = 2 if args.corpus_version == "tal-probe-v2" else 1
        arms = probe_arms(version)
        if args.arms:
            wanted = set(args.arms)
            arms = [arm for arm in arms if arm["id"] in wanted]
            missing = wanted - {arm["id"] for arm in arms}
            if missing:
                raise SystemExit(f"unknown arms: {sorted(missing)}")
        output_dir = args.output_dir or (root / "probe" / args.label)
        other = foreign_corpus(output_dir, args.corpus_version)
        if other is not None:
            raise SystemExit(f"output path belongs to {other}")
        hashes = {}
        if args.fixture_smoke:
            rows = [
                {"game_id": "fixture-ship-bot8-seat0-seed41", "frame_id": "0:0",
                 "seat": 0, "producer": "env_eval"},
                {"game_id": "fixture-ship-bot8-seat0-seed41", "frame_id": "1:0",
                 "seat": 0, "producer": "env_eval"},
            ]
            runner = _probe_fixture_row
            max_rows = 4
            hashes = {"fixture": str(FIXTURE)}
        else:
            rows_path = args.rows or (root / "rows.jsonl")
            expensive_path = root / "expensive_rows.json"
            other = foreign_corpus(rows_path, args.corpus_version)
            if other is not None:
                raise SystemExit(f"rows path belongs to {other}")
            frozen_paths = {p.resolve() for p in
                            (root / "rows.jsonl", root / "expensive_rows.json")}
            if Path(rows_path).resolve() in frozen_paths:
                all_rows, expensive, hashes = validate_probe_inputs(
                    rows_path=rows_path, expensive_path=expensive_path,
                    verify=not args.no_verify,
                    expected_expensive=480 if version == 2 else 256,
                    corpus_root=root,
                    expect_rows=args.expect_rows,
                    expect_expensive=args.expect_expensive)
            else:
                all_rows = read_rows_file(rows_path)
                expensive = read_rows_file(expensive_path)
                hashes = {"rows_path": str(rows_path),
                          "rows_sha256": sha256_file(Path(rows_path)),
                          "rows_count": len(all_rows)}
            if args.baseline:
                rows = all_rows
                arms = [arm for arm in arms if arm["id"] == "exact"]
                max_rows = len(rows)
            elif args.matrix or args.rows is None or Path(rows_path).resolve() == expensive_path.resolve():
                rows = expensive
                max_rows = len(rows)
            else:
                rows = read_rows_file(rows_path)
                max_rows = args.max_rows
            # Reviewer 10.2f: rows replay from their own corpus's captures.
            import functools
            runner = functools.partial(probe_row, capture_root=root / "captures")
        if args.smoke:
            max_rows = min(max_rows, 4)
        if args.jobs < 1:
            raise SystemExit("--jobs must be at least 1")
        if args.dry_run:
            sys.stdout.write(json.dumps({
                "label": args.label, "rows": len(rows), "max_rows": max_rows,
                "arms": [arm["id"] for arm in arms], "jobs": args.jobs,
                "output_dir": str(output_dir),
                "input_hashes": hashes,
                "fixture_smoke": bool(args.fixture_smoke),
            }, indent=2, sort_keys=True) + "\n")
            return
        hashes["corpus_version"] = args.corpus_version
        summary = run_probe_matrix(rows, output_dir=output_dir, label=args.label,
                                   arms=arms, runner=runner, max_rows=max_rows,
                                   jobs=args.jobs, input_hashes=hashes,
                                   probe_version=version)
        from tools import teacher_probe_stats as stats
        config, lines = stats.load_output(output_dir)
        result = stats.analyze(lines, config)
        (output_dir / "summary.json").write_text(
            json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (output_dir / "summary.md").write_text(stats.render_markdown(result), encoding="utf-8")
        summary["summary_json"] = str(output_dir / "summary.json")
        summary["summary_md"] = str(output_dir / "summary.md")
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
        return
    report = replay(args.capture, args.frames)
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
