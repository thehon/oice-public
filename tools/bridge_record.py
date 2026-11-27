#!/usr/bin/env python3
"""Task 8.10c. Record search-versus-greedy games with the inputs the bridge passed.

One game per process, lockstep, ZEN mirror, the same Java launch as
tools/eval_bridge.py. Writes agent.json.gz (diag calls) and java_log.json.gz.
"""
from __future__ import annotations

import argparse
import asyncio
import fcntl
import gzip
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pyftg.socket.aio.gateway import Gateway

from bridge.agent import PufferAgent
from bridge.fice import Engine
from bridge.policy import CheckpointPolicy

REPLAY_DIR = ROOT / "third_party/FightingICE7.1/log/replay"
LOG_DIR = ROOT / "third_party/FightingICE7.1/log"
DEFAULT_SEARCH = (
    str(ROOT / "eval/bridge_checkpoints/s19-pfsp300m-d8-s76/0000000299892736.bin")
)
DEFAULT_GREEDY = (
    str(ROOT / "eval/bridge_checkpoints/s19-s76-argmax/0000000299892736.bin")
)
SCHEMA_PATH = ROOT / "eval/research/tal-probe-v1/manifest.schema.json"
ENV_EVAL = ROOT / "engine/build/env_eval"
RAYLIB = ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib"
# env_eval.c sets the sample streams from the match seed with these salts.
# They are recorded beside the manifest because the frozen schema has no
# field for them.
POLICY_RNG_SALT = 0x9E3779B9
OPPONENT_RNG_SALT = 0x85EBCA77


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_draw_seeds(seed: int) -> dict:
    """The seeded draws env_eval uses for a sample checkpoint."""
    seed_u = int(seed) & 0xFFFFFFFF
    return {
        "seed": seed_u,
        "policy_rng": (seed_u ^ POLICY_RNG_SALT) & 0xFFFFFFFF,
        "opponent_rng": (seed_u ^ OPPONENT_RNG_SALT) & 0xFFFFFFFF,
    }


def strip_timestamps(data: bytes) -> bytes:
    text = data.decode("utf-8")
    text = re.sub(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?", "", text)
    return text.encode("utf-8")


def checkpoint_identity(path: Path) -> dict:
    """Hash the checkpoint and read its sidecar. Call this before any launch."""
    path = Path(path)
    side = path.with_suffix(".json")
    if not path.is_file():
        raise ValueError(f"missing checkpoint {path}")
    if not side.is_file():
        raise ValueError(f"missing sidecar {side}")
    try:
        meta = json.loads(side.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid sidecar {side}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"invalid sidecar {side}")
    decoding = meta.get("sampling")
    if decoding not in ("sample", "argmax"):
        raise ValueError(f"invalid sampling {decoding!r} in {side}")
    if isinstance(meta.get("obs_spec"), bool) or not isinstance(meta.get("obs_spec"), int):
        raise ValueError(f"sidecar {side} has no obs_spec")
    if isinstance(meta.get("abi"), bool) or not isinstance(meta.get("abi"), int):
        raise ValueError(f"sidecar {side} has no abi")
    return {
        "path": str(path),
        "sha256": sha256_file(path),
        "sidecar_sha256": sha256_file(side),
        "obs_spec": int(meta["obs_spec"]),
        "decoding": decoding,
        "abi": int(meta["abi"]),
    }


def _require_decoding(identity: dict, behavior_decoding: str) -> None:
    if behavior_decoding not in ("sample", "argmax"):
        raise ValueError(f"behavior_decoding must be sample or argmax, not {behavior_decoding!r}")
    if identity["decoding"] != behavior_decoding:
        raise ValueError(
            f"behavior_decoding {behavior_decoding} does not match sidecar decoding {identity['decoding']}")


def _commit(commit: str | None) -> str:
    if commit:
        return commit
    try:
        from tools.eval_bridge import git_head
    except ImportError:
        from eval_bridge import git_head
    return git_head()


def _load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _type_ok(instance, expected) -> bool:
    names = expected if isinstance(expected, list) else [expected]
    for name in names:
        if name == "object" and isinstance(instance, dict):
            return True
        if name == "array" and isinstance(instance, list):
            return True
        if name == "string" and isinstance(instance, str):
            return True
        if name == "boolean" and isinstance(instance, bool):
            return True
        if name == "integer" and isinstance(instance, int) and not isinstance(instance, bool):
            return True
        if name == "null" and instance is None:
            return True
        if name == "number" and isinstance(instance, (int, float)) and not isinstance(instance, bool):
            return True
    return False


def _validate(instance, schema: dict, root: dict, path: str, errors: list[str]) -> None:
    if "$ref" in schema:
        ref = schema["$ref"]
        target = root
        for part in ref[2:].split("/"):
            target = target[part]
        _validate(instance, target, root, path, errors)
        return
    if "allOf" in schema:
        for sub in schema["allOf"]:
            _validate(instance, sub, root, path, errors)
    if "oneOf" in schema:
        matches = 0
        for sub in schema["oneOf"]:
            nested: list[str] = []
            _validate(instance, sub, root, path, nested)
            if not nested:
                matches += 1
        if matches != 1:
            errors.append(f"{path}: oneOf matched {matches}")
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected {schema['const']!r}")
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} is not one of {schema['enum']!r}")
    if "type" in schema and not _type_ok(instance, schema["type"]):
        errors.append(f"{path}: type {schema['type']}")
        return
    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: shorter than {schema['minLength']}")
        if "pattern" in schema and re.fullmatch(schema["pattern"], instance) is None:
            errors.append(f"{path}: does not match {schema['pattern']}")
    if isinstance(instance, int) and not isinstance(instance, bool) and "minimum" in schema:
        if instance < schema["minimum"]:
            errors.append(f"{path}: below {schema['minimum']}")
    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: minItems")
        if "maxItems" in schema and len(instance) > schema["maxItems"]:
            errors.append(f"{path}: maxItems")
        if schema.get("uniqueItems"):
            encoded = [json.dumps(item, sort_keys=True) for item in instance]
            if len(encoded) != len(set(encoded)):
                errors.append(f"{path}: uniqueItems")
        if "items" in schema:
            for index, item in enumerate(instance):
                _validate(item, schema["items"], root, f"{path}[{index}]", errors)
    if isinstance(instance, dict):
        props = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extra = sorted(set(instance) - set(props))
            if extra:
                errors.append(f"{path}: unexpected {extra}")
        for key, sub in props.items():
            if key in instance:
                _validate(instance[key], sub, root, f"{path}.{key}", errors)
        for key in schema.get("required", ()):
            if key not in instance:
                errors.append(f"{path}: missing {key}")
    if "if" in schema:
        nested = []
        _validate(instance, schema["if"], root, path, nested)
        if not nested and "then" in schema:
            _validate(instance, schema["then"], root, path, errors)


def validate_manifest(instance: dict, schema: dict | None = None) -> None:
    root = _load_schema() if schema is None else schema
    errors: list[str] = []
    _validate(instance, root, root, "$", errors)
    if errors:
        raise ValueError("manifest: " + "; ".join(errors))


def build_manifest(*, producer: str, game_id: str, commit: str, seed: int, seat: int,
                   rounds: int, round_frames: int, delay: int, action_repeat: int,
                   input_sync, characters: list[str], max_hp: list[int], checkpoint: dict,
                   opponent: dict, search, files: dict, captures: list[str],
                   behavior_decoding: str) -> dict:
    if rounds * round_frames < 1:
        raise ValueError("frame bound must be positive")
    document = {
        "format": "tal-probe-v1",
        "format_version": 1,
        "rebuild": "pinned_init_and_issued_keys",
        "captures": list(captures),
        "producer": producer,
        "game_id": game_id,
        "commit": commit,
        "seed": int(seed),
        "seat": int(seat),
        "rounds": int(rounds),
        "round_frames": int(round_frames),
        "delay": int(delay),
        "action_repeat": int(action_repeat),
        "input_sync": input_sync,
        "characters": list(characters),
        "max_hp": [int(value) for value in max_hp],
        "checkpoint": {
            "path": checkpoint["path"],
            "sha256": checkpoint["sha256"],
            "sidecar_sha256": checkpoint["sidecar_sha256"],
            "obs_spec": checkpoint["obs_spec"],
            "decoding": checkpoint["decoding"],
            "abi": checkpoint["abi"],
        },
        "opponent": opponent,
        "search": search,
        "files": files,
        "behavior_decoding": behavior_decoding,
    }
    validate_manifest(document)
    return document


def wait_until_ready(proc, timeout):
    ready = threading.Event()

    def pump():
        for line in proc.stderr:
            sys.stderr.write(line)
            if "Waiting to launch a game" in line:
                ready.set()

    threading.Thread(target=pump, daemon=True).start()
    deadline = time.monotonic() + timeout
    while not ready.wait(0.25):
        if proc.poll() is not None:
            raise SystemExit(f"game exited with status {proc.returncode} before it was ready")
        if time.monotonic() > deadline:
            raise SystemExit(f"game was not ready within {timeout} s")


async def play(port, c1, c2, p1, p2, timeout):
    gateway = Gateway("127.0.0.1", port)
    gateway.register_ai(p1.name(), p1)
    gateway.register_ai(p2.name(), p2)
    try:
        await asyncio.wait_for(gateway.run_game([c1, c2], [p1.name(), p2.name()], 1), timeout)
    finally:
        await gateway.close_game()


def gzip_file(src: Path, dest: Path) -> None:
    with src.open("rb") as raw, gzip.open(dest, "wb", compresslevel=9) as out:
        shutil.copyfileobj(raw, out)
    src.unlink()


def gzip_deterministic(src: Path, dest: Path) -> None:
    """gzip with mtime 0 and no stored filename, then remove src."""
    payload = src.read_bytes()
    with dest.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0, compresslevel=9) as packed:
            packed.write(payload)
    src.unlink()


def _search_block(args, seed: int):
    if getattr(args, "no_search", False) or not getattr(args, "search", None):
        return None
    parts = [int(part) for part in str(args.search).split(",")]
    if len(parts) != 3:
        raise ValueError(f"search must be K,N,H, not {args.search!r}")
    return {
        "k": parts[0], "n": parts[1], "h": parts[2],
        "honest": int(args.honest), "threads": int(args.search_threads),
        "lead": int(args.search_lead), "seed": int(seed),
    }


def _frame_bound(args) -> int:
    bound = int(args.rounds) * int(args.round_frames)
    limit = getattr(args, "max_frames", None)
    if limit is None:
        limit = bound
    if int(limit) < bound:
        raise ValueError(f"max_frames {limit} is below rounds*round_frames ({bound})")
    return int(limit)


def prepare_bridge(args, seed: int) -> tuple[dict, dict]:
    """Hash and reject bad metadata before Java or env_eval starts."""
    checkpoint = checkpoint_identity(Path(args.weights))
    opponent = checkpoint_identity(Path(args.opponent_weights))
    behavior = getattr(args, "behavior_decoding", None) or checkpoint["decoding"]
    _require_decoding(checkpoint, behavior)
    _frame_bound(args)
    games = getattr(args, "max_games", 1)
    if isinstance(games, bool) or not isinstance(games, int) or games < 1:
        raise ValueError(f"max_games must be a positive integer, not {games!r}")
    return checkpoint, opponent


def record_one(out_dir: Path, args, seed: int) -> None:
    checkpoint, opponent_id = prepare_bridge(args, seed)
    commit = _commit(getattr(args, "commit", None))
    behavior = getattr(args, "behavior_decoding", None) or checkpoint["decoding"]
    search = _search_block(args, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    agent_path = out_dir / "agent.json"
    java_path = out_dir / "java_log.json"
    cmd = [str(ROOT / "tools/run_java.sh"), "--port", str(args.port), "--rounds", str(args.rounds),
           "--frames", str(args.round_frames)]
    lock_path = LOG_DIR / ".fixture_gen.lock"
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with lock_path.open("w") as lock_file:
        fcntl.flock(lock_file, fcntl.LOCK_EX)
        before = set(REPLAY_DIR.glob("*.json")) if REPLAY_DIR.exists() else set()
        proc = subprocess.Popen(cmd, cwd=ROOT, stderr=subprocess.PIPE, text=True)
        try:
            wait_until_ready(proc, 120)
            search_engine = Engine()
            greedy_engine = Engine()
            search_policy = CheckpointPolicy(args.weights, search_engine, seed)
            greedy_policy = CheckpointPolicy(args.opponent_weights, greedy_engine, seed + 1)
            played_search = None if search is None else args.search
            search_agent = PufferAgent(
                search_policy, search_engine, args.round_frames, record=str(agent_path),
                search=played_search, honest=args.honest, search_threads=args.search_threads,
                search_lead=args.search_lead, search_seed=seed, record_diag=True, rounds=args.rounds,
                name="PufferAgent" if args.seat == 0 else "PufferOpponent",
                opponent={
                    "kind": "checkpoint",
                    "path": opponent_id["path"],
                    "sha256": opponent_id["sha256"],
                },
                record_max_frames=_frame_bound(args),
                record_max_games=int(getattr(args, "max_games", 1)),
                delay=int(getattr(args, "delay", 14)))
            greedy = PufferAgent(
                greedy_policy, greedy_engine, args.round_frames, search_seed=seed + 1,
                rounds=args.rounds,
                name="PufferOpponent" if args.seat == 0 else "PufferAgent")
            p1, p2 = (search_agent, greedy) if args.seat == 0 else (greedy, search_agent)
            asyncio.run(play(args.port, args.c1, args.c2, p1, p2, args.timeout))
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
        new = list(set(REPLAY_DIR.glob("*.json")) - before)
        if len(new) != 1:
            raise SystemExit(f"expected one new Java replay log, found {len(new)}")
        shutil.move(str(new[0]), java_path)
        dat = new[0].with_suffix(".dat")
        if dat.exists():
            dat.unlink()
        fcntl.flock(lock_file, fcntl.LOCK_UN)
    if not agent_path.exists():
        raise SystemExit("bridge produced no recording")
    meta = {
        "seed": seed,
        "seat": args.seat,
        "search": None if getattr(args, "no_search", False) else args.search,
        "honest": args.honest,
        "threads": args.search_threads,
        "search_lead": args.search_lead,
        "weights": args.weights,
        "opponent_weights": args.opponent_weights,
        "c1": args.c1,
        "c2": args.c2,
        "rounds": args.rounds,
        "round_frames": args.round_frames,
        "delay": int(getattr(args, "delay", 14)),
        "behavior_decoding": behavior,
        "commit": commit,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    gzip_file(agent_path, out_dir / "agent.json.gz")
    gzip_file(java_path, out_dir / "java_log.json.gz")
    manifest = build_manifest(
        producer="bridge_record",
        game_id=getattr(args, "game_id", None) or f"bridge-seat{args.seat}-seed{seed}",
        commit=commit,
        seed=seed,
        seat=args.seat,
        rounds=args.rounds,
        round_frames=args.round_frames,
        delay=int(getattr(args, "delay", 14)),
        action_repeat=4,
        input_sync=True,
        characters=[args.c1, args.c2],
        max_hp=[400, 400],
        checkpoint=checkpoint,
        opponent={
            "kind": "checkpoint",
            "path": opponent_id["path"],
            "sha256": opponent_id["sha256"],
            "sidecar_sha256": opponent_id["sidecar_sha256"],
            "obs_spec": opponent_id["obs_spec"],
            "decoding": opponent_id["decoding"],
            "abi": opponent_id["abi"],
        },
        search=search,
        files={"meta": "meta.json", "agent": "agent.json.gz", "java_log": "java_log.json.gz"},
        captures=["bridge_diag", "simulator_keys"],
        behavior_decoding=behavior,
    )
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def env_eval_command(*, binary: Path, weights: Path, seed: int, seat: int, rounds: int,
                     round_frames: int, delay: int, action_repeat: int, c1: str, c2: str,
                     bot: int | None, opponent_weights: Path | None, trace: Path | None) -> list[str]:
    command = [
        str(binary), "--episodes", "1", "--seed", str(int(seed) & 0xFFFFFFFF),
        "--c1", c1, "--c2", c2, "--policy", "checkpoint", "--weights", str(weights),
        "--rounds", str(rounds), "--round-frames", str(round_frames),
        "--delay", str(delay), "--action-repeat", str(action_repeat),
        "--seat", str(seat), "--policy-cadence", "frame",
    ]
    if bot is not None:
        command += ["--bot", str(bot)]
    if opponent_weights is not None:
        command += ["--opponent-weights", str(opponent_weights)]
    if trace is not None:
        command += ["--trace", str(trace), "--trace-episodes", "1"]
    return command


def run_env_eval(command: list[str]) -> tuple[str, float]:
    started = time.perf_counter()
    environment = os.environ | {"LD_LIBRARY_PATH": str(RAYLIB)}
    completed = subprocess.run(command, cwd=ROOT, check=False, text=True, capture_output=True, env=environment)
    elapsed = time.perf_counter() - started
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip().splitlines()
        tail = detail[-1] if detail else "no stderr"
        raise RuntimeError(f"env_eval exited {completed.returncode}: {tail}")
    return completed.stdout, elapsed


def capture_simulator(out_dir: Path, *, weights: Path, seed: int, seat: int, commit: str,
                      rounds: int, round_frames: int, delay: int, action_repeat: int,
                      c1: str, c2: str, behavior_decoding: str, bot: int | None = None,
                      opponent_weights: Path | None = None, game_id: str, max_frames: int | None = None,
                      binary: Path | None = None) -> dict:
    """Hash the checkpoint, then run env_eval --trace and write the manifest.

    The seeded draw is seed XOR the env_eval salts. It is written to draw.json
    because manifest.schema.json rejects unknown keys.
    """
    weights = Path(weights)
    checkpoint = checkpoint_identity(weights)
    _require_decoding(checkpoint, behavior_decoding)
    bound = int(rounds) * int(round_frames)
    if bound < 1:
        raise ValueError("frame bound must be positive")
    if max_frames is not None and int(max_frames) < bound:
        raise ValueError(f"max_frames {max_frames} is below rounds*round_frames ({bound})")
    if (bot is None) == (opponent_weights is None):
        raise ValueError("a simulator capture needs a bot or an opponent checkpoint, not both")
    opponent_id = None
    if opponent_weights is not None:
        opponent_id = checkpoint_identity(Path(opponent_weights))
        opponent = {
            "kind": "checkpoint",
            "path": opponent_id["path"],
            "sha256": opponent_id["sha256"],
            "sidecar_sha256": opponent_id["sidecar_sha256"],
            "obs_spec": opponent_id["obs_spec"],
            "decoding": opponent_id["decoding"],
            "abi": opponent_id["abi"],
        }
    else:
        opponent = {"kind": "bot", "level": int(bot)}
    draws = sample_draw_seeds(seed)
    binary = Path(binary) if binary is not None else ENV_EVAL
    if not binary.is_file():
        raise ValueError(f"missing env_eval binary {binary}")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_trace = out_dir / "sim_trace.json"
    packed_trace = out_dir / "sim_trace.json.gz"
    command = env_eval_command(
        binary=binary, weights=weights, seed=seed, seat=seat, rounds=rounds,
        round_frames=round_frames, delay=delay, action_repeat=action_repeat,
        c1=c1, c2=c2, bot=bot, opponent_weights=Path(opponent_weights) if opponent_weights else None,
        trace=raw_trace)
    stdout, elapsed = run_env_eval(command)
    if not raw_trace.is_file():
        raise RuntimeError(f"env_eval wrote no trace at {raw_trace}")
    header = json.loads(raw_trace.read_text(encoding="utf-8"))
    gzip_deterministic(raw_trace, packed_trace)
    names = header["character_names"]
    hp = header["max_hp"]
    manifest = build_manifest(
        producer="env_eval",
        game_id=game_id,
        commit=commit,
        seed=int(seed) & 0xFFFFFFFF,
        seat=seat,
        rounds=rounds,
        round_frames=round_frames,
        delay=delay,
        action_repeat=action_repeat,
        input_sync=None,
        characters=[names["P1"], names["P2"]],
        max_hp=[int(hp["P1"]), int(hp["P2"])],
        checkpoint=checkpoint,
        opponent=opponent,
        search=None,
        files={"sim_trace": "sim_trace.json.gz"},
        captures=["simulator_keys"],
        behavior_decoding=behavior_decoding,
    )
    draw = dict(draws)
    draw["privileged"] = True
    (out_dir / "draw.json").write_text(json.dumps(draw, indent=2) + "\n", encoding="utf-8")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return {
        "manifest": manifest,
        "draws": draws,
        "stdout": stdout,
        "seconds": elapsed,
        "trace_bytes": packed_trace.stat().st_size,
        "trace_sha256": sha256_file(packed_trace),
        "trace_path": packed_trace,
        "command": command,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seat", type=int, choices=(0, 1), required=True)
    parser.add_argument("--seeds", default="1")
    parser.add_argument("--weights", default=DEFAULT_SEARCH)
    parser.add_argument("--opponent-weights", default=None)
    parser.add_argument("--search", default="3,4,16")
    parser.add_argument("--no-search", action="store_true")
    parser.add_argument("--capture-sim", action="store_true")
    parser.add_argument("--bot", type=int, default=None)
    parser.add_argument("--delay", type=int, default=14)
    parser.add_argument("--action-repeat", type=int, default=4)
    parser.add_argument("--behavior-decoding", default=None)
    parser.add_argument("--commit", default=None)
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--max-games", type=int, default=1)
    parser.add_argument("--game-id", default=None)
    parser.add_argument("--honest", type=int, default=4)
    parser.add_argument("--search-threads", type=int, default=4)
    parser.add_argument("--search-lead", type=int, default=0,
                        help="Task 8.10e: start the search this many frames before the decision.")
    parser.add_argument("--c1", default="ZEN")
    parser.add_argument("--c2", default="ZEN")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--round-frames", type=int, default=3600)
    parser.add_argument("--port", type=int, default=31431)
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if not args.capture_sim and args.opponent_weights is None:
        args.opponent_weights = DEFAULT_GREEDY
    seeds = [int(part) for part in args.seeds.split(",") if part]
    for seed in seeds:
        dest = args.out / f"seat{args.seat}-seed{seed}"
        if args.capture_sim:
            if (dest / "manifest.json").exists() and not args.force:
                print(f"keep {dest}", file=sys.stderr)
                continue
            behavior = args.behavior_decoding
            if behavior is None:
                behavior = checkpoint_identity(Path(args.weights))["decoding"]
            game_id = args.game_id or f"sim-seat{args.seat}-seed{seed}"
            capture_simulator(
                dest, weights=Path(args.weights), seed=seed, seat=args.seat,
                commit=_commit(args.commit), rounds=args.rounds, round_frames=args.round_frames,
                delay=args.delay, action_repeat=args.action_repeat, c1=args.c1, c2=args.c2,
                behavior_decoding=behavior, bot=args.bot,
                opponent_weights=Path(args.opponent_weights) if args.opponent_weights else None,
                game_id=game_id, max_frames=args.max_frames)
            print(f"wrote {dest}", file=sys.stderr)
            continue
        if (dest / "agent.json.gz").exists() and not args.force:
            print(f"keep {dest}", file=sys.stderr)
            continue
        print(f"record seat {args.seat} seed {seed}", file=sys.stderr)
        record_one(dest, args, seed)
        print(f"wrote {dest}", file=sys.stderr)


if __name__ == "__main__":
    main()
