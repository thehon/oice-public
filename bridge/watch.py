#!/usr/bin/env python3
"""Launch a reproducible random PufferAgent match through pyftg."""
from __future__ import annotations
import argparse
import asyncio
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

from pyftg.socket.aio.gateway import Gateway

from bridge.agent import PufferAgent
from bridge.policy import CheckpointPolicy, RandomPolicy, resolve_checkpoint
from bridge.fice import Engine

ROOT = Path(__file__).resolve().parents[1]
# Keys a shipping sidecar may record (experiment 9.0r). A sidecar that
# names any of them is a named search config: a flag it does not name is
# refused, and a named value must match. A sidecar that names none of
# them leaves the command line free, which is every checkpoint written
# before that record existed.
SEARCH_SIDECAR_KEYS = ("search", "honest", "search_threads", "search_lead")


async def play(port, c1, c2, opponent, games, agent, opponent_agent=None):
    gateway = Gateway("127.0.0.1", port)
    gateway.register_ai(agent.name(), agent)
    players = [agent.name(), opponent]
    if opponent_agent is not None:
        gateway.register_ai(opponent_agent.name(), opponent_agent)
        players = [agent.name(), opponent_agent.name()]
    try:
        await asyncio.wait_for(gateway.run_game([c1, c2], players, games), 180)
    finally:
        await gateway.close_game()


def wait_until_ready(proc, timeout):
    # The port opens before the game scene accepts run requests; a request sent in that gap is refused and
    # pyftg then waits forever. A fixed sleep hid this on the VM; windowed start on macOS takes far longer.
    ready = threading.Event()

    def pump():
        for line in proc.stderr:
            sys.stderr.write(line)
            if "Waiting to launch a game" in line: ready.set()

    threading.Thread(target=pump, daemon=True).start()
    deadline = time.monotonic() + timeout
    while not ready.wait(0.25):
        if proc.poll() is not None:
            raise SystemExit(f"game exited with status {proc.returncode} before it was ready")
        if time.monotonic() > deadline:
            raise SystemExit(f"game was not ready within {timeout} s")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser()
    p.add_argument("--c1", default="ZEN"); p.add_argument("--c2", default="ZEN")
    p.add_argument("--opponent", default="MctsAi23i", choices=("MctsAi23i", "MctsAiZoning", "Keyboard", "Random"))
    p.add_argument("--games", type=int, default=1); p.add_argument("--seed", type=int, default=1)
    p.add_argument("--round-frames", type=int, default=3600); p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--port", type=int, default=31415); p.add_argument("--window", action="store_true")
    p.add_argument("--record")
    p.add_argument("--policy-cadence", default="frame", choices=("decision", "frame"),
                   help="frame observes every frame and acts once per decision; decision is the old bridge")
    p.add_argument("--policy", default="random", choices=("random", "checkpoint"))
    p.add_argument("--weights", default=None,
                    help='required for --policy checkpoint; a .bin path, or the literal "latest"')
    p.add_argument("--search", default=None,
                   help="Task 8.10b: K,N,H for fice_search behind this agent. Requires --policy checkpoint.")
    p.add_argument("--honest", type=int, default=1,
                   help="Task 8.10b: particle count P. Must be >= 1 and <= N.")
    p.add_argument("--search-threads", type=int, default=1)
    p.add_argument("--search-lead", type=int, default=0,
                   help="Task 8.10e: start the search this many frames before the decision.")
    p.add_argument("--opponent-weights", default=None,
                   help="Task 8.10b: a second checkpoint plays seat 2 instead of a jar AI.")
    p.add_argument("--opponent-search", default=None,
                   help="Task 8.10b: K,N,H for the opponent checkpoint. Requires --opponent-weights.")
    return p


def search_flagged(args) -> dict:
    """Search settings that differ from the parser defaults.

    --search and --opponent-search default to absent. The other three
    always have a value; only a non-default value is a flag the sidecar
    is asked to name.
    """
    flagged = {}
    if args.search is not None:
        flagged["search"] = args.search
    if args.honest != 1:
        flagged["honest"] = args.honest
    if args.search_threads != 1:
        flagged["search_threads"] = args.search_threads
    if args.search_lead != 0:
        flagged["search_lead"] = args.search_lead
    return flagged


def any_search_flag(args) -> bool:
    return bool(search_flagged(args) or args.opponent_search is not None)


def sidecar_path(weights: str) -> Path:
    path = Path(weights)
    if path.suffix == ".bin":
        return path.with_suffix(".json")
    return Path(str(path) + ".json")


def load_sidecar(weights: str) -> dict:
    path = sidecar_path(weights)
    if not path.is_file():
        raise SystemExit(f"missing sidecar {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit(f"{path} is not an object")
    return data


def refuse_unnamed_search(flagged: dict, sidecar: dict, label: str) -> None:
    """A sidecar that records a search config names the flags that may be set.

    One that names none of them (every checkpoint so far) accepts the
    command line. eval_bridge.py does not do this check; 9.4a asks for
    it on the desktop launcher.
    """
    if not flagged:
        return
    named = [key for key in SEARCH_SIDECAR_KEYS if key in sidecar]
    if not named:
        return
    for key, value in flagged.items():
        if key not in sidecar:
            raise SystemExit(f"{label}: search flag {key} is not named by the sidecar")
        if sidecar[key] != value:
            raise SystemExit(
                f"{label}: search flag {key}={value!r} does not match the sidecar "
                f"value {sidecar[key]!r}")


def validate_search(args, sidecar: dict | None = None, opponent_sidecar: dict | None = None) -> None:
    if args.policy == "checkpoint" and not args.weights:
        raise SystemExit("--policy checkpoint requires --weights PATH|latest")
    if any_search_flag(args) and args.policy != "checkpoint":
        raise SystemExit("search flags require --policy checkpoint")
    if args.search and not args.weights:
        raise SystemExit("--search requires --weights")
    if args.opponent_search and not args.opponent_weights:
        raise SystemExit("--opponent-search requires --opponent-weights")
    if args.search_lead < 0:
        raise SystemExit(f"search_lead must be >= 0, not {args.search_lead}")
    if args.search and args.honest < 1:
        raise SystemExit("honest must be >= 1 when search is set")
    if args.opponent_search and args.honest < 1:
        raise SystemExit("honest must be >= 1 when search is set")
    flagged = search_flagged(args)
    if flagged:
        if sidecar is None:
            sidecar = load_sidecar(resolve_checkpoint(args.weights))
        refuse_unnamed_search(flagged, sidecar, "checkpoint")
    if args.opponent_search is not None:
        opp_flagged = {"search": args.opponent_search}
        if args.honest != 1:
            opp_flagged["honest"] = args.honest
        if args.search_threads != 1:
            opp_flagged["search_threads"] = args.search_threads
        if args.search_lead != 0:
            opp_flagged["search_lead"] = args.search_lead
        if opponent_sidecar is None:
            opponent_sidecar = load_sidecar(resolve_checkpoint(args.opponent_weights))
        refuse_unnamed_search(opp_flagged, opponent_sidecar, "opponent")


def parse_args(argv=None):
    return build_parser().parse_args(argv)


def main():
    args = parse_args()
    validate_search(args)
    cmd = [str(ROOT / "tools/run_java.sh"), "--port", str(args.port), "--rounds", str(args.rounds),
           "--frames", str(args.round_frames)] + (["--window"] if args.window else [])
    proc = subprocess.Popen(cmd, cwd=ROOT, stderr=subprocess.PIPE, text=True)
    try:
        wait_until_ready(proc, 120)
        engine = Engine()
        if args.policy == "checkpoint":
            policy = CheckpointPolicy(resolve_checkpoint(args.weights), engine, args.seed)
        else:
            policy = RandomPolicy(args.seed)
        agent = PufferAgent(policy, engine, args.round_frames, record=args.record,
                            policy_cadence=args.policy_cadence, search=args.search,
                            honest=args.honest, search_threads=args.search_threads,
                            search_lead=args.search_lead, search_seed=args.seed,
                            rounds=args.rounds)
        opponent_agent = None
        opponent = args.opponent
        if args.opponent_weights:
            opp_engine = Engine()
            opp_policy = CheckpointPolicy(resolve_checkpoint(args.opponent_weights), opp_engine, args.seed + 1)
            opponent_agent = PufferAgent(
                opp_policy, opp_engine, args.round_frames, search=args.opponent_search,
                honest=args.honest, search_threads=args.search_threads,
                search_lead=args.search_lead, search_seed=args.seed + 1,
                rounds=args.rounds, name="PufferOpponent")
            opponent = opponent_agent.name()
        asyncio.run(play(args.port, args.c1, args.c2, opponent, args.games, agent, opponent_agent))
    finally:
        if proc.poll() is None: proc.kill(); proc.wait()


if __name__ == "__main__": main()
