#!/usr/bin/env python3
"""Task 8.10d. Twin one bridge record against env_eval episode 0.

The record is one Java match (java_log.json.gz plus the search agent's
agent.json.gz). env_eval replays the same weights, opponent, seat, seed
and search flags for one episode and writes a trace. Frame labels are
Java's: the key returned at call t is on frame t+1 of the match, and
frame 0 of a later round is the previous round's last returned key.

The first difference is either a key (name the player) or a state field
under keys that already agree. Exit 0 when the logs match to the end.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import diff_log  # noqa: E402
import eval as eval_mod  # noqa: E402

KEY_FIELDS = ("key_a", "key_b", "key_c", "key_up", "key_down", "key_left", "key_right")
KEY_BITS = {"key_a": 1, "key_b": 2, "key_c": 4, "key_up": 8, "key_down": 16, "key_left": 32, "key_right": 64}
PLAYERS = ("P1", "P2")


def key_mask(frame: dict, player: str) -> int:
    body = frame.get(player) or {}
    mask = 0
    for name, bit in KEY_BITS.items():
        if body.get(name):
            mask |= bit
    return mask


def without_keys(frame: dict) -> dict:
    copied = json.loads(json.dumps(frame))
    for player in PLAYERS:
        body = copied.get(player)
        if isinstance(body, dict):
            for name in KEY_FIELDS:
                body.pop(name, None)
    return copied


def producing_call(round_index: int, frame: int, round_frames: int) -> int | None:
    """Call whose returned key Java applies on this frame. None on match frame 0."""
    if frame == 0 and round_index == 0:
        return None
    if frame == 0:
        return round_index * round_frames - 1
    return round_index * round_frames + frame - 1


def load_agent_calls(path: Path) -> list[dict]:
    payload = diff_log.load_json(path)
    calls = payload.get("calls") if isinstance(payload, dict) else None
    if not isinstance(calls, list):
        raise SystemExit(f"{path} has no calls list")
    return [row for row in calls if isinstance(row, dict) and "key" in row]


def first_split(java: dict, c_log: dict) -> dict | None:
    java_rounds = java.get("rounds") or []
    c_rounds = c_log.get("rounds") or []
    if len(java_rounds) != len(c_rounds):
        return {"kind": "length", "where": "rounds",
                "java": len(java_rounds), "c": len(c_rounds)}
    for round_index, (java_round, c_round) in enumerate(zip(java_rounds, c_rounds)):
        shared = min(len(java_round), len(c_round))
        for frame_index, (java_frame, c_frame) in enumerate(
                zip(java_round[:shared], c_round[:shared])):
            key_players = [player for player in PLAYERS
                           if key_mask(java_frame, player) != key_mask(c_frame, player)]
            state = diff_log.differences(without_keys(java_frame), without_keys(c_frame))
            if not key_players and not state:
                continue
            number = java_frame.get("current_frame", frame_index)
            return {
                "kind": "key" if key_players else "state",
                "round": round_index + 1,
                "frame": number,
                "frame_index": frame_index,
                "players": key_players,
                "keys": {player: {"java": key_mask(java_frame, player),
                                  "c": key_mask(c_frame, player)}
                         for player in key_players},
                "state": state[:8],
                "state_count": len(state),
            }
        if len(java_round) != len(c_round):
            return {"kind": "length", "round": round_index + 1,
                    "java": len(java_round), "c": len(c_round)}
    return None


def agent_at(calls: list[dict], call: int | None) -> dict | None:
    if call is None:
        return None
    for row in calls:
        if row.get("call") == call:
            return row
    return None


def report(meta: dict, split: dict | None, calls: list[dict], frames: int) -> int:
    seat = meta["seat"]
    seed = meta["seed"]
    label = f"seat {seat} seed {seed}"
    if split is None:
        print(f"{label}: MATCH {frames} frames")
        return 0
    if split["kind"] == "length":
        print(f"{label}: first divergence length {split}")
        return 1
    kind = "key" if split["kind"] == "key" else "state under the same applied keys"
    print(f"{label}: first divergence round {split['round']} frame {split['frame']} ({kind})")
    if split["players"]:
        search_player = "P1" if seat == 0 else "P2"
        for player in split["players"]:
            role = "search" if player == search_player else "greedy"
            keys = split["keys"][player]
            print(f"  {player} ({role}) key java={keys['java']} c={keys['c']}")
        call = producing_call(split["round"] - 1, split["frame"], meta["round_frames"])
        row = agent_at(calls, call)
        print(f"  producing call {call}")
        if row is None:
            print("  bridge record has no row for that call")
        else:
            search_key = split["keys"].get(search_player)
            recorded = row.get("key")
            print(f"  bridge search key at call {recorded} "
                  f"action {row.get('action')} decision {row.get('decision')} "
                  f"empty {row.get('empty')} delayed_frame {row.get('delayed_frame')} "
                  f"policy_rng {row.get('policy_rng')} mask {row.get('mask')} "
                  f"own_key {row.get('own_key')} ctrl {row.get('ctrl')}")
            if search_key is not None:
                print(f"  recorded search key vs java {recorded == search_key['java']} "
                      f"vs c {recorded == search_key['c']}")
    if split["state"]:
        print(f"  state fields ({split['state_count']}):")
        for line in split["state"]:
            print(f"    {line}")
    return 1


def env_eval_trace(binary: Path, meta: dict, trace: Path) -> None:
    command = [
        str(binary), "--policy", "checkpoint",
        "--weights", meta["weights"],
        "--opponent-weights", meta["opponent_weights"],
        "--episodes", "1", "--seed", str(meta["seed"]),
        "--seat", str(meta["seat"]),
        "--c1", meta["c1"], "--c2", meta["c2"],
        "--rounds", str(meta["rounds"]),
        "--round-frames", str(meta["round_frames"]),
        "--search", meta["search"],
        "--honest", str(meta["honest"]),
        "--honest-proto",
        "--search-threads", str(meta["threads"]),
        "--policy-cadence", "frame",
        "--java-round-start", "1",
        "--trace", str(trace),
    ]
    lead = int(meta.get("search_lead", 0))
    if lead > 0:
        command += ["--search-lead", str(lead)]
    environment = os.environ | {"LD_LIBRARY_PATH": str(eval_mod.RAYLIB)}
    subprocess.run(command, cwd=ROOT, check=True, env=environment)


def twin_one(record: Path, binary: Path, reuse: bool) -> int:
    meta_path = record / "meta.json"
    java_path = record / "java_log.json.gz"
    agent_path = record / "agent.json.gz"
    for path in (meta_path, java_path, agent_path):
        if not path.exists():
            raise SystemExit(f"missing {path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    trace = record / "env_eval_trace.json"
    if not reuse or not trace.exists():
        env_eval_trace(binary, meta, trace)
    java = diff_log.load_json(java_path)
    c_log = diff_log.load_json(trace)
    split = first_split(java, c_log)
    frames = sum(len(round_) for round_ in java.get("rounds") or [])
    return report(meta, split, load_agent_calls(agent_path), frames)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--binary", type=Path, default=ROOT / "engine/build/env_eval")
    parser.add_argument("--reuse", action="store_true",
                        help="keep an existing env_eval_trace.json")
    args = parser.parse_args(argv)
    status = 0
    for record in args.records:
        status |= twin_one(record, args.binary, args.reuse)
    return status


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
