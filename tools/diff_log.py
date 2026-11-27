#!/usr/bin/env python3
"""Compare FightingICE Java and C logs and report the first divergence."""
import argparse
import gzip
import json
from pathlib import Path
import sys

IGNORED_FIELDS = {"identifier", "_extra", "_delayed", "_decision"}
KEY_FIELDS = (("key_a", "A"), ("key_b", "B"), ("key_c", "C"),
              ("key_up", "U"), ("key_down", "D"), ("key_left", "L"),
              ("key_right", "R"))

def open_text(path):
    return gzip.open(path, "rt", encoding="utf-8") if str(path).endswith(".gz") else open(path, encoding="utf-8")

def load_json(path):
    with open_text(path) as stream:
        return json.load(stream)

def load_jsonl(path):
    with open_text(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]

def differences(expected, actual, path=""):
    """Return every difference below path, excluding C-only observer fields."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        found = []
        for key in sorted((set(expected) | set(actual)) - IGNORED_FIELDS):
            item_path = f"{path}.{key}" if path else key
            if key not in expected:
                found.append(f"{item_path}: java=<missing> c={actual[key]!r}")
            elif key not in actual:
                found.append(f"{item_path}: java={expected[key]!r} c=<missing>")
            else:
                found.extend(differences(expected[key], actual[key], item_path))
        return found
    if isinstance(expected, list) and isinstance(actual, list):
        found = []
        if len(expected) != len(actual):
            found.append(f"{path}: java length {len(expected)} c length {len(actual)}")
        for index, (left, right) in enumerate(zip(expected, actual)):
            found.extend(differences(left, right, f"{path}[{index}]"))
        return found
    return [] if expected == actual else [f"{path}: java={expected!r} c={actual!r}"]

def key_text(frame):
    return " ".join("".join(letter for field, letter in KEY_FIELDS if frame[player].get(field, False)) or "-" for player in ("P1", "P2"))

def print_context(java_round, c_round, frame_index):
    for index in range(max(0, frame_index - 5), frame_index + 1):
        frame = java_round[index]
        print(f"keys {frame['current_frame']}: {key_text(frame)}")
    for player in ("P1", "P2"):
        if frame_index > 0:
            print(f"java {player} @{frame_index - 1}: {json.dumps(java_round[frame_index - 1][player], sort_keys=True)}")
            print(f"c    {player} @{frame_index - 1}: {json.dumps(c_round[frame_index - 1][player], sort_keys=True)}")
        print(f"java {player} @{frame_index}: {json.dumps(java_round[frame_index][player], sort_keys=True)}")
        print(f"c    {player} @{frame_index}: {json.dumps(c_round[frame_index][player], sort_keys=True)}")

def compare_logs(java, c_log):
    for field in ("max_hp", "character_names", "stage_size"):
        found = differences(java.get(field), c_log.get(field), field)
        if found:
            print("FIRST DIVERGENCE metadata")
            print("\n".join(f"  {line}" for line in found))
            return False, 0, 0
    java_rounds, c_rounds = java.get("rounds"), c_log.get("rounds")
    if not isinstance(java_rounds, list) or not isinstance(c_rounds, list):
        print("FIRST DIVERGENCE rounds: both logs require a rounds list")
        return False, 0, 0
    if len(java_rounds) != len(c_rounds):
        print(f"FIRST DIVERGENCE rounds: java length {len(java_rounds)} c length {len(c_rounds)}")
        return False, 0, 0
    total = 0
    for round_index, (java_round, c_round) in enumerate(zip(java_rounds, c_rounds), 1):
        if len(java_round) != len(c_round):
            print(f"FIRST DIVERGENCE round {round_index}: java frames {len(java_round)} c frames {len(c_round)}")
            return False, round_index, total
        for frame_index, (java_frame, c_frame) in enumerate(zip(java_round, c_round)):
            found = differences(java_frame, c_frame)
            if found:
                number = java_frame.get("current_frame", frame_index)
                print(f"FIRST DIVERGENCE round {round_index} frame {number}")
                print("\n".join(f"  {line}" for line in found))
                print_context(java_round, c_round, frame_index)
                return False, round_index, total
            total += 1
    return True, len(java_rounds), total

def agent_file(root, player):
    plain = root / f"agent_{player}.jsonl"
    return plain if plain.exists() else plain.with_suffix(".jsonl.gz")

def compare_agents(c_log, root):
    """Compare pyftg observations and return the number of live delayed views.

    Trimmed records intentionally omit ``non_delayed``.  They still carry the
    delayed observation needed by F3, so retain the delayed comparison while
    skipping the C-only non-delayed diagnostic fields in that case.
    """
    rounds = c_log.get("rounds", [])
    delayed_count = 0
    for player, index in (("P1", 0), ("P2", 1)):
        path = agent_file(root, player)
        if not path.exists():
            print(f"FIRST DIVERGENCE agent {player}: missing {path}")
            return False, delayed_count
        for record in load_jsonl(path):
            if "call" not in record:
                continue
            rn, fn = record.get("nd_round"), record.get("nd_frame")
            if not isinstance(rn, int) or not isinstance(fn, int) or rn < 1 or rn > len(rounds) or fn < 0 or fn >= len(rounds[rn - 1]):
                print(f"FIRST DIVERGENCE agent {player} call {record.get('call')}: missing C frame R{rn} F{fn}")
                return False, delayed_count
            c_frame = rounds[rn - 1][fn]
            extra = c_frame.get(player, {}).get("_extra")
            if not isinstance(extra, dict):
                print(f"FIRST DIVERGENCE agent {player} R{rn} F{fn}: C log lacks {player}._extra")
                return False, delayed_count
            delayed = record.get("delayed") or {}
            expected_delayed = {"empty": delayed.get("empty_flag"), "frame": delayed.get("current_frame_number")}
            if not delayed.get("empty_flag"):
                expected_frame = fn - 14
                if c_frame.get("_delayed", {}).get("frame") != expected_frame:
                    print(f"FIRST DIVERGENCE agent {player} R{rn} F{fn}: "
                          f"C delayed frame {c_frame.get('_delayed', {}).get('frame')!r}, expected {expected_frame}")
                    return False, delayed_count
                delayed_chars = delayed.get("character_data") or []
                if len(delayed_chars) != 2:
                    print(f"FIRST DIVERGENCE agent {player} R{rn} F{fn}: agent delayed character_data is incomplete")
                    return False, delayed_count
                expected_delayed["characters"] = {"P1": delayed_chars[0], "P2": delayed_chars[1]}
                delayed_count += 1
            found = []
            non_delayed = record.get("non_delayed")
            if non_delayed is not None:
                chars = non_delayed.get("character_data") or []
                if len(chars) <= index or chars[index] is None:
                    print(f"FIRST DIVERGENCE agent {player} R{rn} F{fn}: agent lacks character_data[{index}]")
                    return False, delayed_count
                observed = chars[index]
                attack = observed.get("attack_data") or {}
                expected_extra = {
                    "control": observed.get("control"),
                    "hit_confirm": observed.get("hit_confirm"),
                    "hit_count": observed.get("hit_count"),
                    "last_hit_frame": observed.get("last_hit_frame"),
                    "attack_current_frame": -1 if attack.get("empty_flag") else attack.get("current_frame"),
                }
                found.extend(differences(expected_extra, extra, f"{player}._extra"))
            found.extend(differences(expected_delayed, c_frame.get("_delayed"), "_delayed"))
            if found:
                print(f"FIRST DIVERGENCE agent {player} R{rn} F{fn}")
                print("\n".join(f"  {line}" for line in found))
                return False, delayed_count
    return True, delayed_count

def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("java_log")
    parser.add_argument("c_log")
    parser.add_argument("--agent-dir", type=Path)
    args = parser.parse_args(argv)
    matched, rounds, frames = compare_logs(load_json(args.java_log), load_json(args.c_log))
    if not matched:
        return 1
    delayed_views = 0
    if args.agent_dir is not None:
        agents_match, delayed_views = compare_agents(load_json(args.c_log), args.agent_dir)
        if not agents_match:
            return 1
    suffix = f", {delayed_views} delayed views" if args.agent_dir is not None else ""
    print(f"MATCH {rounds} rounds, {frames} frames{suffix}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
