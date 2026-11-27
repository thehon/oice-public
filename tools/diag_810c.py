#!/usr/bin/env python3
"""Task 8.10c checks: bridge-path parity, frame alignment, rebuild, rollout."""
from __future__ import annotations

import argparse
import base64
import gzip
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHARS = ROOT / "third_party/FightingICE7.1/data/characters"
sys.path.insert(0, str(ROOT / "tools"))

from diff_log import differences, load_json  # noqa: E402


def load_record(path: Path) -> dict:
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def game_dir_record(game: Path) -> tuple[dict, dict]:
    agent = game / "agent.json.gz"
    if not agent.exists():
        agent = game / "agent.json"
    java = game / "java_log.json.gz"
    if not java.exists():
        java = game / "java_log.json"
    return load_record(agent), load_json(java)


def write_replay(record: dict, dest: Path) -> None:
    diag = record["diag"]
    k, n, h = diag["search"]
    lines = [
        f"seed {diag['search_seed']}",
        f"seat {diag['seat']}",
        f"k {k}",
        f"n {n}",
        f"h {h}",
        f"p {diag['honest']}",
        f"threads {diag['threads']}",
        f"weights {diag['weights']}",
        f"chars {CHARS}",
        f"c1 {diag['c1']}",
        f"c2 {diag['c2']}",
    ]
    for call in record["calls"]:
        if call.get("round_end"):
            lines.append("R")
            continue
        wire = base64.b64decode(call["wire"])
        ctrl = call["ctrl"]
        lines.append(
            f"O {call['tick']} {call['own_key']} {ctrl['action']} {ctrl['key']} "
            f"{ctrl['phase']} {ctrl['action_repeat']} {1 if ctrl['valid'] else 0} "
            f"{int(call['policy_rng'])} {wire.hex()}"
        )
        if call.get("decision"):
            lines.append(f"D {call['action']} {call['mask']}")
    dest.write_text("\n".join(lines) + "\n", encoding="utf-8")


def ensure_env_eval() -> Path:
    import eval as eval_mod
    return eval_mod.build_env_eval()


def cmd_parity(games: list[Path], binary: Path | None, mode: str = "--search-java-replay") -> int:
    """mode --search-java-lookup-self-test swaps in a tiny checkpoint: no
    record weights needed, so the gate can run it on any checkout."""
    if binary is None:
        binary = ensure_env_eval()
    failed = 0
    env = dict(**{k: v for k, v in __import__("os").environ.items()})
    env["FICE_SEARCH_SO"] = str(ROOT / "engine/build/libfice.so")
    for game in games:
        record, _java = game_dir_record(game)
        with tempfile.TemporaryDirectory() as tmp:
            replay = Path(tmp) / "replay.txt"
            write_replay(record, replay)
            proc = subprocess.run(
                [str(binary), mode, str(replay)],
                cwd=ROOT, env=env, text=True, capture_output=True)
        if proc.returncode != 0:
            failed += 1
            sys.stderr.write(f"FAIL {game.name}\n{proc.stderr}")
        else:
            print(f"PASS {game.name} {proc.stdout.strip()}")
    return 1 if failed else 0


def rounds_of(record: dict) -> list[list[dict]]:
    rounds: list[list[dict]] = [[]]
    for call in record["calls"]:
        if call.get("round_end"):
            rounds.append([])
        else:
            rounds[-1].append(call)
    if rounds and not rounds[-1]:
        rounds.pop()
    return rounds


def cmd_align(games: list[Path]) -> int:
    """Delayed frame number against Java's current frame, both seats."""
    gaps = Counter()
    tick_gaps = Counter()
    bad_len = 0
    calls = 0
    for game in games:
        record, java = game_dir_record(game)
        seat = record["diag"]["seat"]
        paired = rounds_of(record)
        java_rounds = java["rounds"]
        if len(paired) != len(java_rounds):
            print(f"{game.name} seat {seat}: bridge rounds {len(paired)} java rounds {len(java_rounds)}")
            bad_len += 1
        for round_id, (bridge_calls, java_frames) in enumerate(zip(paired, java_rounds)):
            if len(bridge_calls) != len(java_frames):
                print(f"{game.name} round {round_id} seat {seat}: "
                      f"bridge calls {len(bridge_calls)} java frames {len(java_frames)}")
                bad_len += 1
            for call, frame in zip(bridge_calls, java_frames):
                calls += 1
                java_frame = int(frame["current_frame"])
                tick_gaps[call["tick"] - java_frame] += 1
                delayed = call.get("delayed_frame")
                if call.get("empty") or delayed is None or delayed < 0:
                    gaps["empty"] += 1
                else:
                    gaps[int(delayed) - java_frame] += 1
    print(f"align calls {calls} length_mismatches {bad_len}")
    print("tick - java_frame:", dict(tick_gaps))
    print("delayed_frame - java_frame:", dict(gaps))
    return 1 if bad_len else 0


def as_int(value) -> int:
    if isinstance(value, bool):
        return int(value)
    return int(value)


def java_attack(fighter: dict):
    attack = fighter.get("attack")
    if not isinstance(attack, dict):
        return None
    area = attack.get("hit_area") or {}
    return {
        "attack_type": as_int(attack.get("attack_type_id", 0)),
        "hit_damage": as_int(attack.get("hit_damage", 0)),
        "speed_x": as_int(attack.get("speed_x", 0)),
        "speed_y": as_int(attack.get("speed_y", 0)),
        "left": as_int(area.get("left", 0)),
        "right": as_int(area.get("right", 0)),
        "top": as_int(area.get("top", 0)),
        "bottom": as_int(area.get("bottom", 0)),
    }


def java_projectiles(frame: dict) -> list[dict]:
    found = []
    for player, name in ((0, "P1"), (1, "P2")):
        for attack in frame[name].get("projectiles") or []:
            item = java_attack({"attack": attack})
            if item is None:
                continue
            item["player"] = player
            found.append(item)
    return found


def rebuilt_projectiles(row: dict) -> list[dict]:
    found = []
    for proj in row.get("proj") or []:
        found.append({
            "player": proj["player"],
            "attack_type": proj["attack_type"],
            "hit_damage": proj["hit_damage"],
            "speed_x": proj["speed_x"],
            "speed_y": proj["speed_y"],
            "left": proj["left"],
            "right": proj["right"],
            "top": proj["top"],
            "bottom": proj["bottom"],
        })
    return found


BODY_FIELDS = (
    "x", "y", "speed_x", "speed_y", "state", "action", "remaining_frame",
    "hp", "energy", "front",
)
# On the wire, and on the delayed pyftg frame. The Java --json log does not carry them.
PROTO_ONLY = ("control", "hit_confirm", "hit_count")
# The rebuild writes these. The proto cannot carry them.
UNKNOWABLE = ("last_hit_frame", "hist", "round")


def ensure_dump() -> Path:
    binary = ROOT / "engine/build/fice_rebuild_dump"
    subprocess.run(["make", "-C", str(ROOT / "engine"), "build/fice_rebuild_dump"], check=True)
    return binary


def cmd_rebuild(games: list[Path]) -> int:
    binary = ensure_dump()
    counts = Counter()
    first = {}
    delayed_counts = Counter()
    n = 0
    for game in games:
        record, java = game_dir_record(game)
        paired = rounds_of(record)
        java_rounds = java["rounds"]
        wires = []
        targets = []
        for bridge_calls, java_frames in zip(paired, java_rounds):
            by_frame = {int(frame["current_frame"]): frame for frame in java_frames}
            for call, frame in zip(bridge_calls, java_frames):
                if not call.get("decision") or call.get("empty"):
                    continue
                delayed = call.get("delayed_frame")
                if delayed is None or delayed < 0 or delayed not in by_frame:
                    counts["no_java_frame"] += 1
                    n += 1
                    continue
                wires.append(base64.b64decode(call["wire"]).hex())
                targets.append((call, by_frame[int(delayed)], frame))
        if not wires:
            continue
        proc = subprocess.run(
            [str(binary), "--chars", str(CHARS), "--c1", "ZEN", "--c2", "ZEN"],
            input="\n".join(wires) + "\n", text=True, capture_output=True, check=True)
        rows = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        if len(rows) != len(targets):
            raise SystemExit(f"{game.name}: dump lines {len(rows)} decisions {len(targets)}")
        for row, (call, truth, _live) in zip(rows, targets):
            n += 1
            if not row.get("ok") or row.get("empty"):
                counts["rebuild_fail"] += 1
                first.setdefault("rebuild_fail", game.name)
                continue
            for name in ("P1", "P2"):
                got = row[name]
                want = truth[name]
                for field in BODY_FIELDS:
                    java_field = "remaining_frames" if field == "remaining_frame" else field
                    java_value = want.get("action_id") if field == "action" else want.get(java_field)
                    if field == "state":
                        java_value = want.get("state_id")
                    if as_int(java_value) != as_int(got[field]):
                        counts[field] += 1
                        first.setdefault(field, f"{game.name} tick {call['tick']} {name}")
                got_attack = got["attack"] if got["has_attack"] and got["attack"] and got["attack"]["attack_type"] else None
                want_attack = java_attack(want)
                if (got_attack is None) != (want_attack is None):
                    counts["attack_present"] += 1
                    first.setdefault("attack_present", f"{game.name} tick {call['tick']} {name}")
                elif got_attack is not None:
                    for field in ("attack_type", "hit_damage", "speed_x", "speed_y", "left", "right", "top", "bottom"):
                        if got_attack[field] != want_attack[field]:
                            counts[f"attack.{field}"] += 1
                            first.setdefault(f"attack.{field}", f"{game.name} tick {call['tick']} {name}")
                delayed = call.get("delayed") or {}
                characters = delayed.get("characters") or []
                index = 0 if name == "P1" else 1
                if index < len(characters):
                    seen = characters[index]
                    for field in PROTO_ONLY:
                        if as_int(seen[field]) != as_int(got[field]):
                            delayed_counts[field] += 1
                            first.setdefault(f"delayed.{field}", f"{game.name} tick {call['tick']} {name}")
                    seen_attack = seen.get("attack") or {}
                    if seen_attack.get("empty"):
                        if got["has_attack"]:
                            delayed_counts["attack_present"] += 1
                            first.setdefault("delayed.attack_present", f"{game.name} tick {call['tick']} {name}")
                    elif got["attack"]:
                        for field in ("attack_type", "hit_damage", "speed_x", "speed_y",
                                      "active", "current_frame", "left", "right", "top", "bottom"):
                            if as_int(seen_attack[field]) != as_int(got["attack"][field]):
                                delayed_counts[f"attack.{field}"] += 1
                                first.setdefault(
                                    f"delayed.attack.{field}", f"{game.name} tick {call['tick']} {name}")
            got_proj = sorted(rebuilt_projectiles(row), key=lambda item: (item["player"], item["left"], item["attack_type"]))
            want_proj = sorted(java_projectiles(truth), key=lambda item: (item["player"], item["left"], item["attack_type"]))
            if len(got_proj) != len(want_proj):
                counts["proj_count"] += 1
                first.setdefault("proj_count", f"{game.name} tick {call['tick']}")
            else:
                for got_p, want_p in zip(got_proj, want_proj):
                    for field in ("player", "attack_type", "hit_damage", "speed_x", "speed_y", "left", "right", "top", "bottom"):
                        if got_p[field] != want_p[field]:
                            counts[f"proj.{field}"] += 1
                            first.setdefault(f"proj.{field}", f"{game.name} tick {call['tick']}")
                            break
    print(f"rebuild decisions {n}")
    print("unknowable (not scored):", ", ".join(UNKNOWABLE))
    print("java-log mismatches:", dict(counts) if counts else "none")
    print("delayed-frame mismatches:", dict(delayed_counts) if delayed_counts else "none")
    if first:
        print("first:", json.dumps(first, sort_keys=True))
    return 0


def frame_faults(java_round, c_round) -> list:
    """First differing field at each index, or None when the frames match.

    One pass. A 64-frame window then reads this list instead of comparing
    the same frame once per start.
    """
    n = min(len(java_round), len(c_round))
    faults = []
    for index in range(n):
        found = differences(java_round[index], c_round[index])
        faults.append(None if not found else found[0].split(":", 1)[0])
    return faults


def window_stats(java, c_log, limit: int = 64) -> dict:
    marks = (1, 4, 16, 32, 64)
    starts = 0
    within = Counter()
    fields = Counter()
    actions = Counter()
    java_rounds = java["rounds"]
    c_rounds = c_log["rounds"]
    for java_round, c_round in zip(java_rounds, c_rounds):
        faults = frame_faults(java_round, c_round)
        n = len(faults)
        for start in range(n):
            if start + 1 >= n:
                continue
            starts += 1
            first = None
            last = min(n - 1, start + limit)
            for index in range(start + 1, last + 1):
                if faults[index] is not None:
                    first = index - start
                    fields[faults[index]] += 1
                    for name in ("P1", "P2"):
                        actions[java_round[index][name].get("action")] += 1
                    break
            for mark in marks:
                if first is not None and first <= mark:
                    within[mark] += 1
    return {"starts": starts, "within": {str(k): within[k] for k in marks},
            "fields": dict(fields.most_common(12)), "actions": dict(actions.most_common(12))}


def replay_log(java_path: Path, meta: dict, dest: Path) -> None:
    keys = dest.parent / "keys.txt"
    subprocess.run(["python3", str(ROOT / "tools/extract_keys.py"), str(java_path)],
                   check=True, stdout=keys.open("w"))
    hp = meta.get("max_hp", [400, 400])
    cmd = [
        str(ROOT / "engine/build/fice_replay"),
        "--chars", str(CHARS), "--c1", meta["c1"], "--c2", meta["c2"],
        "--frames", str(meta.get("frames", meta.get("round_frames", 3600))),
        "--rounds", str(meta.get("rounds", 3)),
        "--hp1", str(hp[0]), "--hp2", str(hp[1]),
        "--keys", str(keys), "--out", str(dest),
    ]
    subprocess.run(cmd, check=True, cwd=ROOT)


def cmd_rollout(games: list[Path]) -> int:
    subprocess.run(["make", "-C", str(ROOT / "engine"), "build/fice_replay"], check=True)
    for game in games:
        _record, java = game_dir_record(game)
        meta_path = game / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {
            "c1": "ZEN", "c2": "ZEN", "rounds": len(java["rounds"]), "round_frames": 3600,
        }
        with tempfile.TemporaryDirectory() as tmp:
            c_path = Path(tmp) / "c_log.json"
            java_path = game / "java_log.json.gz"
            if not java_path.exists():
                java_path = game / "java_log.json"
            replay_log(java_path, meta, c_path)
            stats = window_stats(java, load_json(c_path))
        starts = stats["starts"] or 1
        shares = {k: v / starts for k, v in stats["within"].items()}
        print(f"{game.name} starts {stats['starts']} share_diverged_by { {k: round(v, 4) for k, v in shares.items()} }")
        print(f"  first_fields {stats['fields']}")
        print(f"  actions {stats['actions']}")
    return 0


def cmd_fixtures() -> int:
    subprocess.run(["make", "-C", str(ROOT / "engine"), "build/fice_replay"], check=True)
    roots = sorted(p for p in (ROOT / "fixtures").glob("cov_*") if p.is_dir())
    total_starts = 0
    diverged = Counter()
    for fixture in roots:
        meta = json.loads((fixture / "meta.json").read_text(encoding="utf-8"))
        java_path = fixture / "java_log.json.gz"
        with tempfile.TemporaryDirectory() as tmp:
            c_path = Path(tmp) / "c_log.json"
            replay_log(java_path, meta, c_path)
            stats = window_stats(load_json(java_path), load_json(c_path))
        total_starts += stats["starts"]
        for key, value in stats["within"].items():
            diverged[key] += value
        if any(stats["within"].values()):
            print(f"DIVERGE {fixture.name} {stats['fields']}")
    print(f"fixtures {len(roots)} starts {total_starts} diverged_by {dict(diverged)}")
    return 1 if any(diverged.values()) else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("parity", "lookup", "align", "rebuild", "rollout", "fixtures"))
    parser.add_argument("games", nargs="*", type=Path)
    parser.add_argument("--binary", type=Path, default=None)
    args = parser.parse_intermixed_args()
    if args.command == "fixtures":
        raise SystemExit(cmd_fixtures())
    if not args.games:
        raise SystemExit("game directory required")
    if args.command == "parity":
        raise SystemExit(cmd_parity(args.games, args.binary))
    if args.command == "lookup":
        raise SystemExit(cmd_parity(args.games, args.binary, "--search-java-lookup-self-test"))
    if args.command == "align":
        raise SystemExit(cmd_align(args.games))
    if args.command == "rebuild":
        raise SystemExit(cmd_rebuild(args.games))
    raise SystemExit(cmd_rollout(args.games))


if __name__ == "__main__":
    main()
