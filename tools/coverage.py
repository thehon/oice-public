#!/usr/bin/env python3
"""Measure fixture coverage and reject regressions below a committed floor."""
import argparse
import gzip
import json
from pathlib import Path
import sys


ACTIONS = (
    "NEUTRAL", "STAND", "FORWARD_WALK", "DASH", "BACK_STEP", "CROUCH",
    "JUMP", "FOR_JUMP", "BACK_JUMP", "AIR", "STAND_GUARD", "CROUCH_GUARD",
    "AIR_GUARD", "STAND_GUARD_RECOV", "CROUCH_GUARD_RECOV", "AIR_GUARD_RECOV",
    "STAND_RECOV", "CROUCH_RECOV", "AIR_RECOV", "CHANGE_DOWN", "DOWN", "RISE",
    "LANDING", "THROW_A", "THROW_B", "THROW_HIT", "THROW_SUFFER", "STAND_A",
    "STAND_B", "CROUCH_A", "CROUCH_B", "AIR_A", "AIR_B", "AIR_DA", "AIR_DB",
    "STAND_FA", "STAND_FB", "CROUCH_FA", "CROUCH_FB", "AIR_FA", "AIR_FB",
    "AIR_UA", "AIR_UB", "STAND_D_DF_FA", "STAND_D_DF_FB", "STAND_F_D_DFA",
    "STAND_F_D_DFB", "STAND_D_DB_BA", "STAND_D_DB_BB", "AIR_D_DF_FA",
    "AIR_D_DF_FB", "AIR_F_D_DFA", "AIR_F_D_DFB", "AIR_D_DB_BA", "AIR_D_DB_BB",
    "STAND_D_DF_FC",
)
STATES = ("STAND", "CROUCH", "AIR", "DOWN")
COUNTERS = (
    "max_hit_count", "frames_hit_count_ge_4", "ko_rounds",
    "max_projectiles_in_flight", "max_concurrent_projectiles_one_side",
    "throw_hit_frames", "throw_suffer_frames", "down_frames_at_wall",
    "attack_frames", "delayed_views", "frames", "rounds", "fixtures",
)
UNREACHABLE = {
    "NEUTRAL": "round-init action is not logged (F1 quirk)",
    "AIR_GUARD_RECOV": (
        "Character.isGuard:761 maps AIR_GUARD hits to STAND_GUARD_RECOV; "
        "no pinned Java producer exists"
    ),
}
MINIMUMS = {
    "max_hit_count": 4,
    "frames_hit_count_ge_4": 1,
    "ko_rounds": 2,
    "max_projectiles_in_flight": 3,
    "throw_hit_frames": 1,
    "throw_suffer_frames": 1,
    "down_frames_at_wall": 1,
}


def open_json(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def fixture_log(root: Path) -> Path:
    plain = root / "java_log.json"
    return plain if plain.exists() else plain.with_suffix(".json.gz")


def c_log(c_log_dir: Path, root: Path) -> dict:
    path = c_log_dir / root.name / "c_log.json"
    return open_json(path) if path.exists() else {}


def empty_report() -> dict:
    return {
        "actions": {action: 0 for action in ACTIONS},
        "states": {state: 0 for state in STATES},
        **{counter: 0 for counter in COUNTERS},
    }


def delayed_views(root: Path) -> int:
    """Count non-empty recorded delayed observations shipped with a fixture."""
    total = 0
    for player in ("P1", "P2"):
        plain = root / f"agent_{player}.jsonl"
        path = plain if plain.exists() else plain.with_suffix(".jsonl.gz")
        if not path.exists():
            continue
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                delayed = record.get("delayed")
                if delayed is not None and not delayed.get("empty_flag", True):
                    total += 1
    return total


def measure(fixtures: list[Path], c_log_dir: Path) -> dict:
    report = empty_report()
    report["fixtures"] = len(fixtures)
    for root in fixtures:
        java = open_json(fixture_log(root))
        c = c_log(c_log_dir, root)
        c_rounds = c.get("rounds", [])
        report["delayed_views"] += delayed_views(root)
        report["rounds"] += len(java.get("rounds", []))
        for round_index, frames in enumerate(java.get("rounds", [])):
            report["frames"] += len(frames)
            if frames and any(frames[-1].get(player, {}).get("hp", 1) <= 0 for player in ("P1", "P2")):
                report["ko_rounds"] += 1
            for frame_index, frame in enumerate(frames):
                c_frame = c_rounds[round_index][frame_index] if round_index < len(c_rounds) and frame_index < len(c_rounds[round_index]) else {}
                for player in ("P1", "P2"):
                    fighter = frame.get(player, {})
                    action = fighter.get("action")
                    state = fighter.get("state")
                    if action in report["actions"]:
                        report["actions"][action] += 1
                    if state in report["states"]:
                        report["states"][state] += 1
                    if "attack" in fighter:
                        report["attack_frames"] += 1
                    projectiles = fighter.get("projectiles", [])
                    report["max_concurrent_projectiles_one_side"] = max(
                        report["max_concurrent_projectiles_one_side"], len(projectiles))
                    extra = c_frame.get(player, {}).get("_extra", {})
                    hit_count = extra.get("hit_count")
                    if isinstance(hit_count, int):
                        report["max_hit_count"] = max(report["max_hit_count"], hit_count)
                        if hit_count >= 4:
                            report["frames_hit_count_ge_4"] += 1
                    if action == "THROW_HIT":
                        report["throw_hit_frames"] += 1
                    elif action == "THROW_SUFFER":
                        report["throw_suffer_frames"] += 1
                    if action == "DOWN" and (fighter.get("left", 1) <= 0 or fighter.get("right", 0) >= 960):
                        report["down_frames_at_wall"] += 1
                in_flight = sum(len(frame.get(player, {}).get("projectiles", [])) for player in ("P1", "P2"))
                report["max_projectiles_in_flight"] = max(report["max_projectiles_in_flight"], in_flight)
    return report


def required_errors(report: dict, baseline: dict | None = None) -> list[str]:
    errors = []
    for action in ACTIONS:
        if action not in UNREACHABLE and report["actions"][action] < 1:
            errors.append(f"required action missing: {action}")
    for name, floor in MINIMUMS.items():
        if report[name] < floor:
            errors.append(f"required coverage missing: {name}: {report[name]} < {floor}")
    if baseline is not None and baseline.get("unreachable") != UNREACHABLE:
        errors.append("baseline unreachable reasons do not match the documented Java exceptions")
    return errors


def floor_report(report: dict) -> dict:
    """Store resilient floors; required minima above carry the hard contract."""
    floor = json.loads(json.dumps(report))
    for group in ("actions", "states"):
        for name, count in floor[group].items():
            floor[group][name] = 0 if name in UNREACHABLE else max(1, count // 2)
    for counter in COUNTERS:
        floor[counter] = max(1, floor[counter] // 2)
    floor["unreachable"] = UNREACHABLE
    floor["observed"] = {
        "max_concurrent_projectiles_one_side": report["max_concurrent_projectiles_one_side"],
    }
    return floor


def regressions(actual: dict, baseline: dict) -> list[str]:
    found = []
    for group in ("actions", "states"):
        for name, floor in baseline.get(group, {}).items():
            value = actual.get(group, {}).get(name, 0)
            if isinstance(floor, int) and value < floor:
                found.append(f"coverage regressed: {group}.{name}: {value} < {floor}")
    for counter in COUNTERS:
        floor = baseline.get(counter)
        if isinstance(floor, int) and actual.get(counter, 0) < floor:
            found.append(f"coverage regressed: {counter}: {actual.get(counter, 0)} < {floor}")
    return found


def print_report(report: dict) -> None:
    print(json.dumps(report, indent=2, sort_keys=True))


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--c-log-dir", type=Path, default=Path("runs/diff"))
    parser.add_argument("--baseline", type=Path, default=Path("fixtures/coverage_baseline.json"))
    parser.add_argument("--write", action="store_true")
    parser.add_argument("fixtures", nargs="+", type=Path)
    args = parser.parse_args(argv)
    fixtures = sorted(args.fixtures, key=lambda path: path.name)
    missing = [path for path in fixtures if not (path / "meta.json").exists() or not fixture_log(path).exists()]
    if missing:
        parser.error("fixture is missing meta.json or java_log.json(.gz): " + ", ".join(map(str, missing)))
    report = measure(fixtures, args.c_log_dir)
    if args.write:
        errors = required_errors(report)
        if errors:
            print("\n".join(errors), file=sys.stderr)
            return 1
        baseline = floor_report(report)
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"WROTE {args.baseline}")
        print_report(baseline)
        return 0
    if not args.baseline.exists():
        parser.error(f"baseline does not exist: {args.baseline}; run with --write")
    baseline = open_json(args.baseline)
    print_report(report)
    errors = required_errors(report, baseline) + regressions(report, baseline)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print("COVERAGE baseline satisfied")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
