#!/usr/bin/env python3
"""Rebuild round-majority scores from a verified historical stdout log.

The log format is the one checked against the BlackMamba cells: standalone
signed integer lines, in order, grouped as (P1 HP, P2 HP, elapsed frames).
Other lines are noise. A line that is only integers but not one of those
standalone values is refused. This is not a general Java replay importer.

The JSONL's summed HP, final HP, and episode duration must match each game
before anything is scored. The output is a new derived report. Historical
JSONL and aggregate reports are left untouched.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

if __package__:
    from .bridge_scoring import SCORING_CONTRACT, aggregate_match_counts, score_rounds
    from .eval_bridge import mean_interval, stat_block, wilson_interval
else:
    from bridge_scoring import SCORING_CONTRACT, aggregate_match_counts, score_rounds
    from eval_bridge import mean_interval, stat_block, wilson_interval

PARSER_VERSION = 1
_STANDALONE_INTEGER = re.compile(r"-?\d+\Z")
_UNEXPECTED_INTEGER = re.compile(r"(?:\+\d+|[+-]?\d+(?:\s+[+-]?\d+)+)\Z")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rate_block(count, n):
    proportion = count / n if n else 0.0
    low, high = wilson_interval(proportion, n)
    return stat_block(proportion, low, high, n, "value")


def parse_standalone_integers(text: str) -> list[int]:
    """Pull the round stream out of a historical stdout log."""
    numbers = []
    for line_no, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped:
            continue
        if _STANDALONE_INTEGER.fullmatch(stripped):
            numbers.append(int(stripped))
            continue
        if _UNEXPECTED_INTEGER.fullmatch(stripped):
            raise ValueError(
                f"rescore_bridge: unexpected integer line {line_no}: {stripped}"
            )
    if not numbers:
        raise ValueError("rescore_bridge: truncated log has no standalone round integers")
    return numbers


def _triplets(numbers: list[int], rounds: int) -> list[list[tuple[int, int, int]]]:
    if rounds < 1:
        raise ValueError(f"rescore_bridge: rounds must be positive, got {rounds}")
    width = rounds * 3
    if len(numbers) % 3 != 0 or len(numbers) % width != 0:
        raise ValueError(
            f"rescore_bridge: truncated log has {len(numbers)} integers, "
            f"not a whole number of {rounds}-round games"
        )
    games = []
    for start in range(0, len(numbers), width):
        chunk = numbers[start:start + width]
        rounds_out = []
        for offset in range(0, width, 3):
            rounds_out.append((chunk[offset], chunk[offset + 1], chunk[offset + 2]))
        games.append(rounds_out)
    return games


def _load_rows(path: Path) -> list[dict]:
    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"rescore_bridge: truncated or corrupt JSONL {path} line {line_no}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"rescore_bridge: JSONL {path} line {line_no} is not an object")
        rows.append(row)
    if not rows:
        raise ValueError(f"rescore_bridge: {path} has no games")
    return rows


def _exact(recorded, actual, label, index):
    if isinstance(recorded, bool) or not isinstance(recorded, (int, float)):
        raise ValueError(f"rescore_bridge: game {index} {label} is not a number")
    if float(recorded) != float(actual):
        raise ValueError(
            f"rescore_bridge: game {index} {label} mismatch: log {actual} vs row {recorded}"
        )


def _records(triples, self_index):
    records = []
    margins = []
    frames = 0
    for index, (p1_hp, p2_hp, elapsed) in enumerate(triples):
        own = p1_hp if self_index == 0 else p2_hp
        other = p2_hp if self_index == 0 else p1_hp
        margins.append(own - other)
        frames += elapsed
        records.append({
            "round_index": index,
            "remaining_hps": [p1_hp, p2_hp],
            "elapsed_frames": elapsed,
        })
    return records, margins, frames


def _refuse_output(log_path: Path, rows_path: Path, output_path: Path) -> None:
    output = output_path.resolve()
    if output == log_path.resolve() or output == rows_path.resolve():
        raise ValueError(f"rescore_bridge: refusing to overwrite input {output_path}")
    if output_path.exists():
        raise ValueError(f"rescore_bridge: refusing to overwrite existing {output_path}")
    if not output_path.parent.is_dir():
        raise ValueError(f"rescore_bridge: output directory {output_path.parent} does not exist")


def rescore(log_path: Path, rows_path: Path, output_path: Path, self_index: int, rounds: int) -> dict:
    if self_index not in (0, 1):
        raise ValueError(f"rescore_bridge: self-index must be 0 or 1, got {self_index}")
    log_path = Path(log_path)
    rows_path = Path(rows_path)
    output_path = Path(output_path)
    if not log_path.is_file():
        raise ValueError(f"rescore_bridge: log {log_path} is not a file")
    if not rows_path.is_file():
        raise ValueError(f"rescore_bridge: rows {rows_path} is not a file")
    _refuse_output(log_path, rows_path, output_path)

    numbers = parse_standalone_integers(log_path.read_text(encoding="utf-8"))
    parsed = _triplets(numbers, rounds)
    rows = _load_rows(rows_path)
    if len(parsed) != len(rows):
        raise ValueError(
            f"rescore_bridge: truncated or mismatched game count: "
            f"log {len(parsed)} vs rows {len(rows)}"
        )

    scored_games = []
    round_wins = 0
    round_losses = 0
    round_draws = 0
    for index, (triples, row) in enumerate(zip(parsed, rows)):
        records, margins, frames = _records(triples, self_index)
        _exact(row.get("hp_diff_sum"), sum(margins), "hp_diff_sum", index)
        _exact(row.get("hp_diff"), margins[-1], "hp_diff", index)
        _exact(row.get("episode_length"), frames, "episode_length", index)
        scored = score_rounds(records, self_index=self_index, expected_rounds=rounds)
        if scored["hp_diff_sum"] != sum(margins) or scored["hp_diff_final"] != margins[-1]:
            raise ValueError(f"rescore_bridge: game {index} scored margins disagree with the log")
        if scored["episode_length"] != frames:
            raise ValueError(f"rescore_bridge: game {index} scored duration disagrees with the log")
        round_wins += scored["round_wins"]
        round_losses += scored["round_losses"]
        round_draws += scored["round_draws"]
        game = {
            "round_results": records,
            "self_index": self_index,
            "match_outcome": scored["match_outcome"],
            "match_score": scored["match_score"],
            "final_round_score": scored["final_round_score"],
            "hp_diff_sum": scored["hp_diff_sum"],
            "hp_diff": scored["hp_diff_final"],
            "episode_length": scored["episode_length"],
            "round_wins": scored["round_wins"],
            "round_losses": scored["round_losses"],
            "round_draws": scored["round_draws"],
        }
        if "perf" in row:
            game["perf"] = row["perf"]
        scored_games.append(game)

    counts = aggregate_match_counts(scored_games, expected_rounds=rounds)
    n = counts["n"]
    mean_score, score_low, score_high = mean_interval(counts["match_scores"])
    final_mean, final_low, final_high = mean_interval(counts["final_round_scores"])
    hp_values = [float(game["hp_diff_sum"]) for game in scored_games]
    hp_mean, hp_low, hp_high = mean_interval(hp_values)
    report = {
        "kind": "eval_bridge_derived_rescore",
        "parser_version": PARSER_VERSION,
        "scoring_contract": dict(SCORING_CONTRACT),
        "sources": {
            "log": {"path": str(log_path.resolve()), "sha256": _sha256(log_path)},
            "rows": {"path": str(rows_path.resolve()), "sha256": _sha256(rows_path)},
        },
        "self_index": self_index,
        "rounds": rounds,
        "validation": {
            "games": n,
            "rounds_per_game": rounds,
            "round_records": n * rounds,
            "integers": len(numbers),
            "hp_diff_sum_matches": n,
            "hp_diff_matches": n,
            "episode_length_matches": n,
        },
        "counts": {
            "round_wins": round_wins,
            "round_losses": round_losses,
            "round_draws": round_draws,
            "match_wins": counts["match_wins"],
            "match_losses": counts["match_losses"],
            "match_draws": counts["match_draws"],
            "hp_ahead": counts["hp_ahead"],
        },
        "results": {
            "match_win_rate": _rate_block(counts["match_wins"], n),
            "match_loss_rate": _rate_block(counts["match_losses"], n),
            "match_draw_rate": _rate_block(counts["match_draws"], n),
            "hp_ahead_rate": _rate_block(counts["hp_ahead"], n),
            "match_mean_score": stat_block(mean_score, score_low, score_high, n),
            "final_round_mean_score": stat_block(final_mean, final_low, final_high, n),
            "hp_differential": stat_block(hp_mean, hp_low, hp_high, n),
        },
    }
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    output_path.write_text(payload, encoding="utf-8")
    return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(
        description="Derive a round-majority report from a historical stdout log and its JSONL.")
    parser.add_argument("--log", required=True, type=Path, help="Stdout that contains the integer triplets.")
    parser.add_argument("--rows", required=True, type=Path, help="Existing per-game JSONL. Read only.")
    parser.add_argument("--output", required=True, type=Path, help="New derived JSON. Must not already exist.")
    parser.add_argument("--self-index", required=True, type=int, choices=(0, 1))
    parser.add_argument("--rounds", required=True, type=int)
    args = parser.parse_args(argv)
    try:
        report = rescore(args.log, args.rows, args.output, args.self_index, args.rounds)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    counts = report["counts"]
    print(
        f"rescore_bridge: {report['validation']['games']} games "
        f"round_wins={counts['round_wins']} match_wins={counts['match_wins']} "
        f"-> {args.output}"
    )


if __name__ == "__main__":
    main()
