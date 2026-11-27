#!/usr/bin/env python3
"""Descriptive comparison of two bridge reports.

This is a separate entry point from tools/compare.py. It prints the
estimates, intervals, and sample sizes already stored in the reports.
It does not run a significance test and it does not issue a shipping verdict.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__:
    from .bridge_scoring import SCORING_CONTRACT
else:
    from bridge_scoring import SCORING_CONTRACT

# Match metrics from the version-2 contract. legacy_final_round_score is
# opt-in and reads the historical results.win_rate field.
MATCH_METRICS = (
    "match_win_rate",
    "match_loss_rate",
    "match_draw_rate",
    "hp_ahead_rate",
    "match_mean_score",
    "final_round_mean_score",
)
HP_METRIC = "hp_differential"
LEGACY_METRIC = "legacy_final_round_score"
METRICS = MATCH_METRICS + (HP_METRIC, LEGACY_METRIC)

_MISSING = object()

_SEMANTICS = {
    "match_win_rate": (
        "Bernoulli round-majority match wins. Draws count as non-wins. "
        "The interval is the Wilson interval stored on this proportion. "
        "A later promotion gate reads this Wilson lower bound. "
        "It does not read match_mean_score."
    ),
    "match_loss_rate": (
        "Bernoulli round-majority match losses. "
        "The interval is the Wilson interval stored on this proportion."
    ),
    "match_draw_rate": (
        "Bernoulli round-majority match draws (round wins equal round losses). "
        "The interval is the Wilson interval stored on this proportion."
    ),
    "hp_ahead_rate": (
        "Bernoulli rate of games whose summed HP margin is positive. "
        "The interval is the Wilson interval stored on this proportion."
    ),
    "match_mean_score": (
        "Mean of per-game match scores (win 1, draw 0.5, loss 0). "
        "The interval is the stored mean interval, not a Wilson win rate."
    ),
    "final_round_mean_score": (
        "Mean of per-game final-round scores. "
        "The interval is the stored mean interval, not a match win rate."
    ),
    "hp_differential": (
        "Mean of per-game summed HP margins, every round. "
        "The interval is the stored mean interval."
    ),
    "legacy_final_round_score": (
        "Explicit legacy mode. Reads results.win_rate, the historical mean "
        "of final-round scores. The interval is whatever the report stored. "
        "This is not a round-majority match win rate."
    ),
}

_POINT_KEY = {
    "match_win_rate": "value",
    "match_loss_rate": "value",
    "match_draw_rate": "value",
    "hp_ahead_rate": "value",
    "match_mean_score": "mean",
    "final_round_mean_score": "mean",
    "hp_differential": "mean",
    "legacy_final_round_score": "value",
}

_RESULT_FIELD = {
    "legacy_final_round_score": "win_rate",
}

# Held fixed. A difference here refuses the comparison.
_REQUIRED = (
    "setup.rounds",
    "setup.round_frames",
    "setup.delay",
    "setup.action_repeat",
    "setup.char_p1",
    "setup.char_p2",
    "run.seat",
)

# Shown either way. A difference is printed and the comparison still runs.
_SHOWN = (
    "setup.search",
    "setup.honest",
    "setup.search_threads",
    "setup.search_lead",
    "run.opponent_search",
    "run.input_sync",
    "run.seed",
    "policy.weights",
    "policy.decoding",
    "policy.obs_spec",
    "opponent.jar_sha256",
)


def _load(path: Path) -> dict:
    if not path.is_file():
        raise ValueError(f"compare_bridge: {path} is not a report file")
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"compare_bridge: {path} is not JSON") from exc
    if not isinstance(report, dict):
        raise ValueError(f"compare_bridge: {path} is not a report object")
    return report


def _dig(report, path):
    value = report
    for part in path.split("."):
        if not isinstance(value, dict) or part not in value:
            return _MISSING
        value = value[part]
    return value


def _show(value):
    if value is _MISSING:
        return "absent"
    return json.dumps(value, sort_keys=True)


def _same(left, right):
    return _show(left) == _show(right)


def _search_lead(report):
    """Reports omit search_lead when it is 0."""
    value = _dig(report, "setup.search_lead")
    if value is _MISSING:
        return 0
    return value


def _harness(report):
    if report.get("harness"):
        return str(report["harness"])
    if report.get("source"):
        return str(report["source"])
    return "absent"


def _opponent_identity(report):
    opponent = report.get("opponent")
    if not isinstance(opponent, dict):
        return "absent"
    if opponent.get("weights"):
        return "weights:" + str(opponent["weights"])
    return "jar:" + str(opponent.get("jar_ai"))


def _require_contract(left, right, metric):
    if metric not in MATCH_METRICS:
        return
    got_left = left.get("scoring_contract")
    got_right = right.get("scoring_contract")
    if got_left != dict(SCORING_CONTRACT) or got_right != dict(SCORING_CONTRACT):
        raise ValueError(
            "compare_bridge: match metrics require the same new scoring contract "
            f"on both reports ({json.dumps(SCORING_CONTRACT, sort_keys=True)}). "
            "A legacy report is not read as a match result. "
            f"Requested {metric}."
        )


def _contracts_if_present(left, right):
    present = [report.get("scoring_contract") for report in (left, right)
               if "scoring_contract" in report]
    if len(present) == 2 and present[0] != present[1]:
        raise ValueError("compare_bridge: scoring contracts differ")


def _metric_block(report, metric, label):
    field = _RESULT_FIELD.get(metric, metric)
    results = report.get("results")
    if not isinstance(results, dict) or field not in results:
        raise ValueError(f"compare_bridge: missing metric {metric} on {label}")
    block = results[field]
    point = _POINT_KEY[metric]
    if not isinstance(block, dict) or any(key not in block for key in (point, "low", "high", "n")):
        raise ValueError(f"compare_bridge: metric block {metric} on {label} is missing {point}, low, high, or n")
    return block, point


def _setup_rows(left, right):
    rows = []
    mismatches = []
    for path in _REQUIRED:
        a, b = _dig(left, path), _dig(right, path)
        rows.append((path, a, b))
        if not _same(a, b):
            mismatches.append(path)
    lead_a, lead_b = _search_lead(left), _search_lead(right)
    rows.append(("setup.search_lead", lead_a, lead_b))
    identity_a, identity_b = _opponent_identity(left), _opponent_identity(right)
    rows.append(("opponent", identity_a, identity_b))
    if identity_a != identity_b:
        mismatches.append("opponent")
    harness_a, harness_b = _harness(left), _harness(right)
    rows.append(("harness", harness_a, harness_b))
    if harness_a != harness_b:
        mismatches.append("harness")
    for path in _SHOWN:
        if path == "setup.search_lead":
            continue
        rows.append((path, _dig(left, path), _dig(right, path)))
    if mismatches:
        parts = []
        for path in mismatches:
            if path == "opponent":
                parts.append(f"opponent: A={identity_a} B={identity_b}")
            elif path == "harness":
                parts.append(f"harness: A={harness_a} B={harness_b}")
            else:
                parts.append(f"{path}: A={_show(_dig(left, path))} B={_show(_dig(right, path))}")
        raise ValueError("compare_bridge: setup mismatch (" + "; ".join(parts) + ")")
    return rows


def _fmt(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    return f"{float(value):.6f}"


def render_comparison(left, right, metric, left_name, right_name) -> str:
    if metric not in METRICS:
        names = ", ".join(METRICS)
        raise ValueError(f"compare_bridge: unsupported metric {metric}. Metrics: {names}")
    _require_contract(left, right, metric)
    _contracts_if_present(left, right)
    left_block, point = _metric_block(left, metric, left_name)
    right_block, _point = _metric_block(right, metric, right_name)
    rows = _setup_rows(left, right)
    left_point = float(left_block[point])
    right_point = float(right_block[point])
    lines = [
        "compare_bridge: descriptive comparison",
        "no significance test and no shipping verdict",
        f"metric: {metric}",
        f"semantics: {_SEMANTICS[metric]}",
        f"A: {left_name}",
        f"  {_POINT_KEY[metric]}: {_fmt(left_point)}",
        f"  low: {_fmt(left_block['low'])}",
        f"  high: {_fmt(left_block['high'])}",
        f"  n: {int(left_block['n'])}",
        f"B: {right_name}",
        f"  {_POINT_KEY[metric]}: {_fmt(right_point)}",
        f"  low: {_fmt(right_block['low'])}",
        f"  high: {_fmt(right_block['high'])}",
        f"  n: {int(right_block['n'])}",
        f"difference of reported estimates (A minus B): {_fmt(left_point - right_point)}",
        "setup:",
    ]
    differences = []
    shared = []
    for path, a, b in rows:
        rendered = f"  {path}: A={_show(a)} B={_show(b)}"
        if _same(a, b):
            shared.append(rendered)
        else:
            differences.append(rendered)
    if differences:
        lines.append("setup differences:")
        lines.extend(differences)
    else:
        lines.append("setup differences: none")
    lines.append("shared setup:")
    lines.extend(shared)
    return "\n".join(lines) + "\n"


def compare_paths(left_path: Path, right_path: Path, metric: str) -> str:
    return render_comparison(
        _load(left_path), _load(right_path), metric, str(left_path), str(right_path))


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Describe two bridge reports on one named metric.")
    parser.add_argument("--a", required=True, type=Path, help="Report for arm A.")
    parser.add_argument("--vs", required=True, type=Path, help="Report for arm B.")
    parser.add_argument("--metric", required=True, help="Explicit metric name. Nothing is selected automatically.")
    args = parser.parse_args(argv)
    try:
        sys.stdout.write(compare_paths(args.a, args.vs, args.metric))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
