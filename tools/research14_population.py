#!/usr/bin/env python3
"""Research line 14.5a. Population identities, payoffs and family splits.

This ticket records the contract. It does not train. The reviewer froze
parents, mixtures and the train/calibration/reserved assignment for 14.5b.
Multiple training seeds of one parent are one lineage. A from-scratch s39
member's lineage is its own run id, with recipe s39 gen-2.

Payoff cells keep raw margins, n and a seat-separate interval. Normalized
rows and greedy coverage use calibration columns only. The reserved-family
mean and the mean of the worst quarter are family summaries, not
exploitability.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

if __package__:
    from .eval_bridge import mean_interval
    from .position_archive import _sweep_arm, parent_from_metadata
    from .research14_manifest import ManifestRefused, prove_weights, score_seat
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from tools.eval_bridge import mean_interval
    from tools.position_archive import _sweep_arm, parent_from_metadata
    from tools.research14_manifest import ManifestRefused, prove_weights, score_seat

ROOT = Path(__file__).resolve().parent.parent
PLAN_PATH = ROOT / "eval" / "research" / "14.5a" / "dry-run.json"
TARGET_FAMILIES = (
    "ship_plain", "ship_searched", "checkpoint_mixture", "configuration_mixture",
)
SEARCH = {"search": "3,4,16", "honest": 4, "search_lead": 1, "search_threads": 2}
NORMALIZATION = "row_min_max"
TIE_BREAK = "smaller_member_id"
SHIP = "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
PICK = "eval/bridge_checkpoints/s39d-gen2-d14-s77/0000000299892736.bin"
SPLIT = (
    ("s32", "eval/bridge_checkpoints/s32-exp-ship-s94/0000000099614720.bin", "train", False),
    ("s40a2", "eval/bridge_checkpoints/s40a2-exp-picksearch-frompick-s99/0000000099614720.bin", "train", False),
    ("EXP1", "eval/bridge_checkpoints/s34a2-exp-shipsearch-s95/0000000099614720.bin", "calibration", True),
    ("EXP2", "eval/bridge_checkpoints/s40b2-exp-picksearch-fromexp1-s99/0000000099614720.bin", "calibration", True),
    ("s39b2", "eval/bridge_checkpoints/s39b2-gen2-d14-s75/0000000299892736.bin", "reserved", False),
)


def split_for_run(run_id: str) -> str | None:
    """14.5a's split for a run id. s43 attackers are reserved evidence."""
    if not isinstance(run_id, str) or not run_id.strip():
        return None
    if run_id.startswith("s43"):
        return "reserved"
    for _short, rel, split, _known in SPLIT:
        folder = Path(rel).parent.name
        if run_id == folder or run_id == _short:
            return split
    return None


class PopulationRefused(ValueError):
    """The population contract is missing a freeze, a cell, or a lineage."""


def lineage_id(parent_run, training_seed):
    """The parent run is the lineage. The seed does not create another one."""
    del training_seed
    if not isinstance(parent_run, str) or not parent_run.strip():
        raise PopulationRefused("a member needs a parent lineage; a seed is not a lineage")
    return parent_run


def config_hash(execution):
    payload = json.dumps(execution, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _proven(rel):
    loaded, sidecar, digest = prove_weights(rel)
    return loaded, sidecar, digest


def _component(rel, execution, weight):
    loaded, sidecar, digest = _proven(rel)
    parent = parent_from_metadata(sidecar["run_id"], sidecar)
    arm, _source = _sweep_arm(sidecar["run_id"])
    seed = int((arm.get("overrides") or {}).get("base.seed"))
    parent_run = parent["parent_run"] or sidecar["run_id"]
    row = {
        "weights": _rel(loaded["weights"]),
        "weights_sha256": digest,
        "sidecar_sha256": loaded["sidecar_sha256"],
        "run_id": sidecar["run_id"],
        "lineage_id": lineage_id(parent_run, seed),
        "parent_run": parent["parent_run"],
        "parent_weights_sha256": parent["parent_weights_sha256"],
        "training_seed": seed,
        "execution": execution,
        "config_sha256": config_hash(execution),
        "weight": weight,
        "target_weights_accessible": True,
        "search_weights_accessible": execution["search"] is not None,
    }
    if parent["parent_run"] is None and str(sidecar["run_id"]).startswith("s39"):
        row["recipe"] = "s39 gen-2"
    return row


def _rel(path):
    text = str(path)
    prefix = str(ROOT) + "/"
    return text[len(prefix):] if text.startswith(prefix) else text


def _plain():
    return {"search": None, "honest": None, "search_lead": None, "search_threads": None}


def _searched():
    return dict(SEARCH)


def build_plan():
    """The four target families. Nothing here is a training authorization."""
    families = {
        "ship_plain": {"kind": "single", "members": [_component(SHIP, _plain(), 1.0)]},
        "ship_searched": {"kind": "single", "members": [_component(SHIP, _searched(), 1.0)]},
        "checkpoint_mixture": {
            "kind": "checkpoints",
            "members": [_component(SHIP, _plain(), 0.5), _component(PICK, _plain(), 0.5)],
        },
        "configuration_mixture": {
            "kind": "configurations",
            "members": [_component(SHIP, _plain(), 0.5), _component(SHIP, _searched(), 0.5)],
        },
    }
    if tuple(families) != TARGET_FAMILIES:
        raise PopulationRefused("the four target families are ship plain, ship searched, and the two mixtures")
    opponents = []
    for name, rel, split, known in SPLIT:
        loaded, sidecar, digest = _proven(rel)
        parent = parent_from_metadata(sidecar["run_id"], sidecar)
        row = {
            "id": name,
            "split": split,
            "weights": _rel(loaded["weights"]),
            "weights_sha256": digest,
            "run_id": sidecar["run_id"],
            "parent_run": parent["parent_run"],
            "training_target": parent["parent_run"],
            "known_development": known,
            "fresh_held_out": False,
        }
        if parent["parent_run"] is None:
            row["lineage_id"] = sidecar["run_id"]
            if str(sidecar["run_id"]).startswith("s39"):
                row["recipe"] = "s39 gen-2"
        opponents.append(row)
    plan = {
        "schema": "14.5a",
        "games_played": False,
        "training_authorized": False,
        "parents_frozen": True,
        "mixtures_frozen": True,
        "splits_frozen": True,
        "normalization": NORMALIZATION,
        "tie_break": TIE_BREAK,
        "diversity_rows": "calibration",
        "not_exploitability": True,
        "target_families": families,
        "opponents": opponents,
        "defender_pool": [],
        "search_models": [],
        "note": (
            "The reviewer froze the four target families, the two mixtures and the "
            "train/calibration/reserved split for 14.5b. "
            "EXP1 and EXP2 are known development opponents, not fresh held-out evidence. "
            "14.5a does not train."
        ),
    }
    validate_population(plan)
    return plan


def _tokens(row):
    found = set()
    for key in ("run_id", "parent_run", "training_target", "lineage_id"):
        value = row.get(key)
        if value:
            found.add(value)
    return found


def refuse_lineage_overlap(opponents):
    """A reserved parent, target or lineage must not sit in train or calibration."""
    occupied = set()
    for row in opponents:
        if row.get("split") in ("train", "calibration"):
            occupied |= _tokens(row)
    for row in opponents:
        if row.get("split") != "reserved":
            continue
        for label in ("parent_run", "training_target", "lineage_id"):
            token = row.get(label)
            if token and token in occupied:
                raise PopulationRefused(
                    f"reserved {row.get('id')} {label} {token} appears in train or calibration"
                )


def refuse_reserved_in_models(reserved_ids, defender_pool, search_models):
    """Reserved identities stay out of defender pools and search models."""
    reserved = set(reserved_ids)
    for label, rows in (("defender pool", defender_pool), ("search model", search_models)):
        for item in rows:
            identity = item.get("weights_sha256") if isinstance(item, dict) else item
            if identity in reserved:
                raise PopulationRefused(f"reserved member in {label}")


def validate_population(plan):
    if not isinstance(plan, dict) or plan.get("schema") != "14.5a":
        raise PopulationRefused("schema must be 14.5a")
    if plan.get("games_played") is not False:
        raise PopulationRefused("this plan stores no played games")
    if plan.get("training_authorized") is not False:
        raise PopulationRefused("14.5a does not authorize training")
    if plan.get("not_exploitability") is not True:
        raise PopulationRefused("reserved-family summaries are not exploitability")
    if plan.get("normalization") != NORMALIZATION or plan.get("tie_break") != TIE_BREAK:
        raise PopulationRefused("normalization is row min-max and ties break toward the smaller member id")
    if plan.get("diversity_rows") != "calibration":
        raise PopulationRefused("diversity selection uses calibration rows only")
    families = plan.get("target_families") or {}
    if tuple(families) != TARGET_FAMILIES:
        raise PopulationRefused("target families are ship plain, ship searched, checkpoint mixture, configuration mixture")
    for name, family in families.items():
        members = family.get("members") or []
        if not members:
            raise PopulationRefused(f"{name} has no members")
        weights = [member["weight"] for member in members]
        if any(not isinstance(weight, (int, float)) or weight <= 0 for weight in weights):
            raise PopulationRefused(f"{name} weights must be positive")
        if abs(sum(weights) - 1.0) > 1e-9:
            raise PopulationRefused(f"{name} weights must sum to 1")
        seen = set()
        for member in members:
            identity = (member["weights_sha256"], member["config_sha256"])
            if identity in seen:
                raise PopulationRefused(f"{name} repeats a checkpoint configuration")
            seen.add(identity)
            if member["lineage_id"] != lineage_id(member["lineage_id"], 0):
                raise PopulationRefused("lineage id is the parent, not a seed")
    opponents = plan.get("opponents") or []
    refuse_lineage_overlap(opponents)
    reserved = [row["weights_sha256"] for row in opponents if row["split"] == "reserved"]
    for family in families.values():
        for member in family["members"]:
            if member["weights_sha256"] in reserved:
                raise PopulationRefused("a reserved checkpoint is in a target mixture")
    for row in opponents:
        if row["id"] in ("EXP1", "EXP2") and row.get("fresh_held_out") is not False:
            raise PopulationRefused("EXP1 and EXP2 are known development opponents, not fresh held-out evidence")
    refuse_reserved_in_models(reserved, plan.get("defender_pool") or [], plan.get("search_models") or [])
    return plan


def training_gate(plan):
    """The freeze check. Even a frozen plan is not trained by this ticket."""
    validate_population(plan)
    missing = [
        name for name in ("parents_frozen", "mixtures_frozen", "splits_frozen")
        if plan.get(name) is not True
    ]
    if missing:
        raise PopulationRefused(f"reviewer has not frozen {', '.join(missing)}")
    raise PopulationRefused("14.5a does not train; 14.5b is the training ticket")


def _cell_key(cell):
    return (cell["member"], cell["opponent"], cell["seat"])


def payoff_table(cells, members, opponents):
    """Both seats, raw margins, and an interval. Incomplete and duplicate cells are refused."""
    if not cells or not members or not opponents:
        raise PopulationRefused("an empty payoff matrix is refused")
    seen = {}
    for cell in cells:
        if cell.get("seat") not in (0, 1) or isinstance(cell.get("seat"), bool):
            raise PopulationRefused("a payoff cell seat must be 0 or 1")
        margins = cell.get("margins")
        if not isinstance(margins, list) or not margins:
            raise PopulationRefused("a payoff cell needs its raw margins")
        key = _cell_key(cell)
        if key in seen:
            raise PopulationRefused(f"duplicate payoff row {key[0]} {key[1]} seat {key[2]}")
        seen[key] = cell
    missing = [
        (member, opponent, seat)
        for member in members for opponent in opponents for seat in (0, 1)
        if (member, opponent, seat) not in seen
    ]
    if missing:
        raise PopulationRefused(f"incomplete payoff matrix, {len(missing)} cells missing")
    rows = []
    for key in sorted(seen):
        cell = seen[key]
        margins = [float(value) for value in cell["margins"]]
        n = len(margins)
        mean = sum(margins) / n
        if n < 2:
            low = high = None
            interval = "undefined"
        else:
            mean, low, high = mean_interval(margins)
            interval = "normal_z_1.96"
        rows.append({
            "member": key[0], "opponent": key[1], "seat": key[2],
            "margins": margins, "n": n, "mean": mean, "low": low, "high": high,
            "interval": interval,
        })
    return {"cells": rows, "not_exploitability": True}


def cell_from_games(member, opponent, games, expected_rounds):
    """One seat, scored by the manifest helper. The raw margins are kept."""
    report = score_seat(games, expected_rounds=expected_rounds)
    from tools.bridge_scoring import score_rounds
    margins = [
        score_rounds(game["round_results"], self_index=game["self_index"], expected_rounds=expected_rounds)["hp_diff_sum"]
        for game in games
    ]
    seat = report.get("seat", games[0].get("seat"))
    return {
        "member": member, "opponent": opponent, "seat": seat, "margins": margins,
        "n": report["n"], "mean": report["M"]["mean"],
    }


def _calibration_opponents(opponents):
    return [row["id"] for row in opponents if row["split"] == "calibration"]


def normalize_rows(table, opponents, seat_order=(0, 1)):
    """Min-max each member across the calibration opponent/seat columns."""
    columns = [(opponent, seat) for opponent in opponents for seat in seat_order]
    by_member = {}
    for cell in table["cells"]:
        if (cell["opponent"], cell["seat"]) not in columns:
            continue
        by_member.setdefault(cell["member"], {})[(cell["opponent"], cell["seat"])] = cell["mean"]
    rows = []
    for member in sorted(by_member):
        values = [by_member[member][column] for column in columns]
        low, high = min(values), max(values)
        if high == low:
            scaled = [0.5 for _value in values]
        else:
            scaled = [(value - low) / (high - low) for value in values]
        rows.append({"member": member, "columns": columns, "values": values, "normalized": scaled})
    return {
        "normalization": NORMALIZATION,
        "tie_break": TIE_BREAK,
        "rows": rows,
        "uses": "calibration",
    }


def _distance(left, right):
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right)))


def row_distances(normalized):
    rows = sorted(normalized["rows"], key=lambda row: row["member"])
    matrix = []
    for i, left in enumerate(rows):
        for right in rows[i + 1:]:
            matrix.append({
                "left": left["member"], "right": right["member"],
                "distance": _distance(left["normalized"], right["normalized"]),
            })
    return matrix


def greedy_coverage(normalized):
    """Farthest-first on calibration rows. Equal distances keep the smaller id."""
    rows = {row["member"]: row["normalized"] for row in normalized["rows"]}
    if not rows:
        raise PopulationRefused("diversity selection needs calibration rows")
    remaining = sorted(rows)
    selected = []
    first = min(remaining, key=lambda member: (-_distance(rows[member], [0.0] * len(rows[member])), member))
    selected.append(first)
    remaining.remove(first)
    while remaining:
        def rank(member):
            nearest = min(_distance(rows[member], rows[chosen]) for chosen in selected)
            return (-nearest, member)
        pick = min(remaining, key=rank)
        selected.append(pick)
        remaining.remove(pick)
    return {"selected": selected, "tie_break": TIE_BREAK, "rows": "calibration"}


def reserved_family_summary(table, reserved_opponents):
    """Mean and worst-quarter mean of reserved families. Not exploitability."""
    if not reserved_opponents:
        raise PopulationRefused("reserved-family summary needs the reserved families")
    means = []
    for opponent in reserved_opponents:
        cells = [cell for cell in table["cells"] if cell["opponent"] == opponent]
        seats = {cell["seat"] for cell in cells}
        if seats != {0, 1}:
            raise PopulationRefused(f"reserved family {opponent} is missing a seat")
        seat_means = []
        for seat in (0, 1):
            group = [cell["mean"] for cell in cells if cell["seat"] == seat]
            seat_means.append(sum(group) / len(group))
        means.append(sum(seat_means) / 2)
    means.sort()
    n = len(means)
    small = n < 4
    count = n if small else max(1, n // 4)
    quarter = means[:count]
    return {
        "unit": "family",
        "n_families": n,
        "mean": sum(means) / n,
        "worst_quarter_mean": sum(quarter) / len(quarter),
        "worst_quarter_count": count,
        "small_set": small,
        "limitation": (
            "fewer than four reserved families; the quarter is the whole set"
            if small else "lowest floor(n/4) family means, seats averaged within a family"
        ),
        "not_exploitability": True,
    }


def write_plan(path=PLAN_PATH):
    plan = build_plan()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="14.5a population contract. Does not train.")
    parser.add_argument("--write-plan", action="store_true")
    parser.add_argument("--plan", default=str(PLAN_PATH))
    args = parser.parse_args(argv)
    try:
        if args.write_plan:
            print(write_plan(Path(args.plan)))
            return 0
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        validate_population(plan)
        training_gate(plan)
    except (PopulationRefused, ManifestRefused) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
