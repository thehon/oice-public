#!/usr/bin/env python3
"""Research line 14.1a. Diagnostic corpus plan and reproducible branching.

Collection waits until the reviewer freezes the game count, the per-tag
quotas and the decision count. A shortfall fails the capture. It does not
lower a quota. Panel-v4 held-out games are not training archives.
BlackMamba trajectories are refused.

The five neutral tags and their provenance fields come from the 12.6a
archive. Ordinary-state decisions are a control stratum, not a sixth tag
that fills a neutral quota. Plain and search stay separate. Occupancy is
which states a policy visited. A restored-state probe is which action each
checkpoint takes from one shared state.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

if __package__:
    from .eval_bridge import abi_version, git_head, sha256_file
    from .position_archive import (
        AIR_NORMALS, PROVENANCE, TAGS, load_held_out, tags_for_seat,
    )
    from .research14_manifest import ManifestRefused, prove_weights
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from tools.eval_bridge import abi_version, git_head, sha256_file
    from tools.position_archive import (
        AIR_NORMALS, PROVENANCE, TAGS, load_held_out, tags_for_seat,
    )
    from tools.research14_manifest import ManifestRefused, prove_weights

ROOT = Path(__file__).resolve().parent.parent
PLAN_PATH = ROOT / "eval" / "research" / "14.1" / "dry-run.json"
ENGINE_REL = "engine/fice.h"
REQUIRED_CHECKPOINTS = ("s41c", "s42a", "pick")
STRATA = ("plain", "search")
ORDINARY = "ordinary"
SLOW_COMMITMENTS = ("STAND_F_D_DFB", "STAND_D_DB_BB", "STAND_D_DF_FC")
SOURCES = {
    "s41c": "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin",
    "s42a": "eval/bridge_checkpoints/s42a-cont-d14-s102/0000000099614720.bin",
    "pick": "eval/bridge_checkpoints/s39d-gen2-d14-s77/0000000299892736.bin",
}
# Reviewer-frozen on 2026-11-05. The same opponents for every source.
OPPONENTS = (
    {
        "id": "s32",
        "split": "train",
        "weights": "eval/bridge_checkpoints/s32-exp-ship-s94/0000000099614720.bin",
        "parent_weights": None,
        "parent_run": None,
        "training_target": "s23-gen2-d8-s77",
    },
    {
        "id": "s40a2",
        "split": "train",
        "weights": "eval/bridge_checkpoints/s40a2-exp-picksearch-frompick-s99/0000000099614720.bin",
        "parent_weights": "eval/bridge_checkpoints/s39d-gen2-d14-s77/0000000299892736.bin",
        "parent_run": "s39d-gen2-d14-s77",
        "training_target": "s39d-gen2-d14-s77",
    },
    {
        "id": "EXP1",
        "split": "calibration",
        "weights": "eval/bridge_checkpoints/s34a2-exp-shipsearch-s95/0000000099614720.bin",
        "parent_weights": None,
        "parent_run": None,
        "training_target": "s23-gen2-d8-s77",
    },
    {
        "id": "EXP2",
        "split": "calibration",
        "weights": "eval/bridge_checkpoints/s40b2-exp-picksearch-fromexp1-s99/0000000099614720.bin",
        "parent_weights": "eval/bridge_checkpoints/s34a2-exp-shipsearch-s95/0000000099614720.bin",
        "parent_run": "s34a2-exp-shipsearch-s95",
        "training_target": "s39d-gen2-d14-s77",
    },
    {
        "id": "s39b2",
        "split": "reserved",
        "weights": "eval/bridge_checkpoints/s39b2-gen2-d14-s75/0000000299892736.bin",
        "parent_weights": None,
        "parent_run": None,
        "training_target": None,
    },
)
FROZEN_GAMES = 600
FROZEN_DECISIONS = 1440
FROZEN_PER_TAG = 240
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 14103
PLAN_OUTPUTS = (
    "eval/research/14.1/planned/corpus.json",
    "eval/research/14.1/planned/coverage.json",
)
BEHAVIOUR = {
    "approach_distance": "absolute centre distance while the approach tag holds",
    "approach_closing_speed": "relative speed toward each other, positive when closing",
    "jump_in_attempt": "air normal started inside the airborne fighter's jump-in range",
    "jump_in_success": "a jump-in attempt that is followed by opponent HP loss",
    "slow_commitment": "STAND_F_D_DFB, STAND_D_DB_BB or STAND_D_DF_FC on an actionable poke-range opportunity",
    "guard_opportunity": "free to act while the opponent is attacking",
    "guard_action": "a GUARD action taken on a guard opportunity",
    "opener_damage": "HP dealt on the first hit of the round",
    "subsequent_hp_cost": "own HP lost after that opener until both are free beyond poke range",
}
IDENTITY_FIELDS = (
    "source_game", "checkpoint", "family", "seat", "round", "frame", "tag", "stratum",
)


class ProbeRefused(ValueError):
    """The corpus plan or a capture breaks the 14.1a contract."""


def _artifact(rel, root=ROOT):
    path = root / rel
    _loaded, sidecar, digest = prove_weights(rel)
    side_rel = str(Path(rel).with_suffix(".json"))
    return {
        "weights": rel,
        "weights_sha256": digest,
        "sidecar": side_rel,
        "sidecar_sha256": sha256_file(root / side_rel),
        "run_id": sidecar["run_id"],
        "sampling": sidecar["sampling"],
    }, path


def lineage_tokens(opponent):
    tokens = {opponent["lineage"]["run_id"]}
    parent = opponent["lineage"].get("parent_run")
    target = opponent["lineage"].get("training_target")
    if parent:
        tokens.add(parent)
    if target:
        tokens.add(target)
    return tokens


def refuse_reserved_lineage(opponents):
    """A reserved parent run or training target must not sit in train or calibration."""
    occupied = set()
    for opponent in opponents:
        if opponent["split"] in ("train", "calibration"):
            occupied |= lineage_tokens(opponent)
    for opponent in opponents:
        if opponent["split"] != "reserved":
            continue
        lineage = opponent["lineage"]
        for label in ("parent_run", "training_target"):
            token = lineage.get(label)
            if token and token in occupied:
                raise ProbeRefused(
                    f"reserved {opponent['id']} {label} {token} appears in train or calibration"
                )


def _code_pin():
    engine = ROOT / ENGINE_REL
    return {
        "git": git_head(),
        "engine": ENGINE_REL,
        "engine_sha256": sha256_file(engine),
        "abi": abi_version(),
    }


def build_plan(root=ROOT):
    checkpoints = []
    for name, rel in SOURCES.items():
        artifact, _path = _artifact(rel, root)
        checkpoints.append({"id": name, **artifact})
    opponents = []
    for spec in OPPONENTS:
        artifact, _path = _artifact(spec["weights"], root)
        lineage = {
            "run_id": artifact["run_id"],
            "parent_run": spec["parent_run"],
            "training_target": spec["training_target"],
        }
        if spec["parent_weights"] is not None:
            parent, _parent_path = _artifact(spec["parent_weights"], root)
            if parent["run_id"] != spec["parent_run"]:
                raise ProbeRefused(
                    f"{spec['id']} parent run {parent['run_id']} is not {spec['parent_run']}"
                )
            lineage["parent_weights"] = parent["weights"]
            lineage["parent_weights_sha256"] = parent["weights_sha256"]
        opponents.append({
            "id": spec["id"],
            "split": spec["split"],
            "weights": artifact["weights"],
            "weights_sha256": artifact["weights_sha256"],
            "run_id": artifact["run_id"],
            "sampling": artifact["sampling"],
            "lineage": lineage,
        })
    plan = {
        "schema": "14.1a",
        "games_played": False,
        "collection_authorized": False,
        "code_pin": _code_pin(),
        "source_checkpoints": checkpoints,
        "strata": list(STRATA),
        "search": {"search": "3,4,16", "honest": 4, "search_lead": 1, "search_threads": 2},
        "opponents": opponents,
        "source_games": [],
        "tags": list(TAGS),
        "ordinary_control": True,
        "provenance": list(PROVENANCE),
        "quotas": {
            "frozen": True,
            "games": FROZEN_GAMES,
            "per_tag": {tag: FROZEN_PER_TAG for tag in TAGS},
            "ordinary": FROZEN_PER_TAG,
            "decisions": FROZEN_DECISIONS,
            "per_source_stratum": 40,
            "per_game_cap": 3,
            "selection_seed": 14102,
        },
        "games": {
            "per_cell": 10,
            "seed": 141,
            "cells": 60,
            "physical_cores": 120,
        },
        "behaviour": dict(BEHAVIOUR),
        "outputs": list(PLAN_OUTPUTS),
    }
    validate_plan(plan, root)
    return plan


def _scan_name(value):
    if isinstance(value, dict):
        for item in value.values():
            _scan_name(item)
    elif isinstance(value, list):
        for item in value:
            _scan_name(item)
    elif isinstance(value, str) and "blackmamba" in value.lower():
        raise ProbeRefused(f"BlackMamba trajectory refused: {value}")


def validate_plan(plan, root=ROOT, launch=False):
    if not isinstance(plan, dict) or plan.get("schema") != "14.1a":
        raise ProbeRefused("schema must be 14.1a")
    if plan.get("games_played") is not False:
        raise ProbeRefused("this plan stores no captured games")
    if plan.get("collection_authorized") is not False:
        raise ProbeRefused("collection is not authorized by the plan file")
    _scan_name(plan)
    pin = plan.get("code_pin") or {}
    if pin.get("engine_sha256") != sha256_file(root / ENGINE_REL):
        raise ProbeRefused("engine hash does not match engine/fice.h")
    if pin.get("abi") != abi_version():
        raise ProbeRefused("abi does not match engine/fice.h")
    if launch and str(pin.get("git", "")).endswith("-dirty"):
        raise ProbeRefused("a capture launch needs a clean commit")
    found = []
    for checkpoint in plan.get("source_checkpoints") or []:
        artifact, _path = _artifact(checkpoint["weights"], root)
        if checkpoint.get("weights_sha256") != artifact["weights_sha256"]:
            raise ProbeRefused(f"checkpoint hash does not match {checkpoint['weights']}")
        if checkpoint.get("id") not in REQUIRED_CHECKPOINTS:
            raise ProbeRefused(f"source checkpoint {checkpoint.get('id')} is not s41c, s42a or the pick")
        found.append(checkpoint["id"])
    if tuple(found) != REQUIRED_CHECKPOINTS:
        raise ProbeRefused("source checkpoints are s41c, s42a and the pick, in that order")
    opponents = plan.get("opponents") or []
    if not opponents:
        raise ProbeRefused("the family split is missing")
    refuse_reserved_lineage(opponents)
    for opponent in opponents:
        artifact, _path = _artifact(opponent["weights"], root)
        if opponent.get("weights_sha256") != artifact["weights_sha256"]:
            raise ProbeRefused(f"opponent hash does not match {opponent['weights']}")
        if opponent["lineage"]["run_id"] != artifact["run_id"]:
            raise ProbeRefused(f"{opponent['id']} run id does not match its sidecar")
        parent_rel = opponent["lineage"].get("parent_weights")
        if parent_rel:
            parent, _parent_path = _artifact(parent_rel, root)
            if opponent["lineage"].get("parent_weights_sha256") != parent["weights_sha256"]:
                raise ProbeRefused(f"{opponent['id']} parent hash does not match the file")
            if opponent["lineage"].get("parent_run") != parent["run_id"]:
                raise ProbeRefused(f"{opponent['id']} parent run does not match the parent file")
    if plan.get("tags") != list(TAGS):
        raise ProbeRefused("the five neutral tags are fixed")
    if plan.get("ordinary_control") is not True:
        raise ProbeRefused("ordinary-state controls are required")
    if plan.get("strata") != list(STRATA):
        raise ProbeRefused("plain and search stay separate")
    if plan.get("behaviour") != BEHAVIOUR:
        raise ProbeRefused("behaviour definitions are frozen")
    held = set(load_held_out())
    for game in plan.get("source_games") or []:
        if game.get("opponent") in held or game.get("id") in held:
            raise ProbeRefused(f"panel held-out game refused as a corpus source: {game.get('id')}")
        _scan_name(game)
    return plan


def capture(plan, entries, root=ROOT):
    """Capture only after the reviewer freezes the quotas, on a clean pin."""
    quotas = plan.get("quotas") or {}
    if quotas.get("frozen") is not True:
        raise ProbeRefused(
            "reviewer has not frozen game count, per-tag quotas and decision count"
        )
    validate_plan(plan, root, launch=True)
    if not isinstance(quotas.get("games"), int) or not isinstance(quotas.get("decisions"), int):
        raise ProbeRefused("frozen quotas need a game count and a decision count")
    per_tag = quotas.get("per_tag")
    if not isinstance(per_tag, dict) or set(per_tag) != set(TAGS):
        raise ProbeRefused("frozen per-tag quotas cover the five neutral tags")
    _require_checkpoints(entries)
    _bind_game_splits(entries)
    table = coverage(entries)
    missing = {
        tag: per_tag[tag] - table["tag"].get(tag, 0)
        for tag in TAGS if table["tag"].get(tag, 0) < per_tag[tag]
    }
    if missing or table["decisions"] < quotas["decisions"] or table["games"] < quotas["games"]:
        raise ProbeRefused(f"coverage shortfall; quotas stay frozen: {missing or quotas}")
    return {"coverage": table, "identities": entry_identities(entries)}


def _require_checkpoints(entries):
    present = {entry["checkpoint"] for entry in entries}
    missing = [name for name in REQUIRED_CHECKPOINTS if name not in present]
    if missing:
        raise ProbeRefused(f"missing required checkpoint artifacts: {missing}")


def _bind_game_splits(entries):
    seen = {}
    for entry in entries:
        game = entry["source_game"]
        split = entry["split"]
        if game in seen and seen[game] != split:
            raise ProbeRefused(f"adjacent source-game leakage: {game}")
        seen[game] = split


def entry_identity(entry):
    payload = {field: entry[field] for field in IDENTITY_FIELDS}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def entry_identities(entries):
    return [entry_identity(entry) for entry in entries]


def tag_decisions(decisions, tables, poke):
    """Neutral tags from the archive, plus ordinary when none of the five fire."""
    tagged = []
    for decision in decisions:
        found = tags_for_seat(decision["p"], decision["seat"], tables, poke)
        labels = found or [ORDINARY]
        for label in labels:
            row = dict(decision)
            row["tag"] = label
            tagged.append(row)
    return tagged


def coverage(entries):
    report = {
        "tag": {}, "family": {}, "seat": {}, "game": {}, "checkpoint": {}, "stratum": {},
        "decisions": 0, "games": 0,
    }
    games = set()
    for entry in entries:
        report["tag"][entry["tag"]] = report["tag"].get(entry["tag"], 0) + 1
        report["decisions"] += 1
        for key in ("family", "seat", "checkpoint", "stratum"):
            bucket = report[key]
            label = str(entry[key])
            bucket[label] = bucket.get(label, 0) + 1
        games.add(entry["source_game"])
        report["game"][entry["source_game"]] = report["game"].get(entry["source_game"], 0) + 1
    report["games"] = len(games)
    return report


def approach_measures(fighters):
    dx = fighters[1]["cx"] - fighters[0]["cx"]
    dv = fighters[1]["sx"] - fighters[0]["sx"]
    distance = abs(dx)
    closing = 0.0 if distance == 0 else -(dx * dv) / distance
    return distance, closing


def _free(fighter):
    return fighter["control"] == 1 and fighter["state"] != "DOWN"


def _actionable(fighters, poke):
    distance, _closing = approach_measures(fighters)
    return all(_free(fighter) for fighter in fighters) and distance <= poke


def is_guard(action):
    return isinstance(action, str) and "_GUARD" in action and not action.endswith("_RECOV")


def is_attack(action):
    if not isinstance(action, str) or "GUARD" in action or action.endswith("_RECOV"):
        return False
    return action not in (
        "STAND", "CROUCH", "AIR", "FORWARD_WALK", "DASH", "BACK_STEP",
        "JUMP", "BACK_JUMP", "FOR_JUMP",
    )


def _resolved(decision, seat):
    """The motion the engine is in, not the integer key index in `actions`."""
    return decision["p"][seat].get("action")


def behaviour_counts(sequence, seat, poke, jump_in, tables):
    """Counts from logged snaps. Integer `actions` are not read.

    The resolved motion is `p[seat]["action"]` on the following decision.
    The opener resets every round. The HP-cost window is tested on every
    decision, including ones where nobody lost HP.
    """
    counts = {name: 0.0 for name in BEHAVIOUR}
    slow_opportunities = 0
    guard_opportunities = 0
    approach_frames = 0
    opener_seen = False
    after_opener = False
    opener_round = None
    for index, decision in enumerate(sequence):
        fighters = decision["p"]
        nxt = sequence[index + 1] if index + 1 < len(sequence) else None
        if decision.get("round") != opener_round:
            opener_seen = False
            after_opener = False
            opener_round = decision.get("round")
        distance, closing = approach_measures(fighters)
        tags = tags_for_seat(fighters, seat, tables, poke)
        if "approach" in tags:
            approach_frames += 1
            counts["approach_distance"] += distance
            counts["approach_closing_speed"] += closing
        resolved = _resolved(nxt, seat) if nxt is not None else None
        opp_resolved = _resolved(nxt, 1 - seat) if nxt is not None else None
        if resolved in AIR_NORMALS and distance <= jump_in:
            counts["jump_in_attempt"] += 1
            if nxt is not None and nxt["p"][1 - seat]["hp"] < fighters[1 - seat]["hp"]:
                counts["jump_in_success"] += 1
        if _actionable(fighters, poke):
            slow_opportunities += 1
            if resolved in SLOW_COMMITMENTS:
                counts["slow_commitment"] += 1
        if nxt is not None and is_attack(opp_resolved) and _free(fighters[seat]):
            guard_opportunities += 1
            counts["guard_opportunity"] += 1
            if is_guard(resolved):
                counts["guard_action"] += 1
        clear = all(_free(fighter) for fighter in fighters) and distance > poke
        if after_opener and clear:
            after_opener = False
        if nxt is None or nxt.get("round") != decision.get("round"):
            continue
        dealt = fighters[1 - seat]["hp"] - nxt["p"][1 - seat]["hp"]
        lost = fighters[seat]["hp"] - nxt["p"][seat]["hp"]
        if dealt > 0 and not opener_seen:
            counts["opener_damage"] += dealt
            opener_seen = True
            after_opener = True
        elif after_opener and lost > 0:
            counts["subsequent_hp_cost"] += lost
    counts["approach_frames"] = approach_frames
    counts["slow_opportunities"] = slow_opportunities
    counts["guard_opportunities"] = guard_opportunities
    return counts


def source_game_interval(per_game, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """95% bootstrap interval of the mean, resampling source games."""
    values = [float(value) for value in per_game]
    n = len(values)
    if n < 2:
        return {"mean": None if n == 0 else values[0], "low": None, "high": None,
                "n_games": n, "interval": "undefined", "resamples": resamples, "seed": seed}
    mean = sum(values) / n
    state = seed & 0x7FFFFFFF
    draws = []
    for _ in range(resamples):
        total = 0.0
        for _game in range(n):
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            total += values[state % n]
        draws.append(total / n)
    draws.sort()
    low = draws[int(0.025 * (resamples - 1))]
    high = draws[int(0.975 * (resamples - 1))]
    return {"mean": mean, "low": low, "high": high, "n_games": n,
            "interval": "source_game_bootstrap_95", "resamples": resamples, "seed": seed}


def behaviour_report(games, seat, poke, jump_in, tables):
    """Means and rates. Each game is (source_game, decision sequence)."""
    rows = [behaviour_counts(sequence, seat, poke, jump_in, tables) for _game, sequence in games]
    def interval(values):
        return source_game_interval(values)
    def rate(num, den):
        values = []
        for row in rows:
            values.append(0.0 if row[den] == 0 else row[num] / row[den])
        out = interval(values)
        out["numerator"] = num
        out["denominator"] = den
        out["denominator_total"] = sum(row[den] for row in rows)
        return out
    return {
        "approach_distance": rate("approach_distance", "approach_frames"),
        "approach_closing_speed": rate("approach_closing_speed", "approach_frames"),
        "jump_in_success": rate("jump_in_success", "jump_in_attempt"),
        "slow_commitment": rate("slow_commitment", "slow_opportunities"),
        "guard": rate("guard_action", "guard_opportunities"),
        # 16.0a: the decision-snapshot count, kept for history under its new name.
        # The per-frame detector in tools/guard_metrics.py is the guard measure.
        "guard_at_next_decision": rate("guard_action", "guard_opportunities"),
        "opener_damage": interval([row["opener_damage"] for row in rows]),
        "subsequent_hp_cost": interval([row["subsequent_hp_cost"] for row in rows]),
        "n_games": len(rows),
    }


def behaviour_table(groups):
    """Occupancy and restored-state actions, kept in separate columns.

    `groups` maps (checkpoint, seat, stratum) to visited entries, and
    `probes` maps a shared state id to {checkpoint: action}.
    """
    occupancy = []
    for key, entries in sorted(groups.items()):
        checkpoint, seat, stratum = key
        tags = {}
        for entry in entries:
            tags[entry["tag"]] = tags.get(entry["tag"], 0) + 1
        occupancy.append({
            "checkpoint": checkpoint, "seat": seat, "stratum": stratum,
            "n": len(entries), "tags": tags, "kind": "occupancy",
        })
    return {
        "occupancy": occupancy,
        "occupancy_is_action_quality": False,
    }


def probe_actions(states):
    """Action each checkpoint takes from one restored state id."""
    rows = []
    for state_id, actions in sorted(states.items()):
        chosen = sorted(actions.items())
        differ = len({action for _checkpoint, action in chosen}) > 1
        rows.append({
            "state_id": state_id, "actions": dict(chosen), "action_difference": differ,
            "kind": "restored_probe",
        })
    return rows


def deployment_features(state):
    if state.get("truth") is not None:
        raise ProbeRefused("truth-state evaluation cannot supply deployment features")
    return {key: value for key, value in state.items() if key != "truth"}


CAPTURE_DIR = ROOT / "eval" / "research" / "14.1" / "capture"
ROLLOUT_SEED = 14104
REPEAT_SEEDS = (14105, 14106, 14107)
TV_FLOOR = 0.20
# The sealed-game fixture chooses the same action whether search_begin runs on
# every lead frame or only at the target. The old disagreement was the
# threaded-search race. Prefix stays: it is the clock 14.1 was scored with,
# and search_lead_execute still writes the live honest particles.
SEARCH_LEAD = "prefix"
# 14.1b runs each search with a begin only at the target. On the 480 frozen
# states, target equals prefix in 2880/2880 default-cell choices (self and set,
# three seeds) and in the all-legal H64 spot check, at about a tenth of the cost.
FACTOR_LEAD = "target"
SEARCH_LEAD_REASON = (
    "On the sealed seat-1 fixture, prefix and target choose the same action at "
    "every sampled frame. That disagreement was the threaded-search race. "
    "search_lead_execute still calls honest_rebuild and search_assign_members "
    "on the live search, and search_choose_diag still consumes the policy RNG, "
    "so the scored path keeps a begin on every lead frame."
)
PROBE_TAGS = TAGS + (ORDINARY,)


def capture_cells():
    """60 cells: 3 sources, 2 strata, 2 seats, 5 opponents. 10 games each."""
    cells = []
    for source in REQUIRED_CHECKPOINTS:
        for stratum in STRATA:
            for seat in (0, 1):
                for opponent in OPPONENTS:
                    cells.append({
                        "name": f"{source}-{stratum}-{opponent['id']}-s{seat}",
                        "source": source,
                        "stratum": stratum,
                        "seat": seat,
                        "opponent": opponent["id"],
                        "split": opponent["split"],
                        "games": 10,
                        "seed": 141,
                        "search": stratum == "search",
                    })
    if len(cells) != 60:
        raise ProbeRefused(f"the frozen corpus is 60 cells, got {len(cells)}")
    return cells


def _draw(state):
    return (state * 1103515245 + 12345) & 0x7FFFFFFF


def sample_decisions(rows, per_tag=40, cap=3, seed=14102):
    """40 per tag per source per stratum, at most 3 from one source game."""
    grouped = {}
    for row in rows:
        grouped.setdefault((row["checkpoint"], row["stratum"], row["tag"]), []).append(row)
    chosen = []
    state = seed & 0x7FFFFFFF
    short = {}
    for source in REQUIRED_CHECKPOINTS:
        for stratum in STRATA:
            for tag in PROBE_TAGS:
                by_game = {}
                for row in grouped.get((source, stratum, tag), []):
                    by_game.setdefault(row["source_game"], []).append(row)
                eligible = []
                for game in sorted(by_game):
                    order = list(by_game[game])
                    for index in range(len(order) - 1, 0, -1):
                        state = _draw(state)
                        swap = state % (index + 1)
                        order[index], order[swap] = order[swap], order[index]
                    eligible.extend(order[:cap])
                for index in range(len(eligible) - 1, 0, -1):
                    state = _draw(state)
                    swap = state % (index + 1)
                    eligible[index], eligible[swap] = eligible[swap], eligible[index]
                if len(eligible) < per_tag:
                    short[f"{source}/{stratum}/{tag}"] = per_tag - len(eligible)
                else:
                    chosen.extend(eligible[:per_tag])
    if short:
        raise ProbeRefused(f"decision shortfall; quotas stay frozen: {short}")
    return chosen


def _decision_index(calls):
    """(round, frame) -> action, with frame counted from the round's first tick."""
    grouped = {}
    for call in calls:
        if call.get("round_end"):
            continue
        grouped.setdefault(int(call.get("round_index") or 0), []).append(call)
    found = {}
    for rnd, rows in grouped.items():
        base = rows[0]["tick"]
        for row in rows:
            if row.get("decision") and isinstance(row.get("action"), int):
                found[(rnd, row["tick"] - base)] = row["action"]
    return found


def seal_capture(capture_dir, meta):
    """Stamp both seats' actions onto the Java log and write the manifest.

    Replay confirmation reads this file. A capture without both actions is
    not sealed.
    """
    import gzip
    capture_dir = Path(capture_dir)
    java = json.loads((capture_dir / "java_log.json").read_text(encoding="utf-8"))
    p1 = json.loads((capture_dir / "p1.json").read_text(encoding="utf-8"))
    p2 = json.loads((capture_dir / "p2.json").read_text(encoding="utf-8"))
    left = _decision_index(p1["calls"])
    right = _decision_index(p2["calls"])
    stamped = 0
    for rnd, frames in enumerate(java["rounds"]):
        for frame in frames:
            key = (rnd, frame["current_frame"])
            if key not in left or key not in right:
                continue
            frame["_decision"] = {"P1": left[key], "P2": right[key]}
            stamped += 1
    if stamped == 0:
        raise ProbeRefused(f"{capture_dir} has no decision where both seats recorded an action")
    packed = capture_dir / "java_log.json.gz"
    with gzip.GzipFile(filename="", mode="wb", fileobj=packed.open("wb"), mtime=0) as handle:
        handle.write(json.dumps(java).encode("utf-8"))
    (capture_dir / "java_log.json").unlink()
    manifest = {
        "producer": "eval_bridge",
        "game_id": meta["game_id"],
        "characters": ["ZEN", "ZEN"],
        "rounds": meta["rounds"],
        "round_frames": meta["round_frames"],
        "delay": 14,
        "action_repeat": 4,
        "seed": meta["seed"],
        "seat": meta["seat"],
        "files": {"java_log": "java_log.json.gz"},
        "checkpoint": {"kind": "checkpoint", "path": meta["weights"]},
        "opponent": {"kind": "checkpoint", "path": meta["opponent_weights"]},
        "source": meta["source"],
        "stratum": meta["stratum"],
        "split": meta["split"],
        "family": meta["opponent"],
    }
    (capture_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def _cell_present(path):
    if not path.is_dir():
        return False
    if any(path.glob("*.jsonl")):
        return True
    return any(path.glob("captures/*/*/manifest.json"))


def _load_confirmed(cell_dir):
    """Replay-confirm every sealed game, then read every round's decisions."""
    from tools.position_archive import (
        CHARS, controls_from_rounds, corpus_sources, decisions_from_rounds,
        load_held_out, load_json_auto, replay_log,
    )
    manifests = sorted(cell_dir.glob("captures/*/*/manifest.json"))
    if not manifests:
        return []
    work = cell_dir / "_replay"
    reports, _games = corpus_sources(
        cell_dir, CHARS, ROOT / "engine/build/fice_replay", work, load_held_out())
    by_id = {row["source_id"]: row for row in reports}
    loaded = []
    for manifest_path in manifests:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        report = by_id.get(manifest["game_id"])
        if report is None or not report.get("exact"):
            reason = None if report is None else report.get("reason")
            raise ProbeRefused(f"{manifest['game_id']} did not replay: {reason}")
        log = load_json_auto(manifest_path.parent / manifest["files"]["java_log"])
        exact, detail, replayed = replay_log(
            ROOT / "engine/build/fice_replay", CHARS, log,
            manifest["characters"][0], manifest["characters"][1],
            int(manifest["rounds"]), int(manifest["round_frames"]), work)
        if not exact:
            raise ProbeRefused(f"{manifest['game_id']} did not replay: {detail}")
        # Control comes from the replay log. fice_replay writes it through
        # fice_log_frame. The bridge java log has no _extra.control.
        decisions = decisions_from_rounds(log["rounds"], controls_from_rounds(replayed["rounds"]))
        if not decisions:
            raise ProbeRefused(f"{manifest['game_id']} replayed with no decisions")
        loaded.append((manifest, manifest_path.parent, decisions))
    return loaded


def plain_distribution(manifest, actions, weights, seat):
    """Exact masked probabilities at the restored prefix. No sampling."""
    import subprocess
    from tools.eval_bridge import sha256_file
    from tools.position_archive import CHARS, config_block
    binary = ROOT / "engine/build/fice_archive"
    entry = {
        "c1": manifest["characters"][0], "c2": manifest["characters"][1],
        "seed": manifest["seed"], "rounds": manifest["rounds"],
        "round_frames": manifest["round_frames"], "delay": manifest["delay"],
        "action_repeat": manifest["action_repeat"], "java_round_start": 1,
        "mirror_spawn": 0, "policy_cadence": "frame",
        "engine_sha256": sha256_file(ROOT / "engine/fice.h"),
        "actions": actions,
    }
    cmd = [
        str(binary), "probs", "--chars", str(CHARS),
        "--c1", entry["c1"], "--c2", entry["c2"], "--seed", str(entry["seed"]),
        "--seat", str(seat), "--rounds", str(entry["rounds"]),
        "--round-frames", str(entry["round_frames"]), "--delay", str(entry["delay"]),
        "--action-repeat", str(entry["action_repeat"]),
        "--java-round-start", "1", "--mirror-spawn", "0",
        "--policy-cadence", "frame", "--engine-sha", entry["engine_sha256"],
        "--policy-weights", str(weights),
    ]
    prefix = config_block(entry) + "".join(f"{pair[0]} {pair[1]}\n" for pair in actions)
    result = subprocess.run(cmd, input=prefix, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        raise ProbeRefused(result.stderr.strip() or "plain distribution failed")
    payload = json.loads(result.stdout)
    total = sum(payload["probs"])
    if abs(total - 1.0) > 1e-4:
        raise ProbeRefused(f"plain probabilities sum to {total}")
    return payload


def _total_variation(left, right):
    if len(left) != len(right):
        raise ProbeRefused("probability lengths differ")
    return 0.5 * sum(abs(a - b) for a, b in zip(left, right))


def _argmax(probs):
    return max(range(len(probs)), key=lambda index: probs[index])


# Task 14.1b. Today's search is the default of every axis. The model set is
# an argument the reviewer names at the freeze. Collection stays refused.
AXIS_CANDIDATES = ("top3", "all")
AXIS_HORIZONS = (16, 32, 64)
AXIS_MODELS = ("self", "set", "oracle")
AXIS_DEFAULT = {"candidates": "top3", "horizon": 16, "model": "self"}
ALL_LEGAL_K = 42
FACTOR_N = 4
OPP_MODEL_MAX = 4
# Reviewer freeze, 2026-11-06. score.py --capture refuses any other values.
FACTOR_SEARCHER = "s41c"
FACTOR_STATES = 480
FACTOR_PER_TAG_STRATUM = 40
FACTOR_REPEATS = 3
FACTOR_JUDGE_SEEDS = (14108, 14109)
FACTOR_THREADS = 2
FACTOR_HONEST = 4
FACTOR_ORACLE_CELLS = (
    {"candidates": "top3", "horizon": 16},
    {"candidates": "all", "horizon": 64},
)
FACTOR_MODEL_SET = (
    {
        "id": "s32-exp-ship-s94",
        "step": 99614720,
        "split": "train",
        "weights": "eval/bridge_checkpoints/s32-exp-ship-s94/0000000099614720.bin",
        "lineage": {
            "run_id": "s32-exp-ship-s94",
            "parent_run": None,
            "training_target": "s23-gen2-d8-s77",
        },
    },
    {
        "id": "s40a2-exp-picksearch-frompick-s99",
        "step": 99614720,
        "split": "train",
        "weights": "eval/bridge_checkpoints/s40a2-exp-picksearch-frompick-s99/0000000099614720.bin",
        "lineage": {
            "run_id": "s40a2-exp-picksearch-frompick-s99",
            "parent_run": "s39d-gen2-d14-s77",
            "training_target": "s39d-gen2-d14-s77",
        },
    },
    {
        "id": "s39d-gen2-d14-s77",
        "step": 299892736,
        "split": "train",
        "weights": "eval/bridge_checkpoints/s39d-gen2-d14-s77/0000000299892736.bin",
        "lineage": {
            "run_id": "s39d-gen2-d14-s77",
            "parent_run": None,
            "training_target": None,
        },
    },
)
FACTOR_THRESHOLDS = {
    "harmful_override": {"rate": 0.25, "low": 0.15},
    "omission": {"rate": 0.20, "low": 0.10},
    "horizon_reversal": {"rate": 0.15, "low": 0.10},
    "shared_neutral": {"rate": 0.25, "low": 0.15},
    "model_harm_gap": {"rate": 0.10, "low": 0.0},
}


def refuse_model_set(members):
    """Refuse s39b2 and any reserved member. Lineage overlap uses the 14.1a rule."""
    if not isinstance(members, list) or not members:
        raise ProbeRefused("model set is empty")
    if len(members) > OPP_MODEL_MAX:
        raise ProbeRefused(f"model set has {len(members)} members; the search holds {OPP_MODEL_MAX}")
    opponents = []
    for member in members:
        if not isinstance(member, dict):
            raise ProbeRefused("model set member is not a record")
        run = str(member.get("run_id") or member.get("id") or "")
        weights = str(member.get("weights") or "")
        if "s39b2" in run or "s39b2" in weights:
            raise ProbeRefused(f"model set refuses reserved {run or weights}")
        lineage = member.get("lineage") or {
            "run_id": run,
            "parent_run": member.get("parent_run"),
            "training_target": member.get("training_target"),
        }
        opponents.append({
            "id": str(member.get("id") or run),
            "split": member.get("split") or "train",
            "lineage": lineage,
        })
    refuse_reserved_lineage(opponents)
    for opponent in opponents:
        if opponent["split"] == "reserved" or "s39b2" in opponent["id"]:
            raise ProbeRefused(f"model set refuses reserved member {opponent['id']}")
    return members


def refuse_factor_collection():
    raise ProbeRefused(
        "14.1b repeat count, effect thresholds and the model set are not frozen")


def _axis_k(candidates):
    if candidates == "top3":
        return 3
    if candidates == "all":
        return ALL_LEGAL_K
    raise ProbeRefused(f"candidates {candidates}")


def _search_choice(record_path, manifest, weights, seat, rollout_seed, repeat_seed, rnd, frame,
                   lead=None, candidates="top3", horizon=16, model="self", model_paths=None,
                   collect=False, threads=2):
    """One search choice from the recorded wires. Rollout and repeat seeds are separate.

    lead "prefix" begins a search on every lead frame up to the target.
    lead "target" begins only on the lead frame of the target decision.
    The default arguments are today's search: top 3, horizon 16, self model.
    """
    import base64
    import ctypes
    from bridge.fice import Engine
    if horizon not in AXIS_HORIZONS:
        raise ProbeRefused(f"horizon {horizon}")
    if model not in AXIS_MODELS:
        raise ProbeRefused(f"model {model}")
    if model == "self" and model_paths:
        raise ProbeRefused("self model takes no weights")
    if model == "oracle" and (not model_paths or len(model_paths) != 1):
        raise ProbeRefused("oracle needs the exact opponent weights")
    if model == "set" and not model_paths:
        raise ProbeRefused("model set needs weights")
    engine = Engine()
    calls = json.loads(Path(record_path).read_text(encoding="utf-8"))["calls"]
    handle = engine.search_create(
        str(weights), str(ROOT / "third_party/FightingICE7.1/data/characters"),
        manifest["characters"][0], manifest["characters"][1], seat,
        _axis_k(candidates), FACTOR_N, int(horizon), 4, int(threads), rollout_seed)
    try:
        engine._lib.fice_search_set_clock.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        engine._lib.fice_search_set_clock.restype = ctypes.c_int
        if engine._lib.fice_search_set_clock(
                handle, int(manifest["delay"]), int(manifest["action_repeat"])) != 0:
            raise ProbeRefused("search clock was refused")
        engine.search_set_match(handle, int(manifest["rounds"]), int(manifest["round_frames"]))
        engine.search_set_lead(handle, 1)
        engine._lib.fice_search_set_policy_rng.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        engine._lib.fice_search_set_policy_rng.restype = None
        engine._lib.fice_search_set_policy_rng(handle, int(repeat_seed))
        if model == "oracle":
            engine.search_set_opponent_model(handle, model_paths[0])
        elif model == "set":
            engine.search_set_opponent_models(
                handle, [(path, 1.0) for path in model_paths])
        if collect:
            engine.search_factor_enable(handle)
        mode = SEARCH_LEAD if lead is None else lead
        if mode not in ("prefix", "target"):
            raise ProbeRefused(f"search lead {mode}")
        grouped = {}
        for call in calls:
            if not call.get("round_end"):
                grouped.setdefault(int(call.get("round_index") or 0), []).append(call)
        rows = grouped.get(rnd) or []
        base = rows[0]["tick"] if rows else 0
        repeat = int(manifest["action_repeat"])
        for row in rows:
            local = row["tick"] - base
            if local > frame:
                break
            wire = base64.b64decode(row["wire"])
            ctrl_row = row["ctrl"]
            ctrl = engine.ctrl(
                ctrl_row["action"], ctrl_row["key"], ctrl_row["phase"], repeat, ctrl_row["valid"])
            engine.search_observe(handle, wire, int(row.get("own_key") or 0), ctrl)
            decision = local % repeat == 0
            is_lead = (not decision) and local % repeat == (repeat - 1) % repeat
            if is_lead and (mode == "prefix" or local + 1 == frame):
                engine.search_begin(handle)
            if decision and local == frame:
                mask = [1 if bit == "1" else 0 for bit in row["mask"]]
                while len(mask) < engine.num_issuable:
                    mask.append(0)
                action = engine.search_decide(handle, mask)
                if not collect:
                    return action
                record = engine.search_factor_diag(handle)
                record["action"] = action
                record["legal"] = sum(mask)
                return action, record
        raise ProbeRefused(f"decision round {rnd} frame {frame} is not in {record_path}")
    finally:
        engine.search_free(handle)


def search_axis(record_path, manifest, weights, seat, rollout_seed, repeat_seed, rnd, frame,
                candidates="top3", horizon=16, model="self", model_paths=None, lead=None):
    """One axis cell. Defaults reproduce _search_choice. Oracle rows are labelled."""
    _action, record = _search_choice(
        record_path, manifest, weights, seat, rollout_seed, repeat_seed, rnd, frame,
        lead=lead, candidates=candidates, horizon=horizon, model=model,
        model_paths=model_paths, collect=True)
    record["candidates"] = candidates
    record["horizon"] = int(horizon)
    record["model"] = model
    record["oracle"] = model == "oracle"
    index = record["chosen_index"]
    q = record["q"]
    record["chosen_return"] = q[index] if index is not None and 0 <= index < len(q) else None
    return record


def _game_stat(rows, value_of):
    per_game = {}
    for row in rows:
        value = value_of(row)
        if value is None:
            continue
        per_game.setdefault(row["source_game"], []).append(float(value))
    values = [sum(bucket) / len(bucket) for bucket in per_game.values()]
    out = source_game_interval(values)
    out["n"] = len(rows)
    return out


def _omission(row):
    q = row.get("q") or []
    index = row.get("chosen_index")
    if not q or index is None or index < 0 or index >= len(q):
        return None
    return max(q) - q[index]


def _coverage(row):
    legal = row.get("legal")
    k = row.get("k")
    if not legal:
        return None
    return k / legal


def _state_id(row):
    return (row["source_game"], row.get("frame"), row.get("seat"), row.get("repeat", 0))


def _cell_rows(rows):
    cells = {}
    for row in rows:
        key = (row["candidates"], row["horizon"], row["model"])
        cells.setdefault(key, []).append(row)
    report = []
    for key in sorted(cells, key=lambda item: (item[1], item[0], item[2])):
        bucket = cells[key]
        candidates, horizon, model = key
        changed = []
        if candidates != AXIS_DEFAULT["candidates"]:
            changed.append("candidates")
        if horizon != AXIS_DEFAULT["horizon"]:
            changed.append("horizon")
        if model != AXIS_DEFAULT["model"]:
            changed.append("model")
        override = _game_stat(bucket, lambda row: 1.0 if row["action"] != row["plain_action"] else 0.0)
        override["hits"] = sum(1 for row in bucket if row["action"] != row["plain_action"])
        report.append({
            "candidates": candidates,
            "horizon": horizon,
            "model": model,
            "oracle": False,
            "axes_changed": changed,
            "n": len(bucket),
            "n_games": len({row["source_game"] for row in bucket}),
            "n_repeats": len({row.get("repeat", 0) for row in bucket}),
            "override": override,
            "omission": _game_stat(bucket, _omission),
            "coverage": _game_stat(bucket, _coverage),
        })
    return report


def _pair_rate(pairs, pred):
    per_game = {}
    for left, right in pairs:
        per_game.setdefault(left["source_game"], []).append(1.0 if pred(left, right) else 0.0)
    values = [sum(bucket) / len(bucket) for bucket in per_game.values()]
    out = source_game_interval(values)
    out["n"] = len(pairs)
    out["hits"] = sum(1 for left, right in pairs if pred(left, right))
    return out


def _contrasts(rows):
    index = {}
    for row in rows:
        index[(*_state_id(row), row["candidates"], row["horizon"], row["model"])] = row
    candidate = []
    continuation = []
    disagreement = []
    for row in rows:
        if row["candidates"] != "all":
            continue
        key = (*_state_id(row), "top3", row["horizon"], row["model"])
        top = index.get(key)
        if top is None:
            continue
        label = (row["horizon"], row["model"])
        best = max(range(len(row["q"])), key=lambda i: row["q"][i]) if row["q"] else None
        best_action = row["candidate"][best] if best is not None else None
        top_q = None
        if top["action"] in row["candidate"]:
            top_q = row["q"][row["candidate"].index(top["action"])]
        regret = None if top_q is None or best is None else row["q"][best] - top_q
        missed = best_action is not None and best_action not in top["candidate"]
        candidate.append((label, row, missed, regret))
    for row in rows:
        if row["horizon"] == 16:
            continue
        key = (*_state_id(row), row["candidates"], 16, row["model"])
        short = index.get(key)
        if short is None or not row["q"]:
            continue
        short_q = None
        if short["action"] in row["candidate"]:
            short_q = row["q"][row["candidate"].index(short["action"])]
        worse = short_q is not None and short_q < max(row["q"])
        reversed_choice = short["action"] != row["action"]
        continuation.append(((row["candidates"], row["horizon"], row["model"]), row, reversed_choice, worse))
    for row in rows:
        if row["model"] != "set":
            continue
        key = (*_state_id(row), row["candidates"], row["horizon"], "self")
        self_row = index.get(key)
        if self_row is None:
            continue
        disagree = row["action"] != self_row["action"]
        plain_return = row.get("plain_return")
        harm = (row["action"] != row["plain_action"] and plain_return is not None
                and row.get("chosen_return") is not None and row["chosen_return"] < plain_return)
        disagreement.append(((row["candidates"], row["horizon"]), row, self_row, disagree, harm))
    candidate_out = []
    for label in sorted({item[0] for item in candidate}):
        group = [item for item in candidate if item[0] == label]
        flags = {id(item[1]): item[2] for item in group}
        regrets = {id(item[1]): item[3] for item in group if item[3] is not None}
        missed = _pair_rate([(item[1], item[1]) for item in group],
                            lambda left, _right: flags[id(left)])
        regret = _game_stat([item[1] for item in group if id(item[1]) in regrets],
                            lambda row: regrets[id(row)])
        candidate_out.append({
            "horizon": label[0], "model": label[1], "missed": missed, "regret": regret,
        })
    continuation_out = []
    for label in sorted({item[0] for item in continuation}):
        group = [item for item in continuation if item[0] == label]
        rev = {id(item[1]): item[2] for item in group}
        worse = {id(item[1]): item[3] for item in group}
        continuation_out.append({
            "candidates": label[0], "horizon": label[1], "model": label[2],
            "from_horizon": 16,
            "reversal": _pair_rate([(item[1], item[1]) for item in group],
                                   lambda left, _right: rev[id(left)]),
            "short_worse": _pair_rate([(item[1], item[1]) for item in group],
                                      lambda left, _right: worse[id(left)]),
        })
    disagree_out = []
    for label in sorted({item[0] for item in disagreement}):
        group = [item for item in disagreement if item[0] == label]
        flags = {id(item[1]): item[3] for item in group}
        harms = {id(item[1]): item[4] for item in group}
        disagree_rows = [item[1] for item in group if item[3]]
        agree_rows = [item[1] for item in group if not item[3]]
        disagree_out.append({
            "candidates": label[0], "horizon": label[1],
            "disagree": _pair_rate([(item[1], item[1]) for item in group],
                                   lambda left, _right: flags[id(left)]),
            "harm_given_disagree": _game_stat(disagree_rows, lambda row: 1.0 if harms[id(row)] else 0.0),
            "harm_given_agree": _game_stat(agree_rows, lambda row: 1.0 if harms[id(row)] else 0.0),
        })
    return {
        "candidate": candidate_out,
        "continuation": continuation_out,
        "model_disagreement": disagree_out,
    }


def factor_cells():
    """The 12 pooled cells. Oracle is not one of them."""
    cells = []
    for candidates in AXIS_CANDIDATES:
        for horizon in AXIS_HORIZONS:
            for model in ("self", "set"):
                cells.append({"candidates": candidates, "horizon": horizon, "model": model})
    return cells


def factor_freeze_constants():
    """The reviewer freeze. A file that is not this object is refused."""
    return {
        "searcher": FACTOR_SEARCHER,
        "states": FACTOR_STATES,
        "tags": list(PROBE_TAGS),
        "per_tag_stratum": FACTOR_PER_TAG_STRATUM,
        "strata": ["plain", "search"],
        "repeats": FACTOR_REPEATS,
        "repeat_seeds": list(REPEAT_SEEDS),
        "rollout_seed": ROLLOUT_SEED,
        "threads": FACTOR_THREADS,
        "honest": FACTOR_HONEST,
        "n": FACTOR_N,
        "lead": FACTOR_LEAD,
        "cells": factor_cells(),
        "oracle_cells": [dict(cell) for cell in FACTOR_ORACLE_CELLS],
        "judge": {
            "candidates": "all",
            "horizon": 64,
            "model": "self",
            "seeds": list(FACTOR_JUDGE_SEEDS),
        },
        "model_set": [dict(member) for member in FACTOR_MODEL_SET],
        "thresholds": {name: dict(bounds) for name, bounds in FACTOR_THRESHOLDS.items()},
    }


def freeze_matches(payload):
    return payload == factor_freeze_constants()


def _median(values):
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return None
    mid = count // 2
    if count % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def _qmap(row):
    return {action: value for action, value in zip(row.get("candidate") or [], row.get("q") or [])}


def _judge_means(judge_rows):
    """Q_judge(state, action) is the mean of the two judge seeds.

    m is twice the median absolute seed difference, over states and actions.
    """
    paired = {}
    for row in judge_rows:
        key = (row["source_game"], row.get("frame"), row.get("seat"))
        slot = paired.setdefault(key, {})
        seed = row.get("judge_seed")
        for action, value in _qmap(row).items():
            slot.setdefault(action, {})[seed] = value
    means = {}
    gaps = []
    for key, actions in paired.items():
        means[key] = {}
        for action, seeds in actions.items():
            present = [seeds[seed] for seed in FACTOR_JUDGE_SEEDS if seed in seeds]
            if len(present) == len(FACTOR_JUDGE_SEEDS):
                gaps.append(abs(present[0] - present[1]))
                means[key][action] = sum(present) / len(present)
            elif present:
                means[key][action] = present[0]
    margin = None if not gaps else 2.0 * _median(gaps)
    return means, margin


def _state_key(row):
    return (row["source_game"], row.get("frame"), row.get("seat"))


def _better(left, right, margin):
    """left is better than right when it leads by at least the margin."""
    if left is None or right is None or margin is None:
        return False
    return left >= right + margin


def _lookup(means, row, action):
    return means.get(_state_key(row), {}).get(action)


def _best_action(means, row):
    table = means.get(_state_key(row), {})
    if not table:
        return None, None
    action = max(table, key=lambda item: table[item])
    return action, table[action]


def _rate_diff(left_rows, right_rows, pred):
    """Bootstrap of the left rate minus the right rate, by source game."""
    def pack(rows):
        acc = {}
        for row in rows:
            hit, count = acc.setdefault(row["source_game"], [0, 0])
            acc[row["source_game"]] = [hit + (1 if pred(row) else 0), count + 1]
        return acc

    left, right = pack(left_rows), pack(right_rows)
    games = sorted(set(left) | set(right))

    def rates(draw):
        def one(table):
            hit = count = 0
            for game in draw:
                if game not in table:
                    continue
                hit += table[game][0]
                count += table[game][1]
            if count == 0:
                return None
            return hit / count
        a, b = one(left), one(right)
        if a is None or b is None:
            return None
        return a - b

    point = rates(games)
    if len(games) < 2 or point is None:
        return {"mean": point, "low": None, "high": None, "n_games": len(games),
                "interval": "undefined"}
    state = BOOTSTRAP_SEED & 0x7FFFFFFF
    draws = []
    for _ in range(BOOTSTRAP_RESAMPLES):
        draw = []
        for _game in range(len(games)):
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            draw.append(games[state % len(games)])
        value = rates(draw)
        if value is not None:
            draws.append(value)
    draws.sort()
    if not draws:
        return {"mean": point, "low": None, "high": None, "n_games": len(games),
                "interval": "undefined"}
    return {
        "mean": point,
        "low": draws[int(0.025 * (len(draws) - 1))],
        "high": draws[int(0.975 * (len(draws) - 1))],
        "n_games": len(games),
        "interval": "source_game_bootstrap_95",
    }


def _passes(stat, bounds):
    if stat is None or stat.get("mean") is None or stat.get("low") is None:
        return False
    return stat["mean"] >= bounds["rate"] and stat["low"] > bounds["low"]


def _group_rows(rows, group):
    if group == "pooled":
        return rows
    if group == "neutral":
        return [row for row in rows if row.get("tag") in TAGS]
    if group == "ordinary":
        return [row for row in rows if row.get("tag") == ORDINARY]
    raise ProbeRefused(f"unknown tag group {group}")


def _frozen_contrasts(rows, means, margin):
    """The four frozen contrasts. Search Q never judges itself."""
    default = [row for row in rows
               if row.get("candidates") == "top3" and row.get("horizon") == 16
               and row.get("model") == "self"]
    overrides = [row for row in default if row["action"] != row["plain_action"]]

    def plain_better(row):
        return _better(
            _lookup(means, row, row["plain_action"]),
            _lookup(means, row, row["action"]), margin)

    def plain_ahead(row):
        left = _lookup(means, row, row["plain_action"])
        right = _lookup(means, row, row["action"])
        return left is not None and right is not None and left > right

    def omitted(row):
        best, best_q = _best_action(means, row)
        choice_q = _lookup(means, row, row["action"])
        held = set(row.get("candidate") or [])
        return (best is not None and best not in held
                and _better(best_q, choice_q, margin))

    harmful = _game_stat(overrides, lambda row: 1.0 if plain_better(row) else 0.0)
    harmful_raw = _game_stat(overrides, lambda row: 1.0 if plain_ahead(row) else 0.0)
    omission = _game_stat(default, lambda row: 1.0 if omitted(row) else 0.0)
    index = {}
    for row in rows:
        if row.get("candidates") == "top3" and row.get("model") == "self":
            index[(*_state_id(row), row["horizon"])] = row
    paired = []
    for row in rows:
        if not (row.get("candidates") == "top3" and row.get("horizon") == 64
                and row.get("model") == "self"):
            continue
        short = index.get((*_state_id(row), 16))
        if short is None:
            continue
        paired.append((short, row))

    def reversed_choice(left, right):
        return left["action"] != right["action"]

    def reversed_worse(left, right):
        if left["action"] == right["action"]:
            return False
        return _better(
            _lookup(means, right, right["action"]),
            _lookup(means, left, left["action"]), margin)

    reversal = _pair_rate(paired, reversed_choice)
    reversal_worse = _pair_rate(paired, reversed_worse)

    def both_worse(row):
        _best, best_q = _best_action(means, row)
        return (_better(best_q, _lookup(means, row, row["plain_action"]), margin)
                and _better(best_q, _lookup(means, row, row["action"]), margin))

    neutral = _group_rows(default, "neutral")
    ordinary = _group_rows(default, "ordinary")
    shared = _game_stat(neutral, lambda row: 1.0 if both_worse(row) else 0.0)
    ordinary_rate = _game_stat(ordinary, lambda row: 1.0 if both_worse(row) else 0.0)
    shared_gap = _rate_diff(neutral, ordinary, both_worse)
    self_rows = {( *_state_id(row), row["candidates"], row["horizon"]): row
                 for row in rows if row.get("model") == "self"}
    model = []
    for candidates in AXIS_CANDIDATES:
        for horizon in AXIS_HORIZONS:
            disagree_rows = []
            agree_rows = []
            for row in rows:
                if row.get("model") != "set" or row.get("candidates") != candidates \
                        or row.get("horizon") != horizon:
                    continue
                other = self_rows.get((*_state_id(row), candidates, horizon))
                if other is None:
                    continue
                harm = row["action"] != row["plain_action"] and plain_better(row)
                marked = dict(row, _disagree=row["action"] != other["action"], _harm=harm)
                (disagree_rows if marked["_disagree"] else agree_rows).append(marked)
            compared = disagree_rows + agree_rows
            model.append({
                "candidates": candidates,
                "horizon": horizon,
                "disagree": _game_stat(compared, lambda row: 1.0 if row["_disagree"] else 0.0),
                "harm_given_disagree": _game_stat(
                    disagree_rows, lambda row: 1.0 if row["_harm"] else 0.0),
                "harm_given_agree": _game_stat(
                    agree_rows, lambda row: 1.0 if row["_harm"] else 0.0),
                "harm_gap": _rate_diff(
                    disagree_rows, agree_rows, lambda row: row["_harm"]),
            })
    return {
        "harmful_override": harmful,
        "harmful_override_unmargined": harmful_raw,
        "omission": omission,
        "horizon_reversal": reversal,
        "horizon_reversal_worse": reversal_worse,
        "shared_neutral": shared,
        "ordinary_failure": ordinary_rate,
        "shared_neutral_gap": shared_gap,
        "model_disagreement": model,
    }


def _verdict_for(splits):
    """Open a ticket only when calibration and reserved each pass. Train is not evidence."""
    thresholds = FACTOR_THRESHOLDS

    def side(name, field):
        block = splits.get(name, {}).get("frozen", {}).get("pooled", {})
        return block.get(field)

    def both(field, key):
        return all(_passes(side(split, field), thresholds[key])
                   for split in ("calibration", "reserved"))

    def gap_both():
        ok = []
        for split in ("calibration", "reserved"):
            gap = splits.get(split, {}).get("frozen", {}).get("pooled", {}).get("shared_neutral_gap")
            neutral = side(split, "shared_neutral")
            ok.append(_passes(neutral, thresholds["shared_neutral"])
                      and gap is not None and gap.get("low") is not None and gap["low"] > 0)
        return all(ok)

    reserved_models = splits.get("reserved", {}).get("frozen", {}).get("pooled", {}).get(
        "model_disagreement") or []
    predicts = False
    for item in reserved_models:
        gap = item.get("harm_gap") or {}
        if _passes(gap, FACTOR_THRESHOLDS["model_harm_gap"]):
            predicts = True
            break
    open_14_2 = both("harmful_override", "harmful_override") or both("omission", "omission")
    open_14_4 = both("horizon_reversal_worse", "horizon_reversal")
    open_14_3 = gap_both()
    return {
        "14.2": "open" if open_14_2 else "inconclusive",
        "14.4": "open" if open_14_4 else "inconclusive",
        "14.3": "open" if open_14_3 else "inconclusive",
        "model_disagreement_predicts_harm": predicts,
    }


def factor_report(rows, freeze=None):
    """Full axis matrix. Oracle and judge rows stay out of every pooled cell.

    Without a freeze the verdict stays null. With the reviewer freeze, m and
    the four contrasts are computed from the judge seeds, per neutral tags,
    ordinary, and pooled.
    """
    oracle = [row for row in rows if row.get("oracle")]
    judge = [row for row in rows if row.get("judge")]
    kept = [row for row in rows if not row.get("oracle") and not row.get("judge")]
    splits = {}
    for split in ("train", "calibration", "reserved"):
        block = [row for row in kept if row.get("split") == split]
        if not block and not any(row.get("split") == split for row in judge):
            continue
        splits[split] = {"cells": _cell_rows(block), **_contrasts(block)}
    latency = []
    by_cell = {}
    for row in kept:
        by_cell.setdefault((row["candidates"], row["horizon"], row["model"]), []).append(row.get("ms"))
    for key in sorted(by_cell):
        samples = [value for value in by_cell[key] if value is not None]
        latency.append({
            "candidates": key[0], "horizon": key[1], "model": key[2],
            "n": len(samples),
            "mean_ms": (sum(samples) / len(samples)) if samples else None,
        })
    report = {
        "thresholds_frozen": False,
        "verdict": None,
        "collection": "refused" if freeze is None else "frozen",
        "oracle_excluded": len(oracle),
        "splits": splits,
        "latency": latency,
    }
    if freeze is None:
        return report
    if not freeze_matches(freeze):
        raise ProbeRefused("freeze does not match the code constants")
    means, margin = _judge_means(judge)
    report["thresholds_frozen"] = True
    report["margin"] = margin
    for split, block in list(splits.items()):
        group_rows = [row for row in kept if row.get("split") == split]
        frozen = {}
        for group in ("pooled", "neutral", "ordinary"):
            frozen[group] = _frozen_contrasts(_group_rows(group_rows, group), means, margin)
        block["frozen"] = frozen
    report["verdict"] = _verdict_for(splits)
    return report


def factor_sample(score):
    """The frozen 480 s41c states. Any other count is refused."""
    sample = [row for row in score.get("sample") or [] if row.get("checkpoint") == FACTOR_SEARCHER]
    if len(sample) != FACTOR_STATES:
        raise ProbeRefused(f"s41c sample is {len(sample)}, the freeze is {FACTOR_STATES}")
    counts = {}
    for row in sample:
        counts[(row.get("tag"), row.get("stratum"))] = counts.get((row.get("tag"), row.get("stratum")), 0) + 1
    for tag in PROBE_TAGS:
        for stratum in ("plain", "search"):
            got = counts.get((tag, stratum), 0)
            if got != FACTOR_PER_TAG_STRATUM:
                raise ProbeRefused(
                    f"s41c {tag} {stratum} has {got} states, the freeze is {FACTOR_PER_TAG_STRATUM}")
    return sample


def _restored_hash(score, sample):
    matches = [
        row.get("restored_hash") for row in score.get("probe_rows") or []
        if row.get("source_game") == sample["source_game"] and row.get("frame") == sample["frame"]
        and row.get("seat") == sample["seat"] and row.get("tag") == sample.get("tag")
    ]
    if len(matches) == 1:
        return matches[0]
    return None


def _locate_decision(manifest, decisions, sample, restored_hash, weights):
    matches = [index for index, row in enumerate(decisions) if row["frame"] == sample["frame"]]
    if not matches:
        raise ProbeRefused(
            f"{sample['source_game']} has no decision at frame {sample['frame']}")
    if len(matches) == 1:
        return matches[0]
    if not restored_hash:
        raise ProbeRefused(
            f"{sample['source_game']} frame {sample['frame']} is in more than one round")
    for index in matches:
        prefix = [row["actions"] for row in decisions[:index]]
        payload = plain_distribution(manifest, prefix, weights, sample["seat"])
        if payload.get("hash") == restored_hash:
            return index
    raise ProbeRefused(
        f"{sample['source_game']} frame {sample['frame']} matched no restored hash")


def _factor_one(task):
    import time
    _index, sample, manifest, decisions, plain = task
    record = sample["record"]
    weights = sample["weights"]
    oracle = sample["oracle_weights"]
    set_paths = sample["set_paths"]
    prefix = [row["actions"] for row in decisions[:sample["index"]]]
    if plain is None:
        started = time.perf_counter()
        plain = plain_distribution(manifest, prefix, weights, sample["seat"])
        plain["_ms"] = (time.perf_counter() - started) * 1e3
    if "draw" not in plain:
        raise ProbeRefused("plain distribution did not return the draw")
    draw = plain["draw"]
    base = {
        "tag": sample["tag"], "split": manifest["split"], "seat": sample["seat"],
        "source_game": sample["source_game"], "round": decisions[sample["index"]]["round"],
        "frame": sample["frame"],
    }

    def pack(choice, repeat, ms, judge=False, judge_seed=None):
        row = dict(base)
        row.update({
            "repeat": repeat, "plain_action": draw, "ms": ms,
            "candidates": choice["candidates"], "horizon": choice["horizon"],
            "model": choice["model"], "oracle": bool(choice.get("oracle")),
            "judge": judge, "action": choice.get("action"), "q": choice.get("q"),
            "candidate": choice.get("candidate"), "k": choice.get("k"),
            "chosen_index": choice.get("chosen_index"),
            "chosen_return": choice.get("chosen_return"), "legal": choice.get("legal"),
        })
        if judge_seed is not None:
            row["judge_seed"] = judge_seed
        return row

    rows = []
    cells = list(factor_cells())
    for extra in FACTOR_ORACLE_CELLS:
        cells.append({**extra, "model": "oracle"})
    for cell in cells:
        paths = None
        if cell["model"] == "set":
            paths = set_paths
        elif cell["model"] == "oracle":
            paths = [oracle]
        for seed in REPEAT_SEEDS:
            started = time.perf_counter()
            choice = search_axis(
                record, manifest, weights, sample["seat"], ROLLOUT_SEED, seed,
                base["round"], base["frame"], candidates=cell["candidates"],
                horizon=cell["horizon"], model=cell["model"], model_paths=paths,
                lead=FACTOR_LEAD)
            rows.append(pack(choice, seed, (time.perf_counter() - started) * 1e3))
    for seed in FACTOR_JUDGE_SEEDS:
        started = time.perf_counter()
        # The judge's rollout seed is its own (14108, 14109), so its noise is
        # independent of the searched cells, which all roll out at 14104.
        choice = search_axis(
            record, manifest, weights, sample["seat"], seed, REPEAT_SEEDS[0],
            base["round"], base["frame"], candidates="all", horizon=64, model="self",
            lead=FACTOR_LEAD)
        rows.append(pack(
            choice, seed, (time.perf_counter() - started) * 1e3, judge=True, judge_seed=seed))
    return rows


def factor_rows(score_json, capture, jobs=1):
    """Frozen s41c states, every cell and repeat, plus the two judge seeds.

    This is the collection path. The runner does not call it.
    """
    score_path = Path(score_json)
    score = json.loads(score_path.read_text(encoding="utf-8"))
    sample = factor_sample(score)
    refuse_model_set([dict(member) for member in FACTOR_MODEL_SET])
    set_paths = [str(ROOT / member["weights"]) for member in FACTOR_MODEL_SET]
    loaded = {}
    tasks = []
    for index, row in enumerate(sample):
        cell, _sep, _game = row["source_game"].rpartition("-g")
        if cell not in loaded:
            games = _load_confirmed(Path(capture) / cell)
            loaded[cell] = {item[0]["game_id"]: item for item in games}
        found = loaded[cell].get(row["source_game"])
        if found is None:
            raise ProbeRefused(f"missing capture for {row['source_game']}")
        manifest, game, decisions = found
        weights = ROOT / SOURCES[FACTOR_SEARCHER]
        seat = row["seat"]
        if manifest.get("split") not in ("train", "calibration", "reserved"):
            raise ProbeRefused(f"{row['source_game']} has no recorded split")
        # eval_bridge manifests name players by position: checkpoint is P1 and
        # opponent is P2, so s41c's opponent is P2 at seat 0 and P1 at seat 1.
        if seat == 0:
            oracle = manifest["opponent"]["path"]
        else:
            oracle = manifest["checkpoint"]["path"]
        located = _locate_decision(
            manifest, decisions, row, _restored_hash(score, row), weights)
        record = game / ("p1.json" if seat == 0 else "p2.json")
        tasks.append((index, {
            "tag": row["tag"], "seat": seat, "source_game": row["source_game"],
            "frame": row["frame"], "index": located, "record": str(record),
            "weights": str(weights), "oracle_weights": str(ROOT / oracle)
            if not str(oracle).startswith("/") else oracle,
            "set_paths": set_paths,
        }, manifest, decisions, None))
    probed = ordered_map(tasks, jobs, _factor_worker)
    rows = []
    for block in probed:
        rows.extend(block)
    return rows


def _factor_worker(task):
    return task[0], _factor_one(task)


def states_per_minute(n, seconds):
    if n < 1 or seconds <= 0:
        return 0.0
    return n / seconds * 60.0


def _probe_one(task):
    """One sampled state. The masked distributions stay on the row."""
    _index, sample, manifest, capture, decisions = task
    capture = Path(capture)
    index = next(
        i for i, decision in enumerate(decisions)
        if decision["round"] == sample["round"] and decision["frame"] == sample["frame"])
    prefix = [row["actions"] for row in decisions[:index]]
    plain = {}
    search = {seed: {} for seed in REPEAT_SEEDS}
    record = capture / ("p1.json" if sample["seat"] == 0 else "p2.json")
    for name, weights in SOURCES.items():
        payload = plain_distribution(manifest, prefix, ROOT / weights, sample["seat"])
        probs = list(payload["probs"])
        plain[name] = {"action": _argmax(probs), "probs": probs, "hash": payload["hash"]}
        for seed in REPEAT_SEEDS:
            search[seed][name] = _search_choice(
                record, manifest, ROOT / weights, sample["seat"],
                ROLLOUT_SEED, seed, sample["round"], sample["frame"])
    names = list(plain)
    pairs = []
    for left_i, left in enumerate(names):
        for right in names[left_i + 1:]:
            pairs.append(_total_variation(plain[left]["probs"], plain[right]["probs"]))
    mean_tv = sum(pairs) / len(pairs) if pairs else None
    varied = 0
    for name in names:
        actions = [search[seed][name] for seed in REPEAT_SEEDS]
        if len(set(actions)) > 1:
            varied += 1
    cross = any(
        len({search[seed][name] for name in names}) > 1 for seed in REPEAT_SEEDS)
    return {
        "row": {
            "source_game": sample["source_game"], "tag": sample["tag"], "seat": sample["seat"],
            "frame": sample["frame"], "plain": plain, "search": search,
            "restored_hash": plain[sample["checkpoint"]]["hash"],
            "mean_pairwise_total_variation": mean_tv,
            "tv_floor": TV_FLOOR,
        },
        "tag": sample["tag"],
        "plain_diff": any(tv >= TV_FLOOR for tv in pairs),
        "argmax_diff": len({plain[name]["action"] for name in names}) > 1,
        "mean_tv": mean_tv,
        "search_diff": cross,
        "within_varied": varied,
        "within_sources": len(names),
    }


def _probe_worker(task):
    return task[0], _probe_one(task)


def _task_name(task):
    if isinstance(task, tuple) and task and isinstance(task[0], int):
        sample = task[1] if len(task) > 1 and isinstance(task[1], dict) else None
        if sample is not None:
            return (f"index {task[0]} game {sample.get('source_game')} "
                    f"round {sample.get('round')} frame {sample.get('frame')} "
                    f"seat {sample.get('seat')}")
        return f"index {task[0]} {task[1] if len(task) > 1 else ''}".strip()
    return repr(task)


def ordered_map(tasks, jobs, worker, timeout=900):
    """Run worker over tasks. Each worker returns (index, value). Values follow task order.

    A dead or timed-out worker is a named failure. It does not hang the pool.
    The whole score is still refused.
    """
    jobs = int(jobs)
    if jobs < 1:
        raise ProbeRefused("jobs must be at least 1")
    tasks = list(tasks)
    if not tasks:
        return []

    def one(task):
        try:
            return worker(task)
        except ProbeRefused:
            raise
        except Exception as exc:
            raise ProbeRefused(f"state failed {_task_name(task)}: {exc}") from exc

    if jobs == 1:
        pairs = [one(task) for task in tasks]
    else:
        import multiprocessing as mp
        with mp.get_context("fork").Pool(jobs) as pool:
            pending = [(task, pool.apply_async(worker, (task,))) for task in tasks]
            pairs = []
            for task, result in pending:
                try:
                    pairs.append(result.get(timeout=timeout))
                except ProbeRefused:
                    raise
                except Exception as exc:
                    raise ProbeRefused(f"state failed {_task_name(task)}: {exc}") from exc
    pairs = sorted(pairs, key=lambda item: item[0])
    return [value for _index, value in pairs]


def _echo_slow(task):
    import time
    index, value = task
    time.sleep(0.01 * ((value % 3) + 1))
    return index, value


def _search_within_row(tag, pairs):
    """pairs are (sources that varied, sources) for one state.

    rate counts source-states. state_rate counts states where any source
    varies across the repeat seeds. With the same source count on every
    state, state_rate is at least rate.
    """
    varied = sum(pair[0] for pair in pairs)
    sources = sum(pair[1] for pair in pairs)
    states = len(pairs)
    states_any = sum(1 for pair in pairs if pair[0] > 0)
    return {
        "tag": tag, "stratum": "search_within", "n": sources,
        "differences": varied,
        "rate": (varied / sources) if sources else None,
        "state_rate": (states_any / states) if states else None,
        "rollout_seed": ROLLOUT_SEED, "repeat_seeds": list(REPEAT_SEEDS),
    }


def _probe_tables(samples, games_by_id, jobs=1):
    tasks = []
    for index, sample in enumerate(samples):
        manifest, capture, decisions = games_by_id[sample["source_game"]]
        tasks.append((index, sample, manifest, str(capture), decisions))
    probed = ordered_map(tasks, jobs, _probe_worker)
    rows = [item["row"] for item in probed]
    per_tag = {}
    for item in probed:
        bucket = per_tag.setdefault(item["tag"], {
            "plain": [], "argmax": [], "tv": [], "search": [], "within": [],
        })
        bucket["plain"].append(item["plain_diff"])
        bucket["argmax"].append(item["argmax_diff"])
        bucket["tv"].append(item["mean_tv"])
        bucket["search"].append(item["search_diff"])
        bucket["within"].append((item["within_varied"], item["within_sources"]))
    table = []
    for tag, bucket in sorted(per_tag.items()):
        flags = bucket["plain"]
        tvs = [value for value in bucket["tv"] if value is not None]
        table.append({
            "tag": tag, "stratum": "plain", "n": len(flags),
            "differences": sum(1 for flag in flags if flag),
            "rate": (sum(1 for flag in flags if flag) / len(flags)) if flags else None,
            "argmax_disagreement_rate": (
                sum(1 for flag in bucket["argmax"] if flag) / len(bucket["argmax"])
                if bucket["argmax"] else None),
            "mean_pairwise_total_variation": (sum(tvs) / len(tvs)) if tvs else None,
            "tv_floor": TV_FLOOR,
            "rollout_seed": ROLLOUT_SEED, "repeat_seeds": list(REPEAT_SEEDS),
        })
        search_flags = bucket["search"]
        table.append({
            "tag": tag, "stratum": "search", "n": len(search_flags),
            "differences": sum(1 for flag in search_flags if flag),
            "rate": (sum(1 for flag in search_flags if flag) / len(search_flags)) if search_flags else None,
            "rollout_seed": ROLLOUT_SEED, "repeat_seeds": list(REPEAT_SEEDS),
        })
        table.append(_search_within_row(tag, bucket["within"]))
    return table, rows


def tag_cells(tagged, quota=40):
    """neutral_close and pre_punish counts per source × stratum. Quotas stay frozen."""
    wanted = ("neutral_close", "pre_punish")
    cells = {}
    for row in tagged:
        key = (row["checkpoint"], row["stratum"])
        bucket = cells.setdefault(key, {tag: 0 for tag in wanted})
        if row["tag"] in bucket:
            bucket[row["tag"]] += 1
    out = []
    for (source, stratum), counts in sorted(cells.items()):
        out.append({
            "source": source, "stratum": stratum,
            "neutral_close": counts["neutral_close"],
            "pre_punish": counts["pre_punish"],
            "short": [tag for tag in wanted if counts[tag] < quota],
        })
    return out


def score_capture(root, cells=None, require_quota=True, probe_limit=None, jobs=1, probe=True):
    """Read a finished capture. A missing cell is a partial batch.

    Sealed eval_bridge games are replay-confirmed, then occupancy, behaviour
    and the restored-state probe are computed. A directory with no sealed
    game is only an inventory.
    """
    root = Path(root)
    cells = list(cells) if cells is not None else capture_cells()
    missing = [cell["name"] for cell in cells if not _cell_present(root / cell["name"])]
    if missing:
        raise ProbeRefused(f"partial capture, {len(missing)} cells missing")
    report = {
        "cells": len(cells),
        "games": sum(cell["games"] for cell in cells),
        "rollout_seed": ROLLOUT_SEED,
        "repeat_seeds": list(REPEAT_SEEDS),
        "capture": str(root),
    }
    sealed = [cell for cell in cells if any((root / cell["name"]).glob("captures/*/*/manifest.json"))]
    if not sealed:
        report["decision_rows"] = 0
        report["sample"] = []
        report["probe"] = "no decision logs"
        return report
    from tools.position_archive import CHARS, matchup_tables
    left, right, poke = matchup_tables(CHARS, "ZEN", "ZEN")
    tagged = []
    groups = {}
    games_by_id = {}
    for cell in sealed:
        for manifest, capture, decisions in _load_confirmed(root / cell["name"]):
            game_id = manifest["game_id"]
            labelled = []
            for index, decision in enumerate(decisions):
                decision = dict(decision)
                decision.update({
                    "checkpoint": cell["source"], "stratum": cell["stratum"],
                    "seat": cell["seat"], "family": cell["opponent"], "split": cell["split"],
                    "source_game": game_id,
                })
                labelled.append(decision)
            games_by_id[game_id] = (manifest, capture, labelled)
            tagged.extend(tag_decisions(labelled, (left, right), poke))
            groups.setdefault(
                (cell["source"], cell["stratum"], cell["seat"], cell["split"]), []).append(
                    (game_id, labelled))
    report["decision_rows"] = len({(row["source_game"], row["frame"], row["round"]) for row in tagged})
    report["occupancy"] = coverage(tagged)
    report["tag_cells"] = tag_cells(tagged)
    if not probe:
        report["probe"] = "not run"
        return report
    report["behaviour"] = []
    for key, games in sorted(groups.items()):
        source, stratum, seat, split = key
        block = behaviour_report(games, seat, poke, max(left["jump_in"], right["jump_in"]), (left, right))
        report["behaviour"].append({
            "source": source, "stratum": stratum, "seat": seat, "split": split, "rates": block,
        })
    if require_quota:
        sample = sample_decisions(tagged)
    else:
        sample = tagged[: probe_limit or len(tagged)]
    seen = []
    used = set()
    for row in sample:
        key = (row["source_game"], row["round"], row["frame"], row["seat"])
        if key in used:
            continue
        used.add(key)
        seen.append(row)
        if probe_limit is not None and len(seen) >= probe_limit:
            break
    import time
    started = time.perf_counter()
    table, detail = _probe_tables(seen, games_by_id, jobs=jobs)
    elapsed = time.perf_counter() - started
    report["probe_states"] = len(detail)
    report["probe_seconds"] = elapsed
    report["states_per_minute"] = (len(detail) / elapsed * 60.0) if detail and elapsed > 0 else 0.0
    report["search_prefix"] = SEARCH_LEAD
    report["search_prefix_reason"] = SEARCH_LEAD_REASON
    report["sample"] = [
        {"source_game": row["source_game"], "tag": row["tag"], "checkpoint": row["checkpoint"],
         "stratum": row["stratum"], "seat": row["seat"], "frame": row["frame"]}
        for row in sample
    ]
    report["probe"] = table
    report["probe_rows"] = detail
    return report


def write_plan(path=PLAN_PATH):
    plan = build_plan()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="14.1a diagnostic corpus plan. Does not capture games.")
    parser.add_argument("--write-plan", action="store_true")
    parser.add_argument("--plan", nargs="?", default=str(PLAN_PATH))
    parser.add_argument("--launch", action="store_true", help="refuse a dirty pin; still does not capture")
    parser.add_argument("--score", nargs="?", const=str(CAPTURE_DIR),
                        help="score a finished capture; refuses a partial directory")
    parser.add_argument("--occupancy", nargs="?", const=str(CAPTURE_DIR),
                        help="tag counts only; no restored-state probe")
    parser.add_argument("--seal", type=Path, help="stamp a one-game eval_bridge capture")
    parser.add_argument("--game-id", default="")
    parser.add_argument("--source", default="")
    parser.add_argument("--stratum", default="")
    parser.add_argument("--seat", type=int, default=0)
    parser.add_argument("--opponent", default="")
    parser.add_argument("--split", default="")
    parser.add_argument("--seed", type=int, default=141)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--round-frames", type=int, default=3600)
    parser.add_argument("--weights", default="")
    parser.add_argument("--opponent-weights", default="")
    parser.add_argument("--jobs", type=int, default=1,
                        help="process pool over sampled states; output stays in sample order")
    args = parser.parse_args(argv)
    try:
        if args.seal:
            seal_capture(args.seal, {
                "game_id": args.game_id, "source": args.source, "stratum": args.stratum,
                "seat": args.seat, "opponent": args.opponent, "split": args.split,
                "seed": args.seed, "rounds": args.rounds, "round_frames": args.round_frames,
                "weights": args.weights, "opponent_weights": args.opponent_weights,
            })
            print(args.seal / "manifest.json")
            return 0
        if args.occupancy:
            report = score_capture(args.occupancy, require_quota=False, probe=False)
            for row in report.get("tag_cells") or []:
                print(
                    f"{row['source']} {row['stratum']} "
                    f"neutral_close {row['neutral_close']} pre_punish {row['pre_punish']} "
                    f"short {row['short'] or 'none'}",
                    file=sys.stderr)
            print(json.dumps(report, indent=2))
            return 0
        if args.score:
            report = score_capture(args.score, jobs=args.jobs)
            states = report.get("probe_states")
            rate = report.get("states_per_minute")
            if isinstance(states, int) and isinstance(rate, (int, float)):
                print(f"probe {states} states, {rate:.2f} per minute", file=sys.stderr)
            print(json.dumps(report, indent=2))
            return 0
        if args.write_plan:
            print(write_plan(Path(args.plan)))
            return 0
        plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
        validate_plan(plan, launch=args.launch)
    except (ProbeRefused, ManifestRefused) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
