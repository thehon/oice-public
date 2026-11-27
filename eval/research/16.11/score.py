#!/usr/bin/env python3
"""16.11a. Scores the short real-time Thunder2021 screen against a reviewer freeze, and nothing else.

A block is three Java real-time cells of the same ship-or-candidate contract against Thunder2021 (the layout the
16.10c driver writes, and 16.11b's driver writes again):

    timing     the ship alone, a short host check (draft: 10 games, at most 0.1% late frames)
    ship       the control arm, scored (draft: 24 games, at most 1% late)
    candidate  the candidate arm, scored (draft: 24 games, at most 1% late)

    ROOT/ck/<cell>/Thunder2021.jsonl           one raw record per game (round_results)
    ROOT/ck/<cell>/Thunder2021.manifest.json   the bridge's own fingerprint of the run
    ROOT/reports/<cell>.json                   the bridge report (latency, identities, setup)
    ROOT/cells/<cell>.json                     the driver's cell record (manifest hash, host, UTC start/end, exit)

Statuses, in this order of precedence:

    INVALID_TIMING  any cell that is complete and valid has a late-frame share above its bound. The ship timing
                    check alone is enough, even when the scored cells were correctly skipped.
    PARTIAL         evidence is absent or incomplete: a cell missing, short, with a wrong identity, seat, setup,
                    hash, input-sync, host, manifest hash or exit, without timestamps or latency, or an arm with
                    fewer than two games. A rejected cell is never scored and the reason is listed.
    STOP            a complete valid block whose one-sided upper bound for candidate minus ship (Welch, from the
                    raw per-game margins) is below the freeze's bound (draft: -200 HP at 95%).
    ADVANCE         a complete valid block otherwise. It opens the remaining screens and the full retention check.

M is the mean per-game sum of round margins (`score_rounds`), so a game is scored the way every bridge cell is. A
freeze with `fabricated` true is a fixture: the result carries `fixture: true` and is never a verdict.

    score.py FREEZE.json ROOT          print the JSON result and the status, exit 0 for STOP or ADVANCE, else 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT_DIR))
from tools.bridge_scoring import score_rounds  # noqa: E402
from tools import compare  # noqa: E402

STATUSES = ("INVALID_TIMING", "PARTIAL", "STOP", "ADVANCE")
TOP_KEYS = ("schema_version", "kind", "fabricated", "id", "opponent", "backend", "arms", "cells", "stop")
OPPONENT_KEYS = ("jar_ai", "jar_sha256")
BACKEND_KEYS = ("seat", "rounds", "round_frames", "delay", "action_repeat", "c1", "c2", "search", "honest",
                "search_threads", "search_lead", "input_sync")
ARM_KEYS = ("weights", "weights_sha256", "sidecar_sha256")
CELL_KEYS = ("name", "arm", "games", "seed", "max_late_share")
CELL_ROLES = ("timing", "ship", "candidate")
STOP_KEYS = ("one_sided_level", "upper_bound_below")
SCHEMA_VERSION = 1
KIND = "thunder_short_screen"
HEX64 = set("0123456789abcdef")


class FreezeRefused(ValueError):
    """The freeze itself is malformed: nothing can be scored against it."""


def _hex(value, where):
    if not isinstance(value, str) or len(value) != 64 or set(value) - HEX64:
        raise FreezeRefused(f"{where} must be a 64-digit lowercase sha256")


def _object(value, keys, where):
    if not isinstance(value, dict) or set(value) != set(keys):
        raise FreezeRefused(f"{where} must have exactly the keys {list(keys)}")
    return value


def check_freeze(freeze):
    """Closed key sets and value checks. Raises FreezeRefused; returns the freeze."""
    _object(freeze, TOP_KEYS, "freeze")
    if freeze["schema_version"] != SCHEMA_VERSION or freeze["kind"] != KIND:
        raise FreezeRefused("schema_version/kind do not name a thunder_short_screen schema 1")
    if not isinstance(freeze["fabricated"], bool) or not isinstance(freeze["id"], str) or not freeze["id"]:
        raise FreezeRefused("fabricated must be a boolean and id a nonempty string")
    opp = _object(freeze["opponent"], OPPONENT_KEYS, "opponent")
    if opp["jar_ai"] != "Thunder2021":
        raise FreezeRefused("the screen is against Thunder2021 only")
    _hex(opp["jar_sha256"], "opponent.jar_sha256")
    backend = _object(freeze["backend"], BACKEND_KEYS, "backend")
    if backend["input_sync"] is not False:
        raise FreezeRefused("the real-time screen is not input-synced: backend.input_sync must be false")
    if backend["seat"] not in (0, 1) or isinstance(backend["seat"], bool):
        raise FreezeRefused("backend.seat must be 0 or 1")
    arms = _object(freeze["arms"], ("ship", "candidate"), "arms")
    for name, arm in arms.items():
        _object(arm, ARM_KEYS, f"arms.{name}")
        _hex(arm["weights_sha256"], f"arms.{name}.weights_sha256")
        _hex(arm["sidecar_sha256"], f"arms.{name}.sidecar_sha256")
    if arms["ship"]["weights_sha256"] == arms["candidate"]["weights_sha256"]:
        raise FreezeRefused("the candidate and the ship are the same checkpoint")
    cells = _object(freeze["cells"], CELL_ROLES, "cells")
    names = set()
    for role in CELL_ROLES:
        cell = _object(cells[role], CELL_KEYS, f"cells.{role}")
        if cell["arm"] not in ("ship", "candidate") or (role != "candidate") != (cell["arm"] == "ship"):
            raise FreezeRefused(f"cells.{role}.arm must be {'candidate' if role == 'candidate' else 'ship'}")
        if not isinstance(cell["name"], str) or not cell["name"] or cell["name"] in names or "/" in cell["name"]:
            raise FreezeRefused(f"cells.{role}.name must be a distinct plain name")
        names.add(cell["name"])
        if not isinstance(cell["games"], int) or isinstance(cell["games"], bool) or cell["games"] < 2:
            raise FreezeRefused(f"cells.{role}.games must be an integer of at least 2")
        if not isinstance(cell["seed"], int) or isinstance(cell["seed"], bool):
            raise FreezeRefused(f"cells.{role}.seed must be an integer")
        if not isinstance(cell["max_late_share"], (int, float)) or not 0 <= cell["max_late_share"] <= 1:
            raise FreezeRefused(f"cells.{role}.max_late_share must be in [0, 1]")
    if cells["ship"]["games"] != cells["candidate"]["games"] or cells["ship"]["seed"] != cells["candidate"]["seed"]:
        raise FreezeRefused("the ship and candidate cells must have the same games and seed")
    stop = _object(freeze["stop"], STOP_KEYS, "stop")
    if stop["one_sided_level"] != 0.95 or not isinstance(stop["upper_bound_below"], (int, float)):
        raise FreezeRefused("stop needs one_sided_level 0.95 and a numeric upper_bound_below")
    return freeze


def freeze_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# One cell.
# ---------------------------------------------------------------------------

def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def read_cell(root, role, freeze, freeze_sha, host=None):
    """Validate and summarise one cell. Returns {"ok": bool, "problems": [...], "summary": {...}}. A cell with any
    problem is not scored; its problems say whether it is absent, short or wrong."""
    cell = freeze["cells"][role]
    arm = freeze["arms"][cell["arm"]]
    backend, name = freeze["backend"], cell["name"]
    root = Path(root)
    problems = []

    def need(path):
        if not path.is_file():
            problems.append(f"missing {path.relative_to(root)}")
            return None
        try:
            return _read(path)
        except (OSError, ValueError) as exc:
            problems.append(f"unreadable {path.relative_to(root)}: {exc}")
            return None
    record = need(root / "cells" / f"{name}.json")
    report = need(root / "reports" / f"{name}.json")
    manifest = need(root / "ck" / name / "Thunder2021.manifest.json")
    rows_path = root / "ck" / name / "Thunder2021.jsonl"
    rows = None
    if not rows_path.is_file():
        problems.append(f"missing {rows_path.relative_to(root)}")
    else:
        try:
            rows = [json.loads(x) for x in rows_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        except ValueError as exc:
            problems.append(f"unreadable games file: {exc}")
    if record is not None:
        problems += _check_record(record, name, freeze_sha, host)
    summary = {"cell": name, "role": role, "arm": cell["arm"]}
    if report is not None:
        problems += _check_report(report, cell, arm, freeze)
        summary.update(_latency(report, problems))
    if manifest is not None and report is not None:
        want = {**{k: backend[k] for k in ("action_repeat", "c1", "c2", "delay", "honest", "input_sync", "rounds",
                                           "round_frames", "search", "search_lead", "search_threads", "seat")},
                "seed": cell["seed"]}
        got = (manifest.get("fingerprint") or {}).get("setup") or {}
        for key, value in want.items():
            if got.get(key) != value:
                problems.append(f"manifest setup {key} is {got.get(key)!r}, the freeze says {value!r}")
    if rows is not None:
        problems += _score_rows(rows, cell, backend, summary)
    if record is not None:
        summary["record"] = {k: record.get(k) for k in ("start_utc", "end_utc", "elapsed_s", "exit", "host")}
    return {"ok": not problems, "problems": problems, "summary": summary,
            "margins": summary.pop("margins", None) if not problems else None}


def _check_record(record, name, freeze_sha, host):
    out = []
    if record.get("cell") != name:
        out.append(f"cell record names {record.get('cell')!r}, expected {name!r}")
    if record.get("manifest_sha256") != freeze_sha:
        out.append("cell record's manifest hash is not the freeze's")
    if record.get("exit") != 0 or not _is_int(record.get("exit")):
        out.append(f"cell exit status is {record.get('exit')!r}")
    for key in ("start_utc", "end_utc"):
        value = record.get(key)
        if not isinstance(value, str) or not value.endswith("Z") or len(value) < 20:
            out.append(f"cell record has no {key}")
    if not isinstance(record.get("elapsed_s"), (int, float)) or record.get("elapsed_s", 0) <= 0:
        out.append("cell record has no elapsed time")
    if not isinstance(record.get("host"), dict) or not record["host"].get("id"):
        out.append("cell record has no host identity")
    elif host is not None and record["host"]["id"] != host:
        out.append(f"cell ran on host {record['host']['id']!r}, the timing check on {host!r}")
    return out


def _check_report(report, cell, arm, freeze):
    out = []
    backend = freeze["backend"]
    policy, opp, run, setup = (report.get(k) or {} for k in ("policy", "opponent", "run", "setup"))
    if policy.get("weights_sha256") != arm["weights_sha256"]:
        out.append("checkpoint hash is not the freeze's arm")
    if policy.get("sidecar_sha256") != arm["sidecar_sha256"]:
        out.append("sidecar hash is not the freeze's arm")
    if opp.get("jar_ai") != "Thunder2021" or opp.get("jar_sha256") != freeze["opponent"]["jar_sha256"]:
        out.append("opponent is not the frozen Thunder2021 jar")
    if run.get("input_sync") is not False:
        out.append("the cell was input-synced")
    if run.get("seat") != backend["seat"]:
        out.append(f"seat is {run.get('seat')!r}, the freeze says {backend['seat']}")
    if run.get("seed") != cell["seed"] or policy.get("seeds") != [cell["seed"]]:
        out.append("seed is not the freeze's")
    for key in ("rounds", "round_frames", "delay", "action_repeat", "search", "honest", "search_threads",
                "search_lead"):
        if setup.get(key) != backend[key]:
            out.append(f"setup {key} is {setup.get(key)!r}, the freeze says {backend[key]!r}")
    if setup.get("episodes") != cell["games"]:
        out.append(f"setup episodes is {setup.get('episodes')!r}, the freeze says {cell['games']}")
    return out


def _latency(report, problems):
    lat = report.get("latency")
    if not isinstance(lat, dict):
        problems.append("no latency block")
        return {}
    n, over = lat.get("n"), lat.get("over_16_67_ms")
    if not _is_int(n) or not _is_int(over) or n <= 0 or over < 0 or over > n:
        problems.append(f"latency numerator/denominator unusable: {over!r}/{n!r}")
        return {}
    return {"late_numerator": over, "late_denominator": n, "late_share": over / n,
            "latency_ms": {k: lat.get(k) for k in ("p50_ms", "p99_ms", "max_ms")}}


def _score_rows(rows, cell, backend, summary):
    out = []
    if len(rows) != cell["games"]:
        return [f"{len(rows)} of {cell['games']} games"]
    margins, wins, losses, draws, scores = [], 0, 0, 0, []
    for i, row in enumerate(rows):
        if row.get("self_index") != backend["seat"]:
            out.append(f"game {i} was played from seat {row.get('self_index')!r}")
            continue
        try:
            scored = score_rounds(row.get("round_results"), self_index=backend["seat"],
                                  expected_rounds=backend["rounds"])
        except ValueError as exc:
            out.append(f"game {i}: {exc}")
            continue
        if "hp_diff_sum" in row and row["hp_diff_sum"] != scored["hp_diff_sum"]:
            out.append(f"game {i}: recorded hp_diff_sum {row['hp_diff_sum']} is not the rounds' "
                       f"{scored['hp_diff_sum']}")
            continue
        margins.append(scored["hp_diff_sum"])
        wins += scored["match_outcome"] == "win"
        losses += scored["match_outcome"] == "loss"
        draws += scored["match_outcome"] == "draw"
        scores.append(scored["match_score"])
    if out:
        return out[:5] + ([f"... {len(out)} bad games"] if len(out) > 5 else [])
    summary.update({"games": len(margins), "M": statistics.fmean(margins),
                    "sd": statistics.stdev(margins) if len(margins) > 1 else None,
                    "round_majority": {"wins": wins, "losses": losses, "draws": draws},
                    "match_score": statistics.fmean(scores), "margins": margins})
    return out


# ---------------------------------------------------------------------------
# The block.
# ---------------------------------------------------------------------------

def welch_bounds(candidate, ship, one_sided_level=0.95):
    """candidate minus ship from raw per-game margins: the difference, its Welch standard error and degrees of
    freedom, the one-sided upper bound at `one_sided_level` and the two-sided 95% interval. Zero variance in both
    arms makes the bounds the difference itself."""
    n1, n2 = len(candidate), len(ship)
    diff = statistics.fmean(candidate) - statistics.fmean(ship)
    v1, v2 = statistics.variance(candidate), statistics.variance(ship)
    se2 = v1 / n1 + v2 / n2
    if se2 <= 0:
        return {"diff": diff, "se": 0.0, "df": None, "upper_one_sided": diff, "lower_two_sided": diff,
                "upper_two_sided": diff}
    se = math.sqrt(se2)
    df = se2 ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    one = compare._t_crit(df, alpha=2 * (1 - one_sided_level))
    two = compare._t_crit(df, alpha=0.05)
    return {"diff": diff, "se": se, "df": df, "upper_one_sided": diff + one * se,
            "lower_two_sided": diff - two * se, "upper_two_sided": diff + two * se}


def score_block(freeze, root, freeze_sha):
    """The block's status and everything behind it."""
    check_freeze(freeze)
    cells, problems = {}, {}
    host = None
    for role in CELL_ROLES:
        got = read_cell(root, role, freeze, freeze_sha, host)
        if role == "timing" and got["summary"].get("record", {}).get("host"):
            host = (got["summary"]["record"]["host"] or {}).get("id")
            if not got["ok"]:
                host = None
        cells[role] = got
        if got["problems"]:
            problems[role] = got["problems"]
    result = {"freeze_id": freeze["id"], "freeze_sha256": freeze_sha, "fixture": freeze["fabricated"],
              "cells": {r: {**c["summary"], "ok": c["ok"], "problems": c["problems"]} for r, c in cells.items()}}
    for r in result["cells"].values():
        r.pop("margins", None)
    late = {}
    for role, c in cells.items():
        share = c["summary"].get("late_share")
        if c["ok"] and share is not None:
            bound = freeze["cells"][role]["max_late_share"]
            late[role] = {"late_share": share, "bound": bound, "within": share <= bound}
    result["timing"] = late
    bad = [r for r, v in late.items() if not v["within"]]
    if bad:
        result["status"] = "INVALID_TIMING"
        result["reasons"] = [f"{r}: {late[r]['late_share']:.4%} late frames, bound {late[r]['bound']:.4%}"
                             for r in bad]
        return result
    missing = [f"{r}: {'; '.join(p[:3])}" for r, p in problems.items()]
    if missing or not all(c["ok"] for c in cells.values()):
        result["status"] = "PARTIAL"
        result["reasons"] = missing or ["incomplete evidence"]
        return result
    cand, ship = cells["candidate"]["margins"], cells["ship"]["margins"]
    bounds = welch_bounds(cand, ship, freeze["stop"]["one_sided_level"])
    result["candidate_minus_ship"] = bounds
    result["stop_rule"] = {"upper_bound_below": freeze["stop"]["upper_bound_below"]}
    if bounds["upper_one_sided"] < freeze["stop"]["upper_bound_below"]:
        result["status"] = "STOP"
        result["reasons"] = [f"one-sided upper bound {bounds['upper_one_sided']:.1f} is below "
                             f"{freeze['stop']['upper_bound_below']}"]
    else:
        result["status"] = "ADVANCE"
        result["reasons"] = ["the screen does not stop the candidate; the remaining screens and the full "
                             "retention check are open"]
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("freeze")
    parser.add_argument("root")
    args = parser.parse_args(argv)
    try:
        freeze = _read(args.freeze)
        result = score_block(freeze, args.root, freeze_hash(args.freeze))
    except (FreezeRefused, OSError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=1, sort_keys=True))
    print(result["status"] + (" (fixture, not a verdict)" if result["fixture"] else ""))
    return 0 if result["status"] in ("STOP", "ADVANCE") else 2


if __name__ == "__main__":
    sys.exit(main())
