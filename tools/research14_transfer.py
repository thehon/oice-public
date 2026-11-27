#!/usr/bin/env python3
"""Research line 14.0b. Historical transfer diagnostic and variance plan.

The metric list, family list and published audit order are fixed here,
before any comparison. Every frozen metric is reported. Nothing in this
module chooses a family, a weight, a threshold or a metric because it
matches the published audit ranking.

M is the mean of summed round HP margins. A match win is a round majority.
Draws are non-wins. Seats stay separate. A pooled seat mean is reported
beside them and is not a substitute for the seats.

The published audit order is the completed 100-game sample for the ship.
The earlier 30-game sample is checked only so it cannot be substituted.

No game is launched. Recorded rows are rescored. A checkpoint with no
recorded searched games in a block stays absent.
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path

if __package__:
    from .bridge_scoring import score_rounds
    from .eval_bridge import (
        abi_version, git_head, mean_interval, sha256_file, wilson_interval,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from tools.bridge_scoring import score_rounds
    from tools.eval_bridge import (
        abi_version, git_head, mean_interval, sha256_file, wilson_interval,
    )

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = 1
PHASE1_PATH = ROOT / "eval" / "research" / "14.0b" / "phase1.json"
PHASE2_PATH = ROOT / "eval" / "research" / "14.0b" / "phase2.json"
REPORT_PATH = ROOT / "eval" / "research" / "14.0b" / "report.md"
DIAGNOSTIC_PATH = ROOT / "eval" / "research" / "14.0b" / "diagnostic.json"
ENGINE_REL = "engine/fice.h"
PANEL_REL = "eval/panel/v4.json"
CHECKSUMS = ROOT / "third_party" / "comp_ais.sha256"
EXPECTED_ROUNDS = 3
AUDIT_THREADS = 2
# Two-sided 95% Student-t critical values, df = n - 1.
T_CRIT = {3: 4.302652729911275, 5: 2.7764451051977987}
MEANINGFUL_HP_EFFECT = 50
SD_GRID = (10, 15, 18, 20, 25, 30, 40, 50, 60, 80)
AUDIT_ORDER = ("s41c", "old_ship", "s42a", "pick")
METRICS = (
    {
        "id": "M",
        "unit": "HP",
        "higher_is_better": True,
        "scope": "seat",
        "tie": "exact_point_estimate",
    },
    {
        "id": "match_win_rate",
        "unit": "match_win_rate",
        "higher_is_better": True,
        "scope": "seat",
        "tie": "exact_point_estimate",
    },
    {
        "id": "M_pooled_seat_mean",
        "unit": "HP",
        "higher_is_better": True,
        "scope": "mean_of_seat_means",
        "tie": "exact_point_estimate",
    },
)
EFFECT_RATIONALE = (
    "50 HP is the standing head-to-head screen bar. "
    "It was fixed before this comparison. "
    "It is not fit to the published audit ranking."
)
SEED_RATIONALE = (
    "A 95% Student-t half-width is t times SD over sqrt(n): about 2.48 SD at n=3 "
    "(t=4.303) and about 1.24 SD at n=5 (t=2.776). "
    "Against a 50 HP effect, n=3 stays under that effect only for an SD below about 20 HP, "
    "and n=5 only below about 40 HP. "
    "SD 18-20 with n=3 is the reference half-width of about 45-50 HP, not 60, "
    "and it is an example rather than a measured paired-effect SD. "
    "Reserved-family variability may be larger. "
    "Neither seed count supports the claim without that SD, so the study is exploratory. "
    "The budget is revised before launch, or it stays exploratory. "
    "Seeds are not added after a result."
)

# Published order. Verification recomputes these from the cited files and
# refuses a mismatch. The 30-game ship sample is not this table.
PUBLISHED_AUDIT = {
    "s41c": {
        "source": "eval/research/13.2/bm/search/BlackMamba.jsonl",
        "n": 100, "seed": 2, "rounds": True,
        "M": -114, "low": -186, "high": -41,
        "wins": 37, "positive_hp": 34,
    },
    "old_ship": {
        "source": "eval/research/9.4c/search/search/BlackMamba.jsonl",
        "n": 30, "seed": 1, "rounds": False,
        "M": -284, "half_width": 127,
        "wins": 8, "positive_hp": 4,
    },
    "s42a": {
        "source": "eval/research/13.1/bm/search/BlackMamba.jsonl",
        "n": 30, "seed": 1, "rounds": True,
        "M": -428, "low": -522, "high": -335,
        "wins": 3, "positive_hp": 3,
    },
    "pick": {
        "source": "eval/research/12.7/bm/search/BlackMamba.jsonl",
        "n": 30, "seed": 1, "rounds": True,
        "M": -651, "low": -764, "high": -537,
        "wins": 0, "positive_hp": 0,
    },
}
EXCLUDED_AUDIT = {
    "id": "s41c_stage13_n30",
    "source": "eval/research/12.11/bm/search/BlackMamba.jsonl",
    "n": 30, "M": -74, "low": -194, "high": 47,
    "used_as_reference": False,
    "reason": "The completed comparison uses the 100-game sample.",
}

CHECKPOINTS = {
    "s41c": "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin",
    "old_ship": "eval/bridge_checkpoints/s23-gen2-d8-s77/0000000299892736.bin",
    "s42a": "eval/bridge_checkpoints/s42a-cont-d14-s102/0000000099614720.bin",
    "pick": "eval/bridge_checkpoints/s39d-gen2-d14-s77/0000000299892736.bin",
}
FAMILIES = {
    "EXP1": {
        "kind": "checkpoint",
        "weights": "eval/bridge_checkpoints/s34a2-exp-shipsearch-s95/0000000099614720.bin",
        "role": "familiar_development",
    },
    "EXP2": {
        "kind": "checkpoint",
        "weights": "eval/bridge_checkpoints/s40b2-exp-picksearch-fromexp1-s99/0000000099614720.bin",
        "role": "familiar_development",
    },
    "s40a2": {
        "kind": "checkpoint",
        "weights": "eval/bridge_checkpoints/s40a2-exp-picksearch-frompick-s99/0000000099614720.bin",
        "role": "familiar_development",
    },
    "s32": {
        "kind": "checkpoint",
        "weights": "eval/bridge_checkpoints/s32-exp-ship-s94/0000000099614720.bin",
        "role": "familiar_development",
    },
    "ERHEA_PI": {
        "kind": "outside_bot",
        "jar": "comp_ais/ERHEA_PI.jar",
        "role": "outside_bot",
    },
    "Thunder2021": {
        "kind": "outside_bot",
        "jar": "comp_ais/Thunder2021.jar",
        "role": "outside_bot",
    },
}
CONTEXT_RUNS = (
    {"id": "s41c", "run_id": "s41c-ctl-d14-s101", "training_seed": 101, "weights_present": True},
    {"id": "s42a", "run_id": "s42a-cont-d14-s102", "training_seed": 102, "weights_present": True},
    {"id": "s42b", "run_id": "s42b-cont-d14-s103", "training_seed": 103, "weights_present": True},
    {"id": "s42c", "run_id": "s42c-cont-d14-s104", "training_seed": 104, "weights_present": True},
)
# Reviewer-frozen matched block. The scorer reads the cells from the manifest.
MATCHED_WEIGHTS = {
    "s41c": CHECKPOINTS["s41c"],
    "old_ship": CHECKPOINTS["old_ship"],
    "s42a": CHECKPOINTS["s42a"],
    "pick": CHECKPOINTS["pick"],
    "s42b": "eval/bridge_checkpoints/s42b-cont-d14-s103/0000000099614720.bin",
    "s42c": "eval/bridge_checkpoints/s42c-cont-d14-s104/0000000099614720.bin",
}
MATCHED_ORDER = ("s41c", "old_ship", "s42a", "pick", "s42b", "s42c")
MATCHED_VARIANCE = ("s41c", "s42a", "s42b", "s42c")
MATCHED_LEARNED = ("EXP1", "EXP2", "s40a2", "s32")
MATCHED_BOTS = ("ERHEA_PI", "Thunder2021")
MATCHED_OUTPUT = "eval/research/14.0b/matched"
BLOCKS = (
    {
        "id": "12.8-seed6", "seed": 6, "seats": [0, 1], "search_threads": 2,
        "audit_thread_match": True, "protocol": "lockstep", "outside_bots": False,
        "host_session": "12.8-rented-box",
        "host_note": "one rented box, one batch",
        "families": ["EXP1", "s32"], "present": ["pick", "old_ship"],
    },
    {
        "id": "12.9-screen-seed1", "seed": 1, "seats": [0, 1], "search_threads": 4,
        "audit_thread_match": False, "protocol": "lockstep", "outside_bots": False,
        "host_session": "12.9-screen",
        "host_note": "one rented box, screen session, seed 1",
        "families": ["s40a2", "EXP2"], "present": ["pick", "old_ship"],
    },
    {
        "id": "12.9-confirm-seed2", "seed": 2, "seats": [0, 1], "search_threads": 4,
        "audit_thread_match": False, "protocol": "lockstep", "outside_bots": False,
        "host_session": "12.9-confirm",
        "host_note": "confirm session, seed 2, a separate session from the screen",
        "families": ["EXP2"], "present": ["pick", "old_ship"],
    },
    {
        "id": "12.7-seed5-bots", "seed": 5, "seats": [0], "search_threads": 2,
        "audit_thread_match": True, "protocol": "input_sync", "outside_bots": True,
        "host_session": "12.7-seed5",
        "host_note": "one box, the 12.4e EPYC 9554, seed 5, the 12.7 screen batch",
        "families": ["ERHEA_PI", "Thunder2021"], "present": ["pick", "old_ship"],
    },
    {
        "id": "12.11-seed10-exp2", "seed": 10, "seats": [0, 1], "search_threads": 4,
        "audit_thread_match": False, "protocol": "lockstep", "outside_bots": False,
        "host_session": "12.11-box-59012168",
        "host_note": "box 59012168, two EPYC 7713, seed 10, the 12.11 screen batch",
        "families": ["EXP2"], "present": ["pick", "s41c"],
    },
    {
        "id": "12.11-seed11-bots", "seed": 11, "seats": [0], "search_threads": 2,
        "audit_thread_match": True, "protocol": "input_sync", "outside_bots": True,
        "host_session": "12.11-box-59012168",
        "host_note": "same box and batch as the 12.11 EXP2 cells, seed 11",
        "families": ["ERHEA_PI", "Thunder2021"], "present": ["pick", "s41c"],
    },
)


class TransferRefused(ValueError):
    """The diagnostic plan or a comparison breaks the 14.0b contract."""


def published_int(value):
    """The audit tables' nearest-integer formatting."""
    return format(float(value), ".0f")


def half_width(sd, n):
    """Student-t 95% half-width of a mean of n paired seed effects.

    This is a precision figure. It is not a power guarantee.
    """
    if n not in T_CRIT:
        raise TransferRefused("the seed count under consideration is 3 or 5")
    if isinstance(sd, bool) or not isinstance(sd, (int, float)) or not math.isfinite(sd) or sd < 0:
        raise TransferRefused("paired-effect SD must be a nonnegative finite HP value")
    return T_CRIT[n] * float(sd) / math.sqrt(n)


def sensitivity_table(effect=MEANINGFUL_HP_EFFECT, grid=SD_GRID):
    rows = []
    for sd in grid:
        for n in (3, 5):
            width = half_width(sd, n)
            rows.append({
                "paired_effect_sd_hp": sd,
                "n_seeds": n,
                "df": n - 1,
                "t_crit": T_CRIT[n],
                "half_width_hp": width,
                "unit": "HP",
                "procedure": "student_t_two_sided_95",
                "precision_covers_effect": width < effect,
                "power_guarantee": False,
                "measured_sd": False,
            })
    return rows


def choose_seed_count(*, paired_sd_known):
    """Freeze exploratory when the paired-effect SD is unmeasured.

    A measured SD is not converted into a 3-or-5 choice here. That choice
    needs its own ticket once the SD exists. The example SD is not measured.
    """
    if paired_sd_known:
        raise TransferRefused(
            "a measured paired-effect SD is a later ticket; this plan does not turn it into a seed count"
        )
    return {
        "choice": "exploratory",
        "n_seeds": None,
        "considered": [3, 5],
        "meaningful_hp_effect": MEANINGFUL_HP_EFFECT,
        "effect_unit": "HP",
        "effect_rationale": EFFECT_RATIONALE,
        "rationale": SEED_RATIONALE,
        "paired_effect_sd_known": False,
        "precision_not_power": True,
        "power_guarantee": False,
        "reviewer_signed": False,
        "reviewer": None,
        "launch_allowed": False,
        "post_result_seed_topup": False,
    }


def select_promotion_metric(_reports):
    raise TransferRefused(
        "metrics, families, weights, thresholds and candidates are not selected to match the audit ranking"
    )


def _sample_sd(values):
    n = len(values)
    if n < 2:
        raise TransferRefused("an SD needs at least two values")
    mean = sum(values) / n
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    return mean, math.sqrt(variance)


def checkpoint_context_sd(rows):
    """SD across contextual continuations. It is not a paired-effect SD."""
    if not rows:
        raise TransferRefused("context SD needs the continuation checkpoints")
    for row in rows:
        if row.get("design") != "context_continuation" or row.get("paired"):
            raise TransferRefused(
                "these continuations are context, not paired candidate-control effects"
            )
    _mean, sd = _sample_sd([row["two_seat_mean"] for row in rows])
    return {
        "label": "context_continuation",
        "stratum": "plain_panel_v4",
        "checkpoint_sd": sd,
        "n_checkpoints": len(rows),
        "paired_effect_sd": None,
        "unit": "HP",
        "search": "off",
    }


def paired_effect_sd(rows):
    """SD of paired candidate-minus-control seed effects."""
    if not rows:
        raise TransferRefused("paired-effect SD needs paired differences")
    for row in rows:
        if row.get("design") != "paired_candidate_control" or not row.get("paired"):
            raise TransferRefused(
                "paired-effect SD requires paired candidate-control differences"
            )
        if row.get("unit") != "HP":
            raise TransferRefused("paired-effect SD is in HP")
    _mean, sd = _sample_sd([row["difference"] for row in rows])
    return {
        "label": "paired_candidate_control",
        "paired_effect_sd": sd,
        "n_pairs": len(rows),
        "unit": "HP",
    }


def independent_difference(left, right):
    """Difference of two independent cell summaries. Units must match."""
    if left["unit"] != right["unit"]:
        raise TransferRefused(
            f"uncertainty units differ: {left['unit']} and {right['unit']}"
        )
    diff = left["mean"] - right["mean"]
    if left.get("se") is None or right.get("se") is None or left.get("interval") == "undefined":
        return {
            "mean": diff, "se": None, "low": None, "high": None,
            "interval": "undefined", "unit": left["unit"],
            "procedure": "independent_normal",
        }
    se = math.hypot(left["se"], right["se"])
    return {
        "mean": diff, "se": se, "low": diff - 1.96 * se, "high": diff + 1.96 * se,
        "interval": "normal_z_1.96", "unit": left["unit"],
        "procedure": "independent_normal",
    }


def outside_bot_difference(left, right):
    """Outside bots are compared only inside one host/session block."""
    if left.get("family_kind") != "outside_bot" or right.get("family_kind") != "outside_bot":
        raise TransferRefused("outside-bot difference requires two outside-bot cells")
    if left.get("block") != right.get("block") or left.get("host_session") != right.get("host_session"):
        raise TransferRefused("outside-bot comparisons stay inside one host/session block")
    if left.get("family") != right.get("family") or left.get("seat") != right.get("seat"):
        raise TransferRefused("outside-bot comparisons keep the family and the seat")
    return independent_difference(left["summary"], right["summary"])


def six_pairs():
    """The six audit pairs, best-to-worst on the published M order."""
    pairs = []
    for index, better in enumerate(AUDIT_ORDER):
        for worse in AUDIT_ORDER[index + 1:]:
            pairs.append((better, worse))
    return pairs


def kendall_tau_b(xs, ys):
    """Tau-b. A tie is exact equality. The denominator follows the tie counts."""
    n = len(xs)
    if n != len(ys) or n < 2:
        raise TransferRefused("tau-b needs two equal-length rankings")
    concordant = discordant = 0
    tie_x = tie_y = tie_both = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0 and dy == 0:
                tie_both += 1
            elif dx == 0:
                tie_x += 1
            elif dy == 0:
                tie_y += 1
            elif dx * dy > 0:
                concordant += 1
            else:
                discordant += 1
    n0 = n * (n - 1) // 2
    denom_x = n0 - (tie_x + tie_both)
    denom_y = n0 - (tie_y + tie_both)
    if denom_x <= 0 or denom_y <= 0:
        tau = None
        status = "undefined_all_tied"
    else:
        tau = (concordant - discordant) / math.sqrt(denom_x * denom_y)
        status = "tau_b"
    return {
        "tau_b": tau,
        "status": status,
        "concordant": concordant,
        "discordant": discordant,
        "ties_x": tie_x,
        "ties_y": tie_y,
        "ties_both": tie_both,
        "tie_rule": "exact_equality",
        "checkpoint_count": n,
        "validates_transfer": False,
        "reason": "four checkpoints cannot validate a transferable proxy",
    }


def _relation(delta):
    if delta > 0:
        return "agrees"
    if delta < 0:
        return "reverses"
    return "tie"


def _overlap_relation(difference):
    if difference is None or difference.get("interval") != "normal_z_1.96":
        return "undefined"
    if difference["low"] > 0:
        return "agrees"
    if difference["high"] < 0:
        return "reverses"
    return "tie"


def compare_to_audit(values, differences=None):
    """Compare a development metric with the published audit M order.

    `values` maps each audit checkpoint to a point estimate or None.
    Fewer than four estimates leave tau undefined. Four estimates still
    do not validate a transferable proxy. Exact ties and interval ties
    are both reported.
    """
    present = [name for name in AUDIT_ORDER if values.get(name) is not None]
    pairs = []
    for better, worse in six_pairs():
        if values.get(better) is None or values.get(worse) is None:
            pairs.append({
                "better_on_audit": better,
                "worse_on_audit": worse,
                "development": "absent",
                "difference": None,
                "interval_relation": "undefined",
            })
            continue
        delta = values[better] - values[worse]
        difference = None if differences is None else differences.get((better, worse))
        pairs.append({
            "better_on_audit": better,
            "worse_on_audit": worse,
            "development": _relation(delta),
            "point_difference": delta,
            "difference": difference,
            "interval_relation": _overlap_relation(difference),
        })
    if len(present) < 4:
        tau = {
            "tau_b": None,
            "status": "undefined_incomplete",
            "concordant": None,
            "discordant": None,
            "ties_x": None,
            "ties_y": None,
            "ties_both": None,
            "tie_rule": "exact_equality",
            "checkpoint_count": len(present),
            "validates_transfer": False,
            "reason": "four checkpoints cannot validate a transferable proxy",
        }
        interval_tau = None
    else:
        tau = kendall_tau_b(
            [values[name] for name in AUDIT_ORDER],
            [PUBLISHED_AUDIT[name]["M"] for name in AUDIT_ORDER],
        )
        interval_tau = _interval_tau(pairs)
    return {
        "pairs": pairs,
        "tau": tau,
        "tau_b_interval_ties": interval_tau,
        "checkpoint_count": len(present),
        "validates_transfer": False,
    }


def _interval_tau(pairs):
    """Tau-b where a pair whose difference interval contains 0 is a tie."""
    relations = [pair["interval_relation"] for pair in pairs]
    if any(relation == "undefined" for relation in relations):
        return {
            "tau_b": None,
            "status": "undefined_incomplete",
            "tie_rule": "difference_interval_contains_0",
            "validates_transfer": False,
            "reason": "four checkpoints cannot validate a transferable proxy",
        }
    concordant = sum(relation == "agrees" for relation in relations)
    discordant = sum(relation == "reverses" for relation in relations)
    tie_x = sum(relation == "tie" for relation in relations)
    n0 = 6
    denom_x = n0 - tie_x
    denom_y = n0  # the audit M order has no ties
    if denom_x <= 0:
        tau = None
        status = "undefined_all_tied"
    else:
        tau = (concordant - discordant) / math.sqrt(denom_x * denom_y)
        status = "tau_b"
    return {
        "tau_b": tau,
        "status": status,
        "concordant": concordant,
        "discordant": discordant,
        "ties_on_development": tie_x,
        "tie_rule": "difference_interval_contains_0",
        "checkpoint_count": 4,
        "validates_transfer": False,
        "reason": "four checkpoints cannot validate a transferable proxy",
    }


def _rate_se(rate, n):
    if rate <= 0 or rate >= 1:
        return None
    return math.sqrt(rate * (1 - rate) / n)


def summarize_margins(margins, wins, losses, draws):
    n = len(margins)
    if n < 1:
        raise TransferRefused("a cell score needs at least one game")
    mean = sum(margins) / n
    if n < 2:
        margin = {
            "n": n, "mean": mean, "sd": None, "se": None, "low": None, "high": None,
            "interval": "undefined", "unit": "HP", "procedure": "undefined_n_below_2",
        }
    else:
        center, low, high = mean_interval([float(value) for value in margins])
        _center, sd = _sample_sd([float(value) for value in margins])
        se = sd / math.sqrt(n)
        margin = {
            "n": n, "mean": center, "sd": sd, "se": se, "low": low, "high": high,
            "interval": "normal_z_1.96", "unit": "HP", "procedure": "normal_z_1.96",
        }
    rate = wins / n
    low, high = wilson_interval(rate, n)
    return {
        "n": n,
        "M": margin,
        "match_wins": wins,
        "match_losses": losses,
        "match_draws": draws,
        "match_win_rate": {
            "n": n, "mean": rate, "se": _rate_se(rate, n), "low": low, "high": high,
            "interval": "wilson", "unit": "match_win_rate", "procedure": "wilson",
        },
    }


def score_recorded_games(fingerprint, games, *, candidate_sha, family, threads, seed,
                         expected_n, expected_rounds=EXPECTED_ROUNDS):
    """Rescore one recorded cell from the candidate's seat.

    The jsonl is the weights side. When the candidate is the opponent, margins
    are flipped by scoring the other seat. The recorded hp_diff_sum must match
    the rounds. `perf` is not read.
    """
    setup = fingerprint["setup"]
    if setup.get("delay") != 14 or setup.get("rounds") != expected_rounds:
        raise TransferRefused("cell is outside the delay-14 three-round contract")
    if setup.get("round_frames") != 3600 or setup.get("action_repeat") != 4:
        raise TransferRefused("cell is outside the 3600-frame action-repeat-4 contract")
    if setup.get("c1") != "ZEN" or setup.get("c2") != "ZEN":
        raise TransferRefused("cell characters are not ZEN versus ZEN")
    if setup.get("honest") != 4 or setup.get("search_lead") != 1:
        raise TransferRefused("cell is not honest 4, lead 1")
    if setup.get("search_threads") != threads:
        raise TransferRefused(
            f"cell search threads {setup.get('search_threads')} are not the declared {threads}"
        )
    if setup.get("seed") != seed:
        raise TransferRefused("cell seed does not match its block")
    if setup.get("input_sync") is not True:
        raise TransferRefused("cell input sync is not the recorded contract")
    if setup.get("seat") != 0:
        raise TransferRefused("recorded rows are from seat 0 of the weights side")
    weights_sha = fingerprint["checkpoint"]["weights_sha256"]
    opponent = fingerprint["opponent"]
    if weights_sha == candidate_sha:
        searching = setup.get("search")
        flip = False
        other_sha = opponent.get("checkpoint", {}).get("weights_sha256")
        other_name = opponent.get("identity")
    else:
        opponent_sha = opponent.get("checkpoint", {}).get("weights_sha256")
        if opponent_sha != candidate_sha:
            raise TransferRefused("cell weights do not identify the candidate")
        if setup.get("search") is not None:
            raise TransferRefused("the weights side and the opponent are both marked searching")
        searching = setup.get("opponent_search")
        flip = True
        other_sha = weights_sha
        other_name = None
    if searching != "3,4,16":
        raise TransferRefused("cell is not the shipped search geometry 3,4,16")
    if family["kind"] == "outside_bot":
        if flip:
            raise TransferRefused("an outside-bot cell is recorded from the candidate's weights")
        if other_name != family["name"]:
            raise TransferRefused(
                f"outside-bot identity {other_name} is not {family['name']}"
            )
    elif other_sha != family["sha"]:
        raise TransferRefused("family checkpoint does not match the cell")
    if len(games) != expected_n:
        raise TransferRefused(f"expected {expected_n} games, found {len(games)}")
    margins = []
    wins = losses = draws = 0
    for index, game in enumerate(games):
        if game.get("self_index") != 0:
            raise TransferRefused(f"game {index} is not recorded from self_index 0")
        recorded = score_rounds(
            game["round_results"], self_index=0, expected_rounds=expected_rounds,
        )
        if abs(recorded["hp_diff_sum"] - float(game["hp_diff_sum"])) > 1e-6:
            raise TransferRefused(f"game {index} hp_diff_sum does not match its rounds")
        if flip:
            scored = score_rounds(
                game["round_results"], self_index=1, expected_rounds=expected_rounds,
            )
        else:
            scored = recorded
        margins.append(scored["hp_diff_sum"])
        outcome = scored["match_outcome"]
        if outcome == "win":
            wins += 1
        elif outcome == "loss":
            losses += 1
        else:
            draws += 1
    summary = summarize_margins(margins, wins, losses, draws)
    summary["candidate_seat"] = 1 if flip else 0
    summary["search_threads"] = threads
    summary["audit_thread_match"] = threads == AUDIT_THREADS
    summary["search"] = "3,4,16"
    summary["honest"] = 4
    summary["search_lead"] = 1
    return summary


def _read_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_fingerprint(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    fingerprint = document.get("fingerprint")
    if not isinstance(fingerprint, dict):
        raise TransferRefused(f"{path} has no fingerprint")
    return fingerprint


def verify_published_audit(root=ROOT):
    """Recompute the cited audit files. Refuse a different sample or a mismatch."""
    if PUBLISHED_AUDIT["s41c"]["source"] == EXCLUDED_AUDIT["source"]:
        raise TransferRefused("the 100-game audit is the comparison; the 30-game sample is excluded")
    if PUBLISHED_AUDIT["s41c"]["n"] != 100:
        raise TransferRefused("the ship comparison is the 100-game audit")
    records = {}
    for name in AUDIT_ORDER:
        spec = PUBLISHED_AUDIT[name]
        path = root / spec["source"]
        rows = _read_jsonl(path)
        if len(rows) != spec["n"]:
            raise TransferRefused(f"{name} audit has {len(rows)} games, the record says {spec['n']}")
        if spec["rounds"]:
            margins = []
            wins = 0
            for index, row in enumerate(rows):
                scored = score_rounds(
                    row["round_results"], self_index=row["self_index"], expected_rounds=3,
                )
                if abs(scored["hp_diff_sum"] - float(row["hp_diff_sum"])) > 1e-6:
                    raise TransferRefused(f"{name} audit game {index} does not match its rounds")
                margins.append(float(scored["hp_diff_sum"]))
                wins += scored["match_outcome"] == "win"
            if wins != spec["wins"]:
                raise TransferRefused(f"{name} audit wins recomputed {wins}, record says {spec['wins']}")
            wins_recomputed = True
        else:
            if any("round_results" in row for row in rows):
                raise TransferRefused(f"{name} audit was declared without round records")
            margins = [float(row["hp_diff_sum"]) for row in rows]
            wins = spec["wins"]
            wins_recomputed = False
        summary = summarize_margins(margins, wins, spec["n"] - wins, 0)
        if not wins_recomputed:
            summary["match_wins"] = spec["wins"]
            summary["match_win_rate"] = {
                "n": spec["n"], "mean": None, "se": None, "low": None, "high": None,
                "interval": "not_recomputed", "unit": "match_win_rate",
                "procedure": "published_count_without_round_records",
            }
        if published_int(summary["M"]["mean"]) != published_int(spec["M"]):
            raise TransferRefused(
                f"{name} audit M recomputed {summary['M']['mean']}, record says {spec['M']}"
            )
        if spec["rounds"]:
            if published_int(summary["M"]["low"]) != published_int(spec["low"]):
                raise TransferRefused(f"{name} audit interval low does not match the record")
            if published_int(summary["M"]["high"]) != published_int(spec["high"]):
                raise TransferRefused(f"{name} audit interval high does not match the record")
        else:
            half = (summary["M"]["high"] - summary["M"]["low"]) / 2
            if published_int(half) != published_int(spec["half_width"]):
                raise TransferRefused(f"{name} audit half-width recomputed {half}, record says {spec['half_width']}")
        positive = sum(value > 0 for value in margins)
        if positive != spec["positive_hp"]:
            raise TransferRefused(
                f"{name} positive-HP recomputed {positive}, record says {spec['positive_hp']}"
            )
        records[name] = {
            "n": spec["n"],
            "seed": spec["seed"],
            "M": summary["M"]["mean"],
            "low": summary["M"]["low"],
            "high": summary["M"]["high"],
            "interval": summary["M"]["interval"],
            "unit": "HP",
            "wins": spec["wins"],
            "wins_recomputed": wins_recomputed,
            "positive_hp": positive,
            "source": spec["source"],
            "source_sha256": sha256_file(path),
        }
    order = tuple(sorted(records, key=lambda name: records[name]["M"], reverse=True))
    if order != AUDIT_ORDER:
        raise TransferRefused("published audit order is fixed; a recomputed order does not replace it")
    excluded_path = root / EXCLUDED_AUDIT["source"]
    excluded_rows = _read_jsonl(excluded_path)
    if len(excluded_rows) != EXCLUDED_AUDIT["n"]:
        raise TransferRefused("the excluded 30-game ship file is not the expected length")
    excluded_margins = []
    for row in excluded_rows:
        scored = score_rounds(row["round_results"], self_index=row["self_index"], expected_rounds=3)
        excluded_margins.append(float(scored["hp_diff_sum"]))
    excluded_summary = summarize_margins(excluded_margins, 0, 0, 0)
    if published_int(excluded_summary["M"]["mean"]) != published_int(EXCLUDED_AUDIT["M"]):
        raise TransferRefused("the excluded 30-game ship file is not that sample")
    if published_int(excluded_summary["M"]["low"]) != published_int(EXCLUDED_AUDIT["low"]):
        raise TransferRefused("the excluded 30-game interval does not match")
    if published_int(excluded_summary["M"]["high"]) != published_int(EXCLUDED_AUDIT["high"]):
        raise TransferRefused("the excluded 30-game interval does not match")
    return {
        "order": list(AUDIT_ORDER),
        "records": records,
        "excluded": {
            **EXCLUDED_AUDIT,
            "recomputed_M": excluded_summary["M"]["mean"],
            "source_sha256": sha256_file(excluded_path),
        },
        "validates_transfer": False,
        "reason": "four checkpoints cannot validate a transferable proxy",
    }


def _artifact(rel_bin, root=ROOT):
    path = root / rel_bin
    if not path.is_file():
        raise TransferRefused(f"missing artifact {rel_bin}")
    sidecar = Path(rel_bin).with_suffix(".json")
    side_path = root / sidecar
    side = json.loads(side_path.read_text(encoding="utf-8"))
    return {
        "weights": rel_bin,
        "weights_sha256": sha256_file(path),
        "sidecar": str(sidecar),
        "sidecar_sha256": sha256_file(side_path),
        "run_id": side["run_id"],
        "step": side["global_step"],
        "commit": side["commit"],
        "sampling": side["sampling"],
        "obs_spec": side["obs_spec"],
        "obs_size": side["obs_size"],
    }


def _published_jar(rel):
    prefix = None
    for line in CHECKSUMS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, name = line.split(None, 1)
        if name == rel:
            prefix = digest
            break
    if prefix is None:
        raise TransferRefused(f"no published checksum for {rel}")
    return prefix


def matched_plan():
    """The reviewer-frozen cell list. Scoring uses the copy stored in the manifest."""
    cells = []
    for checkpoint in MATCHED_ORDER:
        for family in MATCHED_LEARNED:
            for seat, order in ((0, "p1"), (1, "p2")):
                cells.append({
                    "block": "14.0b-matched",
                    "checkpoint": checkpoint,
                    "family": family,
                    "seat": seat,
                    "jsonl": f"{MATCHED_OUTPUT}/ck/{checkpoint}-{family}-{order}/checkpoint.jsonl",
                    "threads": AUDIT_THREADS,
                    "n": 100,
                    "seed": 14,
                    "protocol": "lockstep",
                    "search": "3,4,16",
                    "honest": 4,
                    "search_lead": 1,
                })
        for family in MATCHED_BOTS:
            cells.append({
                "block": "14.0b-matched",
                "checkpoint": checkpoint,
                "family": family,
                "seat": 0,
                "jsonl": f"{MATCHED_OUTPUT}/ck/b{checkpoint}/{family}.jsonl",
                "threads": AUDIT_THREADS,
                "n": 100,
                "seed": 15,
                "protocol": "input_sync",
                "search": "3,4,16",
                "honest": 4,
                "search_lead": 1,
            })
    learned = [cell for cell in cells if cell["protocol"] == "lockstep"]
    bots = [cell for cell in cells if cell["protocol"] == "input_sync"]
    return {
        "id": "14.0b-matched",
        "role": "prospective",
        "historical_blocks": "context",
        "launched": False,
        "search": "3,4,16",
        "honest": 4,
        "search_lead": 1,
        "search_threads": AUDIT_THREADS,
        "learned_seed": 14,
        "bot_seed": 15,
        "games_per_cell": 100,
        "physical_cores_per_cell": 2,
        "learned_cells": len(learned),
        "bot_cells": len(bots),
        "physical_cores": 2 * len(cells),
        "minimum_host_cores": 128,
        "output": MATCHED_OUTPUT,
        "rank_checkpoints": list(AUDIT_ORDER),
        "variance_checkpoints": list(MATCHED_VARIANCE),
        "variance_label": "context_continuation",
        "cells": cells,
    }


def matched_play_status(cells, root=ROOT):
    """The matched block is scored only when every manifest cell has a log."""
    if not cells:
        raise TransferRefused("matched block has no cells")
    missing = [cell["jsonl"] for cell in cells if not (root / cell["jsonl"]).is_file()]
    if len(missing) == len(cells):
        return "not_played"
    if missing:
        raise TransferRefused("matched block is a partial batch; it is not scored")
    return "played"


def context_checkpoint_sd(values):
    """SD across contextual checkpoints on one family. Not a paired-effect SD."""
    _mean, sd = _sample_sd([float(value) for value in values])
    return {
        "label": "context_continuation",
        "checkpoint_sd": sd,
        "n_checkpoints": len(values),
        "paired_effect_sd": None,
        "unit": "HP",
    }


def matched_rank_report(rows, *, rank=AUDIT_ORDER, variance=MATCHED_VARIANCE):
    """Tau on the rank checkpoints, and a context SD on the variance checkpoints.

    `rows` are already scored. Checkpoints outside `rank` do not enter tau.
    """
    families = []
    family_ids = []
    for row in rows:
        if row["family"] not in family_ids:
            family_ids.append(row["family"])
    for family in family_ids:
        family_rows = [row for row in rows if row["family"] == family]
        seats = []
        seat_ids = []
        for row in family_rows:
            if row["seat"] not in seat_ids:
                seat_ids.append(row["seat"])
        for seat in seat_ids:
            seated = [row for row in family_rows if row["seat"] == seat]
            by_checkpoint = {row["checkpoint"]: row for row in seated}
            metrics = []
            for metric in ("M", "match_win_rate"):
                views = {}
                for name in AUDIT_ORDER:
                    if name not in rank:
                        views[name] = None
                        continue
                    row = by_checkpoint.get(name)
                    views[name] = None if row is None else row[metric]
                metrics.append({
                    "seat": seat,
                    "metric": metric,
                    "comparison": _compare_views(views),
                })
            variance_rows = [by_checkpoint.get(name) for name in variance]
            if any(row is None for row in variance_rows):
                spread = None
            else:
                spread = context_checkpoint_sd([row["M"]["mean"] for row in variance_rows])
            seats.append({"seat": seat, "metrics": metrics, "context_sd": spread})
        families.append({"family": family, "seats": seats})
    return families


def _cells():
    cells = []

    def add(block, checkpoint, family, jsonl):
        spec = next(item for item in BLOCKS if item["id"] == block)
        cells.append({
            "block": block,
            "checkpoint": checkpoint,
            "family": family,
            "jsonl": jsonl,
            "threads": spec["search_threads"],
            "n": 100 if spec["outside_bots"] or block.startswith("12.8") else 200,
            "seed": spec["seed"],
        })

    for checkpoint, who in (("pick", "pick"), ("old_ship", "ship")):
        for family, opp in (("EXP1", "exp1"), ("s32", "s32")):
            for order in ("p1", "p2"):
                add(
                    "12.8-seed6", checkpoint, family,
                    f"eval/research/12.8/ck/{who}-S-{opp}-{order}/checkpoint.jsonl",
                )
    runs = {
        "s40a2": "s40a2-exp-picksearch-frompick-s99",
        "EXP2": "s40b2-exp-picksearch-fromexp1-s99",
    }
    for checkpoint, suffix in (("pick", ""), ("old_ship", "-ship")):
        for family, run in runs.items():
            for order in ("p1", "p2"):
                add(
                    "12.9-screen-seed1", checkpoint, family,
                    f"eval/research/12.9/ck/{run}{suffix}-{order}/checkpoint.jsonl",
                )
    for checkpoint, suffix in (("pick", ""), ("old_ship", "-ship")):
        run = runs["EXP2"]
        for order in ("p1", "p2"):
            add(
                "12.9-confirm-seed2", checkpoint, "EXP2",
                f"eval/research/12.9/ck/confirm-{run}{suffix}-{order}/checkpoint.jsonl",
            )
    for checkpoint, who in (("pick", "c"), ("old_ship", "ship")):
        for family in ("ERHEA_PI", "Thunder2021"):
            add("12.7-seed5-bots", checkpoint, family, f"eval/research/12.7/ck/{who}/{family}.jsonl")
    for checkpoint, prefix in (("pick", "ref"), ("s41c", "s41c")):
        for order in ("p1", "p2"):
            add(
                "12.11-seed10-exp2", checkpoint, "EXP2",
                f"eval/research/12.11/ck/{prefix}-{order}/checkpoint.jsonl",
            )
    for checkpoint, prefix in (("pick", "bref"), ("s41c", "bs41c")):
        for family in ("ERHEA_PI", "Thunder2021"):
            add(
                "12.11-seed11-bots", checkpoint, family,
                f"eval/research/12.11/ck/{prefix}/{family}.jsonl",
            )
    return cells


def _absences():
    absent = []
    for block in BLOCKS:
        for family in block["families"]:
            for checkpoint in AUDIT_ORDER:
                if checkpoint not in block["present"]:
                    absent.append({
                        "block": block["id"],
                        "family": family,
                        "checkpoint": checkpoint,
                        "reason": "no recorded searched games in this block",
                    })
    return absent


def _code_pin():
    engine = ROOT / ENGINE_REL
    return {
        "git": git_head(),
        "engine": ENGINE_REL,
        "engine_sha256": sha256_file(engine),
        "abi": abi_version(),
    }


def _family_record(name, spec, root=ROOT):
    record = {
        "id": name,
        "kind": spec["kind"],
        "role": spec["role"],
        "reserved": False,
    }
    if spec["kind"] == "checkpoint":
        artifact = _artifact(spec["weights"], root)
        record.update(artifact)
    else:
        record["jar"] = spec["jar"]
        record["published_jar_sha256"] = _published_jar(spec["jar"])
    return record


def _scan_audit_name(value, allowed):
    if isinstance(value, dict):
        for key, item in value.items():
            _scan_audit_name(item, allowed or key in ("audit_reference", "excluded_audit"))
    elif isinstance(value, list):
        for item in value:
            _scan_audit_name(item, allowed)
    elif isinstance(value, str) and "blackmamba" in value.lower() and not allowed:
        raise TransferRefused("the published-audit opponent is not a development family")


def build_phase1(root=ROOT):
    families = [_family_record(name, spec, root) for name, spec in FAMILIES.items()]
    checkpoints = []
    for name, rel in CHECKPOINTS.items():
        checkpoints.append({"id": name, **_artifact(rel, root)})
    document = {
        "schema_version": SCHEMA_VERSION,
        "phase": "initial_families",
        "games_played": False,
        "launches": False,
        "code_pin": _code_pin(),
        "metrics": [dict(metric) for metric in METRICS],
        "checkpoints": checkpoints,
        "families": families,
        "blocks": [dict(block) for block in BLOCKS],
        "cells": _cells(),
        "absent": _absences(),
        "audit_reference": {
            "order": list(AUDIT_ORDER),
            "use": "rank_target_only",
            "ship_sample": "n100",
            "records": {name: dict(spec) for name, spec in PUBLISHED_AUDIT.items()},
        },
        "excluded_audit": dict(EXCLUDED_AUDIT),
        "variance": {
            "context_runs": [dict(row) for row in CONTEXT_RUNS],
            "stratum": "plain_panel_v4",
            "search": "off",
            "label": "context_continuation",
            "paired_effect_sd": None,
            "panel": PANEL_REL,
            "panel_branch": "origin/run/<run_id>",
        },
        "meaningful_hp_effect": MEANINGFUL_HP_EFFECT,
        "effect_rationale": EFFECT_RATIONALE,
        "sd_grid": list(SD_GRID),
        "seed_count_decision": choose_seed_count(paired_sd_known=False),
        "matched_block": _matched_block(root),
    }
    _scan_audit_name(document, False)
    return document


def _matched_block(root=ROOT):
    block = matched_plan()
    block["checkpoints"] = [
        {"id": name, **_artifact(MATCHED_WEIGHTS[name], root)} for name in MATCHED_ORDER
    ]
    return block


def build_phase2():
    """The post-qualification addendum. It has no attackers and no seed decision."""
    return {
        "schema_version": SCHEMA_VERSION,
        "phase": "post_14.5b",
        "games_played": False,
        "launches": False,
        "status": "blocked_until_attacker_qualification",
        "metrics": [dict(metric) for metric in METRICS],
        "families": [],
        "meaningful_hp_effect": MEANINGFUL_HP_EFFECT,
        "effect_rationale": EFFECT_RATIONALE,
        "sd_grid": list(SD_GRID),
        "seed_count_decision": None,
        "note": (
            "Repeat the frozen diagnostic after attacker qualification. "
            "This file does not carry the phase-1 seed decision forward as a replication count."
        ),
    }


def _require(condition, message):
    if not condition:
        raise TransferRefused(message)


def validate_phase(document, root=ROOT):
    if not isinstance(document, dict):
        raise TransferRefused("phase manifest is not an object")
    _scan_audit_name(document, False)
    _require(document.get("games_played") is False, "this manifest records no new games")
    _require(document.get("launches") is False, "this manifest does not launch a game")
    _require(document.get("schema_version") == SCHEMA_VERSION, "schema_version is 1")
    phase = document.get("phase")
    if phase == "post_14.5b":
        _require(document.get("status") == "blocked_until_attacker_qualification", "phase 2 is blocked")
        _require(document.get("families") == [], "phase 2 has no attackers yet")
        _require(document.get("seed_count_decision") is None, "phase 2 has no seed decision yet")
        _require(
            [metric["id"] for metric in document.get("metrics", [])] == [metric["id"] for metric in METRICS],
            "phase 2 keeps the phase-1 metric ids",
        )
        return document
    _require(phase == "initial_families", "phase is initial_families or post_14.5b")
    _require(
        [metric["id"] for metric in document.get("metrics", [])] == [metric["id"] for metric in METRICS],
        "the metric list is closed",
    )
    for metric, frozen in zip(document["metrics"], METRICS):
        _require(metric["unit"] == frozen["unit"], "metric units are frozen")
    pin = document.get("code_pin") or {}
    engine = root / ENGINE_REL
    _require(pin.get("engine_sha256") == sha256_file(engine), "engine hash does not match engine/fice.h")
    _require(pin.get("abi") == abi_version(), "abi does not match engine/fice.h")
    by_id = {}
    for checkpoint in document["checkpoints"]:
        artifact = _artifact(checkpoint["weights"], root)
        _require(checkpoint["weights_sha256"] == artifact["weights_sha256"], "checkpoint hash does not match the file")
        _require(checkpoint["sidecar_sha256"] == artifact["sidecar_sha256"], "sidecar hash does not match the file")
        by_id[checkpoint["id"]] = artifact["weights_sha256"]
    _require(tuple(item["id"] for item in document["checkpoints"]) == AUDIT_ORDER, "checkpoint order is the audit order")
    family_by_id = {}
    for family in document["families"]:
        _require(family.get("reserved") is False, "these families are not a reserved split")
        if family["kind"] == "checkpoint":
            artifact = _artifact(family["weights"], root)
            _require(family["weights_sha256"] == artifact["weights_sha256"], "family hash does not match the file")
            family_by_id[family["id"]] = {"kind": "checkpoint", "sha": artifact["weights_sha256"], "name": family["id"]}
        else:
            _require(
                family["published_jar_sha256"] == _published_jar(family["jar"]),
                "published jar checksum does not match the tree",
            )
            family_by_id[family["id"]] = {"kind": "outside_bot", "name": family["id"], "sha": None}
    decision = document.get("seed_count_decision") or {}
    _require(decision.get("choice") == "exploratory", "the unmeasured-SD decision is exploratory")
    _require(decision.get("reviewer_signed") is False, "the reviewer signature is not claimed by the builder")
    _require(decision.get("launch_allowed") is False, "the variance plan does not authorize a launch")
    _require(decision.get("n_seeds") is None, "exploratory does not smuggle a seed count")
    document["_matched_sha"] = _validate_matched(document, root)
    document["_checkpoint_sha"] = by_id
    document["_family"] = family_by_id
    return document


def _validate_matched(document, root):
    matched = document.get("matched_block")
    _require(isinstance(matched, dict), "matched block is missing")
    _require(matched.get("launched") is False, "the runner manifest does not record a launch")
    _require(matched.get("learned_cells") == 48, "the matched block has 48 lockstep cells")
    _require(matched.get("bot_cells") == 12, "the matched block has 12 outside-bot cells")
    _require(matched.get("physical_cores") == 120, "the matched block uses 120 physical cores")
    _require(matched.get("minimum_host_cores") == 128, "the matched host needs at least 128 physical cores")
    _require(matched.get("search_threads") == AUDIT_THREADS, "the matched search thread count is 2")
    _require(matched.get("learned_seed") == 14 and matched.get("bot_seed") == 15, "matched seeds are 14 and 15")
    _require(matched.get("rank_checkpoints") == list(AUDIT_ORDER), "rank checkpoints are the four audited policies")
    _require(matched.get("variance_checkpoints") == list(MATCHED_VARIANCE), "variance checkpoints are s41c and s42a-c")
    _require(matched.get("variance_label") == "context_continuation", "matched variance is context, not a paired effect")
    sha = {}
    ids = []
    for checkpoint in matched.get("checkpoints") or []:
        artifact = _artifact(checkpoint["weights"], root)
        _require(checkpoint["weights_sha256"] == artifact["weights_sha256"], "matched checkpoint hash does not match the file")
        _require(checkpoint["sidecar_sha256"] == artifact["sidecar_sha256"], "matched sidecar hash does not match the file")
        _require(artifact["sampling"] == "sample", "matched checkpoints are sampled")
        sha[checkpoint["id"]] = artifact["weights_sha256"]
        ids.append(checkpoint["id"])
    _require(tuple(ids) == MATCHED_ORDER, "matched checkpoint order is frozen")
    cells = matched.get("cells") or []
    _require(len(cells) == 60, "the matched block has 60 cells")
    seen = set()
    for cell in cells:
        _require(cell.get("threads") == AUDIT_THREADS, "every matched cell uses 2 search threads")
        _require(cell.get("n") == 100, "every matched cell is 100 games")
        _require(cell.get("search") == "3,4,16" and cell.get("honest") == 4 and cell.get("search_lead") == 1,
                 "every matched cell uses the audited search configuration")
        _require(str(cell.get("jsonl", "")).startswith(MATCHED_OUTPUT + "/"), "matched output stays under the matched directory")
        if cell.get("protocol") == "lockstep":
            _require(cell.get("seed") == 14 and cell.get("seat") in (0, 1), "lockstep cells are seed 14, both seats")
        else:
            _require(cell.get("protocol") == "input_sync", "a matched cell is lockstep or input-synced")
            _require(cell.get("seed") == 15 and cell.get("seat") == 0, "outside-bot cells are seed 15, seat 0")
            _require(cell.get("family") in MATCHED_BOTS, "outside-bot cells are ERHEA_PI and Thunder2021")
        seen.add((cell["checkpoint"], cell["family"], cell["seat"], cell["protocol"]))
    expected = {
        (checkpoint, family, seat, "lockstep")
        for checkpoint in MATCHED_ORDER for family in MATCHED_LEARNED for seat in (0, 1)
    }
    expected.update(
        (checkpoint, family, 0, "input_sync")
        for checkpoint in MATCHED_ORDER for family in MATCHED_BOTS
    )
    _require(seen == expected, "the matched cell list does not match the frozen block")
    return sha


def _score_cell(cell, phase, root):
    jsonl = root / cell["jsonl"]
    manifest_path = jsonl.with_name(jsonl.name.replace(".jsonl", ".manifest.json"))
    if not jsonl.is_file() or not manifest_path.is_file():
        raise TransferRefused(f"recorded cell is missing: {cell['jsonl']}")
    fingerprint = _load_fingerprint(manifest_path)
    games = _read_jsonl(jsonl)
    if cell.get("block") == "14.0b-matched":
        candidate_sha = phase["_matched_sha"][cell["checkpoint"]]
    else:
        candidate_sha = phase["_checkpoint_sha"][cell["checkpoint"]]
    summary = score_recorded_games(
        fingerprint, games,
        candidate_sha=candidate_sha,
        family=phase["_family"][cell["family"]],
        threads=cell["threads"],
        seed=cell["seed"],
        expected_n=cell["n"],
    )
    if cell.get("block") == "14.0b-matched":
        if summary["candidate_seat"] != cell["seat"]:
            raise TransferRefused("candidate seat does not match the manifest cell")
        host_session = "14.0b-matched"
    else:
        block = next(item for item in phase["blocks"] if item["id"] == cell["block"])
        if summary["candidate_seat"] not in block["seats"]:
            raise TransferRefused("candidate seat is outside the block")
        host_session = block["host_session"]
    summary["block"] = cell["block"]
    summary["checkpoint"] = cell["checkpoint"]
    summary["family"] = cell["family"]
    summary["family_kind"] = phase["_family"][cell["family"]]["kind"]
    summary["host_session"] = host_session
    summary["seat"] = summary["candidate_seat"]
    summary["source"] = cell["jsonl"]
    summary["source_sha256"] = sha256_file(jsonl)
    jar = fingerprint["opponent"].get("jar_sha256")
    if summary["family_kind"] == "outside_bot":
        summary["manifest_jar_sha256"] = jar
        summary["published_jar_sha256"] = next(
            family["published_jar_sha256"]
            for family in phase["families"] if family["id"] == cell["family"]
        )
        summary["jar_sha_matches_published_checksum"] = jar == summary["published_jar_sha256"]
    return summary


def _metric_view(summary, metric_id):
    if summary is None:
        return None
    if metric_id == "M":
        return summary["M"]
    if metric_id == "match_win_rate":
        return summary["match_win_rate"]
    raise TransferRefused(f"unknown metric {metric_id}")


def _pooled(seat0, seat1):
    if seat0 is None or seat1 is None:
        return None
    if seat0["M"]["n"] != seat1["M"]["n"]:
        raise TransferRefused("pooled seat means require equal counts")
    if seat0["M"]["se"] is None or seat1["M"]["se"] is None:
        mean = (seat0["M"]["mean"] + seat1["M"]["mean"]) / 2
        return {
            "n": seat0["M"]["n"], "mean": mean, "se": None, "sd": None,
            "low": None, "high": None, "interval": "undefined", "unit": "HP",
            "procedure": "mean_of_seat_means",
        }
    mean = (seat0["M"]["mean"] + seat1["M"]["mean"]) / 2
    se = math.hypot(seat0["M"]["se"], seat1["M"]["se"]) / 2
    return {
        "n": seat0["M"]["n"], "mean": mean, "se": se, "sd": None,
        "low": mean - 1.96 * se, "high": mean + 1.96 * se,
        "interval": "normal_z_1.96", "unit": "HP", "procedure": "mean_of_seat_means",
    }


def _compare_views(views):
    values = {name: None if views[name] is None else views[name]["mean"] for name in AUDIT_ORDER}
    differences = {}
    for better, worse in six_pairs():
        if views[better] is None or views[worse] is None:
            continue
        differences[(better, worse)] = independent_difference(views[better], views[worse])
    return compare_to_audit(values, differences)


def _load_panel(run_id, root=ROOT):
    members = json.loads((root / PANEL_REL).read_text(encoding="utf-8"))["members"]
    seats = {}
    bot8 = {}
    for seat in (0, 1):
        values = []
        for member in members:
            ref = f"origin/run/{run_id}:eval/panel-reports/v4/{run_id}/{member['id']}-seat{seat}.json"
            proc = subprocess.run(
                ["git", "show", ref], cwd=root, capture_output=True, text=True,
            )
            if proc.returncode != 0:
                raise TransferRefused(f"panel report missing: {ref}")
            document = json.loads(proc.stdout)
            if document["setup"].get("search") not in (None, "off"):
                raise TransferRefused("the context panel is the plain panel")
            values.append(float(document["results"]["hp_differential"]["mean"]))
            if member["id"] == "bot8":
                bot8[str(seat)] = values[-1]
        seats[str(seat)] = sum(values) / len(values)
    return {
        "seat0": seats["0"],
        "seat1": seats["1"],
        "two_seat_mean": (seats["0"] + seats["1"]) / 2,
        "bot8": bot8,
        "n_members": len(members),
        "design": "context_continuation",
        "paired": False,
        "stratum": "plain_panel_v4",
        "search": "off",
        "unit": "HP",
    }


def diagnose(document, root=ROOT):
    phase = validate_phase(document, root)
    if phase["phase"] == "post_14.5b":
        raise TransferRefused(
            "phase post_14.5b has no qualified attackers; the variance addendum is not this report"
        )
    audit = verify_published_audit(root)
    scored = [_score_cell(cell, phase, root) for cell in phase["cells"]]
    blocks_out = []
    reported = []
    for block in phase["blocks"]:
        families_out = []
        for family in block["families"]:
            by_seat = {seat: {name: None for name in AUDIT_ORDER} for seat in block["seats"]}
            cell_rows = []
            for row in scored:
                if row["block"] == block["id"] and row["family"] == family:
                    by_seat[row["candidate_seat"]][row["checkpoint"]] = row
                    cell_rows.append({
                        "checkpoint": row["checkpoint"],
                        "seat": row["candidate_seat"],
                        "n": row["n"],
                        "M": row["M"]["mean"],
                        "M_sd": row["M"]["sd"],
                        "M_low": row["M"]["low"],
                        "M_high": row["M"]["high"],
                        "match_wins": row["match_wins"],
                        "match_win_rate": row["match_win_rate"]["mean"],
                        "win_low": row["match_win_rate"]["low"],
                        "win_high": row["match_win_rate"]["high"],
                        "search_threads": row["search_threads"],
                        "audit_thread_match": row["audit_thread_match"],
                        "source": row["source"],
                        "source_sha256": row["source_sha256"],
                        "jar_sha_matches_published_checksum": row.get("jar_sha_matches_published_checksum"),
                    })
            for checkpoint in AUDIT_ORDER:
                if checkpoint in block["present"]:
                    for seat in block["seats"]:
                        if by_seat[seat][checkpoint] is None:
                            raise TransferRefused(
                                f"missing scored cell {block['id']} {family} {checkpoint} seat {seat}"
                            )
            seat_reports = []
            for seat in block["seats"]:
                for metric in ("M", "match_win_rate"):
                    views = {
                        name: _metric_view(by_seat[seat][name], metric) for name in AUDIT_ORDER
                    }
                    comparison = _compare_views(views)
                    reported.append(metric)
                    seat_reports.append({
                        "seat": seat,
                        "metric": metric,
                        "unit": views[next(name for name in AUDIT_ORDER if views[name] is not None)]["unit"]
                        if any(views.values()) else METRICS[0]["unit"] if metric == "M" else "match_win_rate",
                        "comparison": comparison,
                    })
            pooled_views = {}
            if block["seats"] == [0, 1]:
                for name in AUDIT_ORDER:
                    pooled_views[name] = _pooled(by_seat[0][name], by_seat[1][name])
            else:
                pooled_views = {name: None for name in AUDIT_ORDER}
            pooled_comparison = _compare_views(pooled_views)
            reported.append("M_pooled_seat_mean")
            families_out.append({
                "family": family,
                "cells": cell_rows,
                "seats": seat_reports,
                "pooled": {
                    "metric": "M_pooled_seat_mean",
                    "unit": "HP",
                    "means": {
                        name: None if pooled_views[name] is None else pooled_views[name]["mean"]
                        for name in AUDIT_ORDER
                    },
                    "comparison": pooled_comparison,
                },
            })
        blocks_out.append({
            "id": block["id"],
            "seed": block["seed"],
            "protocol": block["protocol"],
            "search_threads": block["search_threads"],
            "audit_thread_match": block["audit_thread_match"],
            "host_session": block["host_session"],
            "host_note": block["host_note"],
            "outside_bots": block["outside_bots"],
            "families": families_out,
        })
    if sorted(set(reported)) != sorted(metric["id"] for metric in METRICS):
        raise TransferRefused("every frozen metric is reported")
    context_rows = []
    for run in CONTEXT_RUNS:
        panel = _load_panel(run["run_id"], root)
        panel["checkpoint"] = run["id"]
        panel["run_id"] = run["run_id"]
        panel["training_seed"] = run["training_seed"]
        panel["weights_present"] = run["weights_present"]
        context_rows.append(panel)
    context = checkpoint_context_sd(context_rows)
    context["checkpoints"] = [
        {
            "checkpoint": row["checkpoint"],
            "run_id": row["run_id"],
            "training_seed": row["training_seed"],
            "weights_present": row["weights_present"],
            "seat0": row["seat0"],
            "seat1": row["seat1"],
            "two_seat_mean": row["two_seat_mean"],
            "bot8": row["bot8"],
        }
        for row in context_rows
    ]
    match_level = []
    for row in scored:
        if row["checkpoint"] in {item["id"] for item in CONTEXT_RUNS}:
            match_level.append({
                "checkpoint": row["checkpoint"],
                "block": row["block"],
                "family": row["family"],
                "seat": row["candidate_seat"],
                "n": row["n"],
                "sd": row["M"]["sd"],
                "unit": "HP",
                "label": "match_level_fixed_checkpoint",
            })
    sensitivity = sensitivity_table()
    decision = phase["seed_count_decision"]
    matched_doc = phase["matched_block"]
    matched_status = matched_play_status(matched_doc["cells"], root)
    matched = {
        "id": matched_doc["id"],
        "status": matched_status,
        "role": "prospective",
        "historical_role": "context",
        "learned_cells": matched_doc["learned_cells"],
        "bot_cells": matched_doc["bot_cells"],
        "physical_cores": matched_doc["physical_cores"],
        "minimum_host_cores": matched_doc["minimum_host_cores"],
        "learned_seed": matched_doc["learned_seed"],
        "bot_seed": matched_doc["bot_seed"],
        "search_threads": matched_doc["search_threads"],
        "rank_checkpoints": matched_doc["rank_checkpoints"],
        "variance_checkpoints": matched_doc["variance_checkpoints"],
        "families": None,
    }
    if matched_status == "played":
        scored_matched = []
        for cell in matched_doc["cells"]:
            row = _score_cell(cell, phase, root)
            row["seat"] = row["candidate_seat"]
            scored_matched.append(row)
        matched["families"] = matched_rank_report(scored_matched)
    limitations = _limitations()
    mismatched = sorted({
        row["family"] for row in scored
        if row.get("jar_sha_matches_published_checksum") is False
    })
    if mismatched:
        limitations.append(
            "Recorded "
            + " and ".join(mismatched)
            + " jar hashes in the game manifests differ from the current published checksums. "
            "Those cells are still the recorded games. The manifest hash is what that batch loaded."
        )
    return {
        "phase": "initial_families",
        "games_played": False,
        "launches": False,
        "metrics": [dict(metric) for metric in METRICS],
        "audit": audit,
        "blocks": blocks_out,
        "absent": phase["absent"],
        "variance": {
            "context": context,
            "match_level": match_level,
            "paired_effect_sd": None,
            "paired_effect_reason": "no paired candidate-control sample is in this record",
            "label": "context_continuation",
        },
        "sensitivity": sensitivity,
        "seed_count_decision": decision,
        "matched_block": matched,
        "validates_transfer": False,
        "limitations": limitations,
    }


def _limitations():
    return [
        "The published audits use mixed hosts and unequal sample sizes. The ship sample is 100 games; the other three are 30.",
        "The ship's comparison is the 100-game audit. The earlier 30-game sample is excluded.",
        "Four checkpoints cannot validate a transferable proxy. Agreement is retrospective compatibility. A reversal is evidence against a transfer claim.",
        "s42a has no recorded searched games on these families. s42b and s42c have no weight files in this tree; their plain-panel reports are the context sample.",
        "Lockstep blocks 12.9 and 12.11 use 4 search threads. The audits and the 12.8 and bot blocks use 2.",
        "Outside-bot comparisons stay inside one host/session block. The 12.7 and 12.11 bot blocks are not pooled.",
        "The old-ship audit file has no round records, so its match-win count is the published 8/30 and was not recomputed.",
        "Plain-panel spread is the SD of contextual continuations from the pick. It is not the SD of paired candidate-control effects.",
        "No paired-effect SD was estimated. The seed-count example is not that estimate and is not a power guarantee.",
        "The seed-count decision stays unsigned until the matched block is scored. It does not authorize a launch or a later seed top-up.",
        "Historical blocks are context. They are not the matched host/session comparison.",
        "Familiar development opponents are not a fresh reserved split.",
    ]


def _hp(value):
    if value is None:
        return "absent"
    return f"{value:+.0f}"


def _mag(value):
    if value is None:
        return ""
    return f"{value:.0f}"


def _rate(value):
    if value is None:
        return "absent"
    return f"{value:.3f}"


def _tau_text(tau):
    """The number when tau-b is defined. The status word is only the undefined case."""
    value = tau.get("tau_b")
    if value is None:
        return str(tau.get("status"))
    return f"{value:.3f}"


def render_report(diagnosis):
    lines = [
        "# 14.0b · Historical transfer diagnostic and variance plan",
        "",
        "Historical blocks below are context from earlier sessions. "
        "The matched block is the reviewer-frozen comparison, one host and one batch, "
        "and this run did not launch it. "
        "Metrics were fixed before any comparison. Every frozen metric is reported.",
        "",
        "## Frozen metrics",
        "",
        "| Metric | Unit | Scope | Tie rule |",
        "|---|---|---|---|",
    ]
    for metric in diagnosis["metrics"]:
        lines.append(
            f"| `{metric['id']}` | {metric['unit']} | {metric['scope']} | {metric['tie']} |"
        )
    lines += [
        "",
        "A second tie rule is reported beside exact equality: a pair is a tie when the "
        "independent-difference interval contains 0. Both rules are reported.",
        "",
        "M is the mean of summed round HP margins, in HP per game, with a normal interval at z=1.96 "
        "when n is at least 2. A match win is a round majority. Draws are non-wins. The win rate uses a Wilson interval. "
        "Seats are separate. `M_pooled_seat_mean` is the mean of the two seat means when both exist.",
        "",
        "## Published audit order",
        "",
        "The rank target is this M order, best to worst: "
        + ", ".join(
            f"{name} {diagnosis['audit']['records'][name]['M']:+.0f} (n={diagnosis['audit']['records'][name]['n']})"
            for name in diagnosis["audit"]["order"]
        )
        + ". The ship figure is the 100-game audit.",
        "",
        "| Checkpoint | n | seed | M | Interval | Wins | Wins recomputed |",
        "|---|---:|---:|---:|---|---:|---|",
    ]
    for name in diagnosis["audit"]["order"]:
        record = diagnosis["audit"]["records"][name]
        lines.append(
            f"| {name} | {record['n']} | {record['seed']} | {record['M']:+.0f} | "
            f"[{record['low']:+.0f}, {record['high']:+.0f}] | {record['wins']} | {record['wins_recomputed']} |"
        )
    excluded = diagnosis["audit"]["excluded"]
    lines += [
        "",
        f"Excluded ship sample `{excluded['id']}`: n={excluded['n']}, M {excluded['recomputed_M']:+.0f}. "
        "It is not the rank target.",
        "",
        "Four checkpoints cannot validate a transferable proxy. "
        "A reversal is evidence against a transfer claim. "
        "Agreement is retrospective compatibility.",
        "",
        "## Matched block",
        "",
    ]
    matched = diagnosis["matched_block"]
    lines.append(
        f"Status: {matched['status']}. {matched['learned_cells']} lockstep cells at seed "
        f"{matched['learned_seed']} and {matched['bot_cells']} outside-bot cells at seed "
        f"{matched['bot_seed']}. Search threads {matched['search_threads']}. "
        f"{matched['physical_cores']} physical cores, on a host with at least "
        f"{matched['minimum_host_cores']}."
    )
    lines.append("")
    if matched["status"] != "played":
        lines.append(
            "The logs are not in the tree, so tau and the per-family context SD are not computed. "
            "The seed-count signature stays open until they are."
        )
        lines.append("")
    else:
        for family in matched["families"]:
            lines.append(f"### {family['family']}")
            lines.append("")
            for seat in family["seats"]:
                spread = seat["context_sd"]
                if spread is None:
                    lines.append(f"Seat {seat['seat']}: context SD unavailable.")
                else:
                    lines.append(
                        f"Seat {seat['seat']}: context SD {spread['checkpoint_sd']:.1f} HP "
                        f"over {spread['n_checkpoints']} checkpoints ({spread['label']})."
                    )
                for metric in seat["metrics"]:
                    tau = metric["comparison"]["tau"]
                    lines.append(
                        f"Seat {seat['seat']} `{metric['metric']}`: tau {_tau_text(tau)}, "
                        f"checkpoints with a score {tau['checkpoint_count']}."
                    )
                    for pair in metric["comparison"]["pairs"]:
                        lines.append(
                            f"- {pair['better_on_audit']} vs {pair['worse_on_audit']}: {pair['development']}"
                        )
            lines.append("")
    lines += [
        "## Historical blocks",
        "",
        "These sessions are context. Checkpoints are listed in the audit order. "
        "An absent cell was not part of that session.",
        "",
    ]
    for block in diagnosis["blocks"]:
        thread = "matches the audit thread count" if block["audit_thread_match"] else "uses 4 search threads, while the audits used 2"
        lines.append(f"### {block['id']}")
        lines.append("")
        lines.append(
            f"{block['protocol']}, seed {block['seed']}, search threads {block['search_threads']} ({thread}). "
            f"Host/session `{block['host_session']}`: {block['host_note']}."
        )
        lines.append("")
        for family in block["families"]:
            lines.append(f"#### {family['family']}")
            lines.append("")
            lines.append("| Checkpoint | Seat | n | M | M interval | SD | Wins | Win rate | Wilson |")
            lines.append("|---|---:|---:|---:|---|---:|---:|---:|---|")
            for checkpoint in AUDIT_ORDER:
                found = [cell for cell in family["cells"] if cell["checkpoint"] == checkpoint]
                if not found:
                    lines.append(f"| {checkpoint} |  |  | absent |  |  |  |  |  |")
                    continue
                for cell in sorted(found, key=lambda item: item["seat"]):
                    lines.append(
                        f"| {checkpoint} | {cell['seat']} | {cell['n']} | {_hp(cell['M'])} | "
                        f"[{_hp(cell['M_low'])}, {_hp(cell['M_high'])}] | {_mag(cell['M_sd'])} | "
                        f"{cell['match_wins']} | {_rate(cell['match_win_rate'])} | "
                        f"[{cell['win_low']:.3f}, {cell['win_high']:.3f}] |"
                    )
            lines.append("")
            pooled = family["pooled"]["means"]
            lines.append(
                "Pooled seat-mean M: "
                + ", ".join(f"{name} {_hp(pooled[name])}" for name in AUDIT_ORDER)
                + "."
            )
            lines.append("")
            for seat_report in family["seats"]:
                lines.append(
                    f"Seat {seat_report['seat']} `{seat_report['metric']}` ({seat_report['unit']}): "
                    f"tau {_tau_text(seat_report['comparison']['tau'])}, "
                    f"checkpoints with a score {seat_report['comparison']['checkpoint_count']}."
                )
                for pair in seat_report["comparison"]["pairs"]:
                    lines.append(
                        f"- {pair['better_on_audit']} vs {pair['worse_on_audit']}: {pair['development']}"
                    )
            lines.append(
                f"Pooled M tau: {_tau_text(family['pooled']['comparison']['tau'])}, "
                f"checkpoints with a score {family['pooled']['comparison']['checkpoint_count']}."
            )
            lines.append("")
            for pair in family["pooled"]["comparison"]["pairs"]:
                if pair["development"] == "absent":
                    continue
                difference = pair.get("difference") or {}
                extra = ""
                if difference.get("interval") == "normal_z_1.96":
                    extra = (
                        f", difference {_hp(difference['mean'])} HP "
                        f"[{_hp(difference['low'])}, {_hp(difference['high'])}]"
                    )
                lines.append(
                    f"- pooled {pair['better_on_audit']} minus {pair['worse_on_audit']}: "
                    f"{pair['development']}{extra}; interval tie rule {pair['interval_relation']}"
                )
            lines.append("")
    context = diagnosis["variance"]["context"]
    lines += [
        "## Checkpoint spread",
        "",
        "s41c and s42a–c are continuations from the pick. The only common recorded opponent set is plain panel v4, search off. "
        "That SD is labelled `context_continuation`. It is not the SD of paired candidate-control effects, "
        "and the panel is not the familiar-family search matrix.",
        "",
        f"Sample SD of the four two-seat panel means: {context['checkpoint_sd']:.1f} HP "
        f"(n={context['n_checkpoints']}). Paired-effect SD: unavailable.",
        "",
        "| Checkpoint | Training seed | Weights in tree | Seat 0 | Seat 1 | Two-seat mean |",
        "|---|---:|---|---:|---:|---:|",
    ]
    for row in context["checkpoints"]:
        lines.append(
            f"| {row['checkpoint']} | {row['training_seed']} | {row['weights_present']} | "
            f"{row['seat0']:+.0f} | {row['seat1']:+.0f} | {row['two_seat_mean']:+.0f} |"
        )
    lines += [
        "",
        "Match-level SD is the sample SD of game HP margins inside one recorded searched cell. "
        "s42a–c have none on these families. s41c's searched cells are below.",
        "",
        "| Checkpoint | Block | Family | Seat | n | SD (HP) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in diagnosis["variance"]["match_level"]:
        lines.append(
            f"| {row['checkpoint']} | {row['block']} | {row['family']} | {row['seat']} | "
            f"{row['n']} | {row['sd']:.0f} |"
        )
    lines += [
        "",
        "## Seed-count sensitivity",
        "",
        f"Meaningful effect, frozen before the comparison: {MEANINGFUL_HP_EFFECT} HP. {EFFECT_RATIONALE}",
        "",
        "The table is precision of a two-sided 95% Student-t interval on the mean of n paired seed effects. "
        "A row covers the effect when the half-width is below 50 HP. "
        "That is not a power guarantee, and none of these SDs was measured.",
        "",
        "| Assumed paired SD | n | Half-width | Covers 50 HP |",
        "|---:|---:|---:|---|",
    ]
    for row in diagnosis["sensitivity"]:
        lines.append(
            f"| {row['paired_effect_sd_hp']} | {row['n_seeds']} | {row['half_width_hp']:.1f} | "
            f"{'yes' if row['precision_covers_effect'] else 'no'} |"
        )
    decision = diagnosis["seed_count_decision"]
    lines += [
        "",
        "## Seed-count decision",
        "",
        f"Choice: **{decision['choice']}**. Considered counts: 3 and 5. Adopted n: none.",
        "",
        decision["rationale"],
        "",
        "Reviewer signature: unsigned. This choice does not authorize a launch. "
        "Phase `post_14.5b` repeats the diagnostic on qualified attackers before a replication count is final, "
        "and it does not inherit this choice as that count.",
        "",
        "## Limitations",
        "",
    ]
    for item in diagnosis["limitations"]:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def _write_new(path, text):
    if path.exists():
        raise TransferRefused(f"refusing to overwrite {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def write_phases(root=ROOT):
    phase1 = build_phase1(root)
    phase2 = build_phase2()
    _scan_audit_name(phase1, False)
    PHASE1_PATH.parent.mkdir(parents=True, exist_ok=True)
    PHASE1_PATH.write_text(json.dumps(phase1, indent=2) + "\n", encoding="utf-8")
    PHASE2_PATH.write_text(json.dumps(phase2, indent=2) + "\n", encoding="utf-8")
    return PHASE1_PATH, PHASE2_PATH


def score_to(phase_path, report_path, diagnostic_path, root=ROOT):
    report = Path(report_path)
    diagnostic = Path(diagnostic_path)
    if report.exists() or diagnostic.exists():
        raise TransferRefused(f"refusing to overwrite {report if report.exists() else diagnostic}")
    document = json.loads(Path(phase_path).read_text(encoding="utf-8"))
    diagnosis = diagnose(document, root)
    text = render_report(diagnosis)
    _write_new(report, text)
    _write_new(diagnostic, json.dumps(diagnosis, indent=2) + "\n")
    return diagnosis


def dry_run(document, root=ROOT):
    """Validate every matched checkpoint and family hash. Do not launch."""
    phase = validate_phase(document, root)
    matched = phase["matched_block"]
    output = root / matched["output"]
    if output.exists() and any(path.is_file() for path in output.rglob("*")):
        raise TransferRefused(f"refusing: {matched['output']} already has output")
    if matched_play_status(matched["cells"], root) != "not_played":
        raise TransferRefused("dry-run is the pre-launch check")
    return {
        "checkpoints": len(phase["_matched_sha"]),
        "families": len([item for item in phase["families"] if item["kind"] == "checkpoint"]),
        "learned_cells": matched["learned_cells"],
        "bot_cells": matched["bot_cells"],
        "physical_cores": matched["physical_cores"],
        "launched": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="14.0b transfer diagnostic. Scores recorded games only.")
    parser.add_argument("--write-phases", action="store_true", help="rewrite the two phase manifests from the files")
    parser.add_argument("--phase", help="phase manifest to validate or score")
    parser.add_argument("--score", action="store_true", help="score the phase and write the report")
    parser.add_argument("--dry-run", action="store_true", help="validate matched hashes and do not launch")
    parser.add_argument("--report", default=str(REPORT_PATH))
    parser.add_argument("--diagnostic", default=str(DIAGNOSTIC_PATH))
    args = parser.parse_args(argv)
    try:
        if args.write_phases:
            first, second = write_phases()
            print(first)
            print(second)
            return 0
        if not args.phase:
            parser.error("phase path required")
        document = json.loads(Path(args.phase).read_text(encoding="utf-8"))
        if args.dry_run:
            summary = dry_run(document)
            print(
                f"checkpoints {summary['checkpoints']} families {summary['families']} "
                f"cells {summary['learned_cells'] + summary['bot_cells']} "
                f"cores {summary['physical_cores']}"
            )
            print("not launched")
            return 0
        if args.score:
            score_to(args.phase, args.report, args.diagnostic)
            print(args.report)
            return 0
        validate_phase(document)
    except TransferRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
