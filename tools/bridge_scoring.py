"""Pure round scoring for a completed match.

`score_rounds` turns an ordered list of round records into HP margins
and a round-majority result. It does not read a legacy `perf` value,
talk to the engine, or fill in a missing round.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

_RECORD_FIELDS = ("round_index", "remaining_hps", "elapsed_frames")


def _integer(value, label):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{label} must be an integer")
    return value


def score_rounds(round_results, *, self_index, expected_rounds):
    """Score one completed match from `self_index`'s seat.

    Each record has `round_index` (contiguous from 0), `remaining_hps`
    (two integers, seat 0 then seat 1; negative HP is allowed), and
    `elapsed_frames` (a nonnegative integer). `self_index` is 0 or 1.
    The record count must equal `expected_rounds`.

    A round margin is this seat's remaining HP minus the opponent's.
    Positive, negative, and zero margins are a round win, loss, and
    draw. The match is a win, loss, or draw by comparing round wins
    with round losses; round draws do not break that tie. `match_score`
    and `final_round_score` are 1.0, 0.0, or 0.5.
    """
    seat = _integer(self_index, "self_index")
    if seat not in (0, 1):
        raise ValueError(f"self_index must be 0 or 1, got {seat}")
    rounds = _integer(expected_rounds, "expected_rounds")
    if rounds < 1:
        raise ValueError(f"expected_rounds must be positive, got {rounds}")
    if isinstance(round_results, (str, bytes)) or not isinstance(round_results, Sequence):
        raise ValueError("round_results must be a sequence of round records")
    count = len(round_results)
    if count != rounds:
        raise ValueError(
            f"got {count} rounds, expected {rounds}; rounds are not inferred or dropped"
        )

    margins = []
    episode_length = 0
    wins = 0
    losses = 0
    draws = 0
    for position, record in enumerate(round_results):
        if not isinstance(record, Mapping):
            raise ValueError(f"round at position {position} is not a record")
        for field in _RECORD_FIELDS:
            if field not in record:
                raise ValueError(f"round at position {position} is missing {field}")
        round_index = _integer(record["round_index"], f"round {position} round_index")
        if round_index != position:
            raise ValueError(
                f"round at position {position} has round_index {round_index}; "
                "rounds must be contiguous from 0 with no duplicates"
            )
        hps = record["remaining_hps"]
        if isinstance(hps, (str, bytes)) or not isinstance(hps, Sequence) or len(hps) != 2:
            raise ValueError(f"round {position} remaining_hps must be two integers")
        own_hp = _integer(hps[seat], f"round {position} remaining_hps[{seat}]")
        opp_hp = _integer(hps[1 - seat], f"round {position} remaining_hps[{1 - seat}]")
        frames = _integer(record["elapsed_frames"], f"round {position} elapsed_frames")
        if frames < 0:
            raise ValueError(
                f"round {position} elapsed_frames must be nonnegative, got {frames}"
            )
        margin = own_hp - opp_hp
        margins.append(margin)
        episode_length += frames
        if margin > 0:
            wins += 1
        elif margin < 0:
            losses += 1
        else:
            draws += 1

    final_margin = margins[-1]
    if wins > losses:
        outcome = "win"
        match_score = 1.0
    elif wins < losses:
        outcome = "loss"
        match_score = 0.0
    else:
        outcome = "draw"
        match_score = 0.5
    if final_margin > 0:
        final_round_score = 1.0
    elif final_margin < 0:
        final_round_score = 0.0
    else:
        final_round_score = 0.5
    return {
        "hp_diff_sum": sum(margins),
        "hp_diff_final": final_margin,
        "episode_length": episode_length,
        "round_wins": wins,
        "round_losses": losses,
        "round_draws": draws,
        "match_outcome": outcome,
        "match_score": match_score,
        "final_round_score": final_round_score,
    }


SCORING_CONTRACT = {
    "version": 2,
    "match_rule": "round_majority",
    "legacy_win_rate": "final_round_mean_score",
}

_EVIDENCE_FIELDS = (
    "round_results", "self_index", "match_outcome", "match_score", "final_round_score",
)


def claims_round_evidence(game):
    """True when a row carries any explicit-score field."""
    return isinstance(game, Mapping) and any(field in game for field in _EVIDENCE_FIELDS)


def has_round_evidence(game):
    """True when a row carries rescorable round records, not a legacy summary."""
    if not claims_round_evidence(game):
        return False
    if any(field not in game for field in _EVIDENCE_FIELDS):
        return False
    rounds = game["round_results"]
    if isinstance(rounds, (str, bytes)) or not isinstance(rounds, Sequence):
        return False
    return len(rounds) > 0


def _same_number(left, right):
    try:
        return float(left) == float(right)
    except (TypeError, ValueError):
        return False


def aggregate_match_counts(games, *, expected_rounds):
    """Count match outcomes from round records.

    Every row must already carry round evidence. A legacy or partial row
    raises; the missing rounds are not inferred. Stored labels that disagree
    with those records also raise.
    """
    if isinstance(games, (str, bytes)) or not isinstance(games, Sequence):
        raise ValueError("games must be a sequence of result rows")
    if len(games) == 0:
        raise ValueError("match metrics require at least one game; missing rounds are not guessed")
    if not all(has_round_evidence(game) for game in games):
        raise ValueError(
            "match metrics require round evidence on every game; missing rounds are not guessed"
        )

    wins = 0
    losses = 0
    draws = 0
    ahead = 0
    match_scores = []
    final_scores = []
    for index, game in enumerate(games):
        scored = score_rounds(
            game["round_results"],
            self_index=game["self_index"],
            expected_rounds=expected_rounds,
        )
        if game["match_outcome"] != scored["match_outcome"]:
            raise ValueError(f"game {index} match_outcome does not match its round records")
        if not _same_number(game["match_score"], scored["match_score"]):
            raise ValueError(f"game {index} match_score does not match its round records")
        if not _same_number(game["final_round_score"], scored["final_round_score"]):
            raise ValueError(f"game {index} final_round_score does not match its round records")
        if "perf" in game and not _same_number(game["perf"], scored["final_round_score"]):
            raise ValueError(f"game {index} perf does not match final_round_score from its rounds")
        if "hp_diff_sum" in game and not _same_number(game["hp_diff_sum"], scored["hp_diff_sum"]):
            raise ValueError(f"game {index} hp_diff_sum does not match its round records")
        if scored["match_outcome"] == "win":
            wins += 1
        elif scored["match_outcome"] == "loss":
            losses += 1
        else:
            draws += 1
        if scored["hp_diff_sum"] > 0:
            ahead += 1
        match_scores.append(scored["match_score"])
        final_scores.append(scored["final_round_score"])
    return {
        "n": len(games),
        "match_wins": wins,
        "match_losses": losses,
        "match_draws": draws,
        "hp_ahead": ahead,
        "match_scores": match_scores,
        "final_round_scores": final_scores,
    }
