#!/usr/bin/env python3
"""Task 10.2d. Pure statistics for the TAL-02 probe output.

Input is one 10.2c5 output directory (`config.json` + `rows.jsonl`). The
reference evaluator is `n32-reference`; regret, agreement, stable labels and
the validation branch screens are computed here without choosing a branch.
Bootstrap resamples whole games, never frames, with stdlib random.Random.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import random
import statistics

VERSION = 1
BOOTSTRAP_SEED = 0x5EED
BOOTSTRAP_REPLICATES = 2000
STABLE_REPEATS = ("repeat1", "repeat2", "repeat3", "repeat4")
STABLE_WIN_COUNT = 3
STABLE_MIN_ADVANTAGE = 5.0
Z95 = 1.959963984540054
FIDELITY_ARMS = ("prefix", "honest")
COVERAGE_ARMS = ("union", "k8")
ARMS = ("exact", "union", "k8", "h16", "h64", "honest", "prefix",
        "frozen", "reference", "n32-cheap", "n32-reference",
        "exact-seed2", "repeat1", "repeat2", "repeat3", "repeat4")


def mean(values):
    return statistics.fmean(values) if values else None


def percentile(values, q):
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def welch_se(a, b):
    if len(a) < 2 or len(b) < 2:
        return math.inf
    return math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))


def cluster_bootstrap(groups, *, seed=BOOTSTRAP_SEED, replicates=BOOTSTRAP_REPLICATES):
    """Percentile interval over whole-game clusters. `groups` maps game_id to
    the row-level values that belong to that game."""
    keys = sorted(groups)
    if not keys:
        return {"low": None, "high": None, "mean": None, "n": 0}
    rng = random.Random(seed)
    samples = []
    for _ in range(replicates):
        chosen = [keys[rng.randrange(len(keys))] for _ in keys]
        values = [value for key in chosen for value in groups[key]]
        if values:
            samples.append(mean(values))
    return {
        "low": percentile(samples, 0.025),
        "high": percentile(samples, 0.975),
        "mean": mean(samples),
        "n": sum(len(groups[key]) for key in keys),
    }


def _q_map(record):
    return {int(action): float(q)
            for action, q in zip(record["candidates"], record["q"])}


def _winner_set(record):
    q = _q_map(record)
    if not q:
        return set()
    best = max(q.values())
    return {action for action, value in q.items() if value == best}


def _argmax_action(record):
    q = _q_map(record)
    if not q:
        return None
    best = max(q.values())
    return min(action for action, value in q.items() if value == best)


def _greedy(record):
    pairs = list(zip(record["candidates"], record["prior"]))
    if not pairs:
        return None
    return max(pairs, key=lambda item: item[1])[0]


def _target_mass(record):
    bonus = record.get("bonus", [])
    masses = {}
    for index, (action, prior) in enumerate(zip(record["candidates"], record["prior"])):
        value = float(bonus[action]) if action < len(bonus) else float(bonus[index])
        masses[action] = max(float(prior), 0.0) * math.exp(value)
    # Reviewer R2: the composed target is a softmax over every legal action;
    # actions outside the candidate set keep their prior (bonus 0).
    outside = max(0.0, 1.0 - sum(max(float(p), 0.0) for p in record["prior"]))
    total = sum(masses.values()) + outside
    if total <= 0.0:
        return {a: 0.0 for a in masses}
    return {a: value / total for a, value in masses.items()}


def _conditional_bonus(record):
    bonus = record.get("bonus", [])
    values = [float(bonus[action]) if action < len(bonus) else float(bonus[index])
              for index, action in enumerate(record["candidates"])]
    nonzero = [value for value in values if value != 0.0]
    return mean(nonzero)


def _returns(record):
    return {int(action): list(values)
            for action, values in zip(record["candidates"], record["returns"])}


def paired_difference(record, first, second):
    """Per-rollout shared-seed difference first - second. v2's crn=1 makes
    this a legitimate paired series; v1 leaves it unset."""
    returns = _returns(record)
    if first not in returns or second not in returns:
        return None
    left, right = returns[first], returns[second]
    if len(left) != len(right) or len(left) < 2:
        return None
    diff = [float(a) - float(b) for a, b in zip(left, right)]
    return {"mean": mean(diff), "se": statistics.stdev(diff) / math.sqrt(len(diff)),
            "n": len(diff)}


def _behaviour_from_game(game_id):
    """Reviewer R2: ship, distilled or plain from the corpus game id."""
    for name in ("ship", "distilled", "plain"):
        if f"-{name}-" in f"-{game_id}-":
            return name
    return "unknown"


def _sort_key(key):
    return tuple("" if part is None else str(part) for part in key)


def index_rows(lines):
    """Group (game, frame, seat, producer) lines into one row record. Only
    available records contribute to arm metrics."""
    rows = {}
    for line in lines:
        key = (str(line.get("game_id")), str(line.get("frame_id")),
               int(line.get("seat", 0)), str(line.get("producer")))
        entry = rows.setdefault(key, {
            "meta": {
                "game_id": key[0], "frame_id": key[1], "seat": key[2],
                "producer": line.get("producer"),
                "split": line.get("split"), "tag": line.get("tag", "natural"),
                "behavior": line.get("behavior") or _behaviour_from_game(key[0]),
                "opponent_kind": line.get("opponent_kind"),
                "matched": bool(line.get("matched")),
            },
            "arms": {},
        })
        if line.get("record") is not None:
            entry["arms"][line.get("arm")] = line["record"]
    return rows


def analyze_row(entry):
    arms = entry["arms"]
    ref = arms.get("n32-reference")
    ref_q = _q_map(ref) if ref is not None else {}
    if ref_q:
        ref_best = max(ref_q.values())
        ref_set = {action for action, value in ref_q.items() if value == ref_best}
        uninformative = len(ref_set) == len(ref_q)
        ref_returns = _returns(ref)
        greedy = _greedy(ref)
    else:
        ref_set = set()
        uninformative = None
        ref_returns = {}
        greedy = None

    repeats = [arms.get(name) for name in STABLE_REPEATS]
    repeat_sets = [_winner_set(record) for record in repeats if record is not None]
    counts = Counter(action for winners in repeat_sets for action in winners)
    stable_actions = []
    for action, count in counts.items():
        if count < STABLE_WIN_COUNT or action not in ref_q or greedy not in ref_q:
            continue
        advantage = ref_q[action] - ref_q[greedy]
        if advantage < STABLE_MIN_ADVANTAGE:
            continue
        se = welch_se(ref_returns.get(action, []), ref_returns.get(greedy, []))
        if math.isfinite(se) and advantage - Z95 * se > 0.0:
            stable_actions.append(action)
    stable_actions.sort()
    repeat_winner = any(count >= STABLE_WIN_COUNT for count in counts.values())
    stable_row = bool(stable_actions)
    stable_winner = stable_actions[0] if stable_actions else None
    stable_differs = bool(stable_actions) and any(a != greedy for a in stable_actions)

    arm_metrics = {}
    for name in ARMS:
        record = arms.get(name)
        if record is None:
            continue
        q = _q_map(record)
        target_choice = record["core"].get("chosen_action")
        q_choice = _argmax_action(record)
        scored = bool(ref_q) and target_choice in ref_q
        q_scored = bool(ref_q) and q_choice in ref_q
        regret = None
        q_regret = None
        if scored:
            regret = 0.0 if target_choice in ref_set else ref_best - ref_q[target_choice]
            regret = max(regret, 0.0)
        if q_scored:
            q_regret = 0.0 if q_choice in ref_set else ref_best - ref_q[q_choice]
            q_regret = max(q_regret, 0.0)
        mass = _target_mass(record)
        bonus = _conditional_bonus(record)
        arm_greedy = _greedy(record)
        paired = None
        if record.get("crn") == 1 and target_choice is not None and arm_greedy is not None:
            paired = paired_difference(record, target_choice, arm_greedy)
        omitted = sorted(ref_set - set(q))
        omitted_advantage = None
        if omitted and scored:
            # Reviewer R2: both sides on the reference evaluator.
            best_omitted = max(ref_q[action] for action in omitted)
            if best_omitted > ref_q[target_choice]:
                omitted_advantage = best_omitted - ref_q[target_choice]
        arm_metrics[name] = {
            "chosen": target_choice,
            "argmax_q": q_choice,
            "agreement": bool(scored and target_choice in ref_set),
            "argmax_q_agreement": bool(q_scored and q_choice in ref_set),
            "regret": regret,
            "argmax_q_regret": q_regret,
            "unscored": not scored,
            "target_probability": mass.get(target_choice),
            "conditional_bonus": bonus,
            "omitted_advantage": omitted_advantage,
            "paired_vs_greedy": paired,
            "crn": record.get("crn"),
            "informative": record["core"].get("informative"),
        }
    return {
        "meta": entry["meta"], "uninformative": uninformative,
        "reference_set": sorted(ref_set), "greedy": greedy,
        "stable": stable_row, "stable_actions": stable_actions,
        "repeat_winner": repeat_winner,
        "stable_winner": stable_winner, "stable_differs": stable_differs,
        "arms": arm_metrics,
    }


def _stratum_key(meta):
    return (meta["split"], meta["tag"], meta["seat"], meta["behavior"],
            meta["opponent_kind"], meta["producer"], bool(meta["matched"]))


def _stratum_summary(key, analyses, *, seed, replicates):
    rows = [item for item in analyses if _stratum_key(item["meta"]) == key]
    meta = rows[0]["meta"] if rows else {}
    informative = [item for item in rows if item["uninformative"] is not True]
    games = sorted({item["meta"]["game_id"] for item in rows})
    informative_games = sorted({item["meta"]["game_id"] for item in informative})
    out = {
        "split": meta.get("split"), "tag": meta.get("tag"),
        "seat": meta.get("seat"), "behavior": meta.get("behavior"),
        "opponent_kind": meta.get("opponent_kind"),
        "producer": meta.get("producer"), "matched": meta.get("matched"),
        "rows": len(rows), "games": len(games),
        "informative_rows": len(informative),
        "uninformative_rate": (len(rows) - len(informative)) / len(rows) if rows else None,
        "stable_rows": sum(1 for item in informative if item["stable"]),
        "stable_games": len({item["meta"]["game_id"] for item in informative
                             if item["stable"]}),
        "stable_seats": sorted({item["meta"]["seat"] for item in informative
                                if item["stable"]}),
        "stable_disagreement": sum(1 for item in informative if item["stable_differs"]),
        "arms": {},
    }
    for name in ARMS:
        values = [item["arms"][name] for item in informative if name in item["arms"]]
        if not values:
            continue
        scored = [item for item in values if item["regret"] is not None]
        agreement = [1.0 if item["agreement"] else 0.0 for item in scored]
        regret_groups = defaultdict(list)
        agreement_groups = defaultdict(list)
        # Regroup with the row records so the game id travels with each value.
        for item in informative:
            if name not in item["arms"]:
                continue
            value = item["arms"][name]
            if value["regret"] is None:
                continue
            game = item["meta"]["game_id"]
            regret_groups[game].append(value["regret"])
            agreement_groups[game].append(1.0 if value["agreement"] else 0.0)
        out["arms"][name] = {
            "n": len(values),
            "scored": len(scored),
            "unscored": len(values) - len(scored),
            "agreement": mean(agreement),
            "agreement_ci": cluster_bootstrap(agreement_groups, seed=seed,
                                              replicates=replicates),
            "regret": mean([item["regret"] for item in scored]),
            "regret_ci": cluster_bootstrap(regret_groups, seed=seed,
                                           replicates=replicates),
            "argmax_q_agreement": mean([1.0 if item["argmax_q_agreement"] else 0.0
                                        for item in values if item["argmax_q_regret"] is not None]),
            "argmax_q_regret": mean([item["argmax_q_regret"] for item in values
                                     if item["argmax_q_regret"] is not None]),
            "target_probability": mean([item["target_probability"] for item in values
                                        if item["target_probability"] is not None]),
            "conditional_bonus": mean([item["conditional_bonus"] for item in values
                                       if item["conditional_bonus"] is not None]),
            "omitted_advantage": mean([item["omitted_advantage"] for item in values
                                       if item["omitted_advantage"] is not None]),
            "omitted_rows": sum(1 for item in values
                                if item["omitted_advantage"] is not None),
            "paired_vs_greedy": mean([
                item["paired_vs_greedy"]["mean"] for item in values
                if item.get("paired_vs_greedy") is not None]),
            "paired_vs_greedy_se": mean([
                item["paired_vs_greedy"]["se"] for item in values
                if item.get("paired_vs_greedy") is not None]),
        }
    return out


def _ratio_bootstrap(groups, *, seed, replicates):
    """Percentile interval of 1 - sum(arm regret) / sum(exact regret) over
    resampled whole games. `groups` maps game_id to (exact, arm) pairs."""
    def statistic(pairs):
        exact = sum(a for a, _ in pairs)
        return None if exact <= 0.0 else 1.0 - sum(b for _, b in pairs) / exact
    keys = sorted(groups)
    point = statistic([pair for key in keys for pair in groups[key]])
    rng = random.Random(seed)
    samples = []
    for _ in range(replicates):
        chosen = [keys[rng.randrange(len(keys))] for _ in keys]
        value = statistic([pair for key in chosen for pair in groups[key]])
        if value is not None:
            samples.append(value)
    return {"reduction": point, "low": percentile(samples, 0.025),
            "high": percentile(samples, 0.975),
            "n": sum(len(groups[key]) for key in keys), "games": len(keys),
            "replicates_used": len(samples)}


def _paired_reduction(analyses, arm, *, seed, replicates):
    """Reviewer R2: ratio of summed regrets over every informative row where
    both arms are scored, including rows where exact already has zero regret
    (dropping them would only let the arm look better)."""
    groups = defaultdict(list)
    for item in analyses:
        if item["uninformative"] is True:
            continue
        exact = item["arms"].get("exact")
        other = item["arms"].get(arm)
        if exact is None or other is None:
            continue
        if exact["regret"] is None or other["regret"] is None:
            continue
        groups[item["meta"]["game_id"]].append((exact["regret"], other["regret"]))
    interval = _ratio_bootstrap(groups, seed=seed, replicates=replicates)
    interval["method"] = "1 - sum(regret_arm)/sum(regret_exact), game-cluster percentile"
    interval["ge_20pct"] = (interval["reduction"] is not None
                            and interval["reduction"] >= 0.20)
    interval["ci_excludes_zero"] = (interval["low"] is not None
                                    and interval["low"] > 0.0)
    return interval


def analyze(lines, config=None, *, seed=BOOTSTRAP_SEED,
            replicates=BOOTSTRAP_REPLICATES):
    rows = index_rows(lines)
    analyses = []
    skipped = 0
    for entry in rows.values():
        item = analyze_row(entry)
        if item is None:
            skipped += 1
            continue
        analyses.append(item)
    keys = sorted({_stratum_key(item["meta"]) for item in analyses}, key=_sort_key)
    strata = [_stratum_summary(key, analyses, seed=seed, replicates=replicates)
              for key in keys]
    validation = [item for item in analyses
                  if item["meta"]["split"] == "validation"
                  and item["meta"]["matched"] and item["uninformative"] is not True]
    stable = [item for item in validation if item["stable"]]
    stable_games = len({item["meta"]["game_id"] for item in stable})
    stable_seats = sorted({item["meta"]["seat"] for item in stable})
    disagreement = sum(1 for item in stable if item["stable_differs"])
    underlearning = {
        "stable_rows": len(stable),
        "stable_games": stable_games,
        "stable_seats": stable_seats,
        "disagreement_rows": disagreement,
        "disagreement_rate": (disagreement / len(stable)) if stable else None,
        "rows_ge_20": len(stable) >= 20,
        "games_ge_10": stable_games >= 10,
        "both_seats": stable_seats == [0, 1],
        "disagreement_ge_20pct": (disagreement / len(stable) >= 0.20) if stable else False,
        # Reviewer R2: a stable label must beat greedy by >= 5 HP, so greedy
        # disagrees on every stable row by construction. The informative
        # companion: among validation rows with a 3/4 repeat winner, the
        # share whose winner is a stable positive-advantage label.
        "winner_rows": sum(1 for item in validation if item["repeat_winner"]),
        "positive_share": (len(stable) / sum(1 for item in validation if item["repeat_winner"])
                           if any(item["repeat_winner"] for item in validation) else None),
        "note": "disagreement is 1.0 whenever stable_rows > 0 (stable implies "
                "winner != greedy); read positive_share",
    }
    branches = {"underlearning": underlearning, "fidelity": {}, "coverage": {}}
    for arm in FIDELITY_ARMS:
        if any(arm in item["arms"] for item in validation):
            branches["fidelity"][arm] = _paired_reduction(
                validation, arm, seed=seed, replicates=replicates)
    for arm in COVERAGE_ARMS:
        if any(arm in item["arms"] for item in validation):
            branches["coverage"][arm] = _paired_reduction(
                validation, arm, seed=seed, replicates=replicates)
    noise = None
    if any("exact-seed2" in item["arms"] for item in validation):
        noise = _paired_reduction(validation, "exact-seed2",
                                  seed=seed, replicates=replicates)
        branches["noise_control"] = noise
    if noise is not None:
        v2_screens = {}
        for arm, interval in branches["coverage"].items():
            low, high = interval.get("low"), interval.get("high")
            n_low, n_high = noise.get("low"), noise.get("high")
            v2_screens[arm] = {
                "reduction": interval.get("reduction"),
                "interval": [low, high],
                "ge_20pct": interval.get("ge_20pct"),
                "ci_excludes_zero": interval.get("ci_excludes_zero"),
                "noise_control_contains_zero": (n_low is not None and n_high is not None
                                                and n_low <= 0.0 <= n_high),
                "separated_from_noise": (low is not None and n_high is not None
                                         and low > n_high),
            }
        branches["v2_coverage"] = v2_screens
    replay_by_row = {}
    for line in lines:
        if line.get("arm") == "exact" and line.get("record") is not None:
            key = (line.get("game_id"), line.get("frame_id"), line.get("seat"),
                   line.get("producer"))
            replay_by_row[key] = float(line["record"].get("replay_s", 0.0) or 0.0)
    cpu = {}
    for arm in ARMS:
        cpu_lines = [line for line in lines if line.get("arm") == arm
                     and line.get("record") is not None]
        if not cpu_lines:
            continue
        adjusted = []
        for line in cpu_lines:
            key = (line.get("game_id"), line.get("frame_id"), line.get("seat"),
                   line.get("producer"))
            # Reviewer R2: each line's own replay (wall time of the shared
            # truth/honest replay every arm repeats). A prefix arm's extra
            # state replay is its own cost and stays in.
            own = (line["record"] or {}).get("replay_s")
            adjusted.append(max(0.0, float(line.get("cpu_s", 0.0))
                                - float(own if own is not None else replay_by_row.get(key, 0.0))))
        cpu[arm] = {
            "cpu_s_mean": mean(adjusted),
            "cpu_s_including_replay_mean": mean(
                [float(line.get("cpu_s", 0.0)) for line in cpu_lines]),
            "elapsed_s_mean": mean([float(line.get("elapsed_s", 0.0)) for line in cpu_lines]),
            "n": len(cpu_lines),
        }
    return {
        "version": VERSION,
        "config": config,
        "rows": len(rows),
        "analyzed_rows": len(analyses),
        "skipped_rows": skipped,
        "bootstrap": {"seed": seed, "replicates": replicates,
                      "method": "percentile", "cluster": "game_id"},
        "strata": strata,
        "branches": branches,
        "cpu": cpu,
        "memory": {"peak_rss_kb": (config or {}).get("peak_rss_kb"),
                   "note": "process peak, not per row"},
        "stable_rule": {"repeats": list(STABLE_REPEATS),
                        "wins": STABLE_WIN_COUNT,
                        "min_advantage_hp": STABLE_MIN_ADVANTAGE,
                        "confidence": "one-sided 95% normal bound using Welch SE"},
    }


def _fmt(value, digits=3):
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_markdown(summary):
    lines = ["# TAL probe summary", ""]
    lines.append(f"bootstrap {summary['bootstrap']['method']} "
                 f"{summary['bootstrap']['replicates']} seed {summary['bootstrap']['seed']}; "
                 f"cluster {summary['bootstrap']['cluster']}")
    lines.append("")
    lines.append("| split | tag | seat | behaviour | opponent | producer | matched | n | "
                 "uninf | exact agree | exact regret [95%] | stable | stable games | disagree |")
    lines.append("|---|---|---|---|---|---|---|---:|---:|---:|---|---:|---:|---:|")
    for stratum in summary["strata"]:
        exact = stratum["arms"].get("exact", {})
        ci = exact.get("regret_ci") or {}
        lines.append(
            f"| {_fmt(stratum['split'])} | {_fmt(stratum['tag'])} | "
            f"{_fmt(stratum['seat'])} | {_fmt(stratum['behavior'])} | "
            f"{_fmt(stratum['opponent_kind'])} | {_fmt(stratum['producer'])} | "
            f"{_fmt(stratum['matched'])} | {stratum['rows']} | "
            f"{_fmt(stratum['uninformative_rate'])} | {_fmt(exact.get('agreement'))} | "
            f"{_fmt(exact.get('regret'))} [{_fmt(ci.get('low'))}, {_fmt(ci.get('high'))}] | "
            f"{stratum['stable_rows']} | {stratum['stable_games']} | "
            f"{stratum['stable_disagreement']} |")
    lines.append("")
    lines.append("## Validation screens (measured, no decision)")
    under = summary["branches"]["underlearning"]
    lines.append("| screen | measured |")
    lines.append("|---|---|")
    lines.append(f"| underlearning stable rows | {under['stable_rows']} |")
    lines.append(f"| underlearning stable games | {under['stable_games']} |")
    lines.append(f"| underlearning seats | {under['stable_seats']} |")
    lines.append(f"| underlearning disagreement | {_fmt(under['disagreement_rate'])} |")
    for family, values in (("fidelity", summary["branches"]["fidelity"]),
                           ("coverage", summary["branches"]["coverage"])):
        for arm, interval in values.items():
            lines.append(f"| {family} {arm} reduction | {_fmt(interval.get('reduction'))} "
                         f"[{_fmt(interval.get('low'))}, {_fmt(interval.get('high'))}] "
                         f"n={interval.get('n')} ge20={interval.get('ge_20pct')} "
                         f"ci>0={interval.get('ci_excludes_zero')} |")
    control = summary["branches"].get("noise_control")
    if control is not None:
        lines.append(f"| noise control exact-seed2 reduction | {_fmt(control.get('reduction'))} "
                     f"[{_fmt(control.get('low'))}, {_fmt(control.get('high'))}] "
                     f"n={control.get('n')} contains0="
                     f"{control.get('low') is not None and control.get('low') <= 0 <= control.get('high')} |")
    for arm, screen in summary["branches"].get("v2_coverage", {}).items():
        lines.append(f"| v2 coverage {arm} | reduction={_fmt(screen.get('reduction'))} "
                     f"ge20={screen.get('ge_20pct')} ci>0={screen.get('ci_excludes_zero')} "
                     f"noise0={screen.get('noise_control_contains_zero')} "
                     f"separated={screen.get('separated_from_noise')} |")
    lines.append("")
    lines.append("## CPU")
    lines.append("| arm | cpu s/row | elapsed s/row | n |")
    lines.append("|---|---:|---:|---:|")
    for arm, value in summary["cpu"].items():
        lines.append(f"| {arm} | {_fmt(value['cpu_s_mean'])} | "
                     f"{_fmt(value['elapsed_s_mean'])} | {value['n']} |")
    return "\n".join(lines) + "\n"


def load_output(directory: Path):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    lines = [json.loads(line) for line in
             (directory / "rows.jsonl").read_text(encoding="utf-8").splitlines()
             if line.strip()]
    return config, lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=BOOTSTRAP_SEED)
    parser.add_argument("--replicates", type=int, default=BOOTSTRAP_REPLICATES)
    args = parser.parse_args(argv)
    config, lines = load_output(args.directory)
    summary = analyze(lines, config, seed=args.seed, replicates=args.replicates)
    out = args.out or (args.directory / "summary.json")
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (out.parent / "summary.md").write_text(render_markdown(summary), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
