#!/usr/bin/env python3
"""16.7 scorer. Descriptive only: it has no rule and no verdict. Interpretation is the reviewer's.

usage: .venv/bin/python eval/research/16.7/score.py OUT [--ref DIR] [--dump rows.jsonl.gz]

OUT is box.sh's output directory. Groups: A input-synced (4 BlackMamba cells pooled), A real time (4 pooled),
B S and B G against Thunder2021 and ERHEA_PI. For every group:
  * match wins (round majority) with a Wilson interval, M with a 95% interval, HP-positive games (distinct from
    wins), losses and draws; real-time late share (frames over 16.67 ms). An S real-time cell whose late share
    is over 1% is INVALID: reported, not scored.
  * the 16.0a metrics from the per-frame Java logs, replayed through fice_replay for control: block rate, hits
    taken while free to guard and their HP, HP lost in reaction, HP lost by the opponent's move class, throws,
    jump-ins taken, round timeouts, the opponent's top 10 moves by HP dealt, damage dealt and taken per game.
Then the resemblance table (BlackMamba beside the s43 attackers' 16.5 simulator detector numbers for S, Thunder2021
and ERHEA_PI on the same metrics) and, for Part B, G's guards by outcome against S on the same offered decisions.
A missing cell or log is listed under `partial`, never filled in.
"""
import argparse
import gzip
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools import guard_metrics as gm  # noqa: E402
from tools import guard_outcomes as go  # noqa: E402

LATE_CAP = 0.01
GAMES = 100
SEAT = 0  # 18.4e: the replay seat of our agent (0 = p1); a seat 2 scorer sets 1
GROUPS = {
    "A input-synced": [f"A-sync-{s}" for s in (167, 168, 169, 170)],
    "A real time": [f"A-rt-{s}" for s in (171, 172, 173, 174)],
    "B S Thunder2021": ["B-S-Thunder2021"], "B G Thunder2021": ["B-G-Thunder2021"],
    "B S ERHEA_PI": ["B-S-ERHEA_PI"], "B G ERHEA_PI": ["B-G-ERHEA_PI"],
}
REALTIME = {"A real time", "B S Thunder2021", "B G Thunder2021", "B S ERHEA_PI", "B G ERHEA_PI"}


def opponent_of(cell):
    return "BlackMamba" if cell.startswith("A-") else cell.split("-", 2)[2]


def read_results(out, cell):
    path = out / "ck" / cell / f"{opponent_of(cell)}.jsonl"
    if not path.is_file():
        return None
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def read_report(out, cell):
    path = out / "reports" / f"{cell}.json"
    return json.loads(path.read_text()) if path.is_file() else None


def read_decisions(out, cell):
    path = out / "dec" / f"{cell}.jsonl.gz"
    if not path.is_file():
        return None
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(x) for x in handle if x.strip()]


def read_logs(out, cell):
    folder = out / "logs" / cell
    return sorted(folder.glob("game-*.json.gz")) if folder.is_dir() else []


def interval(values):
    if len(values) < 2:
        return [None, None]
    se = statistics.stdev(values) / math.sqrt(len(values))
    m = statistics.fmean(values)
    return [m - 1.96 * se, m + 1.96 * se]


def result_block(rows):
    outcomes = Counter(r["match_outcome"] for r in rows)
    m = [r["hp_diff_sum"] for r in rows]
    return {"games": len(rows), "wins": outcomes["win"], "losses": outcomes["loss"], "draws": outcomes["draw"],
            "win_rate": outcomes["win"] / len(rows) if rows else None,
            "win_wilson": go.wilson(outcomes["win"], len(rows)),
            "M": statistics.fmean(m) if m else None, "M_ci": interval(m),
            "hp_positive": sum(1 for x in m if x > 0)}


def late_block(reports):
    over = sum(r["latency"]["over_16_67_ms"] for r in reports)
    n = sum(r["latency"]["n"] for r in reports)
    return {"late_share": over / n if n else None, "frames": n,
            "p99_ms": max((r["latency"]["p99_ms"] for r in reports), default=None)}


def frame_metrics(logs, motions, keep=False):
    """Summed 16.0a counts and the extra tables over a list of Java replay logs (seat 0)."""
    counts = gm.new_counts()
    hp_class, hp_move, kinds = Counter(), Counter(), Counter()
    jump_ins = dealt = taken = timeouts = rounds_n = 0
    parsed = []
    for path in logs:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            log = json.load(handle)
        rounds, kind, _detail = gm.confirm_rounds(log)
        kinds[kind] += 1
        rounds = [r for r in rounds if r]  # a log can start with an empty round
        gm.merge(counts, gm.analyse_rounds(rounds, SEAT, motions, control_available=kind != "unavailable"))
        cls, ins = go.hp_by_class(rounds, SEAT, motions)
        hp_class.update(cls)
        jump_ins += ins
        hp_move.update(go.hp_by_move(rounds, SEAT, motions))
        d, t = go.damage_per_game(rounds, SEAT)
        dealt, taken = dealt + d, taken + t
        for frames in rounds:
            rounds_n += 1
            if frames and frames[-1]["P1"]["hp"] > 0 and frames[-1]["P2"]["hp"] > 0:
                timeouts += 1
        if keep:
            parsed.append(rounds)
    n = len(logs)
    control = kinds["unavailable"] == 0 and n > 0
    derived = gm.derive(counts, control)

    def per_game(x):
        return x / n if n else None
    return {
        "logs": n, "control_confirmed": {k: v for k, v in kinds.items()},
        "block_rate": derived["block_rate"], "blocked": derived["blocked"],
        "hit_free": derived["hit_free"], "hit_free_hp": counts["hp_hit_free"],
        "hit_in_reaction": derived["hit_in_reaction"], "hit_in_reaction_hp": counts["hp_hit_in_reaction"],
        "hit_committed_hp": counts["hp_hit_committed"], "chip_hp": counts["hp_blocked_chip"],
        "hp_by_move_class": dict(hp_class), "throws": counts["throws"], "jump_ins": jump_ins,
        "round_timeouts": timeouts, "rounds": rounds_n,
        "top10_moves_by_hp": hp_move.most_common(10),
        "per_game": {"dealt": per_game(dealt), "taken": per_game(taken),
                     "hit_free_hp": per_game(counts["hp_hit_free"]),
                     "hit_in_reaction_hp": per_game(counts["hp_hit_in_reaction"]),
                     "throws": per_game(counts["throws"]), "jump_ins": per_game(jump_ins)},
    }, parsed


def reference_attackers(ref):
    """The 16.5 simulator detector numbers for S: the s43 attackers, pooled over the S cells that have one."""
    counts, episodes = gm.new_counts(), 0
    for path in sorted(Path(ref).glob("ck/S-*/detector.json")):
        d = json.loads(path.read_text())
        gm.merge(counts, d["counts"])
        episodes += d["episodes"]
    if not episodes:
        return None
    derived = gm.derive(counts, True)
    return {"games": episodes, "block_rate": derived["block_rate"],
            "hit_free_hp_per_game": counts["hp_hit_free"] / episodes,
            "hit_in_reaction_hp_per_game": counts["hp_hit_in_reaction"] / episodes,
            "throws_per_game": counts["throws"] / episodes}


def guard_rows(decisions, parsed, seat=0):
    """Join a cell's decision rows with its Java logs. Returns (rows with frame data, key_check)."""
    by_game = {}
    for row in decisions:
        by_game.setdefault(row["game"], []).append(row)
    frames_of, joined = {}, []
    for game, rows in sorted(by_game.items()):
        if game >= len(parsed):
            continue
        rank = {r: k for k, r in enumerate(sorted({x["round"] for x in rows}))}
        for row in rows:
            if rank[row["round"]] < len(parsed[game]):
                frames_of[(row["game"], row["round"])] = parsed[game][rank[row["round"]]]
                joined.append(row)
    return joined, frames_of


def outcome_table(items, motions):
    """items: (row, frames, events, starts). Shares by outcome and mean HP."""
    out = Counter()
    hp_taken = Counter()
    hp_dealt = Counter()
    nexts = Counter()
    dist = []
    for row, frames, events, starts in items:
        res = go.decision_outcome(frames, go.frame_index(row), events, starts, 0)
        out[res["outcome"]] += 1
        hp_taken[res["outcome"]] += res["hp_taken"]
        hp_dealt[res["outcome"]] += res["hp_dealt"]
        nexts[res["opp_next_attack"]] += 1
        dist.append(res["distance"])
    n = sum(out.values())
    return {"n": n,
            "outcomes": {k: {"n": out[k], "share": out[k] / n if n else None,
                             "hp_taken_mean": hp_taken[k] / out[k] if out[k] else None,
                             "hp_dealt_mean": hp_dealt[k] / out[k] if out[k] else None}
                         for k in go.OUTCOMES},
            "hp_taken_mean": sum(hp_taken.values()) / n if n else None,
            "hp_dealt_mean": sum(hp_dealt.values()) / n if n else None,
            "distance_mean": statistics.fmean(dist) if dist else None,
            "opponent_next_attack": nexts.most_common(10)}


def part_b(out, bot, motions, partial, dump):
    cells, dropped = {}, Counter()
    for arm in ("S", "G"):
        name = f"B-{arm}-{bot}"
        decisions, logs = read_decisions(out, name), read_logs(out, name)
        results = read_results(out, name)
        if decisions is None or not logs:
            partial.append(f"{name}: no decision log or no per-frame logs")
            continue
        if results is not None and len(logs) != len(results):
            partial.append(f"{name}: {len(logs)} Java logs for {len(results)} games; decisions not joined")
            continue
        _, parsed = frame_metrics(logs, motions, keep=True)
        joined, frames_of = guard_rows(decisions, parsed)
        items = []
        dropped[arm] = 0
        for row in joined:
            frames = frames_of[(row["game"], row["round"])]
            if go.frame_index(row) >= len(frames):
                dropped[arm] += 1
                continue
            events, _ledger = go.round_events(frames, 0, motions)
            starts = go.opponent_attack_starts(frames, 0, motions)
            items.append((row, frames, events, starts, go.offered_by_rule(row, frames, 0)))
        cells[arm] = {"decisions": len(joined), "key_check": go.key_check(joined, frames_of),
                      "items": items}
    if set(cells) != {"S", "G"}:
        return None
    g_chosen = [i[:4] for i in cells["G"]["items"] if i[0]["chosen"]]
    g_offered = [i[:4] for i in cells["G"]["items"] if i[4]]
    s_offered = [i[:4] for i in cells["S"]["items"] if i[4]]
    agree = [i[4] == bool(i[0]["offered"]) for i in cells["G"]["items"]]
    if dump is not None:
        for arm in ("S", "G"):
            for row, frames, events, starts, offered in cells[arm]["items"]:
                if (arm == "G" and row["chosen"]) or offered:
                    res = go.decision_outcome(frames, go.frame_index(row), events, starts, 0)
                    dump.write(json.dumps({"cell": f"B-{arm}-{bot}", "arm": arm, "offered_by_rule": offered,
                                           **row, **res}) + "\n")
    return {
        "G_guards_chosen": outcome_table(g_chosen, motions),
        "G_offered_decisions": outcome_table(g_offered, motions),
        "S_on_offered_decisions": outcome_table(s_offered, motions),
        "decisions": {arm: cells[arm]["decisions"] for arm in cells},
        "decisions_past_round_end": dict(dropped),
        "offered_rule_agrees_with_search": sum(agree) / len(agree) if agree else None,
        "key_check_G": cells["G"]["key_check"],
    }


def score(out, ref, dump_path=None):
    out = Path(out)
    motions = gm.load_motions()
    partial, groups, parsed_logs = [], {}, {}
    for name, cells in GROUPS.items():
        rows, reports, logs, invalid = [], [], [], []
        for cell in cells:
            res, rep = read_results(out, cell), read_report(out, cell)
            cell_logs = read_logs(out, cell)
            if res is None or rep is None:
                partial.append(f"{cell}: no results or no report")
                continue
            if len(res) != GAMES:
                partial.append(f"{cell}: {len(res)} of {GAMES} games")
            if len(cell_logs) != len(res):
                partial.append(f"{cell}: {len(cell_logs)} Java logs for {len(res)} games")
            late = late_block([rep])["late_share"]
            if name in REALTIME and "-S-" in cell or cell.startswith("A-rt"):
                if late is None or late > LATE_CAP:
                    invalid.append({"cell": cell, "late_share": late})
                    continue
            rows += res
            reports.append(rep)
            logs += cell_logs
        if not rows:
            if cells:
                groups[name] = {"cells": cells, "invalid": invalid}
            continue
        block = {"cells": cells, "invalid_cells": invalid, **result_block(rows)}
        if name in REALTIME:
            block.update(late_block(reports))
        if logs:
            block["frame_metrics"], _ = frame_metrics(logs, motions)
        groups[name] = block
    result = {"task": "16.7", "groups": groups}
    # resemblance: the same metrics side by side
    table = {}
    attackers = reference_attackers(ref) if ref else None
    if attackers:
        table["s43 attackers (16.5 sim, S)"] = attackers
    for name in ("A input-synced", "A real time", "B S Thunder2021", "B S ERHEA_PI"):
        fm = groups.get(name, {}).get("frame_metrics")
        if fm:
            table[name] = {"games": groups[name]["games"], "block_rate": fm["block_rate"],
                           "hit_free_hp_per_game": fm["per_game"]["hit_free_hp"],
                           "hit_in_reaction_hp_per_game": fm["per_game"]["hit_in_reaction_hp"],
                           "throws_per_game": fm["per_game"]["throws"], "M": groups[name]["M"]}
    result["resemblance"] = table
    dump = gzip.open(dump_path, "wt", encoding="utf-8") if dump_path else None
    result["part_b_guard_outcomes"] = {}
    for bot in ("Thunder2021", "ERHEA_PI"):
        got = part_b(out, bot, motions, partial, dump)
        if got:
            result["part_b_guard_outcomes"][bot] = got
    if dump:
        dump.close()
    for bot in ("Thunder2021", "ERHEA_PI"):
        s, g = groups.get(f"B S {bot}", {}), groups.get(f"B G {bot}", {})
        sf, gf = s.get("frame_metrics"), g.get("frame_metrics")
        if sf and gf:
            result.setdefault("part_b_damage_dealt_per_game", {})[bot] = {
                "S": sf["per_game"]["dealt"], "G": gf["per_game"]["dealt"],
                "G_minus_S": gf["per_game"]["dealt"] - sf["per_game"]["dealt"]}
    result["partial"] = partial
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out")
    parser.add_argument("--ref", default=str(ROOT / "eval/research/16.5/sim"),
                        help="16.5 simulator directory (its S detector.json files are the attackers' numbers)")
    parser.add_argument("--dump", default=None, help="write G's guards and S's offered decisions, one row each")
    args = parser.parse_args(argv)
    result = score(args.out, args.ref, args.dump)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
