#!/usr/bin/env python3
"""16.2 scorer. It applies exactly the frozen rule in ARCHITECTURE_IMPLEMENTATION.md ("16.2 RULE: FROZEN
2026-11-15") to run.sh's cells, and adds nothing. A run with a missing cell, a cell with the wrong game count,
or a missing detector summary is reported PARTIAL and gets no verdict.

  score.py stage1 DIR
      DIR is run.sh's STAGE=1 output. Per arm and mode, M = the mean of the 16 cell means (8 s43 finals x 2
      seats, equal weight). Per pair, delta = H - C. Per line: mean delta over the 5 pairs with a paired-t 95%
      interval (4 df, t = 2.776).
        LEAD needs all of: delta_searched >= +100 with lower bound > 0; delta_plain >= -50 (point estimate);
        mechanism: H's block rate (blocked / (blocked + hit_free), the 16.0a detector over the searched cells'
        first traced games, summed) exceeds C's in at least 4 of 5 pairs.
      The candidate of a LEAD line is its H arm with the highest searched pooled M among H arms whose plain
      pooled M is within -50 of their own C; a tie goes to the lower seed.
      Reported, not gating: hold-action share, block rate, in-reaction HP per traced game, delta per pair, and
      the warm-versus-scratch gap.
  score.py stage2 CAND STAGE1_DIR SHIP_DIR BRIDGE_DIR ATK_DIR
      The four items. 1: candidate - ship, searched pooled s43 M, >= +50 with the lower bound > 0 (Welch over
      the 16 cells' game-level M, normal 95%). 2: candidate - ship on Thunder2021 and on ERHEA_PI (jar, p1)
      >= -50 each. 3: the mean margin of the three exploitability attackers <= BASELINE + 50 (point estimate).
      4: head to head candidate M >= -50 (mean of the two seat means). All four pass -> CANDIDATE CONFIRMED.

usage: .venv/bin/python eval/research/16.2/score.py stage1 DIR | stage2 CAND S1 SHIP BRIDGE ATK
"""
import json
import math
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.bridge_scoring import score_rounds  # noqa: E402

FAM = "s43a s43b s43c s43d s43e s43f s43g s43h".split()
GAMES = 100
BOT_GAMES = 100
H2H_GAMES = 200
ATK_GAMES = 200
PAIRS = 5
T_4DF = 2.776
T_2DF = 4.303
LEAD_GAIN = 100.0
PLAIN_FLOOR = -50.0
MECH_PAIRS = 4
BEAT_SHIP = 50.0
BOT_FLOOR = -50.0
H2H_FLOOR = -50.0
S41C_BASELINE = 194.0     # the 16.3 s47 v7 attackers' mean margin against s41c
EXPLOIT_MARGIN = 50.0
MAX_HP = 400
ROUND_FRAMES = 3600
BOTS = ("Thunder2021", "ERHEA_PI")


def seed_of(arm):
    return int(arm.rsplit("-s", 1)[1])


def line_of(arm):
    return "scratch" if "scratch" in arm else "warm"


def kind_of(arm):
    return "ctl" if "-ctl-" in arm else "hold"


def arms_from_sweep():
    sweep = json.loads((ROOT / "sweeps/s46.json").read_text())
    return [a["id"] for a in sweep["arms"]]


def games(cell):
    path = Path(cell) / "checkpoint.jsonl"
    if not path.is_file():
        return None
    return [json.loads(line)["hp_diff_sum"] for line in path.read_text().splitlines() if line.strip()]


def cell_stats(values):
    return statistics.fmean(values), (statistics.variance(values) if len(values) > 1 else 0.0), len(values)


def pooled(ck, arm, mode, partial):
    """(M, per-cell means, game-level values) over the 16 s43 cells, or None when a cell is missing or short."""
    means, flat = [], []
    for fam in FAM:
        for seat in ("p1", "p2"):
            name = f"{arm}-{mode}-{fam}-{seat}"
            values = games(ck / name)
            if values is None:
                partial.append(f"{name}: no games")
                return None
            if len(values) != GAMES:
                partial.append(f"{name}: {len(values)} of {GAMES} games")
            means.append(statistics.fmean(values))
            flat.extend(values)
    return statistics.fmean(means), means, flat


def detector(ck, arm, partial):
    """Counts summed over the arm's 16 searched cells, plus traced decisions and holds."""
    total, decisions, holds, episodes = {}, 0, 0, 0
    for fam in FAM:
        for seat in ("p1", "p2"):
            path = ck / f"{arm}-search-{fam}-{seat}" / "detector.json"
            if not path.is_file():
                partial.append(f"{arm}-search-{fam}-{seat}: no detector.json")
                return None
            data = json.loads(path.read_text())
            decisions += data["decisions"]
            holds += data["hold_decisions"]
            episodes += data["episodes"]
            for key, value in data["counts"].items():
                if isinstance(value, (int, float)):
                    total[key] = total.get(key, 0) + value
    blocked, hit_free = total.get("blocked", 0), total.get("hit_free", 0)
    return {
        "block_rate": blocked / (blocked + hit_free) if blocked + hit_free else None,
        "blocked": blocked, "hit_free": hit_free, "traced_games": episodes,
        "in_reaction_hp_per_game": total.get("hp_hit_in_reaction", 0) / episodes if episodes else None,
        "hold_share": holds / decisions if decisions else None,
    }


def paired(deltas):
    mean = statistics.fmean(deltas)
    half = T_4DF * statistics.stdev(deltas) / math.sqrt(len(deltas)) if len(deltas) > 1 else float("nan")
    return [mean, mean - half, mean + half]


def stage1(base):
    ck = Path(base) / "ck"
    partial = []
    arms = {}
    for arm in arms_from_sweep():
        entry = {"line": line_of(arm), "kind": kind_of(arm), "seed": seed_of(arm)}
        for mode in ("plain", "search"):
            result = pooled(ck, arm, mode, partial)
            entry[mode] = None if result is None else result[0]
        entry["detector"] = detector(ck, arm, partial)
        arms[arm] = entry
    out = {"arms": {a: {k: v for k, v in e.items()} for a, e in arms.items()}, "lines": {}, "partial": partial}
    candidates = []
    for line in ("warm", "scratch"):
        pairs = []
        for h in sorted((a for a, e in arms.items() if e["line"] == line and e["kind"] == "hold"),
                        key=seed_of):
            c = next(a for a, e in arms.items() if e["line"] == line and e["kind"] == "ctl"
                     and e["seed"] == arms[h]["seed"])
            pairs.append((h, c))
        block = {"pairs": []}
        complete = all(arms[x][m] is not None for pair in pairs for x in pair for m in ("plain", "search"))
        mech = 0
        for h, c in pairs:
            row = {"hold": h, "control": c}
            if complete:
                row["delta_searched"] = arms[h]["search"] - arms[c]["search"]
                row["delta_plain"] = arms[h]["plain"] - arms[c]["plain"]
            dh, dc = arms[h]["detector"], arms[c]["detector"]
            if dh and dc and dh["block_rate"] is not None and dc["block_rate"] is not None:
                row["block_rate"] = {"hold": dh["block_rate"], "control": dc["block_rate"]}
                row["block_rate_higher"] = dh["block_rate"] > dc["block_rate"]
                mech += row["block_rate_higher"]
            block["pairs"].append(row)
        block["mechanism_pairs_higher"] = mech
        if complete and len(pairs) == PAIRS:
            block["delta_searched"] = paired([r["delta_searched"] for r in block["pairs"]])
            block["delta_plain"] = statistics.fmean(r["delta_plain"] for r in block["pairs"])
            ds, dp = block["delta_searched"], block["delta_plain"]
            gate = {"delta_searched >= +100 and lower > 0": ds[0] >= LEAD_GAIN and ds[1] > 0,
                    "delta_plain >= -50": dp >= PLAIN_FLOOR,
                    "block rate higher in >= 4 of 5 pairs": mech >= MECH_PAIRS}
            block["gate"] = gate
            block["lead"] = all(gate.values())
            block["pooled"] = {k: {"hold": statistics.fmean(arms[h][m] for h, _ in pairs),
                                   "control": statistics.fmean(arms[c][m] for _, c in pairs)}
                               for k, m in (("searched", "search"), ("plain", "plain"))}
            if block["lead"]:
                eligible = [h for h, c in pairs if arms[h]["plain"] - arms[c]["plain"] >= PLAIN_FLOOR]
                if eligible:
                    best = max(eligible, key=lambda a: (arms[a]["search"], -seed_of(a)))
                    block["candidate"] = best
                    candidates.append(best)
        out["lines"][line] = block
    if out["lines"]["warm"].get("pooled") and out["lines"]["scratch"].get("pooled"):
        out["warm_minus_scratch_searched_hold"] = (out["lines"]["warm"]["pooled"]["searched"]["hold"]
                                                   - out["lines"]["scratch"]["pooled"]["searched"]["hold"])
    if partial:
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
    else:
        leads = [line for line in ("warm", "scratch") if out["lines"][line]["lead"]]
        out["verdict"] = ("LEAD: " + ", ".join(leads) + "; candidates " + ", ".join(candidates)) if leads else "NO LEAD"
        if leads and not candidates:
            out["verdict"] += " (a LEAD line with no eligible candidate)"
    return out


def welch(a, b):
    ma, va, na = cell_stats(a)
    mb, vb, nb = cell_stats(b)
    diff = ma - mb
    se = math.sqrt(va / na + vb / nb)
    return [diff, diff - 1.96 * se, diff + 1.96 * se]


def jar_margins(path, self_index):
    if not path.is_file():
        return None
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    return rows, [score_rounds(r["round_results"], expected_rounds=3, self_index=self_index)["hp_diff_sum"]
                  for r in rows]


def jar_extras(rows, self_index):
    """Rounds that hit the time limit and damage dealt per game, from the round records."""
    limit = dealt = 0
    for row in rows:
        for rnd in row["round_results"]:
            limit += rnd["elapsed_frames"] >= ROUND_FRAMES
            dealt += max(MAX_HP - rnd["remaining_hps"][1 - self_index], 0)
    return {"time_limit_rounds_per_game": limit / len(rows), "damage_dealt_per_game": dealt / len(rows)}


def stage2(cand, s1, ship, bridge, atk):
    partial = []
    s1 = Path(s1)
    ctl = next(a for a in arms_from_sweep() if kind_of(a) == "ctl" and line_of(a) == line_of(cand)
               and seed_of(a) == seed_of(cand))
    out = {"candidate": cand, "control": ctl, "items": {}}
    # 1. beats the ship on the attackers, searched
    c = pooled(s1 / "ck", cand, "search", partial)
    s = pooled(Path(ship) / "ck", "ship", "search", partial)
    if c and s:
        item = {"candidate_M": c[0], "ship_M": s[0], "diff": welch(c[2], s[2])}
        item["pass"] = item["diff"][0] >= BEAT_SHIP and item["diff"][1] > 0
        out["items"]["1 beats the ship"] = item
    for extra, who in (("control", ctl), ("candidate", cand)):
        pl = pooled(s1 / "ck", who, "plain", partial)
        out.setdefault("reported", {})[f"{extra}_plain_M"] = None if pl is None else pl[0]
    pl = pooled(Path(ship) / "ck", "ship", "plain", partial)
    out.setdefault("reported", {})["ship_plain_M"] = None if pl is None else pl[0]
    # 2. bots
    bots, ok = {}, True
    for bot in BOTS:
        row = {}
        for who in ("cand", "ctl", "ship"):
            got = jar_margins(Path(bridge) / "ck" / f"{who}-{bot}-p1" / f"{bot}.jsonl", 0)
            if got is None:
                partial.append(f"{who}-{bot}-p1: no results")
                continue
            rows, values = got
            if len(values) != BOT_GAMES:
                partial.append(f"{who}-{bot}-p1: {len(values)} of {BOT_GAMES} games")
            row[who] = {"M": statistics.fmean(values), "n": len(values), **jar_extras(rows, 0)}
        if "cand" in row and "ship" in row:
            row["cand_minus_ship"] = row["cand"]["M"] - row["ship"]["M"]
            ok = ok and row["cand_minus_ship"] >= BOT_FLOOR
        else:
            ok = False
        bots[bot] = row
    out["items"]["2 bot retention"] = {"bots": bots, "pass": ok}
    # 3. exploitability
    margins = {}
    for letter in "abcdef":
        per_seat = []
        for seat in ("p1", "p2"):
            values = games(Path(atk) / "ck" / f"s48{letter}-{seat}")
            if values is None:
                break
            if len(values) != ATK_GAMES:
                partial.append(f"s48{letter}-{seat}: {len(values)} of {ATK_GAMES} games")
            per_seat.append(values)
        if len(per_seat) == 2:
            margins[f"s48{letter}"] = statistics.fmean(per_seat[0] + per_seat[1])
    if len(margins) != 3:
        partial.append(f"exploitability: {len(margins)} of 3 attackers scored")
    else:
        values = list(margins.values())
        mean = statistics.fmean(values)
        half = T_2DF * statistics.stdev(values) / math.sqrt(3)
        out["items"]["3 exploitability"] = {"attackers": margins, "mean": mean, "interval": [mean - half, mean + half],
                                            "threshold": S41C_BASELINE + EXPLOIT_MARGIN,
                                            "pass": mean <= S41C_BASELINE + EXPLOIT_MARGIN}
    # 4. head to head
    h1 = jar_margins(Path(bridge) / "ck" / "H2H-p1" / "checkpoint.jsonl", 0)
    h2 = jar_margins(Path(bridge) / "ck" / "H2H-p2" / "checkpoint.jsonl", 1)
    if h1 is None or h2 is None:
        partial.append("head to head: a cell is missing")
    else:
        for name, got in (("H2H-p1", h1), ("H2H-p2", h2)):
            if len(got[1]) != H2H_GAMES:
                partial.append(f"{name}: {len(got[1])} of {H2H_GAMES} games")
        m = (statistics.fmean(h1[1]) + statistics.fmean(h2[1])) / 2
        out["items"]["4 head to head"] = {"candidate_M": m, "pass": m >= H2H_FLOOR,
                                          "seat_means": [statistics.fmean(h1[1]), statistics.fmean(h2[1])]}
    out["partial"] = partial
    if partial or len(out["items"]) != 4:
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
    elif all(v["pass"] for v in out["items"].values()):
        out["verdict"] = "CANDIDATE CONFIRMED (eligible for the 16.4 BlackMamba audit on Henry's go)"
    else:
        failed = [k for k, v in out["items"].items() if not v["pass"]]
        out["verdict"] = "NOT CONFIRMED: " + "; ".join(failed)
    return out


def main(argv):
    if len(argv) >= 3 and argv[1] == "stage1":
        result = stage1(argv[2])
    elif len(argv) == 7 and argv[1] == "stage2":
        result = stage2(*argv[2:])
    else:
        print(__doc__)
        return 2
    print(json.dumps(result, indent=2))
    print(result["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
