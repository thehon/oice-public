#!/usr/bin/env python3
"""17.2a. Can the ship's STAND_D_DB_BB stuff rate tell opponents apart early enough for a play-time switch?

Offline, from existing per-frame logs only (no new games, no 16.7 BlackMamba log). For each game the ship's seat gives the
resolved STAND_D_DB_BB starts of the FIRST round, in order, by the rule obs v8's FiceRead applies (engine/fice_obs.c,
`fice_read_update_raw`; the accepted Python restatement is `tools/read_block_logs.hand_count`, reused here, which 16.10a's test
checks against the C tracker). A start is INTERRUPTED when the ship's action leaves the class into hit stun (STAND_RECOV,
CROUCH_RECOV, AIR_RECOV, THROW_SUFFER); otherwise blocked, landed or whiffed.

The tracker is fed the delayed stream (delay 14 frames), so the information in a start that is decided at frame f is visible to
the agent at frame f + 14. A detector fires at the first resolved start where, counting every start resolved so far,
    resolved >= m  and  interrupted >= a  and  interrupted / resolved >= q.
Only the first round with frames is used (a Java log can open with an empty round 0): that is the detector rule ("within the first round"), and the 15.3a.6 games are one round.
"Game length" is the actual length of the first round (a KO ends it early); `*_nominal` columns use the 3600-frame round.

Sources (the 16.7 BlackMamba logs are excluded; nothing else is):
  15.3a   eval/research/15.3a/run/captures/sim-<opp>-seat<s>-seed<n>/{capture.json,sim_trace.json.gz}: the ship searched, one
          round, in the simulator, against exp1, exp2, s42a, s42b, s42c, s43a/c/e/g and itself. The capture's seat is the ship's.
  16.10c  eval/research/16.10/stage2c/rt/logs/R-S-Thunder2021/game-*.json.gz: the ship (arm S) in real time, seat 0, 3 rounds.
  16.9    eval/research/16.9/exp1logs/logs/X1-S/game-*.json.gz: the ship (arm S) against EXP1, Java, seat 0, 3 rounds.
  ERHEA_PI: the 16.10c ERHEA_PI cells kept no frame logs and the 16.9 real-time log folder is empty, so there is no ERHEA_PI row.

    detect.py [--out DIR]      writes DIR/table.json and DIR/table.md (default: next to this file)
"""
import argparse
import glob
import gzip
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from tools.read_block_logs import hand_count  # noqa: E402

DELAY = 14
NOMINAL_ROUND = 3600
EARLY = 0.40
CLS = 0  # STAND_D_DB_BB
A_GRID = (1, 2, 3, 4, 5)
Q_GRID = (0.3, 0.4, 0.5, 0.6)
M_GRID = (2, 3, 4, 5, 6, 8)
DETECTORS = [(a, q, m) for a in A_GRID for q in Q_GRID for m in M_GRID if m >= a]
# The draft reading (ARCHITECTURE_IMPLEMENTATION.md 17.2a): a detector earns 17.2b if it fires in at least 80% of EXP1 games before
# 40% of the game and in at most 5% of Thunder2021, s42b and s42c games at all.
NEED_EXP1_EARLY, MAX_FALSE = 0.80, 0.05
FALSE_GROUPS = ("Thunder2021 (16.10c real time)", "s42b (15.3a sim)", "s42c (15.3a sim)")
EXP1_GROUPS = ("EXP1 (15.3a sim)", "EXP1 (16.9 Java)")


def starts_of_game(first_round, seat):
    """The first round's resolved class-0 starts as (visible_frame, interrupted), in order, and the round's length."""
    rows = hand_count([first_round], seat)
    out = [(i + DELAY, outcome == "interrupted") for _, i, cls, outcome, _ in rows if cls == CLS]
    return out, len(first_round)


def fire_frame(starts, a, q, m):
    """The frame a detector fires, or None."""
    resolved = interrupted = 0
    for frame, hit in starts:
        resolved += 1
        interrupted += 1 if hit else 0
        if resolved >= m and interrupted >= a and interrupted / resolved >= q:
            return frame
    return None


def _group_15_3a(name):
    opp = name.split("-seat")[0][len("sim-"):]
    if opp in ("exp1",):
        return "EXP1 (15.3a sim)"
    if opp in ("exp2",):
        return "EXP2 (15.3a sim)"
    if opp.startswith("s43"):
        return "s43 attackers (15.3a sim)"
    if opp == "self":
        return "ship itself (15.3a sim)"
    return f"{opp} (15.3a sim)"


def load_matches(root=ROOT):
    """[(group, game id, [(starts, round length) per round with frames])] and the missing-source notes (17.2a2 reads this;
    17.2a's first-round table is its first round)."""
    games, missing = [], []
    cap = Path(root) / "eval/research/15.3a/run/captures"
    folders = sorted(p for p in cap.glob("sim-*") if (p / "capture.json").is_file()) if cap.is_dir() else []
    if not folders:
        missing.append(f"{cap}: no captures")
    for p in folders:
        meta = json.loads((p / "capture.json").read_text())
        trace = json.loads(gzip.open(p / "sim_trace.json.gz").read())
        rounds = [r for r in trace["rounds"] if r]
        games.append((_group_15_3a(p.name), p.name, [starts_of_game(r, meta["seat"]) for r in rounds]))
    for group, pattern in (("Thunder2021 (16.10c real time)", "eval/research/16.10/stage2c/rt/logs/R-S-Thunder2021/game-*.json.gz"),
                           ("EXP1 (16.9 Java)", "eval/research/16.9/exp1logs/logs/X1-S/game-*.json.gz")):
        files = sorted(glob.glob(str(Path(root) / pattern)))
        if not files:
            missing.append(f"{group}: no logs at {pattern}")
        for f in files:
            trace = json.loads(gzip.open(f).read())
            rounds = [r for r in trace["rounds"] if r]  # a Java log can open with an empty round 0
            if not rounds:
                missing.append(f"{group}: {Path(f).name} has no frames")
                continue
            games.append((group, Path(f).name, [starts_of_game(r, 0) for r in rounds]))
    return games, missing


def load_games(root=ROOT):
    """[(group, game id, starts, round length)] for the first round with frames."""
    matches, missing = load_matches(root)
    return [(g, n, rs[0][0], rs[0][1]) for g, n, rs in matches], missing


def percentile(values, p):
    values = sorted(values)
    if not values:
        return None
    return values[min(len(values) - 1, int(p * len(values)))] if p < 1 else values[-1]


def describe(games):
    """Per group: games, class-0 starts per game, interrupted share of starts, frame of the first interrupt."""
    out = {}
    for group in sorted({g[0] for g in games}):
        rows = [g for g in games if g[0] == group]
        starts = [len(g[2]) for g in rows]
        hits = [sum(1 for _, h in g[2] if h) for g in rows]
        first = [next(f for f, h in g[2] if h) for g in rows if any(h for _, h in g[2])]
        out[group] = {"games": len(rows), "round_frames_median": statistics.median(g[3] for g in rows),
                      "starts_per_game": statistics.fmean(starts), "interrupted_per_game": statistics.fmean(hits),
                      "interrupted_share": (sum(hits) / sum(starts)) if sum(starts) else None,
                      "games_with_an_interrupt": len(first) / len(rows),
                      "first_interrupt_median": statistics.median(first) if first else None}
    return out


def table(games):
    """One row per (group, detector)."""
    rows = []
    groups = sorted({g[0] for g in games})
    for det in DETECTORS:
        a, q, m = det
        per = {}
        for group in groups:
            rs = [g for g in games if g[0] == group]
            fires = [(fire_frame(g[2], a, q, m), g[3]) for g in rs]
            hit = [(f, L) for f, L in fires if f is not None]
            per[group] = {
                "games": len(rs), "fired": len(hit) / len(rs),
                "fire_frame_median": statistics.median(f for f, _ in hit) if hit else None,
                "fire_frame_p90": percentile([f for f, _ in hit], 0.9),
                "remaining_share_median": statistics.median(1 - f / L for f, L in hit) if hit else None,
                "fired_before_40pct": sum(1 for f, L in hit if f <= EARLY * L) / len(rs),
                "fired_before_40pct_nominal": sum(1 for f, _ in hit if f <= EARLY * NOMINAL_ROUND) / len(rs)}
        ok_exp1 = all(per[g]["fired_before_40pct"] >= NEED_EXP1_EARLY for g in EXP1_GROUPS if g in per)
        have_exp1 = any(g in per for g in EXP1_GROUPS)
        ok_false = all(per[g]["fired"] <= MAX_FALSE for g in FALSE_GROUPS if g in per)
        have_false = [g for g in FALSE_GROUPS if g in per]
        rows.append({"a": a, "q": q, "m": m, "per_group": per,
                     "meets_draft_reading": bool(have_exp1 and ok_exp1 and ok_false),
                     "false_groups_present": have_false})
    return rows


def render(games, missing, desc, rows):
    groups = sorted({g[0] for g in games})
    lines = ["# 17.2a tables (generated by detect.py)", "",
             f"Delay {DELAY} frames. First round only. Games: " + ", ".join(f"{g} {desc[g]['games']}" for g in groups), ""]
    if missing:
        lines += ["Missing sources: " + "; ".join(missing), ""]
    lines += ["## What STAND_D_DB_BB looks like per opponent", "",
              "| group | games | round frames (median) | starts / game | interrupted / game | interrupted share | games with an interrupt | first interrupt (median frame) |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for g in groups:
        d = desc[g]
        share = "-" if d["interrupted_share"] is None else f"{d['interrupted_share']:.2f}"
        first = "-" if d["first_interrupt_median"] is None else f"{d['first_interrupt_median']:.0f}"
        lines.append(f"| {g} | {d['games']} | {d['round_frames_median']:.0f} | {d['starts_per_game']:.1f} | "
                     f"{d['interrupted_per_game']:.1f} | {share} | {d['games_with_an_interrupt']:.2f} | {first} |")
    lines += ["", "## False-switch table: share of games in which each detector fires at all", "",
              "| a | q | m | " + " | ".join(g for g in groups) + " | draft reading |",
              "| ---: | ---: | ---: | " + " | ".join("---:" for _ in groups) + " | --- |"]
    for r in rows:
        lines.append(f"| {r['a']} | {r['q']} | {r['m']} | " + " | ".join(f"{r['per_group'][g]['fired']:.2f}" for g in groups)
                     + f" | {'MEETS' if r['meets_draft_reading'] else ''} |")
    lines += ["", "## Timing of the firing detectors (EXP1 groups and the three false-switch opponents)", "",
              "Each cell: share of games that fire before 40% of the round / median fire frame / p90 fire frame / median share of the round remaining.", "",
              "| a | q | m | " + " | ".join(g for g in groups if g in EXP1_GROUPS + FALSE_GROUPS) + " |",
              "| ---: | ---: | ---: | " + " | ".join("---" for g in groups if g in EXP1_GROUPS + FALSE_GROUPS) + " |"]
    for r in rows:
        cells = []
        for g in groups:
            if g not in EXP1_GROUPS + FALSE_GROUPS:
                continue
            p = r["per_group"][g]
            if p["fire_frame_median"] is None:
                cells.append(f"{p['fired_before_40pct']:.2f} / never")
            else:
                cells.append(f"{p['fired_before_40pct']:.2f} / {p['fire_frame_median']:.0f} / {p['fire_frame_p90']:.0f} / "
                             f"{p['remaining_share_median']:.2f}")
        lines.append(f"| {r['a']} | {r['q']} | {r['m']} | " + " | ".join(cells) + " |")
    meets = [r for r in rows if r["meets_draft_reading"]]
    lines += ["", f"Detectors meeting the draft reading (EXP1 early share >= {NEED_EXP1_EARLY:.0%} in every EXP1 group, false switches <= "
              f"{MAX_FALSE:.0%} in Thunder2021, s42b and s42c): {len(meets)} of {len(rows)}."]
    return "\n".join(lines) + "\n"


# ---- 17.2a2. The whole-match detector: state carried across rounds, reset at match start only. -------------------------------
EXP1_B_NEED = 0.75      # draft reading (17.2a2): fires by the end of round 1 in at least 75% of each EXP1 source's matches
POOLED_FALSE = ("s42b (15.3a sim)", "s42c (15.3a sim)")


def flatten(rounds):
    """A match's resolved starts on one clock: (frame since match start the detector can see it, interrupted), in order, and
    the cumulative end of each round. A start decided near a round's end is visible DELAY frames later, which can be
    after that round's last frame; it then counts for the next round's bookkeeping, like the live tracker."""
    starts, offset, ends = [], 0, []
    for round_starts, length in rounds:
        starts += [(offset + f, h) for f, h in round_starts]
        offset += length
        ends.append(offset)
    starts.sort(key=lambda x: x[0])
    return starts, ends


def match_row(rounds, det):
    a, q, m = det
    starts, ends = flatten(rounds)
    f = fire_frame(starts, a, q, m)
    l1 = ends[0]
    out = {"any": f is not None, "early40_r1": f is not None and f <= EARLY * l1, "by_r1": f is not None and f <= l1,
           "by_r2": f is not None and f <= ends[min(1, len(ends) - 1)], "fire_frame": f}
    return out


def table_whole(matches):
    groups = sorted({g[0] for g in matches})
    pooled = [g for g in matches if g[0] in POOLED_FALSE]
    rows = []
    for det in DETECTORS:
        a, q, m = det
        per = {}
        for group in groups + (["s42b+s42c pooled (15.3a sim)"] if pooled else []):
            rs = pooled if group.startswith("s42b+s42c") else [g for g in matches if g[0] == group]
            res = [match_row(g[2], det) for g in rs]
            n = len(res)
            per[group] = {"matches": n, "rounds_per_match": statistics.fmean(len(g[2]) for g in rs),
                          "single_round_only": all(len(g[2]) == 1 for g in rs),
                          "early40_r1": sum(r["early40_r1"] for r in res) / n, "by_r1": sum(r["by_r1"] for r in res) / n,
                          "by_r2": sum(r["by_r2"] for r in res) / n, "any": sum(r["any"] for r in res) / n,
                          "fire_frame_median": statistics.median(r["fire_frame"] for r in res if r["fire_frame"] is not None)
                          if any(r["any"] for r in res) else None}
        ok_exp1 = all(per[g]["by_r1"] >= EXP1_B_NEED for g in EXP1_GROUPS if g in per)
        have = all(g in per for g in EXP1_GROUPS) and FALSE_GROUPS[0] in per and "s42b+s42c pooled (15.3a sim)" in per
        ok_false = have and per[FALSE_GROUPS[0]]["any"] <= MAX_FALSE and per["s42b+s42c pooled (15.3a sim)"]["any"] <= MAX_FALSE
        rows.append({"a": a, "q": q, "m": m, "per_group": per, "meets_draft_reading": bool(have and ok_exp1 and ok_false)})
    return groups, rows


def render_whole(matches, missing, groups, rows):
    keep = [g for g in groups if g in EXP1_GROUPS + FALSE_GROUPS] + ["s42b+s42c pooled (15.3a sim)"]
    n_rounds = {}
    for g in groups:
        rs = [m for m in matches if m[0] == g]
        n_rounds[g] = (len(rs), statistics.fmean(len(m[2]) for m in rs))
    lines = ["# 17.2a2 whole-match tables (generated by detect.py --whole-match)", "",
             f"State carried across rounds, reset at match start. Delay {DELAY}. Matches (rounds per match): "
             + ", ".join(f"{g} {n} ({r:.1f})" for g, (n, r) in n_rounds.items()), ""]
    if missing:
        lines += ["Missing sources: " + "; ".join(missing), ""]
    lines += ["The 15.3a captures hold ONE round per game, so every 15.3a group (EXP1 sim, s42b, s42c, ...) is a round-1 test; "
              "only Thunder2021 (16.10c) and EXP1 (16.9) are whole matches.", "",
              "Cell: before 40% of round 1 / by end of round 1 / by end of round 2 / at any time in the match (share of matches).", "",
              "| a | q | m | " + " | ".join(keep) + " | draft reading |",
              "| ---: | ---: | ---: | " + " | ".join("---" for _ in keep) + " | --- |"]
    for r in rows:
        cells = [f"{p['early40_r1']:.2f} / {p['by_r1']:.2f} / {p['by_r2']:.2f} / {p['any']:.2f}"
                 for p in (r["per_group"][g] for g in keep)]
        lines.append(f"| {r['a']} | {r['q']} | {r['m']} | " + " | ".join(cells)
                     + f" | {'MEETS' if r['meets_draft_reading'] else ''} |")
    meets = [r for r in rows if r["meets_draft_reading"]]
    lines += ["", f"Detectors meeting the 17.2a2 draft reading (by end of round 1 in >= {EXP1_B_NEED:.0%} of each EXP1 source's "
              f"matches; any time in the match in <= {MAX_FALSE:.0%} of Thunder2021 and of pooled s42b+s42c): {len(meets)} of {len(rows)}."]
    for r in meets:
        lines.append(f"- a={r['a']} q={r['q']} m={r['m']}")
    return "\n".join(lines) + "\n"


def main_whole(out):
    matches, missing = load_matches()
    groups, rows = table_whole(matches)
    out.mkdir(parents=True, exist_ok=True)
    (out / "table_whole.json").write_text(json.dumps({"delay": DELAY, "missing": missing, "detectors": rows}, indent=1) + "\n")
    text = render_whole(matches, missing, groups, rows)
    (out / "table_whole.md").write_text(text)
    print(text[:3000])
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=str(HERE))
    parser.add_argument("--whole-match", action="store_true", help="17.2a2: state carried across rounds")
    args = parser.parse_args(argv)
    if args.whole_match:
        return main_whole(Path(args.out))
    games, missing = load_games()
    if not games:
        print("no games found: " + "; ".join(missing), file=sys.stderr)
        return 1
    desc = describe(games)
    rows = table(games)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.json").write_text(json.dumps({"delay": DELAY, "missing": missing, "groups": desc, "detectors": rows,
                                                "games": [{"group": g, "game": n, "starts": s, "round_frames": L}
                                                          for g, n, s, L in games]}, indent=1) + "\n")
    text = render(games, missing, desc, rows)
    (out / "table.md").write_text(text)
    print(text[:4000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
