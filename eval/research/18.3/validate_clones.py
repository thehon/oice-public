#!/usr/bin/env python3
"""18.3b closed-loop validator for BC clones (tools/train_bc_clone.py). The reviewer runs it on the 18.3r box; it plays real games, so
it needs engine/build/env_eval (built by tools/eval_cell.ensure_binary) and the 18.0r dataset and captures.

    validate_clones.py --clones DIR --dataset DIR --captures DIR --s41c CKPT --out clones_manifest.json
                       [--phase1 CKPT ...] [--episodes 100] [--min-qualified 4] [--seed 183]

For every bc-<Bot>-*.bin in --clones (a bot named BlackMamba anywhere is refused, exit 2) it plays the clone in C (env_eval, the
clone at both seats, s41c at the other), `episodes` games a seat, and reports:
  (a) TV: the total-variation distance between the clone's closed-loop action-class distribution (the 42 macro ids it issued at its
      decisions in the first 4 games a seat, read from env_eval's --step-log) and the Java bot's (the dataset's labelled decisions).
      Qualifies at <= 0.20. The Java side is the labelling of tools/bc_export.py, which is exact for the 3-key macros and merges the
      few key patterns two macros share; the clone side is exact.
  (b) margin: the clone's mean hp margin per game against s41c plain, minus the Java bot's against s41c plain in the 18.0r real-time
      captures (the games whose partner was s41c plain, read from each capture's replay log). Qualifies at >= -200 HP ("within
      +-200 of the Java bot, or stronger").
  (c) clean: env_eval exits 0 on every cell, plays every game, every margin is an integer, and every logged decision is one of the 42
      macros. The policy samples under the legal mask and the env turns an action its mask refuses into NEUTRAL without an error, so
      "100% legal" is by construction and this check cannot see a violation; the C loader and logit tests are what pin the mask.
Reported, never gating: the clone against each --phase1 checkpoint. The searched contrast (s41c searched against the clone) is NOT
run: env_eval refuses --search whenever either seat is cc ("a cc seat is refused with --search, --guard-wrapper and --trace"), so the
manifest records it as unsupported. The same refusal applies to the 18.2d X cells (s41c searched against a cc arm). clones_manifest.json lists every clone with its numbers and `qualified`, the qualified clone paths with sha256
(bin and sidecar), and `ok` when at least --min-qualified bots have a qualifying clone. A bot with several clones qualifies through
its best (highest margin) qualifying one.

The decision rules are `judge()`, pure functions on numbers, tested in tools/test_bc_clone.py on fabricated cells.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import bc_export  # noqa: E402
import eval_cell  # noqa: E402

TV_MAX = 0.20
MARGIN_GAP_MIN = -200.0
CLEAN_MAPPED_MIN = 0.99
TRACED = 4   # games a seat whose step log gives the action distribution
NUM_CLASSES = 42
MIN_QUALIFIED = 4


class Refusal(SystemExit):
    pass


def refuse_blackmamba(text, where):
    if "blackmamba" in str(text).lower():
        print(f"REFUSED: {where} names BlackMamba. It is held out and is never cloned or validated.", file=sys.stderr)
        raise Refusal(2)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tv_distance(p, q):
    """Total variation between two count vectors (normalised here). Empty on either side is 1.0: nothing to compare."""
    sp, sq = sum(p), sum(q)
    if sp <= 0 or sq <= 0:
        return 1.0
    return 0.5 * sum(abs(a / sp - b / sq) for a, b in zip(p, q))


def hist_from_dataset(dataset, bot):
    """The Java bot's action-class counts at its mapped decisions, train and val together."""
    refuse_blackmamba(bot, "bot")
    counts = [0] * NUM_CLASSES
    for split in ("train", "val"):
        for shard in sorted((Path(dataset) / bot / split).glob("shard-*.jsonl.gz")):
            with gzip.open(shard, "rt") as fh:
                for line in fh:
                    rec = json.loads(line)
                    refuse_blackmamba(rec.get("bot", ""), f"record in {shard.name}")
                    for label, decision in zip(rec["cc_action_id"], rec["is_decision"]):
                        if decision and 0 <= label < NUM_CLASSES:
                            counts[label] += 1
    return counts


def hist_from_step_log(path, seat):
    """The macro ids a seat issued, from env_eval --step-log: (counts, decisions, in_range). A line's act[seat] is the id issued on
    a decision step and -1 otherwise."""
    counts = [0] * NUM_CLASSES
    decisions = in_range = 0
    with open(path) as fh:
        for line in fh:
            act = json.loads(line)["act"][seat]
            if act >= 0:
                decisions += 1
                if act < NUM_CLASSES:
                    counts[act] += 1
                    in_range += 1
    return counts, decisions, in_range


def java_margin(captures, bot, partner="s41c-plain"):
    """Mean hp margin per game of the Java bot against the partner, from the capture replays: for each game, the sum over rounds of
    (bot hp - partner hp) at the round's last frame. Returns (mean, n); n == 0 when no capture had that partner."""
    values = []
    for meta_path in sorted((Path(captures) / bot).glob("g*/meta.json")):
        meta = json.loads(meta_path.read_text())
        if meta.get("partner") != partner:
            continue
        for name in ("java_log.json.gz", "java_log.json"):
            log_path = meta_path.parent / "game" / name
            if log_path.is_file():
                break
        else:
            continue
        opener = gzip.open if log_path.suffix == ".gz" else open
        with opener(log_path, "rt") as fh:
            log = json.load(fh)
        seat = int(meta["target_seat"])
        me, other = ("P1", "P2") if seat == 0 else ("P2", "P1")
        total = 0
        for rnd in log["rounds"]:
            last = rnd[-1]
            total += int(last[me]["hp"]) - int(last[other]["hp"])
        values.append(total)
    return (statistics.fmean(values), len(values)) if values else (None, 0)


def judge(tv, margin, java_ref, clean, mapped_share, episodes_played, episodes_asked):
    """The qualification rules. margin and java_ref are mean hp margins per game; None for either is a failed (b)."""
    gap = None if margin is None or java_ref is None else margin - java_ref
    checks = {
        "tv": tv is not None and tv <= TV_MAX,
        "margin": gap is not None and gap >= MARGIN_GAP_MIN,
        "clean": bool(clean) and mapped_share is not None and mapped_share >= CLEAN_MAPPED_MIN
        and episodes_played == episodes_asked,
    }
    return {"gap": gap, "checks": checks, "qualified": all(checks.values())}


def play_cell(binary, weights, opponent, seat, episodes, seed, step_log=None):
    """One env_eval cell. Returns (games, header, clean, text): games are the hp_diff_sum values. step_log, when given, is the path
    env_eval writes its per-step record to (act, key, phase for both seats)."""
    argv = eval_cell.command(binary, weights, opponent, episodes, seed, seat, None, None, None, None)
    if step_log is not None:
        argv += ["--step-log", str(step_log)]
    res = subprocess.run(argv, cwd=ROOT, text=True, capture_output=True,
                         env=os.environ | {"LD_LIBRARY_PATH": str(eval_cell.RAYLIB)})
    if res.returncode != 0:
        return [], None, False, (res.stderr or res.stdout)[-300:]
    try:
        header, rows = eval_cell.rows_from_stdout(res.stdout, seat)
    except SystemExit as exc:
        return [], None, False, str(exc)
    games = [r["hp_diff_sum"] for r in rows]
    finite = all(isinstance(g, int) for g in games)
    return games, header, finite, ""


def validate_clone(binary, clone, bot, s41c, dataset, captures, episodes, seed, phase1):
    refuse_blackmamba(clone, "clone path")
    java_hist = hist_from_dataset(dataset, bot)
    java_ref, java_n = java_margin(captures, bot)
    out = {"bot": bot, "bin": str(clone), "sha256": sha256(clone), "sidecar_sha256": sha256(Path(clone).with_suffix(".json")),
           "java_ref_margin": java_ref, "java_ref_games": java_n, "episodes": episodes}
    margins, counts, decisions, in_range, played, clean = [], [0] * NUM_CLASSES, 0, 0, 0, True
    notes = []
    with tempfile.TemporaryDirectory() as tmp:
        for seat in (0, 1):
            games, _hdr, ok, why = play_cell(binary, clone, s41c, seat, episodes, seed + seat)
            played += len(games)
            clean = clean and ok and len(games) == episodes
            if why:
                notes.append(f"seat {seat}: {why}")
            margins += games
            # A short logged cell for the action distribution: the step log is 10,800 lines a game.
            log = Path(tmp) / f"seat{seat}.jsonl"
            logged, _h, ok_log, why = play_cell(binary, clone, s41c, seat, min(TRACED, episodes), seed + seat, step_log=log)
            if why or not ok_log or not log.is_file():
                clean = False
                notes.append(f"seat {seat} step log: {why or 'no log'}")
                continue
            c, d, m = hist_from_step_log(log, seat)
            counts = [a + b for a, b in zip(counts, c)]
            decisions += d
            in_range += m
    out["margin_vs_s41c_plain"] = statistics.fmean(margins) if margins else None
    out["tv"] = tv_distance(counts, java_hist) if decisions else None
    out["mapped_share"] = in_range / decisions if decisions else None
    out["decisions_logged"] = decisions
    out["notes"] = notes
    out.update(judge(out["tv"], out["margin_vs_s41c_plain"], java_ref, clean, out["mapped_share"], played, 2 * episodes))
    out["vs_s41c_searched"] = "unsupported: env_eval refuses --search with a cc seat"
    out["vs_phase1"] = {}
    for ckpt in phase1:
        vals = []
        for seat in (0, 1):
            games, _h, ok, why = play_cell(binary, clone, ckpt, seat, episodes, seed + 20 + seat)
            vals += games
        out["vs_phase1"][Path(ckpt).stem] = statistics.fmean(vals) if vals else None
    return out


def manifest(results, min_qualified=MIN_QUALIFIED):
    """Pure: the manifest from per-clone results. A bot qualifies through its best qualifying clone."""
    best = {}
    for r in results:
        if r["qualified"] and (r["bot"] not in best or r["margin_vs_s41c_plain"] > best[r["bot"]]["margin_vs_s41c_plain"]):
            best[r["bot"]] = r
    qualified = [{"bot": b, "bin": r["bin"], "sha256": r["sha256"], "sidecar_sha256": r["sidecar_sha256"]}
                 for b, r in sorted(best.items())]
    return {"clones": results, "qualified": qualified, "min_qualified": min_qualified, "ok": len(qualified) >= min_qualified,
            "thresholds": {"tv_max": TV_MAX, "margin_gap_min": MARGIN_GAP_MIN, "clean_mapped_min": CLEAN_MAPPED_MIN}}


def bot_of(path):
    name = Path(path).stem
    parts = name.split("-")
    return parts[1] if len(parts) > 2 and parts[0] == "bc" else None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--clones", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--s41c", type=Path, required=True)
    parser.add_argument("--phase1", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path, default=ROOT / "eval/research/18.3/clones_manifest.json")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--min-qualified", type=int, default=MIN_QUALIFIED)
    parser.add_argument("--seed", type=int, default=183)
    args = parser.parse_args(argv)
    refuse_blackmamba(" ".join(sys.argv if argv is None else argv), "arguments")
    for path in sorted(args.clones.glob("bc-*.bin")):
        refuse_blackmamba(path, "clone path")
    binary = eval_cell.ensure_binary()
    results = []
    for clone in sorted(args.clones.glob("bc-*.bin")):
        bot = bot_of(clone)
        if bot not in bc_export.CLONED:
            print(f"skip {clone.name}: {bot} is not a cloned bot", file=sys.stderr)
            continue
        print(f"validating {clone.name}", file=sys.stderr)
        results.append(validate_clone(binary, clone, bot, args.s41c, args.dataset, args.captures, args.episodes, args.seed,
                                      args.phase1))
    result = manifest(results, args.min_qualified)
    refuse_blackmamba(json.dumps(result), "manifest")
    args.out.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n")
    print(f"qualified {len(result['qualified'])} bots of {len(results)} clones; ok={result['ok']} -> {args.out}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
