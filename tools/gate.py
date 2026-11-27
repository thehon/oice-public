#!/usr/bin/env python3
"""F7 Task 3: the gate as a program, not prose. Reads eval/baseline.json --
the frozen W(n)/M(n)/R_zoning tuple Appendix A' defines -- and a candidate's
own reports, and prints, per clause: pass, fail, or refuse.

Refuse is not fail (D1's rule, restated by Task 3 itself): a clause this
tool cannot answer from what it was given -- a missing rung, a mismatched
bots_md version, a report measured at a different rounds/round_frames/delay,
or an episode count below the baseline's -- is a refusal, not a failed
policy. Collapsing the two would make a missing report look like evidence
of a bad policy, which is worse than saying nothing.

Clauses 1-3 are computed from --reports (a directory of tools/eval.py ladder
reports, both seats) and --match (a tools/eval_match.py progression report).
Clause 1 and clause 2 compare each seat to that seat's own W/M when the
baseline carries them (schema 2); the pooled blocks stay the published
numbers and still decide which rungs qualify.
Clauses 4 is computed from --zoning (a tools/eval_bridge.py MctsAiZoning
report) if given. Clauses 5 and 6 (exploitability, five watched matches) are
never computed here -- they are recorded by hand in FINDINGS.md, per
Appendix A' -- and always refuse, so a caller sees that plainly rather than
inferring it from their absence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))
from eval import bots_md_version  # noqa: E402

SCHEMA = 2
HALF = {"mean": 0.5, "low": 0.5, "high": 0.5, "n": 0}


def overlaps(low_a: float, high_a: float, low_b: float, high_b: float) -> bool:
    return low_a <= high_b and low_b <= high_a


def significantly_above(candidate: dict, baseline: dict) -> bool:
    """candidate's whole interval lies strictly above baseline's -- a
    non-overlapping interval on the high side."""
    return candidate["low"] > baseline["high"]


def significantly_below(candidate: dict, baseline: dict) -> bool:
    return candidate["high"] < baseline["low"]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_baseline(path: Path) -> dict:
    """Schema, per-seat blocks, and the live BOTS.md version. Both the
    self-test and a real verdict load through here. A schema-1 file used to
    fall through to pooled W/M inside seat_stat, and the self-test was the
    only place that noticed (prfeedback M2)."""
    baseline = load_json(path)
    schema = baseline.get("schema")
    if schema != SCHEMA:
        raise SystemExit(f"gate.py: baseline schema {schema!r}, expected {SCHEMA} ({path})")
    if "W_by_seat" not in baseline or "M_by_seat" not in baseline:
        raise SystemExit(f"gate.py: baseline has no per-seat W/M (F7 Task 20) ({path})")
    live = bots_md_version()
    if live != baseline["bots_md"]:
        raise SystemExit(
            f"gate.py: BOTS.md version {live} != baseline bots_md {baseline['bots_md']}")
    return baseline


def seat_stat(baseline: dict, kind: str, bot: int, seat: int) -> dict:
    """W or M for one seat. Schema 2 stores each seat beside the pooled
    number (F7 Task 20): clause 1 is applied per seat, and a pooled
    comparator is only sound when the rung is seat-symmetric. The pooled
    W/M blocks are unchanged and still define the qualifying set. There is
    no pooled fallback: a baseline without the per-seat blocks is refused
    by load_baseline, and again here if a caller skipped that."""
    by_seat = baseline.get(f"{kind}_by_seat")
    if by_seat is None:
        raise SystemExit(
            f"gate.py: baseline schema {baseline.get('schema')!r} has no {kind}_by_seat")
    return by_seat[str(bot)][str(seat)]


def load_candidate_ladder(report_dir: Path) -> dict[tuple[int, int], dict]:
    """{(bot, seat): report} for every ladder report (source == "ladder") in
    report_dir. seat defaults to 0 for a report predating F7 Task 0."""
    ladder = {}
    for path in sorted(report_dir.glob("*.json")):
        report = load_json(path)
        if report.get("source") != "ladder":
            continue
        bot = report["opponent"]["bot"]
        seat = report["setup"].get("seat", 0)
        ladder[(bot, seat)] = report
    return ladder


def report_cadence(report: dict) -> str:
    """A report from before Task 44 has no field. Those ladders stepped
    the policy once per decision."""
    return (report.get("setup") or {}).get("policy_cadence") or "decision"


def mixed_cadence(ladder: dict) -> list[str]:
    """Cells in one directory are one measurement. Two cadences in it are
    not comparable to the baseline as a set."""
    seen: dict[str, int] = {}
    for report in ladder.values():
        cadence = report_cadence(report)
        seen[cadence] = seen.get(cadence, 0) + 1
    if len(seen) <= 1:
        return []
    named = ", ".join(f"policy_cadence={cadence} ({count} cells)" for cadence, count in sorted(seen.items()))
    return [f"policy_cadence disagrees across cells: {named}"]


def check_report_compatible(report: dict, baseline: dict) -> str | None:
    """None if report can be compared against baseline; otherwise the
    reason it cannot (D1: a refusal must say why, not just that)."""
    setup = report["setup"]
    for key in ("rounds", "round_frames", "delay", "action_repeat"):
        if setup.get(key) != baseline["setup"][key]:
            return f"setup.{key}={setup.get(key)!r}, baseline used {baseline['setup'][key]!r}"
    bots_md = report.get("opponent", {}).get("bots_md")
    if bots_md != baseline["bots_md"]:
        return f"bots_md={bots_md!r}, baseline is {baseline['bots_md']!r}"
    n = report["results"]["win_rate"]["n"]
    if n < baseline["episodes_per_rung"]:
        return f"n={n}, below baseline's {baseline['episodes_per_rung']}"
    return None


def clause1_tripwire(ladder: dict, baseline: dict) -> dict:
    mixed = mixed_cadence(ladder)
    if mixed:
        return {"clause": 1, "name": "tripwire", "verdict": "refuse", "detail": mixed}
    failures, refused = [], []
    for bot_str in baseline["W"]:
        bot = int(bot_str)
        for seat in (0, 1):
            w, m = seat_stat(baseline, "W", bot, seat), seat_stat(baseline, "M", bot, seat)
            report = ladder.get((bot, seat))
            if report is None:
                refused.append(f"bot {bot} seat {seat}: no report")
                continue
            reason = check_report_compatible(report, baseline)
            if reason is not None:
                refused.append(f"bot {bot} seat {seat}: {reason}")
                continue
            cand_w = report["results"]["win_rate"]
            cand_m = report["results"]["hp_differential"]
            if significantly_below(cand_w, w) or significantly_below(cand_m, m):
                failures.append({"bot": bot, "seat": seat, "candidate_win": cand_w, "baseline_win": w,
                                  "candidate_margin": cand_m, "baseline_margin": m})
    if refused:
        return {"clause": 1, "name": "tripwire", "verdict": "refuse", "detail": refused}
    if failures:
        return {"clause": 1, "name": "tripwire", "verdict": "fail", "detail": failures}
    return {"clause": 1, "name": "tripwire", "verdict": "pass", "detail": []}


def qualifying_rungs(baseline: dict) -> list[int]:
    """PHASE7.md Appendix A' clause 2: every rung whose |M(n)| is below 60%
    of the ladder's own observed margin ceiling (the largest |M(n)| in the
    baseline -- noise already saturates some rungs, e.g. rung 0). Computed
    from the pooled M blocks, not hardcoded here, because re-measuring the
    ladder (M5, Task 2) moves this set. run_self_test recomputes the set
    from each seat's M and requires it to match this one."""
    ceiling = max(abs(m["mean"]) for m in baseline["M"].values())
    return sorted(int(bot_str) for bot_str, m in baseline["M"].items() if abs(m["mean"]) < 0.6 * ceiling)


def clause2_discrimination(ladder: dict, baseline: dict) -> dict:
    qualifying = qualifying_rungs(baseline)
    if len(qualifying) < 2:
        return {"clause": 2, "name": "discrimination", "verdict": "refuse", "qualifying": qualifying,
                "detail": [f"qualifying set {qualifying} has fewer than 2 rungs -- clause 2 is "
                           "unsatisfiable under this baseline, per D1's rule"]}
    mixed = mixed_cadence(ladder)
    if mixed:
        return {"clause": 2, "name": "discrimination", "verdict": "refuse", "qualifying": qualifying,
                "detail": mixed}
    failures, refused, cleared = [], [], []
    for bot in qualifying:
        for seat in (0, 1):
            m = seat_stat(baseline, "M", bot, seat)
            report = ladder.get((bot, seat))
            if report is None:
                refused.append(f"bot {bot} seat {seat}: no report")
                continue
            reason = check_report_compatible(report, baseline)
            if reason is not None:
                refused.append(f"bot {bot} seat {seat}: {reason}")
                continue
            cand_m = report["results"]["hp_differential"]
            entry = {"bot": bot, "seat": seat, "candidate_margin": cand_m, "baseline_margin": m}
            (cleared if significantly_above(cand_m, m) else failures).append(entry)
    if refused:
        return {"clause": 2, "name": "discrimination", "verdict": "refuse", "qualifying": qualifying,
                "detail": refused}
    if failures:
        return {"clause": 2, "name": "discrimination", "verdict": "fail", "qualifying": qualifying,
                "detail": failures}
    return {"clause": 2, "name": "discrimination", "verdict": "pass", "qualifying": qualifying,
            "detail": cleared}


def clause3_progression(match_report: dict | None) -> dict:
    if match_report is None:
        return {"clause": 3, "name": "progression", "verdict": "refuse",
                "detail": ["no --match report given"]}
    seat0 = match_report["agreement"]["a_score_as_seat0"]
    seat1 = match_report["agreement"]["a_score_as_seat1_implied"]
    if significantly_above(seat0, HALF) and significantly_above(seat1, HALF):
        return {"clause": 3, "name": "progression", "verdict": "pass", "detail": [seat0, seat1]}
    return {"clause": 3, "name": "progression", "verdict": "fail", "detail": [seat0, seat1]}


def clause4_external_anchor(bridge_report: dict | None, baseline: dict) -> dict:
    if "R_zoning" not in baseline:
        return {"clause": 4, "name": "external anchor", "verdict": "refuse",
                "detail": ["eval/baseline.json has no R_zoning (Task 4 not yet run)"]}
    if bridge_report is None:
        return {"clause": 4, "name": "external anchor", "verdict": "refuse",
                "detail": ["no --zoning report given"]}
    cand = bridge_report["results"]["win_rate"]
    baseline_r = baseline["R_zoning"]
    cleared = significantly_above(cand, baseline_r)
    # Recorded, not gating (D1: nobody knows in advance whether one run of
    # this budget beats a real competition MCTS agent, so this can't be a
    # pass/fail threshold without repeating the mistake Appendix A' exists
    # to correct).
    return {"clause": 4, "name": "external anchor", "verdict": "recorded", "cleared": cleared,
            "candidate": cand, "baseline": baseline_r}


def clause5_exploitability() -> dict:
    return {"clause": 5, "name": "exploitability", "verdict": "refuse",
            "detail": ["recorded by hand in FINDINGS.md per D6's qualifier, not computed here"]}


def clause6_watched_matches() -> dict:
    return {"clause": 6, "name": "five watched matches", "verdict": "refuse",
            "detail": ["recorded by hand in FINDINGS.md (five paragraphs), not computed here"]}


def synthetic_ladder_from_baseline(baseline: dict) -> dict[tuple[int, int], dict]:
    """The self-test's "candidate": baseline scored against itself. Built
    directly from W(n)/M(n), not from report files on disk, so the self-test
    has no dependency on a real checkpoint ever having been measured."""
    ladder = {}
    for bot_str in baseline["W"]:
        bot = int(bot_str)
        for seat in (0, 1):
            w = seat_stat(baseline, "W", bot, seat)
            m = seat_stat(baseline, "M", bot, seat)
            ladder[(bot, seat)] = {
                "source": "ladder",
                "opponent": {"bot": bot, "bots_md": baseline["bots_md"]},
                "setup": {**baseline["setup"], "seat": seat},
                "results": {"win_rate": dict(w), "hp_differential": dict(m)},
            }
    return ladder


def run_self_test() -> None:
    """Task 3's own self-test: the baseline scored against itself fails
    clause 2 (noise is not better than noise -- an identical interval never
    lies strictly above itself) and passes clause 1 (noise is not worse
    than itself either). Wired into `make gate`."""
    baseline_path = ROOT / "eval/baseline.json"
    if not baseline_path.exists():
        print("gate.py self-test: no eval/baseline.json yet -- nothing to self-test against "
              "(Task 4 has not produced R_zoning, or Task 1/2's baseline hasn't been written).",
              file=sys.stderr)
        return
    baseline = load_baseline(baseline_path)
    # prfeedback S5. The qualifying set is pooled M. Recompute it per seat so
    # a later re-measurement that splits a rung cannot leave the docstring's
    # promise behind.
    pooled = qualifying_rungs(baseline)
    for seat in (0, 1):
        means = {bot: seat_stat(baseline, "M", int(bot), seat)["mean"] for bot in baseline["M"]}
        ceiling = max(abs(m) for m in means.values())
        per_seat = sorted(int(bot) for bot, m in means.items() if abs(m) < 0.6 * ceiling)
        if per_seat != pooled:
            raise SystemExit(
                f"gate.py self-test: qualifying set at seat {seat} is {per_seat}, "
                f"pooled is {pooled}")
    ladder = synthetic_ladder_from_baseline(baseline)
    c1 = clause1_tripwire(ladder, baseline)
    c2 = clause2_discrimination(ladder, baseline)
    assert c1["verdict"] == "pass", f"gate.py self-test: clause 1 should pass against itself: {c1}"
    assert c2["verdict"] == "fail", f"gate.py self-test: clause 2 should fail against itself: {c2}"
    _reports_directory_self_test(baseline)
    print(f"GATE SELF-TEST ok: clause 1 {c1['verdict']}, clause 2 {c2['verdict']} against itself; "
          f"qualifying {pooled} at both seats")


def _write_cells(directory: Path, ladder: dict) -> None:
    for (bot, seat), report in ladder.items():
        (directory / f"bot{bot}-seat{seat}.json").write_text(
            json.dumps(report) + "\n", encoding="utf-8")


def _reports_directory_self_test(baseline: dict) -> None:
    """--reports refuses a missing cell, a delay other than the baseline's,
    and a bots_md other than the baseline's. Those are the clause 1
    refusals; this locks them to a directory of report files."""
    full = synthetic_ladder_from_baseline(baseline)
    with tempfile.TemporaryDirectory(prefix="oice-gate-") as tmp:
        root = Path(tmp)
        missing = dict(full)
        missing.pop((0, 0))
        dest = root / "missing"
        dest.mkdir()
        _write_cells(dest, missing)
        refused = clause1_tripwire(load_candidate_ladder(dest), baseline)
        detail = " ".join(str(line) for line in refused.get("detail", []))
        if refused["verdict"] != "refuse" or "bot 0 seat 0: no report" not in detail:
            raise SystemExit(f"gate.py self-test: a missing cell was {refused}")

        late = synthetic_ladder_from_baseline(baseline)
        late[(0, 0)] = json.loads(json.dumps(late[(0, 0)]))
        late[(0, 0)]["setup"]["delay"] = 0
        dest = root / "delay"
        dest.mkdir()
        _write_cells(dest, late)
        refused = clause1_tripwire(load_candidate_ladder(dest), baseline)
        detail = " ".join(str(line) for line in refused.get("detail", []))
        if refused["verdict"] != "refuse" or "setup.delay=0" not in detail:
            raise SystemExit(f"gate.py self-test: a wrong delay was {refused}")

        wrong = synthetic_ladder_from_baseline(baseline)
        wrong[(0, 0)] = json.loads(json.dumps(wrong[(0, 0)]))
        wrong[(0, 0)]["opponent"]["bots_md"] = baseline["bots_md"] + 1
        dest = root / "bots"
        dest.mkdir()
        _write_cells(dest, wrong)
        refused = clause1_tripwire(load_candidate_ladder(dest), baseline)
        detail = " ".join(str(line) for line in refused.get("detail", []))
        if refused["verdict"] != "refuse" or "bots_md=" not in detail:
            raise SystemExit(f"gate.py self-test: a wrong bots_md was {refused}")

        mixed = synthetic_ladder_from_baseline(baseline)
        mixed[(0, 0)] = json.loads(json.dumps(mixed[(0, 0)]))
        mixed[(0, 0)]["setup"]["policy_cadence"] = "frame"
        dest = root / "cadence"
        dest.mkdir()
        _write_cells(dest, mixed)
        refused = clause1_tripwire(load_candidate_ladder(dest), baseline)
        detail = " ".join(str(line) for line in refused.get("detail", []))
        if refused["verdict"] != "refuse" or "policy_cadence=" not in detail:
            raise SystemExit(f"gate.py self-test: a mixed cadence was {refused}")

        uniform = synthetic_ladder_from_baseline(baseline)
        for report in uniform.values():
            report["setup"]["policy_cadence"] = "frame"
        if clause1_tripwire(uniform, baseline)["verdict"] != "pass":
            raise SystemExit("gate.py self-test: a directory that is all frame was refused")
    _clause3_self_test()


def _clause3_self_test() -> None:
    """--match passes when both seat scores sit strictly above one half,
    and fails when one does not. clause3_progression is that test."""
    def report(low0: float, low1: float) -> dict:
        def block(low: float) -> dict:
            return {"mean": low + 0.02, "low": low, "high": min(1.0, low + 0.08), "n": 500}
        return {"agreement": {
            "a_score_as_seat0": block(low0),
            "a_score_as_seat1_implied": block(low1),
        }}

    with tempfile.TemporaryDirectory(prefix="oice-gate-match-") as tmp:
        path = Path(tmp) / "match.json"
        path.write_text(json.dumps(report(0.62, 0.61)), encoding="utf-8")
        passed = clause3_progression(load_json(path))
        if passed["verdict"] != "pass":
            raise SystemExit(f"gate.py self-test: both seats above one half was {passed}")
        path.write_text(json.dumps(report(0.62, 0.40)), encoding="utf-8")
        failed = clause3_progression(load_json(path))
        if failed["verdict"] != "fail":
            raise SystemExit(f"gate.py self-test: one seat not above one half was {failed}")


def print_verdict(clause: dict) -> None:
    print(f"clause {clause['clause']} ({clause['name']}): {clause['verdict'].upper()}")
    for line in clause.get("detail", []):
        print(f"  {line}")
    if "qualifying" in clause:
        print(f"  qualifying rungs: {clause['qualifying']}")
    if clause["verdict"] == "recorded":
        print(f"  candidate: {clause['candidate']}  baseline: {clause['baseline']}  "
              f"cleared: {clause['cleared']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, default=ROOT / "eval/baseline.json")
    parser.add_argument("--reports", type=Path, help="directory of tools/eval.py ladder reports")
    parser.add_argument("--match", type=Path, help="a tools/eval_match.py progression report")
    parser.add_argument("--zoning", type=Path, help="a tools/eval_bridge.py MctsAiZoning report")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        run_self_test()
        return

    baseline = load_baseline(args.baseline)
    ladder = load_candidate_ladder(args.reports) if args.reports else {}
    match_report = load_json(args.match) if args.match else None
    bridge_report = load_json(args.zoning) if args.zoning else None

    clauses = [
        clause1_tripwire(ladder, baseline),
        clause2_discrimination(ladder, baseline),
        clause3_progression(match_report),
        clause4_external_anchor(bridge_report, baseline),
        clause5_exploitability(),
        clause6_watched_matches(),
    ]
    for clause in clauses:
        print_verdict(clause)

    passed = all(c["verdict"] == "pass" for c in clauses[:3])
    print(f"\nF7 passes when clauses 1-3 hold: {'PASS' if passed else 'NOT YET'}")


if __name__ == "__main__":
    main()
