#!/usr/bin/env python3
"""F7 Task 18. Compare reports. This never runs the environment.

Compatibility is tools/gate.py's check_report_compatible. A second copy
would drift. Reports from two harnesses are refused, and the message names
both producers. A pre-13 box ladder lives in the run manifest's
final.bot_ladder and is harness puffer_ladder; tools/eval.py is env_eval.

--vs-baseline compares one report set to eval/baseline.json. The reference
token a proposal must name for that mode is baseline. --vs random-baseline
is the reserved name for the same file, compared per seat against
W_by_seat and M_by_seat, and the proposal's vs must be that name. A
schema-2 block that lacks a field the Newcombe/Welch table needs is
scored by interval-above, the same rule as gate.py clause 2, and the
line says so. --vs compares two report sets head to head, and the
proposal's vs must be that same argument.
W differences use Newcombe's hybrid-score interval. The p-value is that
interval inverted, so a raw verdict and the interval on the same row are
one test. M differences use Welch's t. Holm-Bonferroni adjusts the family
of tests in the comparison. The adjusted interval is that same interval
at the Holm step's alpha: rank r (smallest p first) uses 0.05/(m-r), and
every test from the first step that does not reject shares that step's
alpha, so the adjusted interval covers 0 exactly when the adjusted test
does not reject. Raw and adjusted p-values are both printed. A per-rung
verdict is better, worse, or indistinguishable at the adjusted 5% level.
A missing policy_cadence is decision. A set whose cells disagree on it
is refused. Two sets at different cadences are refused unless
--allow-cadence-mismatch. The header line names both.

--a and --vs take a group: a comma-separated list of arm ids or report
directories. One id against one id prints the same table as before. With
two or more seeds on each side the difference is Welch's t on the seed
means, so the between-seed spread is the variance and each group's
variance has k-1 degrees of freedom. When one side is a group of one and
the other is not, the test stays the episode-level test and the header
says so. The sorter lines under the header are the seeds, not a filter.

--judge scores the arm's predicts block and writes
eval/research/<id>/verdict.json. It does not check out run/<id>: the
working tree may be dirty, and the verdict research-check reads is this
file. The manifest sha256 is the one on origin/run/<id>. It refuses when
predicts.vs is not the comparison that was just run, and when the predicted
rung was not measured: an unmeasured prediction is not a failed one.
Follow-up arms come from --next-arm, which the person judging supplies.
Omitting it does not write an empty list. Refusing to overwrite an existing
verdict.json is deliberate. There is no --force: a second judgment is a
new file, not a rewrite of the record. --unfinished lists manifests that
have no verdict.

--panel reads eval/panel-reports/<version>/<id> and scores panel_M, the
equal-weight mean of every member's M per seat. --members <id,id,...>
restricts that mean to the named members. The header names them. An id
absent from eval/panel/<version>.json is refused, as is --members
without --panel, and a run missing one of those cells. Without
--members the table is unchanged.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import gate  # noqa: E402
import panel as panel_tool  # noqa: E402
import research  # noqa: E402
from eval import wilson_interval  # noqa: E402

ALPHA = 0.05
Z = 1.96  # the z mean_interval used when the report was written


def producer(report: dict) -> str:
    if report.get("harness"):
        return str(report["harness"])
    # Ladder files written before the field are still env_eval.c. The box
    # ladder never wrote this shape; it is loaded from the manifest below.
    return {
        "ladder": "env_eval",
        "match": "eval_match",
        "bridge": "eval_bridge",
    }.get(report.get("source"), "unspecified")


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def reports_from_manifest(manifest: dict) -> list[dict]:
    """The pre-13 box ladder: one row per rung, harness puffer_ladder.
    perf is the early-stop mean, not a Wilson win rate, so low and high are
    the same number. _cell refuses that shape if it ever reaches a W
    comparison; harness refusal is what normally stops it first."""
    ladder = (manifest.get("final") or {}).get("bot_ladder") or {}
    reports = []
    for bot, row in ladder.items():
        perf, games = float(row["perf"]), int(row["games"])
        reports.append({
            "harness": "puffer_ladder",
            "source": "box_ladder",
            "opponent": {"bot": int(bot), "bots_md": manifest.get("bots_md")},
            "setup": {"seat": 0},
            "results": {"win_rate": {"value": perf, "low": perf, "high": perf, "n": games}},
        })
    return reports


CADENCE_ROOT = ROOT / "eval/reports/f7-cadence"


def load_reference(spec: str, arm_cadence: str, reports_root: Path | None = None,
                   cadence_root: Path | None = None) -> list[dict]:
    """The --vs side. A bare run id names eval/reports/f7/<id>/, which is
    the decision-cadence ladder for every Task 43 arm. When the arm is at
    frame cadence and eval/reports/f7-cadence/<id>/ holds that arm at
    frame, that is the set a bare id means: Task 44 settled that a sweep's
    comparisons are same-cadence, and the judge needs the bare id as the
    reference string so it can match the frozen prediction. A path is
    still that path."""
    bare = "/" not in spec and "*" not in spec and not spec.endswith(".json")
    if bare and not Path(spec).exists():
        candidate = (cadence_root if cadence_root is not None else CADENCE_ROOT) / spec
        paths = sorted(p for p in candidate.glob("*.json") if p.is_file()) if candidate.is_dir() else []
        if paths:
            found = [_load_json(p) for p in paths]
            if gate.report_cadence(found[0]) == arm_cadence:
                default = (reports_root if reports_root is not None else ROOT / "eval/reports/f7") / spec
                if default.is_dir():
                    print(f"compare: {spec} is {candidate.relative_to(ROOT) if candidate.is_relative_to(ROOT) else candidate}, "
                          f"the {arm_cadence} ladder, not {default.relative_to(ROOT) if default.is_relative_to(ROOT) else default}")
                return found
    return load_set(spec, reports_root=reports_root)


def load_set(spec: str, reports_root: Path | None = None) -> list[dict]:
    """A path is that path. A bare arm id is eval/reports/f7/<id>/ when that
    directory has reports, and only then the run manifest. The manifest is
    the puffer_ladder harness, which compare_sets still refuses."""
    path = Path(spec)
    if path.is_file():
        return [_load_json(path)]
    if path.is_dir():
        return [_load_json(p) for p in sorted(path.glob("*.json"))]
    matches = sorted(glob.glob(spec))
    if matches:
        return [_load_json(Path(p)) for p in matches]
    arm_id = spec if "/" not in spec and "*" not in spec and not spec.endswith(".json") else None
    arm_dir = (reports_root if reports_root is not None else ROOT / "eval/reports/f7") / spec
    if arm_id is not None and arm_dir.is_dir():
        paths = sorted(p for p in arm_dir.glob("*.json") if p.is_file())
        if paths:
            return [_load_json(p) for p in paths]
    show = subprocess.run(
        ["git", "show", f"origin/run/{spec}:eval/runs/{spec}.json"],
        cwd=ROOT, capture_output=True)
    if show.returncode != 0:
        show = subprocess.run(
            ["git", "show", f"run/{spec}:eval/runs/{spec}.json"],
            cwd=ROOT, capture_output=True)
    if show.returncode != 0:
        if arm_id is not None:
            raise SystemExit(
                f"compare: {spec!r} is not a report, a directory, or a run id "
                f"(looked in {arm_dir} and origin/run/{spec})")
        raise SystemExit(f"compare: {spec!r} is not a report, a directory, or a run id")
    return reports_from_manifest(json.loads(show.stdout.decode()))


def index_reports(reports: list[dict]) -> dict[tuple[int, int], dict]:
    out = {}
    for report in reports:
        if "results" not in report or "opponent" not in report:
            continue
        bot = report["opponent"].get("bot")
        if bot is None:
            continue
        key = (int(bot), int(report.get("setup", {}).get("seat", 0)))
        if key in out:
            raise SystemExit(f"compare: two reports for bot {key[0]} seat {key[1]}")
        out[key] = report
    if not out:
        raise SystemExit("compare: no ladder reports in that set")
    return out


def harness_refusal(a: dict, b: dict) -> str | None:
    left, right = producer(a), producer(b)
    if left != right:
        return f"refused: harness {left} vs {right}"
    return None


def _prop(block: dict) -> float:
    if "value" in block:
        return float(block["value"])
    return float(block["mean"])


def _var_from_interval(block: dict) -> float:
    n = int(block["n"])
    if n < 2:
        return 0.0
    stderr = (float(block["high"]) - float(block["low"])) / (2 * Z)
    return stderr * stderr * n


def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1.0 - qab * x / qap
    if abs(d) < 1e-30:
        d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 201):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30:
            d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30:
            c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 3e-12:
            break
    return h


def _betai(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1 - x) - ln_beta)
    if x < (a + 1) / (a + b + 2):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1 - x) / b


def t_two_sided(t: float, df: float) -> float:
    if df <= 0:
        return 1.0
    x = df / (df + t * t)
    return min(1.0, _betai(df / 2.0, 0.5, x))


def _z_alpha(alpha: float = ALPHA) -> float:
    """Normal quantile whose two-sided tail equals alpha."""
    lo, hi = 0.0, 1.0
    while math.erfc(hi / math.sqrt(2.0)) > alpha:
        hi *= 2.0
        if hi > 1e6:
            raise SystemExit(f"compare: normal quantile for alpha={alpha} did not converge")
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if math.erfc(mid / math.sqrt(2.0)) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def _newcombe_bounds(p1: float, n1: int, p2: float, n2: int, z: float) -> tuple[float, float, float]:
    l1, u1 = wilson_interval(p1, n1, z)
    l2, u2 = wilson_interval(p2, n2, z)
    diff = p1 - p2
    low = diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    high = diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return diff, low, high


def _covers_zero(low: float, high: float) -> bool:
    return low <= 0.0 <= high


def newcombe(p1: float, n1: int, p2: float, n2: int) -> tuple[float, float, float, float]:
    """Difference p1-p2, Newcombe hybrid-score interval, and the p-value of
    that same interval. A Wald SE is zero when a proportion is 0 or 1, which
    reported a total loss as indistinguishable; inverting the interval keeps
    the p-value finite there and on the same side of 0.05 as the interval."""
    z_alpha = _z_alpha()
    diff, low, high = _newcombe_bounds(p1, n1, p2, n2, z_alpha)
    _, low0, high0 = _newcombe_bounds(p1, n1, p2, n2, 0.0)
    if _covers_zero(low0, high0):
        return diff, low, high, 1.0
    lo, hi_z = 0.0, 1.0
    while True:
        _, lo_b, hi_b = _newcombe_bounds(p1, n1, p2, n2, hi_z)
        if _covers_zero(lo_b, hi_b):
            break
        hi_z *= 2.0
        if hi_z > 1e6:
            return diff, low, high, 0.0
    for _ in range(80):
        mid = (lo + hi_z) / 2.0
        _, lo_b, hi_b = _newcombe_bounds(p1, n1, p2, n2, mid)
        if _covers_zero(lo_b, hi_b):
            hi_z = mid
        else:
            lo = mid
    p = min(1.0, math.erfc(hi_z / math.sqrt(2.0)))
    return diff, low, high, p


def _welch_parts(block_a: dict, block_b: dict):
    n1, n2 = int(block_a["n"]), int(block_b["n"])
    m1, m2 = float(block_a["mean"]), float(block_b["mean"])
    v1, v2 = _var_from_interval(block_a), _var_from_interval(block_b)
    diff = m1 - m2
    se2 = (v1 / n1 if n1 else 0.0) + (v2 / n2 if n2 else 0.0)
    if se2 <= 0 or n1 < 2 or n2 < 2:
        return diff, None, None
    se = math.sqrt(se2)
    df = se2 ** 2 / ((v1 / n1) ** 2 / (n1 - 1) + (v2 / n2) ** 2 / (n2 - 1))
    return diff, se, df


def welch(block_a: dict, block_b: dict) -> tuple[float, float, float, float]:
    diff, se, df = _welch_parts(block_a, block_b)
    if se is None:
        return diff, diff, diff, 1.0 if diff == 0 else 0.0
    crit = _t_crit(df)
    return diff, diff - crit * se, diff + crit * se, t_two_sided(diff / se, df)


def _t_crit(df: float, alpha: float = ALPHA) -> float:
    """Two-sided critical t at alpha. The bracket grows until the tail is
    at most alpha. Capping it (the old [0, 10] search) returned 10 at
    df ≈ 1, where the critical value is 12.706, and the interval was then
    too narrow with nothing saying so."""
    hi = 1.0
    while t_two_sided(hi, df) > alpha:
        hi *= 2.0
        if hi > 1e6:
            raise SystemExit(
                f"compare: Welch critical t did not fall to {alpha} by t={hi:g} at df={df:g}")
    lo = 0.0
    for _ in range(80):
        mid = (lo + hi) / 2.0
        if t_two_sided(mid, df) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [1.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, pvals[i] * (m - rank)))
        adj[i] = running
    return adj


def holm_alphas(pvals: list[float], alpha: float = ALPHA) -> list[float]:
    """Alpha of the adjusted interval. Rank r uses alpha/(m-r). From the
    first ordered step that does not reject, every later test uses that
    step's alpha, so the interval covers 0 when the adjusted test does not
    reject."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    fail = None
    for rank, i in enumerate(order):
        if pvals[i] > alpha / (m - rank):
            fail = rank
            break
    levels = [alpha] * m
    for rank, i in enumerate(order):
        if fail is None or rank < fail:
            levels[i] = alpha / (m - rank)
        else:
            levels[i] = alpha / (m - fail)
    return levels


def _bounds_at(row: dict, alpha: float) -> tuple[float, float]:
    # A seed-mean row is Welch on every stat, including W. Newcombe is the
    # episode-level win-rate test and has nothing to say about k seeds.
    if row["metric"] == "W" and not row.get("seed_welch"):
        _, low, high = _newcombe_bounds(
            _prop(row["a"]), int(row["a"]["n"]),
            _prop(row["b"]), int(row["b"]["n"]), _z_alpha(alpha))
        return low, high
    diff, se, df = _welch_parts(row["a"], row["b"])
    if se is None:
        return diff, diff
    crit = _t_crit(df, alpha)
    return diff - crit * se, diff + crit * se


def _finish(rows: list[dict]) -> list[dict]:
    adj = holm([row["p"] for row in rows])
    levels = holm_alphas([row["p"] for row in rows])
    for row, p_adj, level in zip(rows, adj, levels):
        row["p_adj"] = p_adj
        row["alpha_adj"] = level
        row["low_adj"], row["high_adj"] = _bounds_at(row, level)
        excludes = row["high_adj"] < 0.0 or row["low_adj"] > 0.0
        if excludes != (p_adj <= ALPHA):
            raise SystemExit(
                f"compare: adjusted interval [{row['low_adj']}, {row['high_adj']}] "
                f"and p_adj={p_adj} disagree")
        if p_adj > ALPHA:
            row["verdict"] = "indistinguishable"
        elif row["diff"] > 0:
            row["verdict"] = "better"
        else:
            row["verdict"] = "worse"
    return rows


def _refuse_point_estimate(block: dict) -> None:
    if float(block["low"]) == float(block["high"]):
        raise SystemExit(
            "compare: refused a zero-width win rate "
            f"[{float(block['low']):.6g}, {float(block['high']):.6g}]; "
            "that is a puffer_ladder point estimate, not a Wilson interval")


# W and M are stored under the report's result names. Every other metric
# in research.METRICS is stored under its own name, with the same
# mean/low/high/n shape M uses. Welch backs the variance out of that
# interval (_var_from_interval); the behavioural block has nothing else.
_KIND_METRIC = {"win_rate": "W", "hp_differential": "M"}


def _cell(kind: str, a: dict, b: dict, metric: str | None = None) -> dict:
    ba, bb = a["results"][kind], b["results"][kind]
    metric = metric or _KIND_METRIC.get(kind, kind)
    if kind == "win_rate":
        _refuse_point_estimate(ba)
        _refuse_point_estimate(bb)
        diff, low, high, p = newcombe(_prop(ba), int(ba["n"]), _prop(bb), int(bb["n"]))
    else:
        diff, low, high, p = welch(ba, bb)
    return {
        "metric": metric,
        "a": ba, "b": bb, "diff": diff, "low": low, "high": high, "p": p,
    }


def compare_sets(arm: dict, other: dict) -> list[dict]:
    rows = []
    for key in sorted(set(arm) & set(other)):
        reason = harness_refusal(arm[key], other[key])
        if reason:
            raise SystemExit(reason)
        bot, seat = key
        # One Holm family for W, M, and every other allowed metric the
        # reports actually carry. A missing key is not a row.
        measured = [("win_rate", "W"), ("hp_differential", "M")]
        for name in sorted(research.METRICS - {"W", "M"}):
            measured.append((name, name))
        for kind, metric in measured:
            if kind not in arm[key]["results"] or kind not in other[key]["results"]:
                continue
            cell = _cell(kind, arm[key], other[key], metric)
            cell["bot"] = bot
            cell["seat"] = seat
            rows.append(cell)
    if not rows:
        raise SystemExit("compare: the two sets share no rung")
    return _finish(rows)


def _refuse_baseline_incompatible(arm: dict, baseline: dict) -> None:
    """The baseline is not a report, so harness_refusal cannot see it.
    Name the arm's harness here, or a puffer_ladder manifest fails later
    on a missing setup field and the message never says so."""
    for (bot, seat), report in sorted(arm.items()):
        name = producer(report)
        if name != "env_eval":
            raise SystemExit(f"refused: harness {name} vs baseline")
        reason = gate.check_report_compatible(report, baseline)
        if reason:
            raise SystemExit(f"refused: bot {bot} seat {seat}: {reason}")


def compare_baseline(arm: dict, baseline: dict) -> list[dict]:
    _refuse_baseline_incompatible(arm, baseline)
    # Compatible. Compare each seat to its own block.
    rows = []
    for (bot, seat), report in sorted(arm.items()):
        for kind, base_kind in (("win_rate", "W"), ("hp_differential", "M")):
            base = gate.seat_stat(baseline, base_kind, bot, seat)
            fake = {"results": {kind: base}, "harness": producer(report), "source": "ladder"}
            # seat_stat blocks use "mean" for M and "value" for W.
            cell = _cell(kind, report, fake)
            cell["bot"], cell["seat"] = bot, seat
            rows.append(cell)
    return _finish(rows)


def _table_gap(block: dict, kind: str) -> str | None:
    """A field the Newcombe/Welch table needs and this block does not have.
    low and high are named too: without them interval-above cannot run
    either, and the caller refuses."""
    if kind == "win_rate":
        if "value" not in block and "mean" not in block:
            return "value"
    elif "mean" not in block:
        return "mean"
    for key in ("low", "high", "n"):
        if key not in block:
            return key
    return None


def _point(block: dict) -> float:
    if "value" in block:
        return float(block["value"])
    if "mean" in block:
        return float(block["mean"])
    return (float(block["low"]) + float(block["high"])) / 2.0


def _interval_above_row(kind: str, metric: str, report: dict, base: dict,
                        bot: int, seat: int) -> dict:
    """gate.significantly_above, which is clause 2. better when the arm's
    whole interval lies above the baseline's, worse when it lies below."""
    cand = report["results"][kind]
    for block, side in ((cand, "arm"), (base, "baseline")):
        for key in ("low", "high"):
            if key not in block:
                raise SystemExit(
                    f"compare: random-baseline {metric} rung {bot} seat {seat} "
                    f"{side} lacks {key!r}; interval-above needs it and the "
                    "comparison table needs it")
    if gate.significantly_above(cand, base):
        verdict = "better"
    elif gate.significantly_below(cand, base):
        verdict = "worse"
    else:
        verdict = "indistinguishable"
    diff = _point(cand) - _point(base)
    p = 0.0 if verdict != "indistinguishable" else 1.0
    return {
        "metric": metric,
        "a": cand, "b": base, "diff": diff, "low": diff, "high": diff, "p": p,
        "p_adj": p, "alpha_adj": ALPHA, "low_adj": diff, "high_adj": diff,
        "bot": bot, "seat": seat, "verdict": verdict, "interval_above": True,
    }


def compare_random_baseline(arm: dict, baseline: dict) -> tuple[list[dict], list[str]]:
    """Per seat against W_by_seat / M_by_seat. A complete schema-2 block
    takes the same Newcombe/Welch family as compare_baseline. A block
    missing a field that family needs is interval-above instead, and the
    note says so. Those rows stay out of the Holm family."""
    _refuse_baseline_incompatible(arm, baseline)
    rows: list[dict] = []
    notes: list[str] = []
    statistical: list[dict] = []
    for (bot, seat), report in sorted(arm.items()):
        for kind, base_kind, metric in (("win_rate", "W", "W"), ("hp_differential", "M", "M")):
            base = gate.seat_stat(baseline, base_kind, bot, seat)
            gap = _table_gap(base, kind)
            if gap:
                row = _interval_above_row(kind, metric, report, base, bot, seat)
                notes.append(
                    f"random-baseline: {metric} rung {bot} seat {seat}: "
                    f"schema {baseline.get('schema')} block lacks {gap!r}, "
                    "which the comparison table needs; verdict is interval-above, "
                    "the same rule as gate.py clause 2")
                rows.append(row)
                continue
            fake = {"results": {kind: base}, "harness": producer(report), "source": "ladder"}
            cell = _cell(kind, report, fake)
            cell["bot"], cell["seat"] = bot, seat
            statistical.append(cell)
            rows.append(cell)
    if statistical:
        _finish(statistical)
    return rows, notes


def _fmt_block(block: dict, prop: bool) -> str:
    value = _prop(block) if prop or "value" in block else float(block["mean"])
    if prop:
        return f"{value:.3f} [{float(block['low']):.3f}, {float(block['high']):.3f}]"
    return f"{value:+.1f} [{float(block['low']):+.1f}, {float(block['high']):+.1f}]"


def cadence_of(reports: dict) -> str:
    """One cadence per set. A missing field is decision. Mixed cells are
    a refusal with no override, the same rule as gate.py."""
    reasons = gate.mixed_cadence(reports)
    if reasons:
        raise SystemExit("compare: " + reasons[0])
    return gate.report_cadence(next(iter(reports.values())))


def search_mode(report: dict) -> str:
    """Missing means the cell did not search. Task 8.1.
    setup.search_threads is not part of this identity (Task 8.1b): a
    thread count does not change the choices. Task 8.9: setup.search_honest
    is part of it. An oracle line has no honest count. Oracle against
    honest is a different experiment."""
    setup = report.get("setup") or {}
    value = setup.get("search", "off")
    if value is None or value == "" or value == "off":
        return "off"
    mode = str(value)
    honest = setup.get("search_honest")
    if honest is not None:
        mode = f"{mode} honest {int(honest)}"
        if setup.get("search_honest_proto"):
            mode = f"{mode} proto"
    return mode


def _honest_tag(mode: str) -> str:
    marker = " honest "
    if marker in mode:
        return mode.split(marker, 1)[1]
    if mode == "off":
        return "off"
    return "oracle"


def search_of(reports: dict) -> str:
    modes = {search_mode(report) for report in reports.values()}
    if len(modes) > 1:
        shown = " and ".join(sorted(modes))
        raise SystemExit(f"compare: a set mixes search {shown}")
    return next(iter(modes)) if modes else "off"


def _searching(mode: str) -> bool:
    return mode not in ("off",)


def require_same_search(left: str, right: str, allow: bool) -> None:
    """A search cell against a no-search cell is a different experiment.
    Two search budgets may still be compared. Oracle against honest, or
    two honest particle counts, need --allow-search (Task 8.9)."""
    if allow:
        return
    if _searching(left) != _searching(right):
        raise SystemExit(
            f"compare: search={left} vs search={right}. "
            "Pass --allow-search to compare a search cell against a no-search cell.")
    if _searching(left) and _honest_tag(left) != _honest_tag(right):
        raise SystemExit(
            f"compare: search={left} vs search={right}. "
            "Pass --allow-search to compare an oracle search cell against an honest one.")


def require_same_cadence(left: str, right: str, allow: bool) -> None:
    if left == right or allow:
        return
    raise SystemExit(
        f"compare: policy_cadence={left} vs policy_cadence={right}. "
        "Pass --allow-cadence-mismatch to compare across cadences.")


def print_cadence(left: str, right: str | None, allow: bool) -> None:
    if right is None:
        print(f"policy_cadence: {left}")
        return
    suffix = " (mismatch allowed)" if left != right else ""
    print(f"policy_cadence: {left} vs {right}{suffix}")


def _is_fast_ladder(members: list) -> bool:
    """A fast ladder is rungs 8 and 9 and no earlier rung. A fixture that
    only recorded rung 8 is not one."""
    rungs = {bot for _, indexed in members for bot, _seat in indexed}
    return rungs <= {8, 9} and {8, 9} <= rungs


def print_ladder_span(members_a: list, members_b: list) -> None:
    if _is_fast_ladder(members_a) or _is_fast_ladder(members_b):
        print("ladder: fast (rungs 8, 9)")


# Task 4.1b. Decision-frame policy stats. Recorded beside the table, not
# added to research.METRICS, so they never enter the Holm family.
RECORDED_METRICS = ("decision_policy_entropy", "decision_top_prob")


def _fmt_recorded(block: dict) -> str:
    return (f"{float(block['mean']):.4f} [{float(block['low']):.4f}, {float(block['high']):.4f}] "
            f"n={int(block['n'])}")


def print_recorded(members_a: list, members_b: list) -> None:
    """Print decision-frame policy stats when both cells have them. A cell
    written before the fields existed is skipped."""
    lines = []
    for bot, seat in _shared_keys(members_a, members_b):
        for name in RECORDED_METRICS:
            left = [indexed.get((bot, seat), {}).get("results", {}).get(name)
                    for _, indexed in members_a]
            right = [indexed.get((bot, seat), {}).get("results", {}).get(name)
                     for _, indexed in members_b]
            if any(block is None for block in left + right):
                continue
            if len(left) == 1 and len(right) == 1:
                lines.append(f"{bot:4d} {seat:4d} {name:<22}  {_fmt_recorded(left[0]):>32}  "
                             f"{_fmt_recorded(right[0]):>32}")
            else:
                mean_a = sum(float(block["mean"]) for block in left) / len(left)
                mean_b = sum(float(block["mean"]) for block in right) / len(right)
                lines.append(f"{bot:4d} {seat:4d} {name:<22}  seed-mean {mean_a:.4f}  "
                             f"seed-mean {mean_b:.4f}  n={len(left)}/{len(right)}")
    if not lines:
        return
    print("recorded (not in the primary family)")
    for line in lines:
        print(line)


def print_table(rows: list[dict]) -> None:
    print(f"{'rung':>4} {'seat':>4} {'stat':<22}  {'arm':>28}  {'other':>28}  "
          f"{'diff  raw, then Holm':>48}  {'p':>8}  {'p_adj':>8}  verdict")
    for row in rows:
        prop = row["metric"] == "W"
        diff = (f"{row['diff']:+.3f} [{row['low']:+.3f}, {row['high']:+.3f}] "
                f"holm [{row['low_adj']:+.3f}, {row['high_adj']:+.3f}]" if prop
                else f"{row['diff']:+.1f} [{row['low']:+.1f}, {row['high']:+.1f}] "
                f"holm [{row['low_adj']:+.1f}, {row['high_adj']:+.1f}]")
        print(f"{row['bot']:4d} {row['seat']:4d} {row['metric']:<22}  {_fmt_block(row['a'], prop):>28}  "
              f"{_fmt_block(row['b'], prop):>28}  {diff:>22}  {row['p']:.3g}  {row['p_adj']:.3g}  {row['verdict']}")


def unfinished() -> list[str]:
    refs = subprocess.run(
        ["git", "for-each-ref", "--format=%(refname:short)",
         "refs/remotes/origin/run", "refs/heads/run"],
        cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    ids = set()
    for ref in refs:
        name = ref.split("run/", 1)[-1]
        if name and name != "HEAD":
            ids.add(name)
    for path in (ROOT / "eval/runs").glob("*.json"):
        ids.add(path.stem)
    missing = []
    for run_id in sorted(ids):
        if not (ROOT / "eval/research" / run_id / "verdict.json").is_file():
            missing.append(run_id)
    return missing


def score_prediction(rows: list[dict], predicts: dict) -> str:
    metric = predicts["metric"]
    rung = predicts["rung"]
    want = predicts["direction"]
    # panel_M is two cells, one per seat. The proposal still names a rung,
    # because that field is required for every metric; the panel score
    # does not use it.
    if metric == "panel_M":
        hits = [row for row in rows if row["metric"] == "panel_M"]
        if not hits:
            raise SystemExit(
                "compare: prediction asks for panel_M, which this comparison did not measure")
    else:
        hits = [row for row in rows if row["metric"] == metric and row["bot"] == rung]
        if not hits:
            raise SystemExit(
                f"compare: prediction asks for {metric} rung {rung}, "
                "which this comparison did not measure")
    # A prediction about the policy holds when every seat that was measured
    # agrees. One seat going the other way is a failure. Finding 6 is why
    # a single seat is not enough: the asymmetry is the index, not the side.
    for row in hits:
        if row["verdict"] == "indistinguishable":
            return "failed"
        if want == "increase" and row["verdict"] != "better":
            return "failed"
        if want == "decrease" and row["verdict"] != "worse":
            return "failed"
    return "held"


def judge(run_id: str, rows: list[dict], reference: str, next_arms: list[str]) -> Path:
    proposal_path = ROOT / "eval/research" / run_id / "proposal.json"
    if not proposal_path.is_file():
        raise SystemExit(f"compare: {run_id} has no proposal to score")
    proposal = _load_json(proposal_path)
    problems = research.validate_proposal(proposal)
    if problems:
        raise SystemExit(f"compare: {run_id} proposal: " + "; ".join(problems))
    named = str(proposal["predicts"]["vs"])
    if named != reference:
        raise SystemExit(
            f"compare: prediction is vs {named!r}, this comparison is vs {reference!r}")
    live, refusal = research.manifest_lookup(run_id)
    if refusal or live is None:
        raise SystemExit(f"compare: {run_id}: {refusal}")
    prediction = score_prediction(rows, proposal["predicts"])
    held = [row for row in rows if row["verdict"] != "indistinguishable"]
    bits = [f"{row['metric']} rung {row['bot']} seat {row['seat']} {row['verdict']}" for row in held[:6]]
    text = (f"Prediction {prediction}: {proposal['predicts']['metric']} rung "
            f"{proposal['predicts']['rung']} {proposal['predicts']['direction']} vs "
            f"{proposal['predicts']['vs']}. "
            + ("; ".join(bits) if bits else "No adjusted difference.")
            + " Raw and Holm-adjusted p-values are both in the comparison this verdict was scored from.")
    if any(row.get("interval_above") for row in rows):
        text += (" Cells missing a field the comparison table needs were scored "
                 "by interval-above, the same rule as gate.py clause 2.")
    verdict = {
        "prediction": prediction,
        "interpretation": text,
        "manifest_sha256": live,
        "retroactive": False,
        "comparisons": [
            {"bot": row["bot"], "seat": row["seat"], "metric": row["metric"],
             "diff": row["diff"], "low": row["low"], "high": row["high"],
             "p": row["p"], "p_adj": row["p_adj"], "verdict": row["verdict"]}
            for row in rows
        ],
    }
    if next_arms:
        verdict["next_arms"] = list(next_arms)
    problems = research.validate_verdict(verdict)
    if problems:
        raise SystemExit("compare: verdict: " + "; ".join(problems))
    dest = proposal_path.parent / "verdict.json"
    if dest.exists():
        raise SystemExit(f"compare: {dest.relative_to(ROOT)} already exists")
    dest.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    return dest


def _expect_exit(fn, needle: str) -> None:
    try:
        fn()
    except SystemExit as exc:
        if needle not in str(exc):
            raise SystemExit(f"compare self-test: {exc} does not mention {needle!r}")
        return
    raise SystemExit(f"compare self-test: expected a refusal mentioning {needle!r}")


def _cadence_self_test() -> None:
    """A mixed directory is refused even with the override. Two cadences
    are refused unless the override is set. A missing field is decision."""
    decision = _arm_report(1.0, 0)
    frame = _arm_report(1.0, 0)
    frame["setup"] = {**frame["setup"], "policy_cadence": "frame"}
    mixed = {(8, 0): decision, (8, 1): frame}
    _expect_exit(lambda: cadence_of(mixed), "policy_cadence=")
    left = {(8, 0): frame}
    right = {(8, 0): decision}
    if cadence_of(right) != "decision" or cadence_of(left) != "frame":
        raise SystemExit("compare self-test: a missing cadence was not decision")
    _expect_exit(lambda: require_same_cadence("frame", "decision", False), "policy_cadence=")
    require_same_cadence("frame", "decision", True)
    require_same_cadence("decision", "decision", False)


def _search_self_test() -> None:
    """A missing setup.search is off. Search against off is refused
    unless --allow-search. Two search settings are allowed."""
    plain = _arm_report(1.0, 0)
    searched = _arm_report(1.0, 0)
    searched["setup"] = {**searched["setup"], "search": "4,8,32"}
    threaded = {**searched, "setup": {**searched["setup"], "search_threads": 4}}
    if search_mode(threaded) != "4,8,32":
        raise SystemExit("compare self-test: search_threads changed the search identity")
    honest = {**searched, "setup": {**searched["setup"], "search_honest": 4}}
    if search_mode(honest) != "4,8,32 honest 4":
        raise SystemExit(f"compare self-test: honest mode was {search_mode(honest)!r}")
    proto = {**honest, "setup": {**honest["setup"], "search_honest_proto": 1}}
    if search_mode(proto) != "4,8,32 honest 4 proto":
        raise SystemExit(f"compare self-test: proto mode was {search_mode(proto)!r}")
    if search_of({(8, 0): plain}) != "off":
        raise SystemExit("compare self-test: a report without search was not off")
    _expect_exit(lambda: require_same_search("off", "4,8,32", False), "search=")
    require_same_search("off", "4,8,32", True)
    require_same_search("4,8,32", "2,4,16", False)
    _expect_exit(lambda: require_same_search("4,8,32", "4,8,32 honest 4", False), "honest")
    _expect_exit(lambda: require_same_search("4,8,32 honest 4", "4,8,32 honest 8", False), "honest")
    _expect_exit(lambda: require_same_search("4,8,32 honest 4", "4,8,32 honest 4 proto", False), "proto")
    require_same_search("4,8,32 honest 4", "3,4,16 honest 4", False)
    require_same_search("4,8,32", "4,8,32 honest 4", True)
    mixed = {(8, 0): plain, (8, 1): searched}
    _expect_exit(lambda: search_of(mixed), "mixes search")


def self_test() -> None:
    """The interval and its p-value are one test, including at a boundary
    proportion. An unmeasured rung and a mismatched vs are refusals."""
    diff, low, high, p = newcombe(0.0, 498, 1.0, 498)
    if not (high < 0.0 and p < 1e-6):
        raise SystemExit(
            f"compare self-test: losing every game to a perfect rung was {diff} "
            f"[{low}, {high}] p={p}, which does not say it lost")
    cases = (
        (0.0, 1.0, 498), (1.0, 1.0, 498), (0.5, 0.5, 200),
        (0.52, 0.50, 200), (0.995, 0.960, 200), (0.0, 0.01, 20),
    )
    for p1, p2, n in cases:
        _, lo_b, hi_b, p_b = newcombe(p1, n, p2, n)
        excludes = hi_b < 0.0 or lo_b > 0.0
        if excludes != (p_b < ALPHA):
            raise SystemExit(
                f"compare self-test: Newcombe ({p1}, {p2}, n={n}) interval "
                f"[{lo_b}, {hi_b}] and p={p_b} disagree")
    if abs(_t_crit(10) - 2.228) > 0.01 or abs(_t_crit(2) - 4.303) > 0.01:
        raise SystemExit(f"compare self-test: critical t {_t_crit(10)} {_t_crit(2)}")
    if abs(_t_crit(1) - 12.706) > 0.02:
        raise SystemExit(f"compare self-test: df=1 critical t capped at {_t_crit(1)}")
    half = Z * math.sqrt(4 / 20)
    wide = Z * math.sqrt(9 / 25)
    _, _, _, welch_p = welch(
        {"mean": 10.0, "low": 10.0 - half, "high": 10.0 + half, "n": 20},
        {"mean": 12.0, "low": 12.0 - wide, "high": 12.0 + wide, "n": 25})
    if abs(welch_p - 0.01069) > 5e-4:
        raise SystemExit(f"compare self-test: Welch p={welch_p}")
    if holm([0.01, 0.02, 0.03, 0.04]) != [0.04, 0.06, 0.06, 0.06]:
        raise SystemExit(f"compare self-test: holm {holm([0.01, 0.02, 0.03, 0.04])}")
    levels = holm_alphas([0.01, 0.02, 0.03, 0.04])
    if abs(levels[0] - 0.0125) > 1e-12 or abs(levels[1] - 0.05 / 3) > 1e-12:
        raise SystemExit(f"compare self-test: holm alphas {levels}")
    family = []
    for p1, p2 in ((0.90, 0.10), (0.55, 0.45), (0.52, 0.48), (0.51, 0.49)):
        block = lambda p: {"value": p, "low": 0.0, "high": 1.0, "n": 400}
        family.append(_cell("win_rate", {"results": {"win_rate": block(p1)}},
                            {"results": {"win_rate": block(p2)}}))
    _finish(family)
    alone = _cell("win_rate",
                  {"results": {"win_rate": {"value": 0.6, "low": 0.0, "high": 1.0, "n": 200}}},
                  {"results": {"win_rate": {"value": 0.4, "low": 0.0, "high": 1.0, "n": 200}}})
    _finish([alone])
    if abs(alone["low_adj"] - alone["low"]) > 1e-9 or abs(alone["high_adj"] - alone["high"]) > 1e-9:
        raise SystemExit("compare self-test: a family of one changed the raw interval")
    point = {"value": 0.0, "low": 0.0, "high": 0.0, "n": 498}
    wide_w = {"value": 0.0, "low": 0.0, "high": 1.0, "n": 498}
    _expect_exit(
        lambda: _cell("win_rate", {"results": {"win_rate": point}}, {"results": {"win_rate": wide_w}}),
        "zero-width")
    ladder = {"harness": "puffer_ladder", "source": "box_ladder", "results": {"win_rate": point}}
    _expect_exit(lambda: compare_baseline({(0, 0): ladder}, {}), "harness puffer_ladder vs baseline")
    _expect_exit(
        lambda: score_prediction(
            [{"metric": "M", "bot": 8, "seat": 0, "verdict": "better"}],
            {"metric": "M", "rung": 5, "direction": "increase", "vs": "f7-run"}),
        "rung 5")
    row = {"metric": "M", "bot": 8, "seat": 0, "verdict": "better",
           "diff": 1.0, "low": 0.1, "high": 2.0, "p": 0.01, "p_adj": 0.01}
    _expect_exit(lambda: judge("f7-abl-hp1", [row], "baseline", []), "vs 'baseline'")
    before = (ROOT / "eval/research/f7-abl-hp1/verdict.json").read_bytes()
    _expect_exit(lambda: judge("f7-abl-hp1", [row], "f7-run", []), "already exists")
    if (ROOT / "eval/research/f7-abl-hp1/verdict.json").read_bytes() != before:
        raise SystemExit("compare self-test: an existing verdict was rewritten")
    bare = {"prediction": "held", "interpretation": "scored", "manifest_sha256": "a" * 64}
    if research.validate_verdict(bare):
        raise SystemExit("compare self-test: a verdict with no next_arms was rejected")
    if not research.validate_verdict({**bare, "next_arms": [1]}):
        raise SystemExit("compare self-test: a non-string next_arms was accepted")
    _arm_directory_self_test()
    _cadence_self_test()
    _search_self_test()
    _group_self_test()
    _random_baseline_self_test()
    _panel_self_test()
    _members_self_test()
    print("COMPARE SELF-TEST ok: a total loss is a loss; an unmeasured rung is not a failure")


def _behaviour_block(mean: float) -> dict:
    half = 0.05
    return {"mean": mean, "low": mean - half, "high": mean + half, "n": 498}


def _arm_report(mean: float, seat: int) -> dict:
    return {
        "harness": "env_eval",
        "source": "ladder",
        "opponent": {"bot": 8, "bots_md": 4},
        "setup": {"seat": seat},
        "results": {"attacks_into_block": _behaviour_block(mean)},
    }


def _arm_directory_self_test() -> None:
    """An arm id is its report directory. attacks_into_block is scored,
    not refused, and the variance is the interval's, the same as M."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="oice-compare-") as tmp:
        root = Path(tmp)
        arm = root / "f7-43-temp"
        arm.mkdir()
        (arm / "bot8-seat0.json").write_text(
            json.dumps(_arm_report(1.0, 0)) + "\n", encoding="utf-8")
        loaded = load_set("f7-43-temp", reports_root=root)
        if len(loaded) != 1 or loaded[0]["setup"]["seat"] != 0:
            raise SystemExit(f"compare self-test: arm directory resolved to {loaded!r}")
        try:
            load_set("f7-43-absent", reports_root=root)
        except SystemExit as exc:
            text = str(exc)
            if str(root / "f7-43-absent") not in text or "origin/run/f7-43-absent" not in text:
                raise SystemExit(f"compare self-test: a missing arm named one place ({text})")
        else:
            raise SystemExit("compare self-test: a missing arm id was accepted")
        # A bare id on the --vs side follows the arm's cadence when a
        # frame ladder of it exists beside the decision one.
        cadence_root = root / "cadence"
        both = cadence_root / "f7-43-temp"
        both.mkdir(parents=True)
        frame_report = _arm_report(2.0, 0)
        frame_report["setup"]["policy_cadence"] = "frame"
        (both / "bot8-seat0.json").write_text(json.dumps(frame_report) + "\n", encoding="utf-8")
        got = load_reference("f7-43-temp", "frame", reports_root=root, cadence_root=cadence_root)
        if len(got) != 1 or got[0]["results"]["attacks_into_block"]["mean"] != 2.0:
            raise SystemExit(f"compare self-test: a frame arm's bare --vs did not take the frame ladder ({got!r})")
        got = load_reference("f7-43-temp", "decision", reports_root=root, cadence_root=cadence_root)
        if len(got) != 1 or got[0]["results"]["attacks_into_block"]["mean"] != 1.0:
            raise SystemExit(f"compare self-test: a decision arm's bare --vs left the default directory ({got!r})")
        got = load_reference(str(arm), "frame", reports_root=root, cadence_root=cadence_root)
        if len(got) != 1 or got[0]["results"]["attacks_into_block"]["mean"] != 1.0:
            raise SystemExit("compare self-test: a path on the --vs side was rerouted")
    left, right = {}, {}
    for seat in (0, 1):
        left[(8, seat)] = _arm_report(1.0, seat)
        right[(8, seat)] = _arm_report(8.0, seat)
    rows = compare_sets(left, right)
    scored = [row for row in rows if row["metric"] == "attacks_into_block"]
    if len(scored) != 2:
        raise SystemExit(f"compare self-test: attacks_into_block rows were {scored}")
    try:
        prediction = score_prediction(
            rows, {"metric": "attacks_into_block", "rung": 8, "direction": "decrease"})
    except SystemExit as exc:
        raise SystemExit(f"compare self-test: a measured behavioural prediction was refused ({exc})")
    if prediction not in ("held", "failed"):
        raise SystemExit(f"compare self-test: behavioural prediction scored {prediction!r}")
    if prediction != "held":
        raise SystemExit(
            f"compare self-test: a lower attacks_into_block on both seats was {prediction}")


def split_group(spec: str) -> list[str]:
    parts = [part.strip() for part in spec.split(",")]
    if not parts or any(not part for part in parts):
        raise SystemExit(f"compare: {spec!r} is not a comma-separated group")
    return parts


def member_label(spec: str) -> str:
    if "/" in spec or spec.endswith(".json"):
        return Path(spec).name
    return spec


def _index_member(spec: str, *, follow: str | None, reports_root: Path | None,
                  cadence_root: Path | None) -> dict:
    if follow is None:
        reports = load_set(spec, reports_root=reports_root)
    else:
        reports = load_reference(
            spec, follow, reports_root=reports_root, cadence_root=cadence_root)
    return index_reports(reports)


def _refuse_group_cadence(label: str, this: str, group: str) -> None:
    raise SystemExit(
        f"compare: {label} is policy_cadence={this} and the group is policy_cadence={group}")


def _refuse_missing_step(spec: str) -> None:
    """A label with @step names a checkpoint on origin/run/<run>."""
    text = spec.strip()
    if not text or "/" in text or text.endswith(".json") or any(ch in text for ch in "*?["):
        return
    if "@" not in text and "~" not in text:
        return
    import panel as panel_tool
    panel_tool.require_checkpoint(panel_tool.parse_candidate(text))


def load_arm_group(spec: str, reports_root: Path | None = None,
                   cadence_root: Path | None = None) -> tuple[list[tuple[str, dict]], str]:
    """The --a side. The first member is load_set, so a group of one is the
    directory --a names today. Later members follow that cadence."""
    members = []
    cadence = None
    for index, part in enumerate(split_group(spec)):
        _refuse_missing_step(part)
        indexed = _index_member(
            part, follow=None if index == 0 else cadence,
            reports_root=reports_root, cadence_root=cadence_root)
        this = cadence_of(indexed)
        if cadence is None:
            cadence = this
        elif this != cadence:
            _refuse_group_cadence(member_label(part), this, cadence)
        members.append((member_label(part), indexed))
    return members, cadence


def load_vs_group(spec: str, arm_cadence: str, reports_root: Path | None = None,
                  cadence_root: Path | None = None) -> tuple[list[tuple[str, dict]], str]:
    """Every --vs member goes through load_reference. The first follows the
    arm; later members follow the group's own cadence."""
    members = []
    cadence = None
    for index, part in enumerate(split_group(spec)):
        _refuse_missing_step(part)
        follow = arm_cadence if index == 0 else cadence
        indexed = _index_member(
            part, follow=follow, reports_root=reports_root, cadence_root=cadence_root)
        this = cadence_of(indexed)
        if cadence is None:
            cadence = this
        elif this != cadence:
            _refuse_group_cadence(member_label(part), this, cadence)
        members.append((member_label(part), indexed))
    return members, cadence


def _measured() -> list[tuple[str, str]]:
    measured = [("win_rate", "W"), ("hp_differential", "M")]
    for name in sorted(research.METRICS - {"W", "M"}):
        measured.append((name, name))
    return measured


def _kind_for(metric: str) -> str:
    if metric == "W":
        return "win_rate"
    if metric == "M":
        return "hp_differential"
    return metric


def _shared_keys(members_a: list, members_b: list) -> list[tuple[int, int]]:
    keys = None
    for _, indexed in members_a + members_b:
        found = set(indexed)
        keys = found if keys is None else keys & found
    return sorted(keys) if keys else []


def _refuse_mixed_harness(members_a: list, members_b: list) -> None:
    sample = None
    for _, indexed in members_a + members_b:
        for report in indexed.values():
            if sample is None:
                sample = report
                continue
            reason = harness_refusal(sample, report)
            if reason:
                raise SystemExit(reason)


def _seed_block(values: list[float]) -> dict:
    """n is the seed count. The interval is the normal interval of the
    seed-mean SE, so _var_from_interval returns the sample variance and
    welch's denominator uses k-1."""
    k = len(values)
    mean = sum(values) / k
    if k < 2:
        return {"mean": mean, "low": mean, "high": mean, "n": k}
    var = sum((value - mean) ** 2 for value in values) / (k - 1)
    if var <= 0.0:
        return {"mean": mean, "low": mean, "high": mean, "n": k}
    stderr = math.sqrt(var / k)
    return {"mean": mean, "low": mean - Z * stderr, "high": mean + Z * stderr, "n": k}


def _attach_means(rows: list[dict], members_a: list, members_b: list) -> None:
    for row in rows:
        kind = _kind_for(row["metric"])
        key = (row["bot"], row["seat"])
        row["k_a"] = len(members_a)
        row["k_b"] = len(members_b)
        row["seed_means_a"] = [_prop(indexed[key]["results"][kind]) for _, indexed in members_a]
        row["seed_means_b"] = [_prop(indexed[key]["results"][kind]) for _, indexed in members_b]


def _compare_seed_means(members_a: list, members_b: list) -> list[dict]:
    _refuse_mixed_harness(members_a, members_b)
    keys = _shared_keys(members_a, members_b)
    rows = []
    for key in keys:
        bot, seat = key
        for kind, metric in _measured():
            if not all(kind in indexed[key]["results"] for _, indexed in members_a + members_b):
                continue
            values_a = [_prop(indexed[key]["results"][kind]) for _, indexed in members_a]
            values_b = [_prop(indexed[key]["results"][kind]) for _, indexed in members_b]
            block_a, block_b = _seed_block(values_a), _seed_block(values_b)
            diff, low, high, p = welch(block_a, block_b)
            rows.append({
                "metric": metric, "bot": bot, "seat": seat,
                "a": block_a, "b": block_b,
                "diff": diff, "low": low, "high": high, "p": p,
                "seed_welch": True,
            })
    if not rows:
        raise SystemExit("compare: the two sets share no rung")
    return _finish(rows)


def _mean_episode_block(blocks: list[dict], kind: str) -> dict:
    """The group value is the mean of the seed means. The variance is the
    mean of the episode variances, and n is one seed's episode count, so
    this is not a pooled-episode test."""
    mean = sum(_prop(block) for block in blocks) / len(blocks)
    n = int(blocks[0]["n"])
    if kind == "win_rate":
        half = sum(float(block["high"]) - float(block["low"]) for block in blocks) / (2 * len(blocks))
        return {"value": mean, "low": mean - half, "high": mean + half, "n": n}
    var = sum(_var_from_interval(block) for block in blocks) / len(blocks)
    stderr = math.sqrt(var / n) if n else 0.0
    return {"mean": mean, "low": mean - Z * stderr, "high": mean + Z * stderr, "n": n}


def _synthetic_index(members: list, keys: list[tuple[int, int]]) -> dict:
    indexed = {}
    for key in keys:
        bot, seat = key
        sample = members[0][1][key]
        results = {}
        for kind, _metric in _measured():
            if not all(kind in member[1][key]["results"] for member in members):
                continue
            blocks = [member[1][key]["results"][kind] for member in members]
            results[kind] = _mean_episode_block(blocks, kind)
        indexed[key] = {
            "harness": sample.get("harness"),
            "source": sample.get("source", "ladder"),
            "opponent": {"bot": bot, "bots_md": sample.get("opponent", {}).get("bots_md")},
            "setup": {"seat": seat},
            "results": results,
        }
    return indexed


def _compare_episode_groups(members_a: list, members_b: list) -> list[dict]:
    _refuse_mixed_harness(members_a, members_b)
    keys = _shared_keys(members_a, members_b)
    if not keys:
        raise SystemExit("compare: the two sets share no rung")
    return compare_sets(_synthetic_index(members_a, keys), _synthetic_index(members_b, keys))


def compare_groups(members_a: list, members_b: list) -> list[dict]:
    k_a, k_b = len(members_a), len(members_b)
    if k_a >= 2 and k_b >= 2:
        rows = _compare_seed_means(members_a, members_b)
    elif k_a == 1 and k_b == 1:
        rows = compare_sets(members_a[0][1], members_b[0][1])
    else:
        rows = _compare_episode_groups(members_a, members_b)
    _attach_means(rows, members_a, members_b)
    return rows


def bot_eval_text(run_id: str, lookup: dict | None) -> str:
    """Three decimals, matching the nine-seed table. None is a pool-off run.
    A manifest that cannot be read is unreadable, which is not the same word."""
    if lookup is not None:
        if run_id not in lookup:
            return "unreadable"
        value = lookup[run_id]
        return "none" if value is None else f"{float(value):.3f}"
    ref = f"origin/run/{run_id}:eval/runs/{run_id}.json"
    blob = subprocess.run(["git", "show", ref], cwd=ROOT, capture_output=True)
    if blob.returncode != 0:
        return "unreadable"
    try:
        manifest = json.loads(blob.stdout.decode())
    except json.JSONDecodeError:
        return "unreadable"
    final = manifest.get("final") or {}
    if "bot_eval_mean_perf" not in final:
        return "none"
    return f"{float(final['bot_eval_mean_perf']):.3f}"


def _sorter_line(label: str, indexed: dict, lookup: dict | None) -> str:
    cell = indexed.get((8, 0))
    block = (cell or {}).get("results", {}).get("hp_differential")
    rung = "none" if block is None else f"{float(block['mean']):+.1f}"
    return (f"seed {label}  bot_eval_mean_perf {bot_eval_text(label, lookup)}  "
            f"rung-8 M seat 0 {rung}")


def _print_group(rows: list[dict], members_a: list, members_b: list,
                 arm_cadence: str, other_cadence: str, allow: bool,
                 lookup: dict | None) -> None:
    print_cadence(arm_cadence, other_cadence, allow)
    print_ladder_span(members_a, members_b)
    k_a, k_b = len(members_a), len(members_b)
    if k_a >= 2 and k_b >= 2:
        print("Welch on seed means, k-1 df per group")
    elif not (k_a == 1 and k_b == 1):
        print("group of one: episode-level test")
    if k_a > 1 or k_b > 1:
        for label, indexed in members_a + members_b:
            print(_sorter_line(label, indexed, lookup))
    print_table(rows)
    print_recorded(members_a, members_b)


def public_rows(rows: list[dict]) -> list[dict]:
    return [{key: value for key, value in row.items() if key != "seed_welch"} for row in rows]


def emit_random_baseline(arm_spec: str, *, baseline_path: Path | None = None,
                         reports_root: Path | None = None,
                         cadence_root: Path | None = None) -> list[dict]:
    """--vs random-baseline. One arm. The baseline has no cadence of its
    own; the header names the arm's."""
    if len(split_group(arm_spec)) != 1:
        raise SystemExit("compare: random-baseline takes one arm on --a")
    members, arm_cadence = load_arm_group(arm_spec, reports_root, cadence_root)
    baseline = gate.load_baseline(baseline_path or (ROOT / "eval/baseline.json"))
    rows, notes = compare_random_baseline(members[0][1], baseline)
    print_cadence(arm_cadence, None, False)
    for note in notes:
        print(note)
    print_table(rows)
    return rows


_PANEL_FILE = re.compile(r"^(?P<member>.+)-seat(?P<seat>[01])\.json$")


def panel_report_dir(run_id: str, version: str, reports_root: Path | None = None) -> Path:
    if reports_root is None:
        return ROOT / "eval" / "panel-reports" / version / run_id
    return reports_root / version / run_id


class PanelIndex(dict):
    """(member id, seat) -> cell, plus the members summary.json says the
    panel skipped because the candidate is that member."""
    skipped: frozenset = frozenset()


def load_panel_index(run_id: str, version: str, reports_root: Path | None = None) -> dict:
    """(member id, seat) -> cell. Panel reports, not ladder cells."""
    directory = panel_report_dir(run_id, version, reports_root)
    if not directory.is_dir():
        raise SystemExit(
            f"compare: {run_id} has no panel reports ({directory})")
    indexed = PanelIndex()
    summary = directory / "summary.json"
    if summary.is_file():
        indexed.skipped = frozenset(_load_json(summary).get("skipped_members") or ())
    for path in sorted(directory.glob("*-seat*.json")):
        match = _PANEL_FILE.match(path.name)
        if match is None:
            continue
        report = _load_json(path)
        setup = report.get("setup") or {}
        member = setup.get("member") or match.group("member")
        seat = int(setup.get("seat", match.group("seat")))
        indexed[(str(member), seat)] = report
    if not indexed:
        raise SystemExit(f"compare: {directory} has no panel cells")
    return indexed


def _panel_ids(indexed: dict, seat: int) -> tuple[str, ...]:
    return tuple(sorted(member for member, this in indexed if this == seat))


def _expand_member_set(name: str, panel: str) -> list[str]:
    """@name is a list in the panel file's sets object."""
    path = ROOT / "eval" / "panel" / f"{panel}.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"compare: eval/panel/{panel}.json is not a panel file ({exc})") from None
    sets = data.get("sets") if isinstance(data, dict) else None
    if not isinstance(sets, dict) or name not in sets:
        raise SystemExit(f"compare: --members @{name} is not a set in eval/panel/{panel}.json")
    ids = sets[name]
    if not isinstance(ids, list) or not ids or any(not isinstance(item, str) or not item for item in ids):
        raise SystemExit(f"compare: --members @{name} is not a list of member ids")
    return list(ids)


def parse_panel_members(spec: str | None, panel: str | None) -> list[str] | None:
    """--members, or None when the flag is absent. @name expands a set
    from the panel file. The ids are checked against the panel file in
    emit_panel, after the version is known."""
    if spec is None:
        return None
    if not panel:
        raise SystemExit("compare: --members needs --panel")
    parts = [part.strip() for part in spec.split(",")]
    if not parts or any(not part for part in parts):
        raise SystemExit(f"compare: --members {spec!r} is not a comma-separated list")
    expanded: list[str] = []
    for part in parts:
        if part.startswith("@"):
            expanded.extend(_expand_member_set(part[1:], panel))
        else:
            expanded.append(part)
    if len(expanded) != len(set(expanded)):
        raise SystemExit("compare: --members repeats an id")
    return expanded


def _panel_member_ids(version: str) -> set[str]:
    path = ROOT / "eval" / "panel" / f"{version}.json"
    panel = panel_tool.load_panel(path)
    return {member["id"] for member in panel["members"]}


def compare_panel(members_a: list, members_b: list, *,
                  only: list[str] | None = None) -> list[dict]:
    """Two cells: panel M per seat. Each seed's value is the equal-weight
    mean of its members' M. Welch is on those seed means; Holm is over
    the two seats. only restricts the mean to those member ids."""
    if len(members_a) < 2 or len(members_b) < 2:
        raise SystemExit("compare: panel M needs at least two seeds on each side")
    seats = (0, 1)
    member_present = None
    member_total = None
    if only:
        expected = tuple(only)
        counts = []
        for label, indexed in members_a + members_b:
            for seat in seats:
                present = [member for member in expected if (member, seat) in indexed]
                skipped = getattr(indexed, "skipped", frozenset())
                missing = [member for member in expected
                           if (member, seat) not in indexed and member not in skipped]
                if missing:
                    raise SystemExit(
                        f"compare: {label} has no cell for {', '.join(missing)} at seat {seat}"
                        " and its summary.json does not skip them")
                if not present:
                    raise SystemExit(
                        f"compare: {label} has none of {', '.join(expected)} at seat {seat}")
                counts.append(len(present))
        member_present = min(counts)
        member_total = len(expected)
    else:
        expected = None
        for label, indexed in members_a + members_b:
            for seat in seats:
                found = _panel_ids(indexed, seat)
                if not found:
                    raise SystemExit(f"compare: {label} has no panel cell at seat {seat}")
                if expected is None:
                    expected = found
                elif found != expected:
                    raise SystemExit(
                        f"compare: {label} seat {seat} members {found} "
                        f"are not {expected}")
    rows = []
    for seat in seats:
        values_a = []
        values_b = []
        for _, indexed in members_a:
            here = [member for member in expected if (member, seat) in indexed]
            means = [_prop(indexed[(member, seat)]["results"]["hp_differential"])
                     for member in here]
            values_a.append(sum(means) / len(means))
        for _, indexed in members_b:
            here = [member for member in expected if (member, seat) in indexed]
            means = [_prop(indexed[(member, seat)]["results"]["hp_differential"])
                     for member in here]
            values_b.append(sum(means) / len(means))
        block_a, block_b = _seed_block(values_a), _seed_block(values_b)
        diff, low, high, p = welch(block_a, block_b)
        rows.append({
            "metric": "panel_M", "bot": 0, "seat": seat,
            "a": block_a, "b": block_b,
            "diff": diff, "low": low, "high": high, "p": p,
            "seed_welch": True,
            "k_a": len(members_a), "k_b": len(members_b),
            "seed_means_a": values_a, "seed_means_b": values_b,
            "members_present": member_present, "members_total": member_total,
        })
    return _finish(rows)


def print_panel_recorded(members_a: list, members_b: list) -> None:
    """Per-member W and M. Outside the Holm family, same words as the
    decision-frame rows."""
    ids = None
    for _, indexed in members_a + members_b:
        found = {member for member, _seat in indexed}
        ids = found if ids is None else ids & found
    lines = []
    for member in sorted(ids or []):
        for seat in (0, 1):
            if not all((member, seat) in indexed for _, indexed in members_a + members_b):
                continue
            for kind, label in (("win_rate", "W"), ("hp_differential", "M")):
                left = [indexed[(member, seat)]["results"][kind] for _, indexed in members_a]
                right = [indexed[(member, seat)]["results"][kind] for _, indexed in members_b]
                mean_a = sum(_prop(block) for block in left) / len(left)
                mean_b = sum(_prop(block) for block in right) / len(right)
                lines.append(
                    f"{member} seat {seat} {label:<22}  seed-mean {mean_a:.4f}  "
                    f"seed-mean {mean_b:.4f}")
    if not lines:
        return
    print("recorded (not in the primary family)")
    for line in lines:
        print(line)


def emit_panel(arm_spec: str, vs_spec: str, version: str, *,
               reports_root: Path | None = None,
               members: list[str] | None = None) -> list[dict]:
    if not panel_tool.known_panel_version(version):
        raise SystemExit(f"compare: unknown panel version {version!r}")
    if vs_spec == research.RANDOM_BASELINE or research.RANDOM_BASELINE in split_group(vs_spec):
        raise SystemExit("compare: panel M is not a comparison against random-baseline")
    if members:
        known = _panel_member_ids(version)
        for member in members:
            if member not in known:
                raise SystemExit(
                    f"compare: --members {member!r} is not in eval/panel/{version}.json")
    members_a = []
    members_b = []
    for part in split_group(arm_spec):
        indexed = load_panel_index(part, version, reports_root)
        members_a.append((part, indexed))
    for part in split_group(vs_spec):
        indexed = load_panel_index(part, version, reports_root)
        members_b.append((part, indexed))
    arm_cadence = cadence_of(members_a[0][1])
    other_cadence = cadence_of(members_b[0][1])
    require_same_cadence(arm_cadence, other_cadence, False)
    require_same_search(search_of(members_a[0][1]), search_of(members_b[0][1]), False)
    rows = compare_panel(members_a, members_b, only=members)
    print_cadence(arm_cadence, other_cadence, False)
    header = "Welch on seed means, k-1 df per group"
    if members:
        present = rows[0].get("members_present")
        total = rows[0].get("members_total")
        if present is not None and total is not None and present < total:
            header += f", members present {present} of {total}"
        else:
            header += ", members " + ", ".join(members)
    print(header)
    print_table(rows)
    print_panel_recorded(members_a, members_b)
    return rows


def emit_vs(arm_spec: str, vs_spec: str, *, allow: bool = False,
            allow_search: bool = False,
            reports_root: Path | None = None, cadence_root: Path | None = None,
            bot_eval: dict | None = None, baseline: Path | None = None) -> list[dict]:
    if vs_spec == research.RANDOM_BASELINE:
        return emit_random_baseline(
            arm_spec, baseline_path=baseline, reports_root=reports_root,
            cadence_root=cadence_root)
    if research.RANDOM_BASELINE in split_group(vs_spec):
        raise SystemExit(
            f"compare: {research.RANDOM_BASELINE} is the whole --vs argument, "
            "not a member of a group")
    members_a, arm_cadence = load_arm_group(arm_spec, reports_root, cadence_root)
    members_b, other_cadence = load_vs_group(vs_spec, arm_cadence, reports_root, cadence_root)
    require_same_cadence(arm_cadence, other_cadence, allow)
    require_same_search(search_of(members_a[0][1]), search_of(members_b[0][1]), allow_search)
    rows = compare_groups(members_a, members_b)
    _print_group(rows, members_a, members_b, arm_cadence, other_cadence, allow, bot_eval)
    return rows


def _capture(fn) -> str:
    buf = io.StringIO()
    old = sys.stdout
    try:
        sys.stdout = buf
        fn()
    finally:
        sys.stdout = old
    return buf.getvalue()


def _write_member(root: Path, name: str, report: dict) -> None:
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "bot8-seat0.json").write_text(json.dumps(report) + "\n", encoding="utf-8")


def _group_report(m_mean: float, *, cadence: str | None = None) -> dict:
    half = 0.01
    setup = {"seat": 0}
    if cadence is not None:
        setup["policy_cadence"] = cadence
    return {
        "harness": "env_eval",
        "source": "ladder",
        "opponent": {"bot": 8, "bots_md": 4},
        "setup": setup,
        "results": {
            "win_rate": {"value": 0.5, "low": 0.45, "high": 0.55, "n": 498},
            "hp_differential": {"mean": m_mean, "low": m_mean - half, "high": m_mean + half, "n": 498},
            "attacks_into_block": {"mean": 1.0, "low": 0.99, "high": 1.01, "n": 498},
        },
    }


def _today_table(arm_spec: str, vs_spec: str, root: Path, cadence_root: Path) -> str:
    def run() -> None:
        arm = index_reports(load_set(arm_spec, reports_root=root))
        arm_cadence = cadence_of(arm)
        other = index_reports(load_reference(
            vs_spec, arm_cadence, reports_root=root, cadence_root=cadence_root))
        other_cadence = cadence_of(other)
        require_same_cadence(arm_cadence, other_cadence, False)
        print_cadence(arm_cadence, other_cadence, False)
        print_table(compare_sets(arm, other))
    return _capture(run)


def _verdicts(text: str) -> list[str]:
    found = []
    for line in text.splitlines():
        stripped = line.lstrip()
        if stripped[:1].isdigit():
            found.append(stripped.rsplit(None, 1)[-1])
    return found


def _group_self_test() -> None:
    """A group of one matches today's table. Three identical seeds are
    indistinguishable on every stat. A shift larger than the between-seed
    spread is called; a smaller shift is not. The sorter names a fork."""
    import tempfile
    with tempfile.TemporaryDirectory(prefix="oice-compare-group-") as tmp:
        root = Path(tmp)
        cadence_root = root / "cadence"
        _write_member(root, "f7-one", _group_report(1.0))
        _write_member(cadence_root, "f7-one", _group_report(9.0, cadence="frame"))
        _write_member(root, "f7-two", _group_report(2.0))
        today = _today_table("f7-one", "f7-two", root, cadence_root)
        try:
            got = _capture(lambda: emit_vs(
                "f7-one", "f7-two", reports_root=root, cadence_root=cadence_root))
        except SystemExit as exc:
            raise SystemExit(f"compare self-test: a group of one was refused ({exc})")
        if got != today:
            raise SystemExit(
                "compare self-test: a group of one changed the table:\n"
                f"{got}\n---\n{today}")
        if "f7-one" in got and "+9.0" in got:
            raise SystemExit("compare self-test: --a followed the cadence directory")
        if "Welch on seed means" in got or "group of one:" in got or got.startswith("seed "):
            raise SystemExit(f"compare self-test: a group of one printed a group header ({got!r})")
        _write_member(root, "f7-frame", _group_report(3.0, cadence="frame"))
        _write_member(root, "f7-ref", _group_report(1.0))
        _write_member(cadence_root, "f7-ref", _group_report(4.0, cadence="frame"))
        today = _today_table("f7-frame", "f7-ref", root, cadence_root)
        got = _capture(lambda: emit_vs(
            "f7-frame", "f7-ref", reports_root=root, cadence_root=cadence_root))
        if got != today or "the frame ladder" not in got:
            raise SystemExit("compare self-test: a group of one dropped the cadence redirect")
        low = ["f7-low-a", "f7-low-b", "f7-low-c"]
        high = ["f7-high-a", "f7-fork", "f7-high-c"]
        same = ["f7-same-a", "f7-same-b", "f7-same-c"]
        for name, mean in zip(low, (0.0, 10.0, 20.0)):
            _write_member(root, name, _group_report(mean))
        for name, mean in zip(high, (100.0, 120.0, 110.0)):
            _write_member(root, name, _group_report(mean))
        for name in same:
            _write_member(root, name, _group_report(5.0))
        for name, mean in zip(("f7-near-a", "f7-near-b", "f7-near-c"), (1.0, 11.0, 21.0)):
            _write_member(root, name, _group_report(mean))
        lookup = {
            "f7-low-a": 0.950, "f7-low-b": None, "f7-low-c": 0.940,
            "f7-high-a": 0.951, "f7-fork": 0.868, "f7-high-c": 0.952,
            "f7-same-a": 0.900, "f7-same-b": 0.900, "f7-same-c": 0.900,
            "f7-near-a": 0.950, "f7-near-b": 0.950, "f7-near-c": 0.950,
        }
        identical = _capture(lambda: emit_vs(
            ",".join(same), ",".join(same), reports_root=root, cadence_root=cadence_root,
            bot_eval=lookup))
        if "Welch on seed means, k-1 df per group" not in identical:
            raise SystemExit("compare self-test: a seed group did not name its test")
        verdicts = _verdicts(identical)
        if not verdicts or any(item != "indistinguishable" for item in verdicts):
            raise SystemExit(f"compare self-test: identical seeds were called ({verdicts})")
        called = _capture(lambda: emit_vs(
            ",".join(high), ",".join(low), reports_root=root, cadence_root=cadence_root,
            bot_eval=lookup))
        m_lines = [line for line in called.splitlines()
                   if " M " in line and line.lstrip()[:1].isdigit()]
        if len(m_lines) != 1 or m_lines[0].rsplit(None, 1)[-1] == "indistinguishable":
            raise SystemExit(f"compare self-test: a shift past the seed spread was not called ({m_lines})")
        if "seed f7-fork  bot_eval_mean_perf 0.868  rung-8 M seat 0 +120.0" not in called:
            raise SystemExit(f"compare self-test: the fork seed is missing from the sorter\n{called}")
        if "seed f7-low-b  bot_eval_mean_perf none  rung-8 M seat 0 +10.0" not in called:
            raise SystemExit("compare self-test: a pool-off seed was not 'none'")
        quiet = _capture(lambda: emit_vs(
            ",".join(low), ",".join(("f7-near-a", "f7-near-b", "f7-near-c")),
            reports_root=root, cadence_root=cadence_root, bot_eval=lookup))
        m_lines = [line for line in quiet.splitlines()
                   if " M " in line and line.lstrip()[:1].isdigit()]
        if len(m_lines) != 1 or not m_lines[0].endswith("indistinguishable"):
            raise SystemExit(f"compare self-test: a shift inside the seed spread was called ({m_lines})")
        rows = compare_groups(
            [(name, index_reports(load_set(name, reports_root=root))) for name in same],
            [(name, index_reports(load_set(name, reports_root=root))) for name in same])
        if any(row["k_a"] != 3 or row["k_b"] != 3 or len(row["seed_means_a"]) != 3 for row in rows):
            raise SystemExit(f"compare self-test: seed means were not on the row ({rows[0]!r})")
        one = compare_groups(
            [("f7-one", index_reports(load_set("f7-one", reports_root=root)))],
            [("f7-two", index_reports(load_set("f7-two", reports_root=root)))])
        if any(row["k_a"] != 1 or row["k_b"] != 1 or row.get("seed_welch") for row in one):
            raise SystemExit("compare self-test: a group of one was scored as seed means")
        _write_member(root, "f7-other-cadence", _group_report(1.0, cadence="frame"))
        _expect_exit(
            lambda: load_arm_group(
                "f7-one,f7-other-cadence", reports_root=root, cadence_root=cadence_root),
            "policy_cadence=")
        mixed = _capture(lambda: emit_vs(
            ",".join(high), "f7-one", reports_root=root, cadence_root=cadence_root, bot_eval=lookup))
        if "group of one: episode-level test" not in mixed or "Welch on seed means" in mixed:
            raise SystemExit("compare self-test: a one-sided group did not fall back")
        if "decision_policy_entropy" in research.METRICS or "decision_top_prob" in research.METRICS:
            raise SystemExit("compare self-test: policy diagnostics entered the primary family")
        quiet = _capture(lambda: emit_vs(
            "f7-one", "f7-two", reports_root=root, cadence_root=cadence_root))
        if "recorded" in quiet:
            raise SystemExit("compare self-test: an old cell grew a recorded row")
        new_a = _group_report(1.0)
        new_b = _group_report(2.0)
        new_a["results"]["decision_policy_entropy"] = {"mean": 1.2, "low": 1.0, "high": 1.4, "n": 20}
        new_a["results"]["decision_top_prob"] = {"mean": 0.4, "low": 0.3, "high": 0.5, "n": 20}
        new_b["results"]["decision_policy_entropy"] = {"mean": 0.8, "low": 0.6, "high": 1.0, "n": 20}
        new_b["results"]["decision_top_prob"] = {"mean": 0.6, "low": 0.5, "high": 0.7, "n": 20}
        _write_member(root, "f8-rec-a", new_a)
        _write_member(root, "f8-rec-b", new_b)
        rows = compare_sets(
            index_reports(load_set("f8-rec-a", reports_root=root)),
            index_reports(load_set("f8-rec-b", reports_root=root)))
        if any(row["metric"] in RECORDED_METRICS for row in rows):
            raise SystemExit("compare self-test: a recorded metric entered the Holm family")
        shown = _capture(lambda: emit_vs(
            "f8-rec-a", "f8-rec-b", reports_root=root, cadence_root=cadence_root))
        if "recorded (not in the primary family)" not in shown:
            raise SystemExit("compare self-test: recorded metrics were not printed")
        if "decision_policy_entropy" not in shown or "decision_top_prob" not in shown:
            raise SystemExit("compare self-test: a recorded field was missing")
        half = _capture(lambda: emit_vs(
            "f8-rec-a", "f7-one", reports_root=root, cadence_root=cadence_root))
        if "decision_policy_entropy" in half:
            raise SystemExit("compare self-test: a missing recorded field was required")


def _baseline_report(baseline: dict, seat: int) -> dict:
    """A rung-8 cell that beats the random baseline on both W and M, with
    the setup gate.check_report_compatible requires."""
    return {
        "harness": "env_eval",
        "source": "ladder",
        "opponent": {"bot": 8, "bots_md": baseline["bots_md"]},
        "setup": {**baseline["setup"], "seat": seat},
        "results": {
            "win_rate": {"value": 0.96, "low": 0.94, "high": 0.98, "n": 498},
            "hp_differential": {"mean": 200.0, "low": 180.0, "high": 220.0, "n": 498},
        },
    }


def _git_bytes(args: list[str], data: bytes | None = None) -> str:
    import os
    env = dict(os.environ)
    env.update({
        "GIT_AUTHOR_NAME": "compare-self-test",
        "GIT_AUTHOR_EMAIL": "compare-self-test@example.com",
        "GIT_COMMITTER_NAME": "compare-self-test",
        "GIT_COMMITTER_EMAIL": "compare-self-test@example.com",
    })
    proc = subprocess.run(
        ["git", *args], cwd=ROOT, input=data, capture_output=True, env=env)
    if proc.returncode != 0:
        raise SystemExit(
            f"compare self-test: git {' '.join(args)} failed: {proc.stderr.decode()}")
    return proc.stdout.decode().strip()


def _random_baseline_self_test() -> None:
    """A complete schema-2 block matches compare_baseline. A block missing
    n is interval-above and the line says so. --judge on a fake arm whose
    predicts.vs is random-baseline writes a verdict."""
    import shutil
    import tempfile
    baseline = gate.load_baseline(ROOT / "eval/baseline.json")
    arm = {(8, seat): _baseline_report(baseline, seat) for seat in (0, 1)}
    rows, notes = compare_random_baseline(arm, baseline)
    if notes or rows != compare_baseline(arm, baseline):
        raise SystemExit(
            "compare self-test: random-baseline diverged from the baseline table "
            f"({notes!r})")
    gapped = json.loads(json.dumps(baseline))
    del gapped["W_by_seat"]["8"]["0"]["n"]
    gap_rows, gap_notes = compare_random_baseline(arm, gapped)
    seat0 = [row for row in gap_rows if row["metric"] == "W" and row["seat"] == 0]
    if (len(gap_notes) != 1 or "interval-above" not in gap_notes[0]
            or "clause 2" not in gap_notes[0] or "'n'" not in gap_notes[0]):
        raise SystemExit(f"compare self-test: a missing n said {gap_notes!r}")
    if len(seat0) != 1 or not seat0[0].get("interval_above") or seat0[0]["verdict"] != "better":
        raise SystemExit(f"compare self-test: the gapped seat was {seat0!r}")
    if any(row.get("interval_above") for row in gap_rows if row is not seat0[0]):
        raise SystemExit("compare self-test: a complete block was scored by interval-above")
    run_id = "f7-cmp-rand-self"
    dest = ROOT / "eval/research" / run_id
    ref = f"refs/remotes/origin/run/{run_id}"
    if dest.exists():
        raise SystemExit(f"compare self-test: {dest} already exists")
    probe = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", ref], cwd=ROOT, capture_output=True)
    if probe.returncode == 0:
        raise SystemExit(f"compare self-test: {ref} already exists")
    created = False
    try:
        with tempfile.TemporaryDirectory(prefix="oice-compare-rand-") as tmp:
            root = Path(tmp)
            directory = root / run_id
            directory.mkdir()
            for seat in (0, 1):
                (directory / f"bot8-seat{seat}.json").write_text(
                    json.dumps(_baseline_report(baseline, seat)) + "\n", encoding="utf-8")
            shown = _capture(lambda: emit_vs(
                run_id, research.RANDOM_BASELINE, reports_root=root))
            if "policy_cadence:" not in shown or "interval-above" in shown:
                raise SystemExit(
                    f"compare self-test: random-baseline table was\n{shown}")
            blob = _git_bytes(["hash-object", "-w", "--stdin"], b'{"self-test": true}\n')
            tree = _git_bytes(["mktree"], f"100644 blob {blob}\t{run_id}.json\n".encode())
            tree = _git_bytes(["mktree"], f"040000 tree {tree}\truns\n".encode())
            tree = _git_bytes(["mktree"], f"040000 tree {tree}\teval\n".encode())
            commit = _git_bytes(["commit-tree", tree, "-m", "compare self-test random-baseline"])
            _git_bytes(["update-ref", ref, commit])
            created = True
            proposal = {
                "hypothesis": "A fake arm beats uniform random at rung 8.",
                "predicts": {
                    "metric": "W", "rung": 8, "direction": "increase",
                    "vs": research.RANDOM_BASELINE,
                },
                "parent": "F7-002",
            }
            dest.mkdir(parents=True)
            (dest / "proposal.json").write_text(
                json.dumps(proposal, indent=2) + "\n", encoding="utf-8")
            judged = compare_random_baseline(arm, baseline)[0]
            path = judge(run_id, judged, research.RANDOM_BASELINE, [])
            written = json.loads(path.read_text(encoding="utf-8"))
            if written.get("prediction") != "held":
                raise SystemExit(
                    f"compare self-test: random-baseline prediction was {written.get('prediction')!r}")
            if research.RANDOM_BASELINE not in written.get("interpretation", ""):
                raise SystemExit("compare self-test: the verdict does not name random-baseline")
    finally:
        if created:
            subprocess.run(["git", "update-ref", "-d", ref], cwd=ROOT, capture_output=True)
        if dest.exists():
            shutil.rmtree(dest)


def _panel_cell(member: str, seat: int, m_mean: float) -> dict:
    return {
        "harness": "env_eval",
        "source": "panel",
        "setup": {
            "seat": seat, "panel": "v1", "member": member, "policy_cadence": "frame",
        },
        "results": {
            "win_rate": {"value": 0.5, "low": 0.45, "high": 0.55, "n": 498},
            "hp_differential": {
                "mean": m_mean, "low": m_mean - 1.0, "high": m_mean + 1.0, "n": 498,
            },
        },
    }


def _panel_self_test() -> None:
    """Two seeds, two members, numbers computed by hand. Identical groups
    are indistinguishable. panel_M holds on both seats even when the
    proposal's rung is 8. Recorded rows name the members and stay out of
    the family."""
    import tempfile
    # a1 seat 0: members 100 and 200 -> 150. a2: 110 and 210 -> 160. mean 155.
    # seat 1: a1 10 and 30 -> 20. a2 12 and 32 -> 22. mean 21.
    left = {
        "a1": {("m-alpha", 0): 100.0, ("m-beta", 0): 200.0,
               ("m-alpha", 1): 10.0, ("m-beta", 1): 30.0},
        "a2": {("m-alpha", 0): 110.0, ("m-beta", 0): 210.0,
               ("m-alpha", 1): 12.0, ("m-beta", 1): 32.0},
    }
    with tempfile.TemporaryDirectory(prefix="oice-compare-panel-") as tmp:
        root = Path(tmp)
        for name, cells in left.items():
            for side in (name, "b-" + name):
                directory = root / "v1" / side
                directory.mkdir(parents=True)
                for (member, seat), mean in cells.items():
                    (directory / f"{member}-seat{seat}.json").write_text(
                        json.dumps(_panel_cell(member, seat, mean)) + "\n", encoding="utf-8")
        rows = compare_panel(
            [(name, load_panel_index(name, "v1", root)) for name in ("a1", "a2")],
            [(name, load_panel_index(name, "v1", root)) for name in ("b-a1", "b-a2")])
        if len(rows) != 2 or [row["metric"] for row in rows] != ["panel_M", "panel_M"]:
            raise SystemExit(f"compare self-test: panel family was {rows!r}")
        if [row["seat"] for row in rows] != [0, 1]:
            raise SystemExit(f"compare self-test: panel seats were {[row['seat'] for row in rows]}")
        seat0, seat1 = rows
        if seat0["seed_means_a"] != [150.0, 160.0] or abs(seat0["a"]["mean"] - 155.0) > 1e-9:
            raise SystemExit(f"compare self-test: seat 0 panel M was {seat0!r}")
        if seat1["seed_means_a"] != [20.0, 22.0] or abs(seat1["a"]["mean"] - 21.0) > 1e-9:
            raise SystemExit(f"compare self-test: seat 1 panel M was {seat1!r}")
        if any(row["diff"] != 0.0 or row["verdict"] != "indistinguishable" for row in rows):
            raise SystemExit(f"compare self-test: identical panel groups were called ({rows})")
        shown = _capture(lambda: emit_panel("a1,a2", "b-a1,b-a2", "v1", reports_root=root))
        if "recorded (not in the primary family)" not in shown:
            raise SystemExit(f"compare self-test: panel recorded rows were missing\n{shown}")
        if "m-alpha" not in shown or "m-beta" not in shown:
            raise SystemExit(f"compare self-test: panel recorded rows omit a member\n{shown}")
        family_lines = [line for line in shown.splitlines() if "panel_M" in line and line.lstrip()[:1].isdigit()]
        if len(family_lines) != 2:
            raise SystemExit(f"compare self-test: panel table was not two cells\n{shown}")
    try:
        emit_panel("no-such-v2-a", "no-such-v2-b", "v2")
    except SystemExit as exc:
        text = str(exc)
        if "unknown panel version" in text or "v2" not in text:
            raise SystemExit(f"compare self-test: panel v2 said {exc}")
    else:
        raise SystemExit("compare self-test: missing v2 reports were accepted")
    held = score_prediction(
        [{"metric": "panel_M", "bot": 8, "seat": 0, "verdict": "better"},
         {"metric": "panel_M", "bot": 8, "seat": 1, "verdict": "better"}],
        {"metric": "panel_M", "rung": 8, "direction": "increase", "vs": "other"})
    if held != "held":
        raise SystemExit(f"compare self-test: panel_M on both seats was {held!r}")
    failed = score_prediction(
        [{"metric": "panel_M", "bot": 0, "seat": 0, "verdict": "better"},
         {"metric": "panel_M", "bot": 0, "seat": 1, "verdict": "worse"}],
        {"metric": "panel_M", "rung": 8, "direction": "increase", "vs": "other"})
    if failed != "failed":
        raise SystemExit(f"compare self-test: a split panel_M was {failed!r}")


def _write_panel_run(root: Path, version: str, name: str, cells: dict) -> None:
    directory = root / version / name
    directory.mkdir(parents=True)
    for (member, seat), mean in cells.items():
        (directory / f"{member}-seat{seat}.json").write_text(
            json.dumps(_panel_cell(member, seat, mean)) + "\n", encoding="utf-8")


def _members_self_test() -> None:
    """Two fake groups. panel_M over bot8 and bot9 ignores a third member.
    The header names that subset. A seed missing some of those members is
    averaged over the members it has, and the header names that count.
    An unknown id and --members without --panel are refused. The
    unrestricted header is unchanged."""
    import tempfile
    # Subset seat 0: a1 (100+200)/2 = 150, a2 (110+210)/2 = 160.
    # Seat 1: a1 (10+30)/2 = 20, a2 (12+32)/2 = 22.
    # The third member would pull seat 0 to (100+200+1000)/3.
    wide = {
        "ma1": {
            ("bot8", 0): 100.0, ("bot9", 0): 200.0, ("ctrlfix-s73", 0): 1000.0,
            ("bot8", 1): 10.0, ("bot9", 1): 30.0, ("ctrlfix-s73", 1): 0.0,
        },
        "ma2": {
            ("bot8", 0): 110.0, ("bot9", 0): 210.0, ("ctrlfix-s73", 0): 1000.0,
            ("bot8", 1): 12.0, ("bot9", 1): 32.0, ("ctrlfix-s73", 1): 0.0,
        },
    }
    with tempfile.TemporaryDirectory(prefix="oice-compare-members-") as tmp:
        root = Path(tmp)
        for name, cells in wide.items():
            _write_panel_run(root, "v1", name, cells)
            _write_panel_run(root, "v1", "b-" + name, cells)
        subset = ["bot8", "bot9"]
        rows = compare_panel(
            [(name, load_panel_index(name, "v1", root)) for name in ("ma1", "ma2")],
            [(name, load_panel_index(name, "v1", root)) for name in ("b-ma1", "b-ma2")],
            only=subset)
        seat0, seat1 = rows
        if seat0["seed_means_a"] != [150.0, 160.0] or abs(seat0["a"]["mean"] - 155.0) > 1e-9:
            raise SystemExit(f"compare self-test: subset seat 0 was {seat0!r}")
        if seat1["seed_means_a"] != [20.0, 22.0] or abs(seat1["a"]["mean"] - 21.0) > 1e-9:
            raise SystemExit(f"compare self-test: subset seat 1 was {seat1!r}")
        if seat0["seed_means_b"] != [150.0, 160.0] or seat1["seed_means_b"] != [20.0, 22.0]:
            raise SystemExit(f"compare self-test: subset reference means were {rows!r}")
        full = compare_panel(
            [(name, load_panel_index(name, "v1", root)) for name in ("ma1", "ma2")],
            [(name, load_panel_index(name, "v1", root)) for name in ("b-ma1", "b-ma2")])
        full_mean = (((100.0 + 200.0 + 1000.0) / 3) + ((110.0 + 210.0 + 1000.0) / 3)) / 2
        if abs(full[0]["a"]["mean"] - full_mean) > 1e-9:
            raise SystemExit(f"compare self-test: unrestricted panel M dropped a member ({full[0]!r})")
        shown = _capture(lambda: emit_panel(
            "ma1,ma2", "b-ma1,b-ma2", "v1", reports_root=root, members=subset))
        if "Welch on seed means, k-1 df per group, members bot8, bot9" not in shown:
            raise SystemExit(f"compare self-test: the members header was missing\n{shown}")
        plain = _capture(lambda: emit_panel(
            "ma1,ma2", "b-ma1,b-ma2", "v1", reports_root=root))
        welch = [line for line in plain.splitlines() if line.startswith("Welch")]
        if welch != ["Welch on seed means, k-1 df per group"]:
            raise SystemExit(f"compare self-test: unrestricted header changed ({welch})")
        held = {
            ("bot8", 0): 1.0, ("bot9", 0): 2.0,
            ("bot8", 1): 3.0, ("bot9", 1): 4.0,
        }
        _write_panel_run(root, "v1", "held-a", held)
        _write_panel_run(root, "v1", "held-b", held)
        narrowed = compare_panel(
            [("ma1", load_panel_index("ma1", "v1", root)),
             ("held-a", load_panel_index("held-a", "v1", root))],
            [("b-ma1", load_panel_index("b-ma1", "v1", root)),
             ("held-b", load_panel_index("held-b", "v1", root))],
            only=["bot8"])
        if narrowed[0]["seed_means_a"] != [100.0, 1.0]:
            raise SystemExit(
                f"compare self-test: a one-member subset was {narrowed[0]['seed_means_a']}")
        _expect_exit(
            lambda: emit_panel(
                "ma1,ma2", "b-ma1,b-ma2", "v1", reports_root=root, members=["not-a-member"]),
            "not in eval/panel/v1.json")
        gap = dict(wide["ma1"])
        del gap[("bot9", 0)]
        _write_panel_run(root, "v1", "gap", gap)
        _expect_exit(
            lambda: compare_panel(
                [("ma1", load_panel_index("ma1", "v1", root)),
                 ("gap", load_panel_index("gap", "v1", root))],
                [("b-ma1", load_panel_index("b-ma1", "v1", root)),
                 ("b-ma2", load_panel_index("b-ma2", "v1", root))],
                only=subset),
            "does not skip them")
        (root / "v1" / "gap" / "summary.json").write_text(
            json.dumps({"skipped_members": ["bot9"]}), encoding="utf-8")
        gapped = compare_panel(
            [("ma1", load_panel_index("ma1", "v1", root)),
             ("gap", load_panel_index("gap", "v1", root))],
            [("b-ma1", load_panel_index("b-ma1", "v1", root)),
             ("b-ma2", load_panel_index("b-ma2", "v1", root))],
            only=subset)
        if gapped[0]["seed_means_a"] != [150.0, 100.0]:
            raise SystemExit(
                f"compare self-test: a short member list was {gapped[0]['seed_means_a']}")
        if gapped[0]["members_present"] != 1 or gapped[0]["members_total"] != 2:
            raise SystemExit(
                f"compare self-test: members present was {gapped[0]['members_present']}")
        shown = _capture(lambda: emit_panel(
            "ma1,gap", "b-ma1,b-ma2", "v1", reports_root=root, members=subset))
        if "members present 1 of 2" not in shown:
            raise SystemExit(f"compare self-test: the present-count header was missing\n{shown}")
    _expect_exit(lambda: parse_panel_members("bot8", None), "--members needs --panel")
    _expect_exit(lambda: parse_panel_members("bot8,bot8", "v1"), "repeats")
    _expect_exit(lambda: parse_panel_members("", "v1"), "not a comma-separated list")
    _expect_exit(lambda: parse_panel_members("bot8,", "v1"), "not a comma-separated list")
    held_out = [
        "exp-s93", "v3-g999-s76", "league-s78",
        "g999-s75", "g999-s78", "v3ref-s77", "mix50-s77",
    ]
    if parse_panel_members("@held_out", "v4") != held_out:
        raise SystemExit("compare self-test: @held_out did not expand from panel v4")
    if parse_panel_members("bot8,bot9", "v4") != ["bot8", "bot9"]:
        raise SystemExit("compare self-test: a literal member list was rewritten")
    _expect_exit(lambda: parse_panel_members("@missing", "v4"), "@missing")
    _fast_ladder_self_test()


def _fast_ladder_self_test() -> None:
    """A copy of s10-s73 with only rungs 8 and 9 matches the full copy's
    rung 8 rows against the reference group, and those cells' setup
    blocks are the full ladder's."""
    arm = "s10-botleague-d8-s73"
    reference = [
        "s3-obsv3-d8-s73", "s3-obsv3-d8-s75", "s3-obsv3-d8-s76",
        "s4-v3ref-d8-s77", "s4-v3ref-d8-s78",
    ]
    vs = ",".join(reference)
    source = ROOT / "eval/reports/f7"
    if not (source / arm / "bot8-seat0.json").is_file():
        raise SystemExit(f"compare self-test: {source / arm} has no rung 8 cell")

    def _emitted(reports_root: Path | None = None) -> tuple[str, list[dict]]:
        buf = io.StringIO()
        old = sys.stdout
        sys.stdout = buf
        try:
            rows = emit_vs(arm, vs, reports_root=reports_root)
        finally:
            sys.stdout = old
        return buf.getvalue(), public_rows(rows)

    full_text, full_public = _emitted()
    full_rows = [row for row in full_public if row["bot"] == 8]
    with tempfile.TemporaryDirectory(prefix="oice-fast-ladder-") as tmp:
        root = Path(tmp)
        fast = root / arm
        fast.mkdir()
        for bot in (8, 9):
            for seat in (0, 1):
                name = f"bot{bot}-seat{seat}.json"
                shutil.copy2(source / arm / name, fast / name)
                full_setup = json.loads((source / arm / name).read_text(encoding="utf-8"))["setup"]
                copied = json.loads((fast / name).read_text(encoding="utf-8"))["setup"]
                if copied != full_setup:
                    raise SystemExit(f"compare self-test: {name} setup differs from the full ladder")
        for member in reference:
            shutil.copytree(source / member, root / member)
        fast_text, fast_public = _emitted(root)
    fast_rows = [row for row in fast_public if row["bot"] == 8]
    # Holm's adjusted interval depends on how many cells are in the family.
    # The fast ladder's family is rungs 8 and 9. The Welch itself is the
    # unadjusted row.
    welch_keys = (
        "metric", "bot", "seat", "diff", "low", "high", "p",
        "seed_means_a", "seed_means_b", "a", "b", "verdict")

    def _welch(rows: list[dict]) -> list[dict]:
        return [{key: row[key] for key in welch_keys} for row in rows]

    if "ladder: fast (rungs 8, 9)" not in fast_text:
        raise SystemExit(f"compare self-test: fast header missing\n{fast_text}")
    if "ladder: fast" in full_text:
        raise SystemExit("compare self-test: the full ladder printed a fast header")
    if _welch(fast_rows) != _welch(full_rows):
        raise SystemExit(
            f"compare self-test: rung 8 Welch differed\n{_welch(fast_rows)}\n{_welch(full_rows)}")
    if any(row["bot"] < 8 for row in fast_public):
        raise SystemExit("compare self-test: a fast ladder compared a rung below 8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--a", help="report file, directory, glob, run id, or a comma-separated group")
    parser.add_argument("--vs", help="the other report set, a run id, a comma-separated group, or random-baseline")
    parser.add_argument("--panel", default=None,
                        help="compare eval/panel-reports/<version>/<id> instead of ladder cells")
    parser.add_argument("--members", default=None,
                        help="with --panel, restrict panel_M to these member ids")
    parser.add_argument("--vs-baseline", action="store_true")
    parser.add_argument("--baseline", type=Path, default=ROOT / "eval/baseline.json")
    parser.add_argument("--allow-cadence-mismatch", action="store_true",
                        help="compare two sets whose policy_cadence differs; a mixed set is still refused")
    parser.add_argument("--allow-search", action="store_true",
                        help="compare a search cell against a no-search cell")
    parser.add_argument("--json", action="store_true", help="print the machine-readable rows")
    parser.add_argument("--unfinished", action="store_true",
                        help="manifests with no eval/research/<id>/verdict.json")
    parser.add_argument("--judge", help="score this run's proposal and write its verdict")
    parser.add_argument("--next-arm", action="append", default=None,
                        help="a follow-up arm to record in the verdict; repeatable")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.unfinished:
        missing = unfinished()
        for run_id in missing:
            print(run_id)
        print(f"{len(missing)} unfinished")
        return
    members = parse_panel_members(args.members, args.panel)
    if not args.a:
        parser.error("pass --a, or --unfinished")
    if args.vs_baseline:
        if len(split_group(args.a)) != 1:
            parser.error("--vs-baseline takes one arm on --a")
        arm = index_reports(load_set(args.a))
        arm_cadence = cadence_of(arm)
        baseline = gate.load_baseline(args.baseline)
        rows = compare_baseline(arm, baseline)
        print_cadence(arm_cadence, None, False)
        print_table(rows)
    elif args.vs:
        if args.panel:
            rows = emit_panel(args.a, args.vs, args.panel, members=members)
        else:
            rows = emit_vs(args.a, args.vs, allow=args.allow_cadence_mismatch,
                           allow_search=args.allow_search, baseline=args.baseline)
    else:
        parser.error("pass --vs or --vs-baseline")
    if args.json:
        print(json.dumps(public_rows(rows), indent=2, default=float))
    if args.judge:
        reference = "baseline" if args.vs_baseline else args.vs
        path = judge(args.judge, rows, reference, args.next_arm or [])
        print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
