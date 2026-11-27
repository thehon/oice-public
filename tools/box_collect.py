#!/usr/bin/env python3
"""F7 Task 5b (D8): the collection script that runs on the box after a
launch finishes. It parses the captured console for the dashboard's final
numbers, picks the checkpoints worth keeping, writes their sidecars and
sha256s, builds a run manifest (tools/run_manifest.py), and commits the
result to a `run/<run_id>` branch. Tested here against fabricated inputs
so the untested step on box day is "run this command", not "get a six-flag
invocation right for the first time at an hourly rate" (D8).

Transport is git, not scp (D8): this script does the commit itself and
pushes by default (M2) -- the push is the backup, and an instance that dies
between the shakedown and the run should cost setup time, not data. Pass
--no-push for the rare local-only case.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import panel as panel_tool  # noqa: E402  (sys.path must be set first)
import run_manifest  # noqa: E402

# pufferl.cu's puf_dashboard_print wraps every cell in SGR color codes and
# repositions the cursor with \033[H each redraw (2200-2210); this strips
# both so the row/column text below can be matched with plain regexes.
ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[a-zA-Z]")

# env/ocean/fice/fice.h puf_log -- the exact set of keys the env logs, each
# printed by pufferl.cu as "env/<key>" with the prefix stripped.
# gas_level is PHASE8.md Task B1, the level at episode end.
# An explicit allowlist, not a generic "\S+ <number>" scan: the dashboard's
# header/stats/loss cells (Env, Params, Steps, Epoch, Uptime, To go, Train,
# Model, Copy, policy, value, entropy, kl, ...) would otherwise match the
# same shape and pollute `final` with numbers from the wrong column.
ENV_KEYS = (
    "perf", "score", "episode_return", "episode_length", "policy_0_score",
    "policy_1_score", "draw_rate", "entropy_in_range", "attacks_into_block",
    "mean_distance", "fireballs_per_round", "time_cornered",
    "attacks_landed_per_round", "gas_level",
)
ENV_ROW_RE = re.compile(
    r"\b(" + "|".join(sorted(ENV_KEYS, key=len, reverse=True)) + r")\b"
    r"\s+(-?[\d.]+(?:[eE][+-]?\d+)?)"
)

# pufferl.cu:2270-2321 -- "Params" and "SPS" are header/row labels followed
# by a dash_abbrev'd value ("851.2K", "630.6K") with no other cell between
# the label and the value once ANSI is stripped.
HEADER_RE = re.compile(r"\b(Params|SPS)\b\s+([\d.]+[KMBT]?)\b")

# pufferl.cu:3328 and :3337 -- plain printfs, not part of the redrawn
# dashboard, so they need no ANSI-stripping. :3328 prints once per ladder rung
# (M1: structured per-opponent results, worth keeping alongside mean_perf);
# :3337 prints once per bot-ladder pass.
BOT_EVAL_POLICY_RE = re.compile(r"^bot_eval policy=(-?\d+) games=(\d+) perf=([\-\d.eE+]+)", re.MULTILINE)
BOT_EVAL_RE = re.compile(r"bot_eval mean_perf=([\-\d.eE+]+)")

# Losses column, left to right as the dashboard prints it. The four Task
# 5.2a rows are absent from a console captured before that patch; a frame
# simply omits them. Longer labels first so old_kl is not read as kl.
TRAIN_KEYS = (
    "policy", "value", "entropy", "old_kl", "kl", "clipfrac",
    "grad_norm", "grad_clip", "ret_mean", "ret_std",
    "n_decision_frac", "entropy_decision", "decision_fallback",
)
TRAIN_ROW_RE = re.compile(
    r"\b(" + "|".join(sorted(TRAIN_KEYS, key=len, reverse=True)) + r")"
    r"\s+(-?[\d.]+(?:[eE][+-]?\d+)?)"
)
EPOCH_RE = re.compile(r"\bEpoch\b\s+(\d+)")
STEPS_RE = re.compile(r"\bSteps\b\s+([\d.]+[KMBT]?)")

# M1: run_train's post-training bot ladder calls eval_loop per rung
# (pufferl.cu:3326), and eval_loop prints its own dashboard frames carrying
# the same env/* keys whenever verbose (pufferl.cu:2880, :2893). Those frames
# come after training in the capture, so the first "bot_eval policy=" line is
# the boundary past which env/* and header cells belong to the ladder, not to
# training -- parsing past it silently records the policy's numbers against
# the *last rung* as the run's final training metrics (found in review, not
# by testing: the fabricated fixture below never had a ladder in it).
# Not anchored. A TTY capture prefixes the printf with the dashboard's
# cursor-show sequence (\x1b[J\x1b[?2026l), so ^ only matches after ANSI
# is stripped, and a raw cut would start one rung late.
LADDER_BOUNDARY_RE = re.compile(r"bot_eval policy=")

REQUIRED_FINAL_KEYS = ("entropy_in_range", "episode_length", "perf", "SPS", "Params")


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


def _unabbrev(token: str) -> float:
    """Reverses pufferl.cu's dash_abbrev (pufferl.cu:2164-2172): "851.2K" -> 851200.0."""
    match = re.match(r"^(-?[\d.]+)([KMBT]?)$", token)
    if not match:
        raise ValueError(f"not a dash_abbrev token: {token!r}")
    mult = {"": 1.0, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}
    return float(match.group(1)) * mult[match.group(2)]


def _step_value(token: str) -> int | float:
    value = _unabbrev(token)
    if value.is_integer():
        return int(value)
    return value


def _dashboard_frames(raw: str) -> list[str]:
    """One dashboard redraw each. A TTY capture homes the cursor between
    frames; a pipe prints them one after another, each opening with the
    top rule."""
    if "\x1b[H" in raw:
        parts = re.split(r"\x1b\[H", raw)
    else:
        parts = re.split(r"(?=╭)", raw)
    return [part for part in parts if part.strip()]


def _train_row(frame: str) -> dict | None:
    found: dict[str, float] = {}
    for key, value in TRAIN_ROW_RE.findall(frame):
        found[key] = float(value)
    if not found:
        return None
    steps = STEPS_RE.findall(frame)
    epochs = EPOCH_RE.findall(frame)
    if not steps or not epochs:
        return None
    row: dict = {"step": _step_value(steps[-1]), "epoch": int(epochs[-1])}
    for key in TRAIN_KEYS:
        if key in found:
            row[key] = found[key]
    return row


def train_curve_jsonl(rows: list[dict]) -> str:
    return "".join(json.dumps(row, ensure_ascii=True) + "\n" for row in rows)


def _parse_console(text: str) -> tuple[dict, list[dict]]:
    """final, and one train-curve row per dashboard frame before the ladder.

    A console with no Losses column still parses. final["train"] is then
    absent, not an empty object, and the curve is empty."""
    raw_boundary = LADDER_BOUNDARY_RE.search(text)
    raw_training = text[:raw_boundary.start()] if raw_boundary else text
    training_text = strip_ansi(raw_training)
    clean = strip_ansi(text)

    final: dict = {}
    for line in training_text.splitlines():
        for label, value in HEADER_RE.findall(line):
            final[label] = _unabbrev(value)
        for key, value in ENV_ROW_RE.findall(line):
            final[key] = float(value)

    curve = []
    for part in _dashboard_frames(raw_training):
        row = _train_row(strip_ansi(part))
        if row:
            curve.append(row)
    if curve:
        final["train"] = {key: curve[-1][key] for key in TRAIN_KEYS if key in curve[-1]}

    ladder = {
        int(policy): {"games": int(games), "perf": float(perf)}
        for policy, games, perf in BOT_EVAL_POLICY_RE.findall(clean)
    }
    if ladder:
        final["bot_ladder"] = ladder

    bot_eval = BOT_EVAL_RE.findall(clean)
    if bot_eval:
        final["bot_eval_mean_perf"] = float(bot_eval[-1])

    missing = [key for key in REQUIRED_FINAL_KEYS if key not in final]
    if missing:
        raise SystemExit(
            f"console capture has no final value for {missing} -- "
            "check the capture covers the run's last dashboard redraw, "
            "before any bot-ladder pass"
        )
    return final, curve


def parse_console(text: str) -> dict:
    """Extracts the dashboard's final numbers from a captured console
    (`script -f` / `tmux pipe-pane`, Task 6). The dashboard redraws over
    itself every epoch, so a capture holds every frame concatenated end to
    end; keeping only the LAST match for each recognised field is what
    makes that give the screen's final state, regardless of how many
    frames were printed or how the terminal reflowed between them.

    Training ends where the bot ladder begins (M1): env/* and header cells,
    and the Losses column, are only trusted from the text before the first
    "bot_eval policy=" line, so a ladder that reuses the dashboard doesn't
    overwrite the run's final training numbers with its last rung's.
    final["train"] is that last training frame's Losses column."""
    final, _curve = _parse_console(text)
    return final


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    result = subprocess.run(cmd, cwd=ROOT, text=True, **kwargs)
    if result.returncode != 0:
        err = (result.stderr or "").rstrip()
        message = f"command failed ({result.returncode}): {' '.join(cmd)}"
        if err:
            message = f"{message}\n{err}"
        raise SystemExit(message)
    return result


def current_branch() -> str:
    """The ref to come back to. A pinned checkout is detached, so there is
    no branch name; the commit is the ref, and returning to it stays detached."""
    shown = subprocess.run(["git", "branch", "--show-current"], cwd=ROOT,
                            capture_output=True, text=True, check=True).stdout.strip()
    if shown:
        return shown
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout.strip()
    if not head:
        raise SystemExit("box_collect: HEAD could not be read")
    return head


def select_checkpoints(checkpoint_dir: Path, keep: list[str] | None) -> list[Path]:
    found = sorted(p for p in checkpoint_dir.glob("*.bin") if not p.name.endswith(".train.bin"))
    names = [path.name for path in found]
    known = panel_tool.live_checkpoint_names(names) + panel_tool.ema_checkpoint_names(names)
    bins = [path for path in found if path.name in set(known)]
    if not bins:
        raise SystemExit(f"no *.bin in {checkpoint_dir}")
    # M3: no default. checkpoint_interval=95 against ~1907 epochs writes ~21
    # files; keeping too many costs ~60MB of permanent history, keeping too
    # few costs another box day discovered after this one is destroyed. Those
    # risks aren't symmetric, so guessing (e.g. "just the final one") is the
    # wrong failure mode -- refuse and make the caller name the final
    # checkpoint, the shakedown's, and the milestones eval_match.py compares
    # (Task 9 point 2; about five files).
    if not keep:
        available = ", ".join(p.name for p in bins)
        raise SystemExit(
            "--keep is required -- name the final checkpoint, the shakedown's, "
            "and the milestones eval_match.py will compare (Task 9 point 2); "
            f"available in {checkpoint_dir}: {available}"
        )
    chosen = []
    by_name = {p.name: p for p in bins}
    for name in keep:
        if name not in by_name:
            raise SystemExit(f"--keep names {name!r}, not present in {checkpoint_dir}")
        chosen.append(by_name[name])
    return chosen


AGREE_NAMES = ("gpu_actions.jsonl", "gpu_actions_bf16.jsonl")


def agree_followup(run_id: str, agree: Path, push: bool, remote: str,
                   bf16: Path | None = None) -> None:
    """Commit the agreement captures onto an existing run/<id>. The
    checkpoint commit is already pushed; this one is only the captures.

    capture_agreement writes FICE_AGREE straight into eval/runs/<id>/.
    That path is `agree` (the float32 file) and, when present, `bf16`.
    Copying a file onto itself raises SameFileError, which is what every
    collected arm of the box day recorded. Hash and commit the files
    where they sit. Both names go in SHA256SUMS."""
    captures = [agree] if bf16 is None else [agree, bf16]
    for capture in captures:
        if not capture.is_file():
            raise SystemExit(f"missing agreement capture {capture}")
        if capture.name not in AGREE_NAMES:
            raise SystemExit(f"agreement capture {capture.name} is not a capture file")
    branch = f"run/{run_id}"
    if subprocess.run(["git", "rev-parse", "--verify", branch], cwd=ROOT,
                      capture_output=True).returncode != 0:
        raise SystemExit(f"no {branch} to attach the capture to")
    start_branch = current_branch()
    run(["git", "checkout", branch])
    stage_t0 = time.monotonic()
    try:
        out_dir = ROOT / "eval/runs" / run_id
        rels = []
        for capture in captures:
            if capture.parent.resolve() != out_dir.resolve():
                raise SystemExit(f"agreement capture {capture} is not already in {out_dir}")
            rels.append(capture.relative_to(ROOT).as_posix())
        sums_path = out_dir / "SHA256SUMS"
        kept = []
        if sums_path.exists():
            for line in sums_path.read_text(encoding="utf-8").splitlines(True):
                stripped = line.strip()
                parts = stripped.split(None, 1)
                path = parts[1] if len(parts) == 2 else ""
                if path in rels:
                    continue
                kept.append(line if line.endswith("\n") else line + "\n")
        for capture, rel in zip(captures, rels):
            digest = hashlib.sha256(capture.read_bytes()).hexdigest()
            kept.append(f"{digest}  {rel}\n")
        sums_path.write_text("".join(kept), encoding="utf-8")
        added = [*(str(capture.relative_to(ROOT)) for capture in captures),
                 str(sums_path.relative_to(ROOT))]
        if record_followup_stage(run_id, "agreement", stage_t0, time.monotonic(), "ok"):
            added.append(f"eval/runs/{run_id}.json")
        run(["git", "add", *added])
        staged = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode != 0
        names = " ".join(capture.name for capture in captures)
        if staged:
            commit_result = run(
                ["git", "commit", "-m", f"run {run_id}: {names}"],
                capture_output=True)
            print(commit_result.stdout)
        else:
            print(f"nothing to commit -- {branch} already has this capture")
        if push:
            run(["git", "push", "-u", remote, branch])
    finally:
        run(["git", "checkout", start_branch])
    print(f"wrote {' '.join(rels)} on branch {branch}"
          + (" (pushed)" if push else " (not pushed -- --no-push was given)"))


def _ensure_run_branch(run_id: str) -> str:
    """The local run/<id> the follow-up commits onto. A box that only
    fetched origin/run/<id> gets a local branch at that tip."""
    branch = f"run/{run_id}"
    if subprocess.run(["git", "rev-parse", "--verify", branch], cwd=ROOT,
                      capture_output=True).returncode == 0:
        return branch
    remote = f"origin/{branch}"
    if subprocess.run(["git", "rev-parse", "--verify", remote], cwd=ROOT,
                      capture_output=True).returncode != 0:
        raise SystemExit(f"no {branch} to attach the ladder to")
    run(["git", "branch", branch, remote])
    return branch


def _is_ladder_suffix(run_id: str, name: str) -> bool:
    """True when <run>@<name> or <run>~<name> is a candidate whose ladder
    directory is `name`. t0.5 is that directory for run~t0.5. A source
    directory that is not a suffix (the sweep's ladder-src) is not."""
    for sep in ("@", "~"):
        try:
            parsed = panel_tool.parse_candidate(f"{run_id}{sep}{name}")
        except SystemExit:
            continue
        if parsed.suffix == name:
            return True
    return False


def selfplay_block(config: dict, console_text: str) -> dict | None:
    """The manifest's selfplay object. Slot lines alone are a frozen load.
    Grow writes the block, and pool_capacity is the capacity the trainer
    printed, which is 64 when the ini says 0."""
    history = run_manifest.slot_history(console_text)
    report = run_manifest.pool_report(console_text)
    sp_cfg = config.get("selfplay") if isinstance(config, dict) else None
    sp_cfg = sp_cfg if isinstance(sp_cfg, dict) else {}
    mode = str(sp_cfg.get("pool_mode", "frozen"))
    if report is None and mode != "grow":
        return None
    return {
        "pool_mode": "grow" if report is not None else mode,
        "pool_capacity": None if report is None else report.get("capacity"),
        "pinned": None if report is None else report["pinned"],
        "pfsp_p": sp_cfg.get("pfsp_p"),
        "pfsp_floor": sp_cfg.get("pfsp_floor"),
        "pfsp_last": run_manifest.pfsp_last(console_text),
        "slot_history": history,
    }


def _ladder_commit_rel(run_id: str, ladder: Path) -> str:
    """eval/runs/<id>/ladder, or ladder/<suffix> when --ladder names that directory.
    A source directory that is not a suffix (the sweep's ladder-src) still
    lands in ladder/, which is the directory a full ladder commits."""
    base = f"eval/runs/{run_id}/ladder"
    if _is_ladder_suffix(run_id, ladder.name):
        return f"{base}/{ladder.name}"
    return base


def _sums_line_replaced(path: str, prefix: str) -> bool:
    """Drop a sums line this commit rewrites. A line under a further
    directory (ladder/<suffix>/...) belongs to another label."""
    if not path.startswith(prefix):
        return False
    return "/" not in path[len(prefix):]


def ladder_followup(run_id: str, ladder: Path, push: bool, remote: str,
                    root: Path | None = None) -> None:
    """Commit eval/runs/<id>/ladder/ onto an existing run/<id>. The
    checkpoint commit is already there; this one is only the cells and
    the sums that name them."""
    tree = root or ROOT
    if not ladder.is_dir():
        raise SystemExit(f"missing ladder directory {ladder}")
    cells = sorted(path for path in ladder.glob("bot*-seat*.json") if path.is_file())
    if not cells:
        raise SystemExit(f"ladder directory {ladder} has no cells")
    branch = _ensure_run_branch(run_id) if tree == ROOT else f"run/{run_id}"
    if tree != ROOT and subprocess.run(
            ["git", "rev-parse", "--verify", branch], cwd=tree, capture_output=True).returncode != 0:
        raise SystemExit(f"no {branch} to attach the ladder to")
    start_branch = current_branch() if tree == ROOT else subprocess.run(
        ["git", "branch", "--show-current"], cwd=tree, capture_output=True, text=True,
        check=True).stdout.strip()
    subprocess.run(["git", "checkout", branch], cwd=tree, check=True)
    stage_t0 = time.monotonic()
    try:
        rel = _ladder_commit_rel(run_id, ladder)
        out_dir = tree / rel
        out_dir.mkdir(parents=True, exist_ok=True)
        for cell in cells:
            dest = out_dir / cell.name
            if cell.resolve() != dest.resolve():
                shutil.copy2(cell, dest)
        written = sorted(out_dir.glob("bot*-seat*.json"))
        prefix = rel + "/"
        sums_path = tree / "eval/runs" / run_id / "SHA256SUMS"
        kept = []
        if sums_path.exists():
            for line in sums_path.read_text(encoding="utf-8").splitlines(True):
                stripped = line.strip()
                parts = stripped.split(None, 1)
                path = parts[1] if len(parts) == 2 else ""
                if _sums_line_replaced(path, prefix):
                    continue
                kept.append(line if line.endswith("\n") else line + "\n")
        rels = []
        for cell in written:
            cell_rel = cell.relative_to(tree).as_posix()
            digest = hashlib.sha256(cell.read_bytes()).hexdigest()
            kept.append(f"{digest}  {cell_rel}\n")
            rels.append(cell_rel)
        sums_path.parent.mkdir(parents=True, exist_ok=True)
        sums_path.write_text("".join(kept), encoding="utf-8")
        extra = [f"eval/runs/{run_id}.json"] if record_followup_stage(
            run_id, "ladder", stage_t0, time.monotonic(), "ok", root=tree) else []
        if tree == ROOT:
            run(["git", "add", "--", str(sums_path.relative_to(ROOT)), *rels, *extra])
            staged = subprocess.run(
                ["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode != 0
            if staged:
                commit_result = run(
                    ["git", "commit", "-m", f"run {run_id}: ladder"],
                    capture_output=True)
                print(commit_result.stdout)
            else:
                print(f"nothing to commit -- {branch} already has this ladder")
            if push:
                run(["git", "push", "-u", remote, branch])
        else:
            subprocess.run(["git", "add", "--", str(sums_path.relative_to(tree)), *rels, *extra],
                           cwd=tree, check=True)
            staged = subprocess.run(
                ["git", "diff", "--cached", "--quiet"], cwd=tree).returncode != 0
            if staged:
                subprocess.run(
                    ["git", "commit", "-m", f"run {run_id}: ladder"],
                    cwd=tree, check=True)
    finally:
        if tree == ROOT:
            run(["git", "checkout", start_branch])
        else:
            subprocess.run(["git", "checkout", start_branch], cwd=tree, check=True)
    print(f"wrote { _ladder_commit_rel(run_id, ladder)} on branch {branch}"
          + (" (pushed)" if push else " (not pushed -- --no-push was given)"))


def panel_followup(run_id: str, panel_dir: Path, version: str, push: bool, remote: str) -> None:
    """Commit eval/panel-reports/<version>/<id>/ onto an existing run/<id>.
    The checkpoint commit and the ladder commit are already there; this
    one is only the panel cells and the sums that name them."""
    if not panel_tool.known_panel_version(version):
        raise SystemExit(f"unknown panel version {version!r}")
    if not panel_dir.is_dir():
        raise SystemExit(f"missing panel directory {panel_dir}")
    cells = sorted(
        path for pattern in ("*-seat0.json", "*-seat1.json")
        for path in panel_dir.glob(pattern) if path.is_file())
    if not cells:
        raise SystemExit(f"panel directory {panel_dir} has no cells")
    branch = _ensure_run_branch(run_id)
    start_branch = current_branch()
    run(["git", "checkout", branch])
    stage_t0 = time.monotonic()
    try:
        directory = panel_dir.name
        out_dir = ROOT / "eval/panel-reports" / version / directory
        out_dir.mkdir(parents=True, exist_ok=True)
        # summary.json exists only when the candidate is a member and that
        # member was skipped; compare reads it to allow the missing cells.
        extras = [panel_dir / name for name in ("self-match.json", "summary.json")
                  if (panel_dir / name).is_file()]
        for cell in cells + extras:
            dest = out_dir / cell.name
            if cell.resolve() != dest.resolve():
                shutil.copy2(cell, dest)
        written = sorted(
            path for pattern in ("*-seat0.json", "*-seat1.json", "self-match.json", "summary.json")
            for path in out_dir.glob(pattern) if path.is_file())
        prefix = f"eval/panel-reports/{version}/{directory}/"
        sums_path = ROOT / "eval/runs" / run_id / "SHA256SUMS"
        kept = []
        if sums_path.exists():
            for line in sums_path.read_text(encoding="utf-8").splitlines(True):
                parts = line.strip().split(None, 1)
                path = parts[1] if len(parts) == 2 else ""
                if path.startswith(prefix):
                    continue
                kept.append(line if line.endswith("\n") else line + "\n")
        rels = []
        for cell in written:
            rel = cell.relative_to(ROOT).as_posix()
            digest = hashlib.sha256(cell.read_bytes()).hexdigest()
            kept.append(f"{digest}  {rel}\n")
            rels.append(rel)
        sums_path.parent.mkdir(parents=True, exist_ok=True)
        sums_path.write_text("".join(kept), encoding="utf-8")
        extra = [f"eval/runs/{run_id}.json"] if record_followup_stage(
            run_id, "panel", stage_t0, time.monotonic(), "ok") else []
        run(["git", "add", "--", str(sums_path.relative_to(ROOT)), *rels, *extra])
        staged = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode != 0
        if staged:
            commit_result = run(
                ["git", "commit", "-m", f"run {run_id}: panel"],
                capture_output=True)
            print(commit_result.stdout)
        else:
            print(f"nothing to commit -- {branch} already has this panel")
        if push:
            run(["git", "push", "-u", remote, branch])
    finally:
        run(["git", "checkout", start_branch])
    print(f"wrote {prefix} on branch {branch}"
          + (" (pushed)" if push else " (not pushed -- --no-push was given)"))


def tournament_followup(run_id: str, report: Path, push: bool, remote: str) -> None:
    """Commit eval/runs/<id>/tournament.json onto an existing run/<id>."""
    if not report.is_file():
        raise SystemExit(f"missing tournament report {report}")
    branch = _ensure_run_branch(run_id)
    start_branch = current_branch()
    run(["git", "checkout", branch])
    try:
        out_dir = ROOT / "eval/runs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / "tournament.json"
        if report.resolve() != dest.resolve():
            shutil.copy2(report, dest)
        rel = dest.relative_to(ROOT).as_posix()
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        sums_path = out_dir / "SHA256SUMS"
        kept = []
        if sums_path.exists():
            for line in sums_path.read_text(encoding="utf-8").splitlines(True):
                parts = line.strip().split(None, 1)
                path = parts[1] if len(parts) == 2 else ""
                if path == rel:
                    continue
                kept.append(line if line.endswith("\n") else line + "\n")
        kept.append(f"{digest}  {rel}\n")
        sums_path.write_text("".join(kept), encoding="utf-8")
        run(["git", "add", "--", str(sums_path.relative_to(ROOT)), rel])
        staged = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode != 0
        if staged:
            commit_result = run(
                ["git", "commit", "-m", f"run {run_id}: tournament"],
                capture_output=True)
            print(commit_result.stdout)
        else:
            print(f"nothing to commit -- {branch} already has this tournament")
        if push:
            run(["git", "push", "-u", remote, branch])
    finally:
        run(["git", "checkout", start_branch])
    print(f"wrote {rel} on branch {branch}"
          + (" (pushed)" if push else " (not pushed -- --no-push was given)"))


def match_followup(run_id: str, match: Path, push: bool, remote: str) -> None:
    """Commit eval/runs/<id>/match.json onto an existing run/<id>. The
    checkpoint commit and the ladder commit are already there; this one
    is only the match report and the sums line that names it."""
    if not match.is_file():
        raise SystemExit(f"missing match report {match}")
    branch = _ensure_run_branch(run_id)
    start_branch = current_branch()
    run(["git", "checkout", branch])
    stage_t0 = time.monotonic()
    try:
        out_dir = ROOT / "eval/runs" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / "match.json"
        if match.resolve() != dest.resolve():
            shutil.copy2(match, dest)
        rel = dest.relative_to(ROOT).as_posix()
        digest = hashlib.sha256(dest.read_bytes()).hexdigest()
        sums_path = out_dir / "SHA256SUMS"
        kept = []
        if sums_path.exists():
            for line in sums_path.read_text(encoding="utf-8").splitlines(True):
                parts = line.strip().split(None, 1)
                path = parts[1] if len(parts) == 2 else ""
                if path == rel:
                    continue
                kept.append(line if line.endswith("\n") else line + "\n")
        kept.append(f"{digest}  {rel}\n")
        sums_path.write_text("".join(kept), encoding="utf-8")
        extra = [f"eval/runs/{run_id}.json"] if record_followup_stage(
            run_id, "match", stage_t0, time.monotonic(), "ok") else []
        run(["git", "add", "--", str(sums_path.relative_to(ROOT)), rel, *extra])
        staged = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode != 0
        if staged:
            commit_result = run(
                ["git", "commit", "-m", f"run {run_id}: match"],
                capture_output=True)
            print(commit_result.stdout)
        else:
            print(f"nothing to commit -- {branch} already has this match")
        if push:
            run(["git", "push", "-u", remote, branch])
    finally:
        run(["git", "checkout", start_branch])
    print(f"wrote {rel} on branch {branch}"
          + (" (pushed)" if push else " (not pushed -- --no-push was given)"))


def _dash_frame(step: str, epoch: str, train: dict, env: dict, sps: str = "1.0K") -> str:
    """A stripped dashboard frame. Alignment is whatever the regex needs."""
    loss = " ".join(f"{key}      {train[key]:.3f}" for key in TRAIN_KEYS if key in train)
    return "\n".join([
        "╭" + "─" * 78 + "╮",
        f"│ Params    851.2K    {loss}",
        f"│ Steps     {step}",
        f"│ SPS       {sps}",
        f"│ Epoch     {epoch}",
        f"│ entropy_in_range  {env['entropy_in_range']:.3f}",
        f"│ episode_length    {env['episode_length']:.3f}",
        f"│ perf              {env['perf']:.3f}",
        "╰" + "─" * 78 + "╯",
        "",
    ])


def record_frozen_opponents(config: dict, raw: str) -> None:
    """The resolved list, under config.frozen_opponents. A policy entry is
    the path the box loaded and both sha256 values. A padded member also
    records padded_from: the source spec, width, and sha256. A bot entry is
    {"kind": "bot", "id": <id>} and names no file."""
    try:
        records = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"frozen opponents record is not JSON: {exc}") from exc
    if not isinstance(records, list) or not records:
        raise SystemExit("frozen opponents record must be a non-empty list")
    cleaned = []
    for record in records:
        if isinstance(record, dict) and record.get("kind") == "bot":
            bot_id = record.get("id")
            if isinstance(bot_id, bool) or not isinstance(bot_id, int) or bot_id < 0:
                raise SystemExit("frozen opponents bot entry needs an id")
            cleaned.append({"kind": "bot", "id": bot_id})
            continue
        if (not isinstance(record, dict) or not isinstance(record.get("path"), str)
                or not record.get("path") or not isinstance(record.get("sha256"), str)
                or not record.get("sha256")
                or not isinstance(record.get("sidecar_sha256"), str)
                or not record.get("sidecar_sha256")):
            raise SystemExit(
                "frozen opponents record needs path, sha256, and sidecar_sha256")
        item = {
            "path": record["path"],
            "sha256": record["sha256"],
            "sidecar_sha256": record["sidecar_sha256"],
        }
        origin = record.get("padded_from")
        if origin is not None:
            if (not isinstance(origin, dict)
                    or isinstance(origin.get("obs_spec"), bool)
                    or not isinstance(origin.get("obs_spec"), int)
                    or isinstance(origin.get("obs_size"), bool)
                    or not isinstance(origin.get("obs_size"), int)
                    or not isinstance(origin.get("sha256"), str)
                    or not origin.get("sha256")):
                raise SystemExit(
                    "frozen opponents padded_from needs obs_spec, obs_size, and sha256")
            item["padded_from"] = {
                "obs_spec": origin["obs_spec"],
                "obs_size": origin["obs_size"],
                "sha256": origin["sha256"],
            }
        cleaned.append(item)
    config["frozen_opponents"] = cleaned


def record_trained_on_panel_bots(config: dict, raw: str) -> None:
    """Panel member ids whose bot cells this run trained on."""
    parts = [part.strip() for part in raw.split(",")]
    if not parts or any(not part for part in parts):
        raise SystemExit("trained_on_panel_bots is empty")
    config["trained_on_panel_bots"] = parts


def record_frozen_opponent(config: dict, raw: str) -> None:
    """The resolved checkpoint, under config.frozen_opponent. The arm's
    override stays selfplay.frozen_run; this is the path the box loaded
    and the sha256 of that file."""
    try:
        record = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"frozen opponent record is not JSON: {exc}") from exc
    if (not isinstance(record, dict) or not isinstance(record.get("path"), str)
            or not record.get("path") or not isinstance(record.get("sha256"), str)
            or not record.get("sha256")):
        raise SystemExit("frozen opponent record needs path and sha256")
    config["frozen_opponent"] = record


def record_init_from(config: dict, raw: str) -> None:
    """The warm-start checkpoint the box staged, under config.init_from."""
    try:
        record = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"init_from record is not JSON: {exc}") from exc
    if (not isinstance(record, dict) or not isinstance(record.get("path"), str)
            or not record.get("path") or not isinstance(record.get("sha256"), str)
            or not record.get("sha256")):
        raise SystemExit("init_from record needs path and sha256")
    config["init_from"] = record


RATE_COUNTERS = (
    "agent_frames", "game_frames", "learner_valid_frames",
    "accepted_decisions", "completed_searches",
)


def cumulative_rates(before: dict | None, after: dict | None, duration_s: float | None) -> dict:
    """Counter delta over a measured duration. A missing counter is unavailable, not zero."""
    out: dict = {}
    if duration_s is None or not (duration_s > 0):
        out["duration_s"] = "unavailable"
        for name in RATE_COUNTERS:
            out[name + "_per_s"] = "unavailable"
        return out
    out["duration_s"] = duration_s
    for name in RATE_COUNTERS:
        if (not isinstance(before, dict) or not isinstance(after, dict)
                or name not in before or name not in after):
            out[name + "_per_s"] = "unavailable"
            continue
        out[name + "_per_s"] = (float(after[name]) - float(before[name])) / float(duration_s)
    return out


def stage_timeline(stages: list[dict]) -> dict:
    """Monotonic stage records. Overlapping phases are listed and not added into wall time."""
    cleaned = []
    overlapping = []
    for stage in stages:
        name = stage.get("name")
        start = stage.get("start_s")
        end = stage.get("end_s")
        status = stage.get("status") or "unknown"
        if start is None:
            raise ValueError(f"stage {name} has no start")
        if end is not None and end < start:
            raise ValueError(f"stage {name} ends before it starts")
        cleaned.append({"name": name, "start_s": start, "end_s": end, "status": status})
    ordered = sorted(cleaned, key=lambda item: (item["start_s"], item["name"]))
    for i, stage in enumerate(ordered):
        if stage["end_s"] is None:
            continue
        for other in ordered[i + 1:]:
            if other["start_s"] < stage["end_s"] and other["name"] != stage["name"]:
                overlapping.append([stage["name"], other["name"]])
    starts = [stage["start_s"] for stage in ordered]
    ends = [stage["end_s"] for stage in ordered if stage["end_s"] is not None]
    wall = None if not starts or not ends else max(ends) - min(starts)
    summed = 0.0
    for stage in ordered:
        if stage["end_s"] is not None:
            summed += stage["end_s"] - stage["start_s"]
    return {
        "stages": ordered,
        "overlapping": overlapping,
        "wall_s": wall,
        "summed_stage_s": summed,
        "durations_are_additive": not overlapping,
    }


LAUNCHER_STAGES = ("build", "trainer_init", "first_rollout", "final_drain", "builtin_eval")
COLLECT_STAGES = ("checkpoint_collection", "agreement", "ladder", "panel", "match")


def trainer_final_step(text: str):
    """The trainer's own last Steps cell, before the ladder. None when it was not printed."""
    raw_boundary = LADDER_BOUNDARY_RE.search(text)
    training = strip_ansi(text[:raw_boundary.start()] if raw_boundary else text)
    found = STEPS_RE.findall(training)
    if not found:
        return None
    return _step_value(found[-1])


def completed_work(checkpoints: list | None, trainer_steps) -> tuple:
    """The step actually collected, then the trainer counter. Never the requested budget."""
    steps = []
    for entry in checkpoints or []:
        if not isinstance(entry, dict):
            continue
        step = entry.get("step")
        if isinstance(step, int):
            steps.append(step)
    if steps:
        return max(steps), "collected_checkpoint"
    if isinstance(trainer_steps, (int, float)) and not isinstance(trainer_steps, bool):
        return trainer_steps, "trainer_final_step"
    return "unavailable", "unavailable"


def _stage_record(name: str, raw) -> dict:
    if not isinstance(raw, dict) or not isinstance(raw.get("start_s"), (int, float)):
        status = raw.get("status") if isinstance(raw, dict) and raw.get("status") else "unavailable"
        return {"name": name, "start_s": "unavailable", "end_s": "unavailable", "status": status}
    end = raw.get("end_s")
    if not isinstance(end, (int, float)):
        end = "unavailable"
    return {"name": name, "start_s": raw["start_s"], "end_s": end,
            "status": raw.get("status") or "ok"}


def read_launcher_stages(path: Path | None) -> list[dict]:
    """Build, trainer init, first rollout, drain and built-in eval. A missing file is unavailable."""
    raw = None
    if path is not None and Path(path).is_file():
        try:
            loaded = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            loaded = None
        if isinstance(loaded, dict):
            raw = loaded
    raw = raw or {}
    return [_stage_record(name, raw.get(name)) for name in LAUNCHER_STAGES]


def collect_stage_records(measured: dict | None) -> list[dict]:
    measured = measured or {}
    return [_stage_record(name, measured.get(name)) for name in COLLECT_STAGES]


def performance_stages(launcher: list[dict], collect: list[dict]) -> dict:
    records = list(launcher) + list(collect)
    numeric = [rec for rec in records
               if isinstance(rec.get("start_s"), (int, float))
               and isinstance(rec.get("end_s"), (int, float))]
    if numeric:
        timeline = stage_timeline(numeric)
    else:
        timeline = {
            "stages": [], "overlapping": [], "wall_s": "unavailable",
            "summed_stage_s": "unavailable", "durations_are_additive": False,
        }
    return {"records": records, "timeline": timeline}


def write_launcher_stages(path: Path, measured: dict | None) -> None:
    """The file sweep leaves for box_collect. Unmeasured trainer stages stay unavailable."""
    body = {}
    measured = measured or {}
    for name in LAUNCHER_STAGES:
        rec = _stage_record(name, measured.get(name))
        body[name] = {"start_s": rec["start_s"], "end_s": rec["end_s"], "status": rec["status"]}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def record_followup_stage(run_id: str, name: str, start: float, end: float, status: str,
                          root: Path | None = None) -> bool:
    """Replace one collect-stage record. False when there was nothing to rewrite."""
    tree = root or ROOT
    path = tree / "eval/runs" / f"{run_id}.json"
    if not path.is_file():
        return False
    manifest = json.loads(path.read_text(encoding="utf-8"))
    stages = manifest.get("stages")
    if not isinstance(stages, dict):
        return False
    for rec in stages.get("records") or []:
        if rec.get("name") == name:
            rec["start_s"] = start
            rec["end_s"] = end
            rec["status"] = status
            break
    else:
        return False
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return True


def dashboard_throughput(text: str, wall_clock_s: float | None = None,
                         completed_steps: float | None = None,
                         completed_steps_source: str = "unavailable") -> dict:
    """The last dashboard SPS is the final instantaneous value, not a sustained rate.

    agent_frames_per_launch_to_collect_s divides completed steps by launch-to-collection
    time. It is not a sampling rate. A missing SPS or step count stays unavailable.
    """
    try:
        final, curve = _parse_console(text)
        instantaneous = final.get("SPS")
        frames = len(curve)
    except SystemExit:
        instantaneous = None
        frames = 0
    steps = completed_steps if isinstance(completed_steps, (int, float)) and not isinstance(
        completed_steps, bool) else None
    source = completed_steps_source if steps is not None else "unavailable"
    rates = cumulative_rates(
        {"agent_frames": 0} if steps is not None and wall_clock_s else None,
        {"agent_frames": steps} if steps is not None and wall_clock_s else None,
        wall_clock_s)
    return {
        "final_instantaneous_sps": instantaneous if instantaneous is not None else "unavailable",
        "sps_kind": "final_instantaneous",
        "legacy_sps": instantaneous if instantaneous is not None else "unavailable",
        "dashboard_frames": frames,
        "completed_steps": steps if steps is not None else "unavailable",
        "completed_steps_source": source,
        "duration_kind": "launch_to_collect" if wall_clock_s else "unavailable",
        "agent_frames_per_launch_to_collect_s": rates["agent_frames_per_s"],
    }


def self_test() -> None:
    """Two training frames, then a ladder frame the boundary must drop.
    An older capture with no Losses column still parses, and final.train
    is absent rather than empty."""
    frame1 = _dash_frame("1.0M", "1", {
        "policy": 0.5, "value": 1.0, "entropy": 3.0, "old_kl": 0.25,
        "kl": 0.125, "clipfrac": 0.5, "grad_norm": 0.25, "grad_clip": 0.0,
        "ret_mean": 0.5, "ret_std": 1.0,
    }, {"entropy_in_range": 0.25, "episode_length": 100.0, "perf": 0.25})
    frame2 = _dash_frame("2.0M", "2", {
        "policy": -0.25, "value": 2.0, "entropy": 1.5, "old_kl": 0.125,
        "kl": 0.375, "clipfrac": 0.5, "grad_norm": 0.75, "grad_clip": 0.25,
        "ret_mean": 0.5, "ret_std": 1.0,
    }, {"entropy_in_range": 0.5, "episode_length": 200.0, "perf": 0.5})
    # Color around one cell, the way a TTY capture stores it.
    frame2 = frame2.replace("value      2.000", "value      \x1b[97m2.000\x1b[0m")
    ladder = _dash_frame("9.0M", "99", {
        "policy": 9.0, "value": 9.0, "entropy": 9.0, "old_kl": 9.0,
        "kl": 9.0, "clipfrac": 9.0, "grad_norm": 9.0, "grad_clip": 9.0,
        "ret_mean": 9.0, "ret_std": 9.0,
    }, {"entropy_in_range": 0.75, "episode_length": 900.0, "perf": 0.75}, sps="9.0K")
    text = (frame1 + "\x1b[H" + frame2
            + "\x1b[J\x1b[?2026lbot_eval policy=8 games=10 perf=0.5000\n"
            + "\x1b[H" + ladder)
    final, curve = _parse_console(text)
    if final.get("entropy_in_range") != 0.5 or final.get("SPS") != 1000.0:
        raise SystemExit(f"box_collect self-test: ladder frame leaked into final ({final})")
    train = final.get("train")
    if not isinstance(train, dict) or train.get("value") != 2.0 or train.get("grad_norm") != 0.75:
        raise SystemExit(f"box_collect self-test: final.train is not the second frame ({train})")
    if train.get("policy") != -0.25 or train.get("old_kl") != 0.125 or train.get("kl") != 0.375:
        raise SystemExit(f"box_collect self-test: old_kl and kl were not kept apart ({train})")
    if any(value == 9.0 for value in train.values()):
        raise SystemExit(f"box_collect self-test: ladder losses were kept ({train})")
    lines = train_curve_jsonl(curve).splitlines()
    if len(lines) != 2 or len(curve) != 2:
        raise SystemExit(f"box_collect self-test: curve has {len(curve)} rows")
    first, second = json.loads(lines[0]), json.loads(lines[1])
    if first["epoch"] != 1 or first["step"] != 1_000_000 or second["epoch"] != 2:
        raise SystemExit(f"box_collect self-test: curve frames were {first} {second}")
    if second["value"] != 2.0 or second["grad_clip"] != 0.25 or "9.0" in lines[1]:
        raise SystemExit(f"box_collect self-test: second line is {lines[1]}")
    if "n_decision_frac" in second or "entropy_decision" in second:
        raise SystemExit("box_collect self-test: an old frame grew decision keys")
    decided = _train_row(
        frame2 + "n_decision_frac 0.270000 entropy_decision 1.250000 decision_fallback 1\n")
    if (decided.get("n_decision_frac") != 0.27 or decided.get("entropy_decision") != 1.25
            or decided.get("decision_fallback") != 1):
        raise SystemExit(f"box_collect self-test: decision diagnostics were {decided}")
    if run_manifest.slot_history(text) or run_manifest.pool_report(text):
        raise SystemExit("box_collect self-test: an old console grew a selfplay history")
    grown = (
        "selfplay slot 0 step 1000 bot:8\n"
        "selfplay slot 1 step 5000 eval/runs/toy/checkpoints/a.bin\n"
        "selfplay pool_size 4 pinned 2 own 2\n")
    slots = run_manifest.slot_history(grown)
    if slots != [
        {"slot": 0, "step": 1000, "checkpoint": "bot:8"},
        {"slot": 1, "step": 5000, "checkpoint": "eval/runs/toy/checkpoints/a.bin"},
    ]:
        raise SystemExit(f"box_collect self-test: slot history was {slots}")
    if run_manifest.pool_report(grown) != {"pool_size": 4, "pinned": 2, "own": 2}:
        raise SystemExit("box_collect self-test: the grow summary was not read")
    if run_manifest.pfsp_last(grown) is not None:
        raise SystemExit("box_collect self-test: a uniform grow console grew a pfsp vector")
    pfsp = (grown + "selfplay pfsp step 7000 size 2 0.5000,0.6250\n"
            "selfplay pfsp step 9000 size 3 0.5000,0.7000,0.5000\n")
    if run_manifest.pfsp_last(pfsp) != {"step": 9000, "pool_size": 3, "w": [0.5, 0.7, 0.5]}:
        raise SystemExit(f"box_collect self-test: the last pfsp line was {run_manifest.pfsp_last(pfsp)}")
    if run_manifest.pool_report("selfplay pool_size 8\n") is not None:
        raise SystemExit("box_collect self-test: a frozen pool_size line was read as grow")
    frozen_cfg = {"selfplay": {"pool_mode": "frozen", "pool_capacity": 0}}
    if selfplay_block(frozen_cfg, "selfplay slot 0 step 1 a.bin\nselfplay pool_size 8\n") is not None:
        raise SystemExit("box_collect self-test: a frozen console grew a selfplay block")
    grown_block = selfplay_block(
        {"selfplay": {"pool_mode": "grow", "pool_capacity": 0}},
        "selfplay pool_size 4 pinned 2 own 2 capacity 64\n")
    if grown_block is None or grown_block.get("pool_capacity") != 64:
        raise SystemExit(f"box_collect self-test: grow capacity was {grown_block}")
    if final.get("bot_ladder", {}).get(8, {}).get("perf") != 0.5:
        raise SystemExit("box_collect self-test: the ladder result was dropped")
    old = "\n".join([
        "│ Params    851.2K",
        "│ Steps     1.0M",
        "│ SPS       1.0K",
        "│ Epoch     1",
        "│ entropy_in_range  0.500",
        "│ episode_length    100.000",
        "│ perf              0.200",
        "",
    ])
    old_final, old_curve = _parse_console(old)
    if "train" in old_final or old_curve:
        raise SystemExit(f"box_collect self-test: a console without Losses gained train ({old_final})")
    if old_final["perf"] != 0.2:
        raise SystemExit("box_collect self-test: the old console stopped parsing")
    print("TRAIN CURVE SELF-TEST ok: the second frame is final.train; "
          "the ladder frame is ignored; a console without Losses still parses")
    _throughput_self_test()
    _ladder_suffix_self_test()


def _throughput_self_test() -> None:
    """14P.0a. The last SPS is instantaneous. Cumulative rates need a duration."""
    env = {"entropy_in_range": 0.5, "episode_length": 100.0, "perf": 0.2}
    train = {"policy": 0.1, "value": 0.2, "entropy": 0.3, "kl": 0.01, "clipfrac": 0.0,
             "grad_norm": 0.1, "grad_clip": 0.0, "ret_mean": 0.0, "ret_std": 1.0}
    sustained = _dash_frame("99.6M", "40", train, env, sps="10.9K")
    drain = _dash_frame("99.6M", "41", train, env, sps="5.6M")
    text = sustained + "\x1b[H" + drain
    report = dashboard_throughput(
        text, wall_clock_s=8943.8, completed_steps=99614720,
        completed_steps_source="collected_checkpoint")
    if report["final_instantaneous_sps"] != 5_600_000:
        raise SystemExit(f"14P.0a: 5.6M was not the final instantaneous SPS ({report})")
    if report["sps_kind"] != "final_instantaneous":
        raise SystemExit("14P.0a: the legacy spike was not labelled")
    if report["duration_kind"] != "launch_to_collect":
        raise SystemExit("14P.0a: launch-to-collection time was labelled as sampling")
    cumulative = report["agent_frames_per_launch_to_collect_s"]
    if not isinstance(cumulative, float) or abs(cumulative - 99614720 / 8943.8) > 1.0:
        raise SystemExit(f"14P.0a: launch-to-collect rate was {cumulative}")
    if abs(cumulative - report["final_instantaneous_sps"]) < 1000:
        raise SystemExit("14P.0a: the launch-to-collect rate was treated as the 5.6M spike")
    if report["completed_steps_source"] != "collected_checkpoint":
        raise SystemExit("14P.0a: completed steps were not the collected checkpoint")
    spike = dashboard_throughput(drain)
    if spike["agent_frames_per_launch_to_collect_s"] != "unavailable":
        raise SystemExit("14P.0a: a last-frame-only capture invented a sustained rate")
    epochs = []
    for epoch, sps in (("1", "9.0K"), ("2", "10.9K"), ("3", "5.6M")):
        epochs.append(_dash_frame("99.6M", epoch, train, env, sps=sps))
    multi = dashboard_throughput(
        "\x1b[H".join(epochs), wall_clock_s=100.0, completed_steps=48_000_000,
        completed_steps_source="collected_checkpoint")
    if multi["dashboard_frames"] != 3 or multi["final_instantaneous_sps"] != 5_600_000:
        raise SystemExit(f"14P.0a: multi-epoch logging kept the wrong frame ({multi})")
    if multi["completed_steps"] != 48_000_000:
        raise SystemExit("14P.0a: multi-epoch used a step other than the collected checkpoint")
    done, source = completed_work(
        [{"step": 48_000_000}, {"step": 99_614_720}], trainer_steps=99_600_000)
    if done != 99_614_720 or source != "collected_checkpoint":
        raise SystemExit(f"14P.0a: completed work ignored the collected checkpoint ({done}, {source})")
    done, source = completed_work([], 99_600_000)
    if source != "trainer_final_step" or done != 99_600_000:
        raise SystemExit("14P.0a: a missing checkpoint did not fall back to the trainer step")
    done, source = completed_work([], None)
    if source != "unavailable":
        raise SystemExit("14P.0a: missing work was guessed")
    bare = "│ perf              0.250\n│ episode_length    10.000\n"
    missing = dashboard_throughput(bare, wall_clock_s=2.0)
    legacy = {"schema": 1, "notes": "kept", "final": {"perf": 0.25},
              "budget": {"total_timesteps": 100, "wall_clock_s": 2.0}}
    if missing["final_instantaneous_sps"] != "unavailable":
        raise SystemExit("14P.0a: a console without SPS grew an instantaneous rate")
    if missing["agent_frames_per_launch_to_collect_s"] != "unavailable":
        raise SystemExit("14P.0a: a console without a completed step grew a rate")
    if "sps" in legacy["budget"] or legacy["notes"] != "kept" or legacy["final"]["perf"] != 0.25:
        raise SystemExit("14P.0a: reading a partial console rewrote legacy fields")
    absent = read_launcher_stages(None)
    if [row["status"] for row in absent] != ["unavailable"] * len(LAUNCHER_STAGES):
        raise SystemExit(f"14P.0a: a missing stage file was guessed ({absent})")
    with tempfile.TemporaryDirectory() as tmp:
        stage_path = Path(tmp) / "stages.json"
        write_launcher_stages(stage_path, {
            "build": {"start_s": 1.0, "end_s": 2.5, "status": "ok"},
        })
        read_back = {row["name"]: row for row in read_launcher_stages(stage_path)}
    if read_back["build"]["status"] != "ok" or read_back["build"]["end_s"] != 2.5:
        raise SystemExit(f"14P.0a: the build stamp was not kept ({read_back['build']})")
    if read_back["trainer_init"]["status"] != "unavailable":
        raise SystemExit("14P.0a: an unmeasured trainer stage was filled in")
    staged = performance_stages(absent, collect_stage_records({
        "checkpoint_collection": {"start_s": 10.0, "end_s": 12.0, "status": "ok"},
        "ladder": {"status": "interrupted"},
    }))
    by_name = {row["name"]: row for row in staged["records"]}
    if by_name["checkpoint_collection"]["status"] != "ok":
        raise SystemExit("14P.0a: checkpoint collection was not stamped")
    if by_name["agreement"]["status"] != "unavailable" or by_name["ladder"]["status"] != "interrupted":
        raise SystemExit(f"14P.0a: stage status was rewritten ({by_name})")
    if by_name["build"]["status"] != "unavailable":
        raise SystemExit("14P.0a: an absent build stamp was invented")
    zero = cumulative_rates({"agent_frames": 4, "game_frames": 4},
                            {"agent_frames": 4, "game_frames": 4}, 10.0)
    if zero["agent_frames_per_s"] != 0.0 or zero["learner_valid_frames_per_s"] != "unavailable":
        raise SystemExit(f"14P.0a: zero work or a missing counter was guessed ({zero})")
    stages = stage_timeline([
        {"name": "collect", "start_s": 0.0, "end_s": 5.0, "status": "ok"},
        {"name": "learn", "start_s": 1.0, "end_s": 4.0, "status": "ok"},
        {"name": "ladder", "start_s": 5.0, "end_s": None, "status": "interrupted"},
    ])
    if stages["durations_are_additive"] or stages["wall_s"] != 5.0:
        raise SystemExit(f"14P.0a: overlapping stages were added ({stages})")
    if stages["stages"][-1]["status"] != "interrupted":
        raise SystemExit("14P.0a: an interrupted stage was dropped")
    try:
        stage_timeline([{"name": "bad", "start_s": 3.0, "end_s": 1.0, "status": "ok"}])
    except ValueError:
        pass
    else:
        raise SystemExit("14P.0a: a stage that ends before it starts was kept")
    print("14P.0a SELF-TEST ok: 5.6M is final instantaneous SPS; "
          "cumulative rate uses the measured duration")


def _git(repo: Path, *args: str) -> None:
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
    if proc.returncode != 0:
        raise SystemExit(f"box_collect self-test: git {' '.join(args)} failed: {proc.stderr}")


def _ladder_suffix_self_test() -> None:
    """A follow-up of a directory named 49807360 commits ladder/49807360/ beside ladder/."""
    with tempfile.TemporaryDirectory(prefix="oice-ladder-suffix-") as tmp:
        repo = Path(tmp)
        _git(repo, "init", "-b", "main")
        _git(repo, "config", "user.email", "box@example.com")
        _git(repo, "config", "user.name", "box")
        _git(repo, "config", "commit.gpgsign", "false")
        run_id = "toy"
        ladder = repo / "eval/runs" / run_id / "ladder"
        ladder.mkdir(parents=True)
        cell = ladder / "bot0-seat0.json"
        cell.write_text("{}\n", encoding="utf-8")
        digest = hashlib.sha256(cell.read_bytes()).hexdigest()
        sums = repo / "eval/runs" / run_id / "SHA256SUMS"
        sums.write_text(f"{digest}  eval/runs/{run_id}/ladder/bot0-seat0.json\n", encoding="utf-8")
        _git(repo, "add", "eval")
        _git(repo, "commit", "-m", "run")
        _git(repo, "branch", f"run/{run_id}")
        incoming = repo / "49807360"
        incoming.mkdir()
        (incoming / "bot8-seat0.json").write_text('{"bot": 8}\n', encoding="utf-8")
        ladder_followup(run_id, incoming, False, "origin", root=repo)
        shown = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", f"run/{run_id}"],
            cwd=repo, capture_output=True, text=True, check=True).stdout
        if f"eval/runs/{run_id}/ladder/bot0-seat0.json" not in shown:
            raise SystemExit(f"box_collect self-test: the full ladder was dropped\n{shown}")
        if f"eval/runs/{run_id}/ladder/49807360/bot8-seat0.json" not in shown:
            raise SystemExit(f"box_collect self-test: the step ladder was not committed\n{shown}")
        sums_text = subprocess.run(
            ["git", "show", f"run/{run_id}:eval/runs/{run_id}/SHA256SUMS"],
            cwd=repo, capture_output=True, text=True, check=True).stdout
        if f"eval/runs/{run_id}/ladder/bot0-seat0.json" not in sums_text:
            raise SystemExit(f"box_collect self-test: the parent ladder sums were dropped\n{sums_text}")
        if f"eval/runs/{run_id}/ladder/49807360/bot8-seat0.json" not in sums_text:
            raise SystemExit(f"box_collect self-test: the step ladder was not summed\n{sums_text}")
        for name in ("t0.5", "argmax"):
            incoming = repo / name
            incoming.mkdir()
            (incoming / "bot8-seat0.json").write_text("{}\n", encoding="utf-8")
            ladder_followup(run_id, incoming, False, "origin", root=repo)
        shown = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", f"run/{run_id}"],
            cwd=repo, capture_output=True, text=True, check=True).stdout
        for name in ("t0.5", "argmax"):
            rel = f"eval/runs/{run_id}/ladder/{name}/bot8-seat0.json"
            if rel not in shown:
                raise SystemExit(f"box_collect self-test: {name} was not committed\n{shown}")
        parent = repo / "parent-ladder"
        parent.mkdir()
        (parent / "bot0-seat0.json").write_text('{"full": true}\n', encoding="utf-8")
        ladder_followup(run_id, parent, False, "origin", root=repo)
        sums_text = subprocess.run(
            ["git", "show", f"run/{run_id}:eval/runs/{run_id}/SHA256SUMS"],
            cwd=repo, capture_output=True, text=True, check=True).stdout
        for name in ("49807360", "t0.5", "argmax"):
            rel = f"eval/runs/{run_id}/ladder/{name}/bot8-seat0.json"
            if rel not in sums_text:
                raise SystemExit(
                    f"box_collect self-test: a full ladder dropped {name}\n{sums_text}")


def main() -> None:
    if "--self-test" in sys.argv[1:]:
        self_test()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--agree-followup", action="store_true",
                        help="commit --agree onto the existing run/<id> branch")
    parser.add_argument("--ladder-followup", action="store_true",
                        help="commit --ladder onto the existing run/<id> branch")
    parser.add_argument("--ladder", type=Path, default=None,
                        help="directory of bot*-seat*.json cells for --ladder-followup")
    parser.add_argument("--panel-followup", action="store_true",
                        help="commit --panel-dir onto the existing run/<id> branch")
    parser.add_argument("--panel-dir", type=Path, default=None,
                        help="directory of <member>-seat{0,1}.json cells for --panel-followup")
    parser.add_argument("--panel-version", default="v1",
                        help="panel version recorded under eval/panel-reports/<version>/<id>/")
    parser.add_argument("--match-followup", action="store_true",
                        help="commit --match onto the existing run/<id> branch")
    parser.add_argument("--match", type=Path, default=None,
                        help="eval_match.py report for --match-followup")
    parser.add_argument("--tournament-followup", action="store_true",
                        help="commit --tournament onto the existing run/<id> branch")
    parser.add_argument("--tournament", type=Path, default=None,
                        help="run_tournament.py report for --tournament-followup")
    parser.add_argument("--checkpoint-dir", type=Path, default=None,
                         help="the box's checkpoints/fice/<run_id>/ directory")
    parser.add_argument("--log-dir", type=Path, default=None,
                         help="the box's logs/fice/ directory; <log-dir>/<run-id>.ini is read")
    parser.add_argument("--console", type=Path, default=None,
                         help="the script(1)/tmux pipe-pane capture from Task 6")
    parser.add_argument("--keep", default=None,
                         help="comma-separated checkpoint filenames to commit -- required (M3): "
                              "the final one, the shakedown's, and the milestones eval_match.py compares")
    parser.add_argument("--pufferlib-pin", default=None)
    parser.add_argument("--gpu", default=None)
    parser.add_argument("--cpu", default=None)
    parser.add_argument("--vcpu", type=int, default=None)
    parser.add_argument("--total-timesteps", type=int, default=None)
    parser.add_argument("--wall-clock-s", type=float, default=None)
    parser.add_argument("--stages", type=Path, default=None,
                        help="launcher stage stamps (build, trainer init, first rollout, drain, built-in eval)")
    parser.add_argument("--sps", type=float,
                         help="defaults to the console's own final SPS reading if omitted")
    parser.add_argument("--notes", default="")
    parser.add_argument("--proposal", type=Path,
                         help="proposal frozen at launch; copied into the manifest unchanged")
    parser.add_argument("--frozen-opponent", default=None,
                        help="JSON object recorded at config.frozen_opponent")
    parser.add_argument("--frozen-opponents", default=None,
                        help="JSON list recorded at config.frozen_opponents")
    parser.add_argument("--init-from", default=None,
                        help="JSON object recorded at config.init_from")
    parser.add_argument("--trained-on-panel-bots", default=None,
                        help="comma-separated panel member ids recorded at config.trained_on_panel_bots")
    parser.add_argument("--agree", type=Path,
                         help="gpu_actions.jsonl from the float32 agreement eval; hashed into SHA256SUMS")
    parser.add_argument("--agree-bf16", type=Path, default=None,
                         help="gpu_actions_bf16.jsonl from the training binary; hashed, not gated")
    parser.add_argument("--push", dest="push", action="store_true", default=True,
                         help=argparse.SUPPRESS)
    parser.add_argument("--no-push", dest="push", action="store_false",
                         help="commit locally only (M2: the push IS the backup -- an instance "
                              "that dies between the shakedown and the run should cost setup "
                              "time, not data, so pushing is the default; the write credential "
                              "is already scoped and revoked by D8, not by withholding it here)")
    parser.add_argument("--remote", default="origin",
                         help="S3: overridable so --push can be exercised against a disposable "
                              "local bare repo without repointing the real 'origin'; the box "
                              "always uses the default")
    args = parser.parse_args()
    if args.agree_followup:
        if args.agree is None:
            parser.error("--agree-followup needs --agree")
        agree_followup(args.run_id, args.agree, args.push, args.remote, bf16=args.agree_bf16)
        return
    if args.ladder_followup:
        if args.ladder is None:
            parser.error("--ladder-followup needs --ladder")
        ladder_followup(args.run_id, args.ladder, args.push, args.remote)
        return
    if args.panel_followup:
        if args.panel_dir is None:
            parser.error("--panel-followup needs --panel-dir")
        panel_followup(args.run_id, args.panel_dir, args.panel_version, args.push, args.remote)
        return
    if args.match_followup:
        if args.match is None:
            parser.error("--match-followup needs --match")
        match_followup(args.run_id, args.match, args.push, args.remote)
        return
    if args.tournament_followup:
        if args.tournament is None:
            parser.error("--tournament-followup needs --tournament")
        tournament_followup(args.run_id, args.tournament, args.push, args.remote)
        return
    missing = [name for name, value in (
        ("--checkpoint-dir", args.checkpoint_dir),
        ("--log-dir", args.log_dir),
        ("--console", args.console),
        ("--keep", args.keep),
        ("--pufferlib-pin", args.pufferlib_pin),
        ("--gpu", args.gpu),
        ("--cpu", args.cpu),
        ("--vcpu", args.vcpu),
        ("--total-timesteps", args.total_timesteps),
        ("--wall-clock-s", args.wall_clock_s),
    ) if value is None]
    if missing:
        parser.error("missing " + ", ".join(missing))

    ini_path = args.log_dir / f"{args.run_id}.ini"
    if not ini_path.exists():
        raise SystemExit(f"missing {ini_path} -- run_manifest.py cannot fabricate sidecars "
                          "without the trainer's resolved [policy] section")
    if not args.console.exists():
        raise SystemExit(f"missing console capture {args.console}")

    final, curve = _parse_console(args.console.read_text(encoding="utf-8", errors="replace"))
    sps = args.sps if args.sps is not None else final["SPS"]

    keep = [name.strip() for name in args.keep.split(",") if name.strip()] or None
    chosen = select_checkpoints(args.checkpoint_dir, keep)

    out_dir = ROOT / "eval/runs" / args.run_id
    manifest_path = ROOT / "eval/runs" / f"{args.run_id}.json"

    # Switch to run/<run_id> BEFORE writing anything under eval/runs/: writing
    # first and switching branches after leaves the new files untracked on
    # the starting branch, where a second invocation's write-then-checkout
    # then collides with git refusing to clobber untracked files (found by
    # running this end to end against a re-invocation, per Task 5b's own
    # "re-runnable" requirement).
    branch = f"run/{args.run_id}"
    start_branch = current_branch()
    # `commit` must be the source commit the box's trainer binary was actually
    # built from -- captured from start_branch, BEFORE switching to
    # run/<run_id>. Reading it after checkout is self-referential on a
    # re-invocation: the branch's own prior collection commit is by then its
    # HEAD, so `commit` would drift forward every re-run instead of staying
    # pinned to the code that produced this run (found while testing S1's
    # no-op fix -- a second invocation with no new checkpoints still produced
    # a one-line diff, entirely from this field).
    commit = run_manifest.git_head()
    existing = subprocess.run(["git", "rev-parse", "--verify", branch], cwd=ROOT,
                               capture_output=True).returncode == 0
    run(["git", "checkout", branch] if existing else ["git", "checkout", "-b", branch])
    collect_t0 = time.monotonic()
    agree_stage: dict = {"status": "not_requested"}
    try:
        ckpt_out = out_dir / "checkpoints"
        ckpt_out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ini_path, out_dir / ini_path.name)
        shutil.copy2(args.console, out_dir / f"{args.run_id}.console")
        for bin_path in chosen:
            shutil.copy2(bin_path, ckpt_out / bin_path.name)
            sidecar = bin_path.with_suffix(".json")
            if sidecar.exists():
                shutil.copy2(sidecar, ckpt_out / sidecar.name)
        collect_t1 = time.monotonic()

        config = run_manifest.resolved_config_from_ini(out_dir / ini_path.name)
        if args.frozen_opponent:
            record_frozen_opponent(config, args.frozen_opponent)
        if args.frozen_opponents:
            record_frozen_opponents(config, args.frozen_opponents)
        if args.init_from:
            record_init_from(config, args.init_from)
        if args.trained_on_panel_bots:
            record_trained_on_panel_bots(config, args.trained_on_panel_bots)
        checkpoints = run_manifest.checkpoints_from_dir(ckpt_out, config, args.run_id, commit)

        # Task 8 verifies with `sha256sum -c` on this VM before the box is
        # destroyed -- that wants a plain checksums file (sha256sum's own
        # format), not just the hashes embedded in the JSON manifest below.
        # S2: paths are repo-root-relative (entry["path"] already is, per
        # run_manifest.py), not run-dir-relative -- `sha256sum -c` on the
        # committed SHA256SUMS works from the repo root, which is where Task 8
        # has someone standing, not from inside eval/runs/<run_id>/.
        sums_path = out_dir / "SHA256SUMS"
        lines = [f"{entry['sha256']}  {entry['path']}\n" for entry in checkpoints]
        if args.agree:
            if not args.agree.is_file():
                raise SystemExit(f"missing agreement capture {args.agree}")
            agree_t0 = time.monotonic()
            agree_dest = out_dir / "gpu_actions.jsonl"
            shutil.copy2(args.agree, agree_dest)
            agree_stage = {"start_s": agree_t0, "end_s": time.monotonic(), "status": "ok"}
            digest = hashlib.sha256(agree_dest.read_bytes()).hexdigest()
            lines.append(f"{digest}  {agree_dest.relative_to(ROOT).as_posix()}\n")
        if curve:
            curve_path = out_dir / "train_curve.jsonl"
            curve_path.write_text(train_curve_jsonl(curve), encoding="utf-8")
            digest = hashlib.sha256(curve_path.read_bytes()).hexdigest()
            lines.append(f"{digest}  {curve_path.relative_to(ROOT).as_posix()}\n")
        sums_path.write_text("".join(lines), encoding="utf-8")

        proposal = json.loads(args.proposal.read_text(encoding="utf-8")) if args.proposal else None
        console_text = args.console.read_text(encoding="utf-8", errors="replace")
        manifest = run_manifest.build_manifest(
            run_id=args.run_id,
            hardware={"gpu": args.gpu, "cpu": args.cpu, "vcpu": args.vcpu},
            budget={"total_timesteps": args.total_timesteps, "wall_clock_s": args.wall_clock_s, "sps": sps},
            final=final, config=config, checkpoints=checkpoints,
            pufferlib_pin=args.pufferlib_pin, notes=args.notes, commit=commit,
            proposal=proposal,
        )
        block = selfplay_block(config, console_text)
        if block is not None:
            manifest["selfplay"] = block
        done, source = completed_work(checkpoints, trainer_final_step(console_text))
        manifest["throughput"] = dashboard_throughput(
            console_text, wall_clock_s=args.wall_clock_s,
            completed_steps=None if source == "unavailable" else done,
            completed_steps_source=source)
        manifest["budget"]["sps_kind"] = "final_instantaneous"
        manifest["stages"] = performance_stages(
            read_launcher_stages(args.stages),
            collect_stage_records({
                "checkpoint_collection": {
                    "start_s": collect_t0, "end_s": collect_t1, "status": "ok"},
                "agreement": agree_stage,
                "ladder": {"status": "not_requested"},
                "panel": {"status": "not_requested"},
                "match": {"status": "not_requested"},
            }))
        run_manifest.write_manifest(manifest)

        run(["git", "add", str(manifest_path.relative_to(ROOT)), str(out_dir.relative_to(ROOT))])
        # S1: `git commit` exits 1 on a clean tree, and `run()` turns any
        # non-zero exit into a fatal SystemExit -- but Task 5b requires
        # re-runnability, and a re-invocation with no new checkpoints is
        # exactly the case where someone unsure whether the first call
        # worked runs this again. That should be a no-op, not an error.
        staged = subprocess.run(["git", "diff", "--cached", "--quiet"], cwd=ROOT).returncode != 0
        if staged:
            commit_result = run(["git", "commit", "-m", f"run {args.run_id}: manifest + checkpoints"],
                                 capture_output=True)
            print(commit_result.stdout)
        else:
            print(f"nothing to commit -- {branch} already reflects this state")
        if args.push:
            run(["git", "push", "-u", args.remote, branch])
    finally:
        run(["git", "checkout", start_branch])

    print(f"wrote {manifest_path.relative_to(ROOT)} on branch {branch}"
          + (" (pushed)" if args.push else " (not pushed -- --no-push was given)"))


if __name__ == "__main__":
    main()
