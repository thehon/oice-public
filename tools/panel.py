#!/usr/bin/env python3
"""Stage 6 panel: one frozen panel, both seats.

A bot member is the ladder's cell when that cell was measured with this
panel's setup. A policy member is env_eval with a checkpoint on both
seats. A cell already written for the same member under another panel
version is copied, with setup.reused_from naming that version. The
candidate plays itself once, not once per member. A candidate that is a
member is skipped, and the summary names it. Each policy member's sha256
is checked against the panel file before any episode.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
import hashlib
import importlib.util
import json
import math
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


ROOT = Path(__file__).resolve().parent.parent
PANEL_EPISODES = 500
PANEL_SEEDS = (1, 2, 3)
PANEL_ROUNDS = 3
PANEL_ROUND_FRAMES = 3600
PANEL_DELAY = 14
PANEL_ACTION_REPEAT = 4
PANEL_CADENCE = "frame"
PANEL_CHARS = ("ZEN", "ZEN")
# A payload is one member/seat/seed. Reviewer 11.1: the VM panel of
# 2026-10-25 averaged about 120 s a payload (57 payloads, 4 jobs, 29 min);
# 300 s leaves room for a slower core. The timeout is a backstop, counted
# from when the payload is handed to a free worker.
PANEL_EXPECTED_PAYLOAD_S = 300
PANEL_PAYLOAD_TIMEOUT_S = 3 * PANEL_EXPECTED_PAYLOAD_S


def _load_tool(name: str):
    path = ROOT / "tools" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"panel_{name}", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Candidate:
    """`<run>[@<step>][~argmax|~t<T>]`. Iterates (run_id, step) so older callers unpack."""

    def __init__(self, text: str, run_id: str, step: int | None,
                 sampling: str | None, temperature: float | None,
                 ema: bool = False):
        self.text = text
        self.run_id = run_id
        self.step = step
        self.sampling = sampling
        self.temperature = temperature
        self.ema = ema

    def __iter__(self):
        yield self.run_id
        yield self.step

    @property
    def is_default(self) -> bool:
        return self.step is None and self.sampling is None and self.temperature is None

    @property
    def suffix(self) -> str | None:
        """Directory name under ladder/. None keeps today's ladder/ path."""
        if self.is_default:
            return None
        rest = self.text[len(self.run_id):]
        if rest[:1] in ("@", "~"):
            rest = rest[1:]
        return rest


def parse_candidate(text: str) -> Candidate:
    """One grammar for panel, ladder, collect, compare, and vast."""
    raw = text.strip()
    body = raw
    sampling = None
    temperature = None
    if "~" in raw:
        body, suffix = raw.rsplit("~", 1)
        if suffix == "argmax":
            sampling = "argmax"
        elif suffix in ("sample", "t1", "t1.0"):
            raise SystemExit(
                f"panel: --candidate {text!r} is the default sampling; omit {suffix}")
        elif suffix.startswith("t"):
            try:
                temperature = float(suffix[1:])
            except ValueError:
                raise SystemExit(
                    f"panel: --candidate {text!r} is not <run>[@<step>][~argmax|~t<T>]") from None
            if not math.isfinite(temperature) or temperature <= 0 or temperature == 1.0:
                raise SystemExit(
                    f"panel: --candidate {text!r} temperature must be a finite float "
                    "above 0 and other than 1")
            sampling = "sample"
            shown = f"{temperature:.6f}".rstrip("0").rstrip(".")
            raw = f"{body}~t{shown}"
        else:
            raise SystemExit(
                f"panel: --candidate {text!r} is not <run>[@<step>][~argmax|~t<T>]")
    step = None
    ema = False
    if "@" in body:
        run_id, step_text = body.rsplit("@", 1)
        if step_text.endswith(".ema"):
            ema = True
            step_text = step_text[:-4]
        if not run_id or not step_text.isdigit():
            raise SystemExit(
                f"panel: --candidate {text!r} is not <run_id> or <run_id>@<step>[.ema]")
        step = int(step_text)
    else:
        run_id = body
    if not run_id or "@" in run_id or "~" in run_id or "/" in run_id:
        raise SystemExit(
            f"panel: --candidate {text!r} is not <run>[@<step>][~argmax|~t<T>]")
    return Candidate(raw, run_id, step, sampling, temperature, ema)


def label_stage(kind: str, label: str) -> str:
    """A stage, sentinel, and console path for one label. Two labels of
    one run must not share it: stage_checkpoints removes the directory."""
    safe = label.replace("@", "-at-").replace("~", "-sm-")
    allowed = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789._-")
    if not safe or any(ch not in allowed for ch in safe):
        raise SystemExit(f"panel: label {label!r} is not a stage path")
    return f"/tmp/oice-{kind}-{safe}"


def require_checkpoint(candidate: Candidate) -> None:
    """A label with @step names a checkpoint on origin/run/<run>. Refuse with the step."""
    if candidate.step is None:
        return
    name = checkpoint_name(candidate.step, candidate.ema)
    rel = f"eval/runs/{candidate.run_id}/checkpoints/{name}"
    proc = _git(["cat-file", "-e", f"origin/run/{candidate.run_id}:{rel}"])
    if proc.returncode != 0:
        raise SystemExit(
            f"compare: {candidate.run_id} has no checkpoint at step {candidate.step}")


def apply_candidate_sidecar(sidecar: Path, candidate: Candidate) -> None:
    """Rewrite a staged sidecar. Members are never passed here."""
    if candidate.sampling is None and candidate.temperature is None:
        return
    data = json.loads(sidecar.read_text(encoding="utf-8"))
    data["sampling"] = candidate.sampling or "sample"
    data["temperature"] = 1.0 if candidate.temperature is None else candidate.temperature
    sidecar.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def load_panel(path: Path) -> dict:
    try:
        panel = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"panel: {path} is not a panel file ({exc})") from None
    version = panel.get("version")
    members = panel.get("members")
    if not isinstance(version, str) or not version:
        raise SystemExit(f"panel: {path} has no version")
    if version != path.stem:
        raise SystemExit(f"panel: {path} says version {version!r}, the file name says {path.stem!r}")
    if not isinstance(members, list) or not members:
        raise SystemExit(f"panel: {path} has no members")
    seen = set()
    for member in members:
        if not isinstance(member, dict) or not isinstance(member.get("id"), str):
            raise SystemExit(f"panel: a member of {path} has no id")
        if member["id"] in seen:
            raise SystemExit(f"panel: duplicate member {member['id']}")
        seen.add(member["id"])
        kind = member.get("kind")
        if kind == "bot":
            rung = member.get("rung")
            if not isinstance(rung, int) or isinstance(rung, bool):
                raise SystemExit(f"panel: {member['id']} has no rung")
        elif kind == "policy":
            for key in ("run", "step", "path", "bin_sha256", "sidecar_sha256", "obs_spec"):
                if key not in member:
                    raise SystemExit(f"panel: {member['id']} is missing {key}")
            if not isinstance(member["step"], int) or isinstance(member["step"], bool):
                raise SystemExit(f"panel: {member['id']} step is not an integer")
        else:
            raise SystemExit(f"panel: {member['id']} kind {kind!r} is not bot or policy")
    return panel


# TAL-01. These three are not panel members. probe_forbidden is the only
# list the teacher probe reads; held-out ids still come from the panel file.
PROBE_BOSSES = ("BlackMamba", "Thunder2021", "ERHEA_PI")


def probe_forbidden(version: str = "v4") -> frozenset[str]:
    """Panel held-out ids, their run ids, and the boss names above."""
    data = load_panel(ROOT / "eval" / "panel" / f"{version}.json")
    held = data.get("sets", {}).get("held_out")
    if not isinstance(held, list) or not held:
        raise SystemExit(f"panel: {version} has no held_out set")
    names = set(held)
    by_id = {member["id"]: member for member in data["members"]}
    for name in list(names):
        member = by_id.get(name)
        if member and isinstance(member.get("run"), str):
            names.add(member["run"])
    names.update(PROBE_BOSSES)
    return frozenset(names)


def known_panel_version(version: str) -> bool:
    """eval/panel/<version>.json exists and its version field matches."""
    if not isinstance(version, str) or not version or version.startswith("."):
        return False
    if not version.replace(".", "").replace("_", "").replace("-", "").isalnum():
        return False
    path = ROOT / "eval" / "panel" / f"{version}.json"
    if not path.is_file():
        return False
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return isinstance(data, dict) and data.get("version") == version


def checkpoint_name(step: int, ema: bool = False) -> str:
    if ema:
        return f"{step:016d}.ema.bin"
    return f"{step:016d}.bin"


def live_checkpoint_names(names: list[str]) -> list[str]:
    """Checkpoint names that are not EMA files, in the order given.

    `N.ema.bin` sorts after `N.bin` and its stem is not an integer. A
    default label is the last name this returns."""
    # 18.2c3. *.train.bin is the training-only block beside a checkpoint: not a policy, never a candidate.
    return [name for name in names
            if name.endswith(".bin") and not name.endswith(".ema.bin") and not name.endswith(".train.bin")]


def ema_checkpoint_names(names: list[str]) -> list[str]:
    return [name for name in names if name.endswith(".ema.bin")]


def checkpoint_step(name: str) -> int | None:
    base = Path(name).name
    if base.endswith(".ema.bin"):
        digits = base[: -len(".ema.bin")]
    elif base.endswith(".train.bin"):
        return None
    elif base.endswith(".bin"):
        digits = base[:-4]
    else:
        digits = Path(base).stem
    return int(digits) if digits.isdigit() else None


def default_live_checkpoint(paths: list[Path]) -> Path:
    """The last live checkpoint. An EMA file in the same directory is not it."""
    ordered = sorted(paths, key=lambda path: path.name)
    live = live_checkpoint_names([path.name for path in ordered])
    if not live:
        raise SystemExit("no live checkpoint")
    by_name = {path.name: path for path in ordered}
    return by_name[live[-1]]


def _git(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True)


def _ref_bytes(run_id: str, rel: str) -> bytes | None:
    for ref in (f"origin/run/{run_id}", f"run/{run_id}"):
        proc = _git(["show", f"{ref}:{rel}"])
        if proc.returncode == 0:
            return proc.stdout
    return None


def _ref_checkpoint_names(run_id: str) -> list[str] | None:
    rel = f"eval/runs/{run_id}/checkpoints"
    for ref in (f"origin/run/{run_id}", f"run/{run_id}"):
        proc = _git(["ls-tree", "-r", "--name-only", ref, rel])
        if proc.returncode != 0:
            continue
        names = sorted(
            Path(line.strip()).name
            for line in proc.stdout.decode().splitlines()
            if line.strip().endswith(".bin"))
        if names:
            return names
    return None


def list_checkpoint_names(run_id: str) -> list[str]:
    live = live_checkpoint_names(_ref_checkpoint_names(run_id) or [])
    if not live:
        raise SystemExit(f"panel: origin/run/{run_id} has no checkpoint")
    return live


def list_ema_checkpoint_names(run_id: str) -> list[str]:
    return ema_checkpoint_names(_ref_checkpoint_names(run_id) or [])


def stage_named(run_id: str, name: str, dest: Path) -> Path:
    """Write the run branch's checkpoint and its sidecar under dest."""
    rel = f"eval/runs/{run_id}/checkpoints/{name}"
    side_rel = rel[:-4] + ".json" if rel.endswith(".bin") else rel + ".json"
    blob = _ref_bytes(run_id, rel)
    side = _ref_bytes(run_id, side_rel)
    if blob is None or side is None:
        raise SystemExit(f"panel: {rel} or its sidecar is not on origin/run/{run_id}")
    dest.mkdir(parents=True, exist_ok=True)
    bin_path = dest / name
    bin_path.write_bytes(blob)
    side_path = dest / (name[:-4] + ".json" if name.endswith(".bin") else name + ".json")
    side_path.write_bytes(side)
    return bin_path


def check_member_hashes(member: dict, bin_path: Path) -> None:
    side_path = bin_path.with_suffix(".json")
    got_bin = sha256_file(bin_path)
    got_side = sha256_file(side_path) if side_path.is_file() else ""
    if got_bin != member["bin_sha256"] or got_side != member["sidecar_sha256"]:
        raise SystemExit(
            f"panel: {member['id']} sha256 mismatch: "
            f"bin {got_bin} (panel {member['bin_sha256']}), "
            f"sidecar {got_side} (panel {member['sidecar_sha256']})")


def _episode_count(episodes: int) -> int:
    return max(1, episodes // len(PANEL_SEEDS)) * len(PANEL_SEEDS)


def _is_override_report(report: dict) -> bool:
    setup = report.get("setup") or {}
    sampling = setup.get("candidate_sampling")
    temperature = setup.get("candidate_temperature")
    if sampling not in (None, "sample"):
        return True
    return temperature not in (None, 1, 1.0)


def _setup_matches(report: dict, *, seat: int, candidate_sha: str, episodes: int,
                   candidate_sidecar: str | None = None) -> bool:
    """Panel setup, including the candidate checkpoint. A delay-14 ladder
    cell with a different cadence or seed list is a different measurement."""
    setup = report.get("setup") or {}
    policy = report.get("policy") or {}
    n = _episode_count(episodes)
    recorded_n = (report.get("results") or {}).get("hp_differential", {}).get("n")
    return (
        setup.get("seat") == seat
        and setup.get("delay") == PANEL_DELAY
        and setup.get("rounds") == PANEL_ROUNDS
        and setup.get("round_frames") == PANEL_ROUND_FRAMES
        and setup.get("action_repeat") == PANEL_ACTION_REPEAT
        and (setup.get("policy_cadence") or "decision") == PANEL_CADENCE
        and setup.get("char_p1") == PANEL_CHARS[0]
        and setup.get("char_p2") == PANEL_CHARS[1]
        and list(setup.get("seeds") or []) == list(PANEL_SEEDS)
        and (setup.get("episodes") == n or recorded_n == n)
        and policy.get("checkpoint_sha256") == candidate_sha
        and (
            policy.get("sidecar_sha256") == candidate_sidecar
            if candidate_sidecar is not None
            else not _is_override_report(report)
        )
    )


def cell_matches(report: dict, *, rung: int, seat: int, candidate_sha: str, episodes: int,
                 candidate_sidecar: str | None = None) -> bool:
    """The committed ladder cell is this panel cell only when the setup
    is the panel's. A delay-14 ladder cell is a different measurement."""
    opponent = report.get("opponent") or {}
    return opponent.get("bot") == rung and _setup_matches(
        report, seat=seat, candidate_sha=candidate_sha, episodes=episodes,
        candidate_sidecar=candidate_sidecar)


def members_same(left: dict, right: dict) -> bool:
    """Same id, and either the same bot rung or the same policy checkpoint."""
    if left.get("id") != right.get("id") or left.get("kind") != right.get("kind"):
        return False
    if left.get("kind") == "bot":
        return left.get("rung") == right.get("rung")
    if left.get("kind") != "policy":
        return False
    return (
        left.get("run") == right.get("run")
        and left.get("step") == right.get("step")
        and left.get("bin_sha256") == right.get("bin_sha256")
        and left.get("sidecar_sha256") == right.get("sidecar_sha256")
    )


def member_cell_matches(report: dict, member: dict, *, seat: int, candidate_sha: str,
                        episodes: int, candidate_sidecar: str | None = None) -> bool:
    if member.get("kind") == "bot":
        return cell_matches(
            report, rung=member["rung"], seat=seat, candidate_sha=candidate_sha,
            episodes=episodes, candidate_sidecar=candidate_sidecar)
    if member.get("kind") != "policy":
        return False
    opponent = report.get("opponent") or {}
    return (
        _setup_matches(report, seat=seat, candidate_sha=candidate_sha, episodes=episodes,
                       candidate_sidecar=candidate_sidecar)
        and opponent.get("run") == member["run"]
        and opponent.get("checkpoint_sha256") == member["bin_sha256"]
        and opponent.get("sidecar_sha256") == member["sidecar_sha256"]
    )


def skipped_member_ids(panel: dict, run_id: str, step: int, digest: str) -> list[str]:
    """A candidate that is a member is not scored against itself. The
    other members still run. The summary records these ids."""
    found = []
    for member in panel["members"]:
        if member.get("kind") != "policy":
            continue
        same_step = member["run"] == run_id and member["step"] == step
        if same_step or member["bin_sha256"] == digest:
            found.append(member["id"])
    return found


def _read_panel_cell(run_id: str, version: str, member_id: str, seat: int,
                     panel_reports_root: Path | None,
                     report_name: str | None = None) -> dict | None:
    directory = report_name or run_id
    name = f"{member_id}-seat{seat}.json"
    if panel_reports_root is not None:
        report = _load_json(Path(panel_reports_root) / version / directory / name)
        return report
    report = _load_json(ROOT / "eval" / "panel-reports" / version / directory / name)
    if report is not None:
        return report
    rel = f"eval/panel-reports/{version}/{directory}/{name}"
    for ref in (f"run/{run_id}", f"origin/run/{run_id}"):
        proc = _git(["show", f"{ref}:{rel}"])
        if proc.returncode != 0:
            continue
        try:
            return json.loads(proc.stdout.decode())
        except json.JSONDecodeError:
            continue
    return None


def find_version_cell(panel_path: Path, panel: dict, member: dict, run_id: str, seat: int,
                      candidate_sha: str, episodes: int,
                      panel_reports_root: Path | None,
                      candidate_sidecar: str | None = None,
                      report_name: str | None = None) -> tuple[dict, str] | None:
    """A cell under another version, when that version's member entry matches."""
    current = panel["version"]
    for path in sorted(panel_path.parent.glob("*.json")):
        if path.resolve() == panel_path.resolve():
            continue
        try:
            other = load_panel(path)
        except SystemExit:
            continue
        if other["version"] == current:
            continue
        match = next((item for item in other["members"] if item.get("id") == member.get("id")), None)
        if match is None or not members_same(member, match):
            continue
        report = _read_panel_cell(
            run_id, other["version"], member["id"], seat, panel_reports_root,
            report_name=report_name)
        if report is None or not member_cell_matches(
                report, member, seat=seat, candidate_sha=candidate_sha, episodes=episodes,
                candidate_sidecar=candidate_sidecar):
            continue
        return report, other["version"]
    return None


def _load_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def find_ladder_cell(run_id: str, rung: int, seat: int, reports_root: Path | None,
                     suffix: str | None = None, report_name: str | None = None) -> dict | None:
    name = f"bot{rung}-seat{seat}.json"
    directory = report_name or run_id
    ladder = ROOT / "eval/runs" / run_id / "ladder"
    if suffix:
        ladder = ladder / suffix
    paths = []
    if reports_root is not None:
        paths.append(reports_root / directory / name)
    paths.append(ROOT / "eval/reports/f7" / directory / name)
    paths.append(ladder / name)
    for path in paths:
        report = _load_json(path)
        if report is not None:
            return report
    rel = f"eval/runs/{run_id}/ladder/{name}" if not suffix else f"eval/runs/{run_id}/ladder/{suffix}/{name}"
    for ref in (f"run/{run_id}", f"origin/run/{run_id}"):
        proc = _git(["show", f"{ref}:{rel}"])
        if proc.returncode != 0:
            continue
        try:
            return json.loads(proc.stdout.decode())
        except json.JSONDecodeError:
            continue
    return None


def _flip_episode(record: dict) -> dict:
    """env_eval's columns describe --weights. After the files are swapped
     so the candidate sits in seat 1, complement them."""
    flipped = dict(record)
    flipped["outcome"] = {"W": "L", "L": "W", "D": "D"}[record["outcome"]]
    flipped["perf"] = 1.0 - float(record["perf"])
    flipped["hp_diff"] = -int(record["hp_diff"])
    flipped["hp_diff_sum"] = -int(record["hp_diff_sum"])
    # Task 8.0. Present only on reports written after the damage split.
    # Swapping seats swaps who took the damage. Absent keys stay absent.
    if "damage_taken" in record and "damage_dealt" in record:
        flipped["damage_taken"] = int(record["damage_dealt"])
        flipped["damage_dealt"] = int(record["damage_taken"])
    return flipped


def _policy_seed(payload: dict) -> tuple[int, dict, list[dict]]:
    match_eval = _load_tool("eval_match")
    seat = payload["seat"]
    if seat == 0:
        weights_a, weights_b = payload["weights"], payload["opponent"]
    else:
        weights_a, weights_b = payload["opponent"], payload["weights"]
    per_seed = max(1, payload["episodes"] // len(payload["seeds"]))
    header, records = match_eval.run_match(
        Path(payload["binary"]), weights_a, weights_b, per_seed, payload["seed"],
        PANEL_CHARS[0], PANEL_CHARS[1], PANEL_ROUNDS, PANEL_ROUND_FRAMES,
        PANEL_DELAY, PANEL_ACTION_REPEAT, PANEL_CADENCE)
    header = dict(header)
    header["seat"] = seat
    header["policy_cadence"] = PANEL_CADENCE
    if seat == 1:
        records = [_flip_episode(record) for record in records]
    return payload["seed"], header, records


def _bot_seed(payload: dict) -> tuple[int, dict, list[dict]]:
    ladder_eval = _load_tool("eval")
    return ladder_eval._run_seed(payload)


def _worker(payload: dict) -> tuple[int, dict, list[dict]]:
    if payload["kind"] == "self":
        return _self_seed(payload)
    if payload["kind"] == "bot":
        return _bot_seed(payload)
    return _policy_seed(payload)


def _annotate(report: dict, *, version: str, member: dict, sidecar_sha: str,
              reused_from: str | None = None, candidate: Candidate | None = None,
              committed_sidecar: str | None = None) -> dict:
    report = json.loads(json.dumps(report))
    report.setdefault("setup", {})
    report["setup"]["panel"] = version
    report["setup"]["member"] = member["id"]
    if reused_from:
        report["setup"]["reused_from"] = reused_from
    if candidate is not None and not candidate.is_default and committed_sidecar is not None:
        report["setup"]["sidecar_sha256_committed"] = committed_sidecar
        report["setup"]["candidate_sampling"] = candidate.sampling or "sample"
        report["setup"]["candidate_temperature"] = (
            1.0 if candidate.temperature is None else candidate.temperature)
    report.setdefault("policy", {})
    report["policy"]["sidecar_sha256"] = sidecar_sha
    if member["kind"] == "policy":
        report.setdefault("opponent", {})
        report["opponent"]["kind"] = "checkpoint"
        report["opponent"]["run"] = member["run"]
        report["opponent"]["checkpoint"] = Path(member["path"]).name
        report["opponent"]["checkpoint_sha256"] = member["bin_sha256"]
        report["opponent"]["sidecar_sha256"] = member["sidecar_sha256"]
        report["opponent"]["obs_spec"] = member["obs_spec"]
    return report


def _write(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _assemble(ladder_eval, payload: dict, parts: list, version: str, member: dict,
              sidecar_sha: str, candidate: Candidate | None = None,
              committed_sidecar: str | None = None) -> dict:
    if member["kind"] == "bot":
        report = ladder_eval._finish_cell(payload, parts)
    else:
        seeds = payload["seeds"]
        by_seed = {seed: (header, records) for seed, header, records in parts}
        episodes = []
        header = None
        for seed in seeds:
            header, records = by_seed[seed]
            episodes += records
        report = ladder_eval.build_report(
            "checkpoint", payload["weights_record"], seeds, 0, header, episodes)
        report["opponent"] = {
            "bot": None,
            "kind": "checkpoint",
            "weights": payload["opponent_record"],
        }
        report["policy"]["branch"] = payload["branch"]
        report["policy"]["commit"] = payload["commit"]
        report["policy"]["checkpoint"] = payload["checkpoint"]
        report["policy"]["checkpoint_sha256"] = payload["checkpoint_sha256"]
        report["policy"]["weights"] = payload["weights_record"]
        spec = ladder_eval.checkpoint_obs_spec(payload.get("weights"))
        if spec is not None:
            report["policy"]["obs_spec"] = spec
        report["setup"]["binary_sha256"] = payload["binary_sha256"]
        report["setup"]["cflags"] = ladder_eval.ENV_EVAL_CFLAGS
        report["setup"]["seat"] = payload["seat"]
        report["source"] = "panel"
    return _annotate(report, version=version, member=member, sidecar_sha=sidecar_sha,
                     candidate=candidate, committed_sidecar=committed_sidecar)


def _self_seed(payload: dict) -> tuple[int, dict, list[dict]]:
    match_eval = _load_tool("eval_match")
    per_seed = max(1, payload["episodes"] // len(payload["seeds"]))
    header, records = match_eval.run_match(
        Path(payload["binary"]), payload["weights"], payload["weights"], per_seed, payload["seed"],
        PANEL_CHARS[0], PANEL_CHARS[1], PANEL_ROUNDS, PANEL_ROUND_FRAMES,
        PANEL_DELAY, PANEL_ACTION_REPEAT, PANEL_CADENCE)
    return payload["seed"], header, records


SELF_MEMBER = {"id": "self", "kind": "self"}


def _self_summary(parts: list, ladder_eval) -> dict:
    """The candidate against itself, seat 0's score. Recorded, not a gate:
    a policy can have a real seat preference (s6-exp-s75-s91 scored 0.456,
    s92 0.424 over 498 episodes), and that is a fact about the policy, not
    the harness. eval_match.py's check_self records it the same way."""
    games = []
    for _seed, _header, records in sorted(parts, key=lambda part: part[0]):
        games.extend(records)
    mean, low, high = ladder_eval.mean_interval([float(game["perf"]) for game in games])
    passed = low <= 0.5 <= high
    print(f"panel self-match: {mean:.4f} [{low:.4f}, {high:.4f}] over {len(games)} episodes"
          + ("" if passed else "; 0.5 is outside that interval (recorded, not a gate)"))
    return {"mean_score": ladder_eval.stat_block(mean, low, high, len(games)), "passed": passed,
            "seat": 0, "seeds": list(PANEL_SEEDS)}


def run_panel(candidate: str, panel_path: Path, *, jobs: int = 0, out_dir: Path | None = None,
              weights_local: Path | None = None, episodes: int = PANEL_EPISODES,
              reports_root: Path | None = None, panel_reports_root: Path | None = None,
              staged: dict | None = None,
              play=None, binary: Path | None = None, check_sums: bool = True,
              payload_timeout_s: float | None = None, worker=None) -> Path:
    parsed = parse_candidate(candidate)
    run_id, step = parsed
    panel = load_panel(panel_path)
    version = panel["version"]
    if jobs <= 0:
        jobs = _load_tool("eval").usable_cpus()
    owned = None
    try:
        if weights_local is None:
            if parsed.ema:
                names = list_ema_checkpoint_names(run_id)
                name = checkpoint_name(step, True)
            else:
                names = list_checkpoint_names(run_id)
                if step is None:
                    name = names[-1]
                    step = checkpoint_step(name)
                else:
                    name = checkpoint_name(step)
            if name not in names:
                raise SystemExit(f"panel: {run_id} has no checkpoint at step {step}")
            owned = Path(tempfile.mkdtemp(prefix=f"oice-panel-{run_id}-"))
            weights = stage_named(run_id, name, owned / "candidate")
        else:
            weights = Path(weights_local)
            if not weights.is_file():
                raise SystemExit(f"panel: --weights-local {weights} is not a file")
            if step is None:
                parsed_step = checkpoint_step(weights.name)
                step = parsed_step if parsed_step is not None else 0
            name = weights.name
        digest = sha256_file(weights)
        sidecar = weights.with_suffix(".json")
        if not sidecar.is_file():
            raise SystemExit(f"panel: {weights} has no sidecar")
        committed_sidecar = sha256_file(sidecar)
        if parsed.sampling is not None or parsed.temperature is not None:
            if weights_local is not None:
                if owned is None:
                    owned = Path(tempfile.mkdtemp(prefix=f"oice-panel-{run_id}-"))
                import shutil
                staged_bin = owned / "candidate" / name
                staged_bin.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(weights, staged_bin)
                shutil.copy2(sidecar, staged_bin.with_suffix(".json"))
                weights = staged_bin
                sidecar = weights.with_suffix(".json")
            apply_candidate_sidecar(sidecar, parsed)
        sidecar_sha = sha256_file(sidecar)
        reuse_sidecar = None if parsed.sampling is None and parsed.temperature is None else sidecar_sha
        skipped = skipped_member_ids(panel, run_id, step, digest)
        member_bins: dict[str, Path] = {}
        for member in panel["members"]:
            if member["kind"] != "policy" or member["id"] in skipped:
                continue
            if staged is not None and member["id"] in staged:
                member_bins[member["id"]] = Path(staged[member["id"]])
            else:
                if owned is None:
                    owned = Path(tempfile.mkdtemp(prefix=f"oice-panel-{run_id}-"))
                member_name = checkpoint_name(member["step"])
                member_bins[member["id"]] = stage_named(member["run"], member_name, owned / member["id"])
            check_member_hashes(member, member_bins[member["id"]])
        if weights_local is not None and check_sums:
            ladder_eval = _load_tool("eval")
            expected = ladder_eval.origin_run_checkpoint_sha(run_id, name)
            if expected != digest:
                raise SystemExit(
                    f"panel: --weights-local {weights} is sha256 {digest}, but origin/run/{run_id} "
                    f"records {expected} for eval/runs/{run_id}/checkpoints/{name}")
        if binary is None:
            if owned is None:
                owned = Path(tempfile.mkdtemp(prefix=f"oice-panel-{run_id}-"))
            ladder_eval = _load_tool("eval")
            binary = ladder_eval.compile_env_eval(owned / "env_eval")
        else:
            ladder_eval = _load_tool("eval")
        label = run_id if parsed.is_default else parsed.text
        dest = out_dir or (ROOT / "eval/panel-reports" / version / label)
        if not dest.is_absolute():
            dest = ROOT / dest
        dest.mkdir(parents=True, exist_ok=True)
        try:
            commit = ladder_eval.origin_run_commit(run_id)
        except SystemExit:
            commit = "fabricated"
        recorded = f"eval/runs/{run_id}/checkpoints/{name}"
        pending = []
        for member in panel["members"]:
            if member["id"] in skipped:
                print(f"panel {run_id} {member['id']}: skipped, the candidate is this member")
                continue
            for seat in (0, 1):
                path = dest / f"{member['id']}-seat{seat}.json"
                prior = find_version_cell(
                    panel_path, panel, member, run_id, seat, digest, episodes, panel_reports_root,
                    candidate_sidecar=reuse_sidecar, report_name=label)
                if prior is not None:
                    report, prior_version = prior
                    _write(path, _annotate(
                        report, version=version, member=member, sidecar_sha=sidecar_sha,
                        reused_from=prior_version, candidate=parsed,
                        committed_sidecar=committed_sidecar))
                    print(f"panel {run_id} {member['id']} seat {seat}: reused {prior_version} cell")
                    continue
                if member["kind"] == "bot":
                    existing = find_ladder_cell(
                        run_id, member["rung"], seat, reports_root,
                        suffix=parsed.suffix, report_name=label)
                    if existing is not None and cell_matches(
                            existing, rung=member["rung"], seat=seat,
                            candidate_sha=digest, episodes=episodes,
                            candidate_sidecar=reuse_sidecar):
                        _write(path, _annotate(
                            existing, version=version, member=member, sidecar_sha=sidecar_sha,
                            candidate=parsed, committed_sidecar=committed_sidecar))
                        print(f"panel {run_id} {member['id']} seat {seat}: reused ladder cell")
                        continue
                pending.append((member, seat, path))
        base = {
            "weights": str(weights),
            "weights_record": recorded,
            "episodes": episodes,
            "seeds": list(PANEL_SEEDS),
            "branch": f"origin/run/{run_id}",
            "commit": commit,
            "checkpoint": name,
            "checkpoint_sha256": digest,
            "policy_cadence": PANEL_CADENCE,
            "binary": str(binary),
            "binary_sha256": sha256_file(binary) if binary.is_file() else "fabricated",
            "rounds": PANEL_ROUNDS,
            "round_frames": PANEL_ROUND_FRAMES,
            "delay": PANEL_DELAY,
            "action_repeat": PANEL_ACTION_REPEAT,
        }
        progress_path = dest / "progress.log"
        progress_path.write_text("", encoding="utf-8")
        total_jobs = len(pending) * len(PANEL_SEEDS) + len(PANEL_SEEDS)
        completed_jobs = 0

        def note_progress(member_id, seat, seed, seconds):
            nonlocal completed_jobs
            completed_jobs += 1
            with progress_path.open("a", encoding="utf-8") as out:
                out.write(f"done {completed_jobs}/{total_jobs} {member_id} seat {seat} "
                          f"seed {seed} {seconds:.1f}s\n")
                out.flush()

        parts: dict[tuple[str, int], list] = {}
        jobs_payload = []
        for member, seat, path in pending:
            for seed in PANEL_SEEDS:
                payload = dict(base, kind=member["kind"], member_id=member["id"], seat=seat,
                               seed=seed, bot=member.get("rung", 0))
                if member["kind"] == "policy":
                    payload["opponent"] = str(member_bins[member["id"]])
                    payload["opponent_record"] = member["path"]
                jobs_payload.append((member, seat, path, payload))
        # The self-match shares the pool, so it adds no wall-clock round.
        for seed in PANEL_SEEDS:
            jobs_payload.append((SELF_MEMBER, 0, dest / "self-match.json", dict(
                base, kind="self", member_id="self", seat=0, seed=seed,
                opponent=str(weights))))
        timeout_s = PANEL_PAYLOAD_TIMEOUT_S if payload_timeout_s is None else float(payload_timeout_s)
        if play is not None:
            for member, seat, path, payload in jobs_payload:
                started = time.monotonic()
                header, records = play(payload)
                elapsed = time.monotonic() - started
                if elapsed > timeout_s:
                    raise RuntimeError(
                        f"panel payload {member['id']} seat {seat} seed {payload['seed']} "
                        f"exceeded {timeout_s:g}s")
                parts.setdefault((member["id"], seat), []).append((payload["seed"], header, records))
                note_progress(member["id"], seat, payload["seed"], elapsed)
        else:
            # Reviewer 11.1: at most `jobs` payloads in flight, so a payload's
            # clock starts when a worker takes it, not while it waits in the
            # queue. A payload past the timeout kills the pool and names itself.
            context = multiprocessing.get_context("forkserver")
            pool = ProcessPoolExecutor(max_workers=max(1, jobs), mp_context=context)
            queue = list(jobs_payload)
            running: dict = {}
            failed = False
            try:
                while queue or running:
                    while queue and len(running) < max(1, jobs):
                        member, seat, path, payload = queue.pop(0)
                        running[pool.submit(worker or _worker, payload)] = (
                            member, seat, path, payload, time.monotonic())
                    done, _ = wait(list(running), timeout=min(1.0, timeout_s),
                                   return_when=FIRST_COMPLETED)
                    for future in done:
                        member, seat, path, payload, started = running.pop(future)
                        parts.setdefault((member["id"], seat), []).append(future.result())
                        note_progress(member["id"], seat, payload["seed"],
                                      time.monotonic() - started)
                    now = time.monotonic()
                    for member, seat, path, payload, started in running.values():
                        if now - started > timeout_s:
                            raise RuntimeError(
                                f"panel payload {payload['member_id']} seat {payload['seat']} "
                                f"seed {payload['seed']} exceeded {timeout_s:g}s")
            except BaseException:
                failed = True
                raise
            finally:
                if failed:
                    for process in list(getattr(pool, "_processes", {}).values()):
                        process.kill()
                pool.shutdown(wait=not failed, cancel_futures=True)
        by_member = {member["id"]: member for member in panel["members"]}
        self_record = _self_summary(parts.pop(("self", 0)), ladder_eval)
        self_record.update({"panel": version, "candidate": run_id, "checkpoint": name,
                            "checkpoint_sha256": digest})
        _write(dest / "self-match.json", self_record)
        if skipped:
            _write(dest / "summary.json", {
                "candidate": parsed.text, "checkpoint": name,
                "checkpoint_sha256": digest, "skipped_members": skipped,
            })
        written = set()
        for member, seat, path in pending:
            key = (member["id"], seat)
            if key in written:
                continue
            payload = dict(base, seat=seat, bot=member.get("rung", 0))
            if member["kind"] == "policy":
                payload["opponent_record"] = member["path"]
            report = _assemble(
                ladder_eval, payload, parts[key], version, by_member[member["id"]], sidecar_sha,
                candidate=parsed, committed_sidecar=committed_sidecar)
            _write(path, report)
            written.add(key)
            print(f"panel {run_id} {member['id']} seat {seat}: wrote {path}")
        return dest
    finally:
        if owned is not None:
            import shutil
            shutil.rmtree(owned, ignore_errors=True)


def _fake_episode(index: int) -> dict:
    return {
        "episode": index, "outcome": "D", "perf": 0.5, "hp_diff": 0, "hp_diff_sum": 0,
        "episode_length": 1.0, "entropy_in_range": 0.0, "attacks_into_block": 0.0,
        "mean_distance": 0.0, "fireballs_per_round": 0.0, "time_cornered": 0.0,
        "attacks_landed_per_round": 0.0, "decision_policy_entropy": 0.0,
        "decision_top_prob": 1.0,
    }


def _candidate_self_test() -> None:
    accepted = {
        "s10-botleague-d8-s73": ("s10-botleague-d8-s73", None, None, None),
        "s10-botleague-d8-s73@49807360": ("s10-botleague-d8-s73", 49807360, None, None),
        "s10-botleague-d8-s73~argmax": ("s10-botleague-d8-s73", None, "argmax", None),
        "s10-botleague-d8-s73@49807360~t0.5": ("s10-botleague-d8-s73", 49807360, "sample", 0.5),
    }
    for text, expect in accepted.items():
        got = parse_candidate(text)
        if (got.run_id, got.step, got.sampling, got.temperature) != expect:
            raise SystemExit(f"panel self-test: {text} parsed as {got.__dict__}")
    if parse_candidate("s10-botleague-d8-s73@49807360").suffix != "49807360":
        raise SystemExit("panel self-test: a step label's ladder suffix was not the step")
    if parse_candidate("s10-botleague-d8-s73~argmax").suffix != "argmax":
        raise SystemExit("panel self-test: an argmax label's ladder suffix was not argmax")
    if parse_candidate("s10-botleague-d8-s73@49807360~t0.5").suffix != "49807360~t0.5":
        raise SystemExit("panel self-test: a temperature label's ladder suffix dropped the step")
    for text in ("s10~t1.0", "s10~sample", "s10~t1", "s10~t0", "s10~nope"):
        try:
            parse_candidate(text)
        except SystemExit as exc:
            if text.rsplit("~", 1)[-1] not in str(exc) and "temperature" not in str(exc):
                raise SystemExit(f"panel self-test: {text} said {exc}")
        else:
            raise SystemExit(f"panel self-test: {text} was accepted")
    with tempfile.TemporaryDirectory(prefix="oice-label-") as tmp:
        root = Path(tmp)
        side = root / "w.json"
        side.write_text(json.dumps({"sampling": "sample", "obs_spec": 3}) + "\n", encoding="utf-8")
        committed = sha256_file(side)
        apply_candidate_sidecar(side, parse_candidate("run~argmax"))
        staged = sha256_file(side)
        data = json.loads(side.read_text(encoding="utf-8"))
        if data.get("sampling") != "argmax" or data.get("temperature") != 1.0 or staged == committed:
            raise SystemExit(f"panel self-test: staged sidecar was {data} {staged}")
        report = {
            "policy": {"checkpoint_sha256": "abc", "sidecar_sha256": committed},
            "setup": {
                "seat": 0, "delay": PANEL_DELAY, "rounds": PANEL_ROUNDS,
                "round_frames": PANEL_ROUND_FRAMES, "action_repeat": PANEL_ACTION_REPEAT,
                "policy_cadence": PANEL_CADENCE, "char_p1": "ZEN", "char_p2": "ZEN",
                "seeds": list(PANEL_SEEDS), "episodes": _episode_count(PANEL_EPISODES),
            },
            "results": {"hp_differential": {"n": _episode_count(PANEL_EPISODES)}},
        }
        if not _setup_matches(
                report, seat=0, candidate_sha="abc", episodes=PANEL_EPISODES):
            raise SystemExit("panel self-test: a default cell no longer matches itself")
        if _setup_matches(
                report, seat=0, candidate_sha="abc", episodes=PANEL_EPISODES,
                candidate_sidecar=staged):
            raise SystemExit("panel self-test: an argmax candidate reused the default cell")
        report["setup"]["candidate_sampling"] = "argmax"
        report["setup"]["candidate_temperature"] = 1.0
        report["policy"]["sidecar_sha256"] = staged
        if _setup_matches(report, seat=0, candidate_sha="abc", episodes=PANEL_EPISODES):
            raise SystemExit("panel self-test: a default candidate reused an argmax cell")
    got = parse_candidate("run~t0.50")
    if got.text != "run~t0.5" or got.suffix != "t0.5" or got.temperature != 0.5:
        raise SystemExit(f"panel self-test: t0.50 parsed as {got.text} {got.suffix}")
    a = label_stage("panel", "s10-botleague-d8-s73~argmax")
    b = label_stage("panel", "s10-botleague-d8-s73~t0.5")
    if a == b or "-sm-" not in a:
        raise SystemExit(f"panel self-test: two labels shared a stage ({a}, {b})")
    ema = parse_candidate("s10-botleague-d8-s73@49807360.ema")
    if (ema.run_id, ema.step, ema.ema, ema.sampling) != (
            "s10-botleague-d8-s73", 49807360, True, None):
        raise SystemExit(f"panel self-test: @N.ema parsed as {ema.__dict__}")
    if ema.suffix != "49807360.ema":
        raise SystemExit(f"panel self-test: @N.ema ladder suffix was {ema.suffix}")
    if checkpoint_name(ema.step, ema.ema) != "0000000049807360.ema.bin":
        raise SystemExit("panel self-test: checkpoint_name dropped .ema")
    greedy_ema = parse_candidate("s10-botleague-d8-s73@49807360.ema~argmax")
    if not greedy_ema.ema or greedy_ema.sampling != "argmax" or greedy_ema.step != 49807360:
        raise SystemExit(f"panel self-test: @N.ema~argmax parsed as {greedy_ema.__dict__}")
    if greedy_ema.suffix != "49807360.ema~argmax" or ".ema" not in label_stage("ladder", greedy_ema.text):
        raise SystemExit(
            f"panel self-test: ema label lost its directory suffix ({greedy_ema.suffix})")
    both = [
        "0000000000000001.bin",
        "0000000000000002.bin",
        "0000000000000002.ema.bin",
    ]
    if live_checkpoint_names(both)[-1] != "0000000000000002.bin":
        raise SystemExit("panel self-test: the default checkpoint was the EMA file")
    if ema_checkpoint_names(both) != ["0000000000000002.ema.bin"]:
        raise SystemExit("panel self-test: the EMA listing dropped the ema file")
    if checkpoint_step("0000000000000002.ema.bin") != 2:
        raise SystemExit("panel self-test: an EMA stem was not the step")
    with tempfile.TemporaryDirectory(prefix="oice-ema-pick-") as tmp:
        root = Path(tmp)
        for name in both:
            (root / name).write_bytes(b"w")
        picked = default_live_checkpoint(list(root.glob("*.bin")))
        if picked.name != "0000000000000002.bin":
            raise SystemExit(f"panel self-test: default pick was {picked.name}")


def _skip_member_self_test() -> None:
    """A candidate that is a member writes no cell for itself. The other
    member is played, and summary.json names the skip."""
    with tempfile.TemporaryDirectory(prefix="oice-panel-skip-") as tmp:
        root = Path(tmp)
        side = b'{"obs_spec": 3}\n'
        same = root / "same.bin"
        same.write_bytes(b"same-weights")
        same.with_suffix(".json").write_bytes(side)
        other = root / "other.bin"
        other.write_bytes(b"other-weights")
        other.with_suffix(".json").write_bytes(side)
        binary = root / "env_eval"
        binary.write_bytes(b"not-run\n")
        panel_path = root / "v9.json"
        panel_path.write_text(json.dumps({
            "version": "v9",
            "members": [
                {
                    "id": "same-s", "kind": "policy", "run": "toy", "step": 1,
                    "path": "eval/runs/toy/checkpoints/0000000000000001.bin",
                    "bin_sha256": sha256_file(same),
                    "sidecar_sha256": sha256_file(same.with_suffix(".json")),
                    "obs_spec": 3,
                },
                {
                    "id": "other-s", "kind": "policy", "run": "other", "step": 2,
                    "path": "eval/runs/other/checkpoints/0000000000000002.bin",
                    "bin_sha256": sha256_file(other),
                    "sidecar_sha256": sha256_file(other.with_suffix(".json")),
                    "obs_spec": 3,
                },
            ],
        }), encoding="utf-8")
        played: list[str] = []

        def play(payload: dict):
            played.append(payload["member_id"])
            header = {
                "rounds": 1, "round_frames": 1, "delay": 0, "action_repeat": 1,
                "char_p1": "ZEN", "char_p2": "ZEN", "seat": payload["seat"],
                "policy_cadence": "decision",
            }
            return header, [_fake_episode(0)]

        out = root / "out"
        run_panel(
            "toy@1", panel_path, out_dir=out, weights_local=same, episodes=3,
            staged={"other-s": other}, play=play, binary=binary, check_sums=False, jobs=1)
        if "same-s" in played:
            raise SystemExit(f"panel self-test: a member candidate was played ({played})")
        if played.count("other-s") != 6 or played.count("self") != 3:
            raise SystemExit(f"panel self-test: the other member was not played ({played})")
        summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
        if summary.get("skipped_members") != ["same-s"]:
            raise SystemExit(f"panel self-test: skipped_members was {summary}")
        if list(out.glob("same-s-seat*.json")):
            raise SystemExit("panel self-test: a skipped member wrote a cell")


def _selftest_pool_worker(payload: dict):
    """Reviewer 11.1. The toy play, as a top-level function the pool can
    pickle. A payload for member `slow` sleeps past any small timeout."""
    if payload["member_id"] == "slow":
        time.sleep(30)
    per_seed = max(1, payload["episodes"] // len(PANEL_SEEDS))
    header = {
        "rounds": PANEL_ROUNDS, "round_frames": PANEL_ROUND_FRAMES, "delay": PANEL_DELAY,
        "action_repeat": PANEL_ACTION_REPEAT, "char_p1": "ZEN", "char_p2": "ZEN",
        "seat": payload["seat"], "policy_cadence": PANEL_CADENCE,
    }
    return payload["seed"], header, [_fake_episode(i) for i in range(per_seed)]


def _pool_self_test(panel_path: Path, weights: Path, opponent: Path, sequential: Path,
                    root: Path, reports: Path) -> None:
    """Reviewer 11.1. The process pool writes the same cells as the
    in-process play, logs one progress line per payload, and a payload past
    its timeout fails the panel by name instead of hanging it."""
    pooled = root / "pooled"
    run_panel(
        "toy-run", panel_path, weights_local=weights, episodes=6, jobs=2,
        staged={"toy": opponent}, out_dir=pooled, binary=weights, check_sums=False,
        reports_root=reports, worker=_selftest_pool_worker)
    for cell in sorted(sequential.glob("*.json")):
        if (pooled / cell.name).read_bytes() != cell.read_bytes():
            raise SystemExit(f"panel self-test: the pool changed {cell.name}")
    lines = (pooled / "progress.log").read_text(encoding="utf-8").splitlines()
    total = len(lines)
    if total < 2 or lines[-1].split()[1] != f"{total}/{total}":
        raise SystemExit(f"panel self-test: progress.log was {lines}")
    slow_panel = json.loads(panel_path.read_text(encoding="utf-8"))
    slow_panel["members"] = [dict(m, id="slow") for m in slow_panel["members"] if m["kind"] == "policy"]
    slow_path = root / "slow" / "v1.json"
    slow_path.parent.mkdir()
    slow_path.write_text(json.dumps(slow_panel) + "\n", encoding="utf-8")
    started = time.monotonic()
    try:
        run_panel(
            "toy-run", slow_path, weights_local=weights, episodes=6, jobs=2,
            staged={"slow": opponent}, out_dir=root / "slow-out", binary=weights,
            check_sums=False, worker=_selftest_pool_worker, payload_timeout_s=1)
    except RuntimeError as exc:
        if "slow" not in str(exc) or "exceeded" not in str(exc):
            raise SystemExit(f"panel self-test: a timed-out payload said {exc}")
    else:
        raise SystemExit("panel self-test: a payload past its timeout did not fail")
    if time.monotonic() - started > 20:
        raise SystemExit("panel self-test: the timed-out pool was not killed")


def self_test() -> None:
    """A two-member toy panel. A sha mismatch is refused before any episode.
    A ladder cell with this setup is copied and not re-run."""
    _candidate_self_test()
    _skip_member_self_test()
    calls: list[tuple[str, int]] = []

    def play(payload: dict):
        calls.append((payload["member_id"], payload["seat"]))
        per_seed = max(1, payload["episodes"] // len(PANEL_SEEDS))
        header = {
            "rounds": PANEL_ROUNDS, "round_frames": PANEL_ROUND_FRAMES, "delay": PANEL_DELAY,
            "action_repeat": PANEL_ACTION_REPEAT, "char_p1": "ZEN", "char_p2": "ZEN",
            "seat": payload["seat"], "policy_cadence": PANEL_CADENCE,
        }
        return header, [_fake_episode(i) for i in range(per_seed)]

    with tempfile.TemporaryDirectory(prefix="oice-panel-") as tmp:
        root = Path(tmp)
        blob = b"panel-self-test-weights"
        side = b'{"obs_spec": 2, "obs_size": 210}\n'
        weights = root / "candidate.bin"
        weights.write_bytes(blob)
        weights.with_suffix(".json").write_bytes(side)
        opponent = root / "opponent.bin"
        opponent.write_bytes(b"panel-self-test-opponent")
        opponent.with_suffix(".json").write_bytes(side)
        digest = sha256_file(weights)
        panel = {
            "version": "v1",
            "members": [
                {"id": "bot8", "kind": "bot", "rung": 8},
                {
                    "id": "toy", "kind": "policy", "run": "toy-run", "step": 1,
                    "path": "eval/runs/toy-run/checkpoints/0000000000000001.bin",
                    "bin_sha256": sha256_file(opponent),
                    "sidecar_sha256": sha256_file(opponent.with_suffix(".json")),
                    "obs_spec": 2,
                },
            ],
        }
        panel_path = root / "v1.json"
        panel_path.write_text(json.dumps(panel) + "\n", encoding="utf-8")
        bad = json.loads(json.dumps(panel))
        bad["members"][1]["bin_sha256"] = "0" * 64
        bad_dir = root / "bad"
        bad_dir.mkdir()
        bad_path = bad_dir / "v1.json"
        bad_path.write_text(json.dumps(bad) + "\n", encoding="utf-8")
        try:
            run_panel(
                "toy-run", bad_path, weights_local=weights, episodes=6, jobs=1,
                staged={"toy": opponent}, play=play, out_dir=root / "bad-out",
                binary=weights, check_sums=False)
        except SystemExit as exc:
            text = str(exc)
            if "toy" not in text or "sha256" not in text:
                raise SystemExit(f"panel self-test: a sha mismatch said {exc}")
        else:
            raise SystemExit("panel self-test: a sha mismatch was played")
        if calls:
            raise SystemExit(f"panel self-test: a refused panel played {calls}")
        bad_out = root / "bad-out"
        if bad_out.is_dir() and list(bad_out.glob("*.json")):
            raise SystemExit("panel self-test: a refused panel wrote a cell")

        n = _episode_count(6)
        reused = {
            "harness": "env_eval",
            "source": "ladder",
            "opponent": {"bot": 8, "bots_md": 4, "char": "ZEN"},
            "policy": {"kind": "checkpoint", "checkpoint_sha256": digest, "seeds": [1, 2, 3]},
            "setup": {
                "seat": 0, "delay": PANEL_DELAY, "rounds": PANEL_ROUNDS,
                "round_frames": PANEL_ROUND_FRAMES, "action_repeat": PANEL_ACTION_REPEAT,
                "policy_cadence": PANEL_CADENCE, "char_p1": "ZEN", "char_p2": "ZEN",
                "seeds": [1, 2, 3], "episodes": n,
            },
            "results": {
                "win_rate": {"value": 0.5, "low": 0.4, "high": 0.6, "n": n},
                "hp_differential": {"mean": 12.0, "low": 10.0, "high": 14.0, "n": n},
            },
        }
        reports = root / "reports"
        (reports / "toy-run").mkdir(parents=True)
        (reports / "toy-run" / "bot8-seat0.json").write_text(json.dumps(reused) + "\n", encoding="utf-8")
        # Seat 1 has no committed cell, so that seat is played. Seat 0 is not.
        out = root / "out"
        run_panel(
            "toy-run", panel_path, weights_local=weights, episodes=6, jobs=1,
            staged={"toy": opponent}, play=play, out_dir=out,
            reports_root=reports, binary=weights, check_sums=False)
        if ("bot8", 0) in calls:
            raise SystemExit(f"panel self-test: a reused ladder cell was re-run ({calls})")
        if calls.count(("bot8", 1)) != 3 or calls.count(("toy", 0)) != 3 or calls.count(("toy", 1)) != 3:
            raise SystemExit(f"panel self-test: toy panel calls were {calls}")
        if calls.count(("self", 0)) != 3:
            raise SystemExit(f"panel self-test: the self-match was not once ({calls})")
        self_record = json.loads((out / "self-match.json").read_text(encoding="utf-8"))
        if self_record.get("passed") is not True or self_record["mean_score"]["n"] != _episode_count(6):
            raise SystemExit(f"panel self-test: self-match.json was {self_record}")
        _pool_self_test(panel_path, weights, opponent, out, root, reports)
        seat0 = json.loads((out / "bot8-seat0.json").read_text(encoding="utf-8"))
        if seat0["setup"].get("panel") != "v1" or seat0["setup"].get("member") != "bot8":
            raise SystemExit(f"panel self-test: reused cell was {seat0['setup']}")
        if seat0["results"]["hp_differential"]["mean"] != 12.0:
            raise SystemExit("panel self-test: reuse rewrote the ladder margin")
        if seat0["policy"].get("sidecar_sha256") != sha256_file(weights.with_suffix(".json")):
            raise SystemExit("panel self-test: the reused cell dropped the sidecar hash")
        toy1 = json.loads((out / "toy-seat1.json").read_text(encoding="utf-8"))
        if toy1["setup"].get("member") != "toy" or toy1["setup"].get("seat") != 1:
            raise SystemExit(f"panel self-test: policy seat 1 was {toy1['setup']}")
        if toy1["setup"].get("cflags") != _load_tool("eval").ENV_EVAL_CFLAGS:
            raise SystemExit(f"panel self-test: policy cell cflags were {toy1['setup'].get('cflags')!r}")
        if "cflags" in seat0["setup"]:
            raise SystemExit("panel self-test: a reused cell was stamped with this build's cflags")
        if toy1["opponent"].get("checkpoint_sha256") != sha256_file(opponent):
            raise SystemExit("panel self-test: the policy cell has no opponent hash")
        if toy1["policy"].get("checkpoint_sha256") != digest:
            raise SystemExit("panel self-test: the policy cell has no candidate hash")
        for seat in (0, 1):
            for member_id in ("bot8", "toy"):
                if not (out / f"{member_id}-seat{seat}.json").is_file():
                    raise SystemExit(f"panel self-test: missing {member_id}-seat{seat}.json")

        # Task 6.3a. A v2 member identical to v1 is copied, not re-run.
        v2 = json.loads(json.dumps(panel))
        v2["version"] = "v2"
        v2_path = root / "v2.json"
        v2_path.write_text(json.dumps(v2) + "\n", encoding="utf-8")
        prior = root / "prior"
        cell_dir = prior / "v1" / "toy-run"
        cell_dir.mkdir(parents=True)
        opp_sha = sha256_file(opponent)
        side_sha = sha256_file(opponent.with_suffix(".json"))

        def prior_setup(seat: int, member_id: str) -> dict:
            return {
                "seat": seat, "delay": PANEL_DELAY, "rounds": PANEL_ROUNDS,
                "round_frames": PANEL_ROUND_FRAMES, "action_repeat": PANEL_ACTION_REPEAT,
                "policy_cadence": PANEL_CADENCE, "char_p1": "ZEN", "char_p2": "ZEN",
                "seeds": [1, 2, 3], "episodes": n, "panel": "v1", "member": member_id,
            }

        for seat in (0, 1):
            bot_cell = {
                "harness": "env_eval", "source": "panel",
                "opponent": {"bot": 8, "bots_md": 4, "char": "ZEN"},
                "policy": {"kind": "checkpoint", "checkpoint_sha256": digest, "seeds": [1, 2, 3]},
                "setup": prior_setup(seat, "bot8"),
                "results": {
                    "win_rate": {"value": 0.5, "low": 0.4, "high": 0.6, "n": n},
                    "hp_differential": {"mean": 21.0, "low": 10.0, "high": 30.0, "n": n},
                },
            }
            toy_cell = {
                "harness": "env_eval", "source": "panel",
                "opponent": {
                    "kind": "checkpoint", "run": "toy-run",
                    "checkpoint_sha256": opp_sha, "sidecar_sha256": side_sha,
                },
                "policy": {"kind": "checkpoint", "checkpoint_sha256": digest, "seeds": [1, 2, 3]},
                "setup": prior_setup(seat, "toy"),
                "results": {
                    "win_rate": {"value": 0.5, "low": 0.4, "high": 0.6, "n": n},
                    "hp_differential": {"mean": 7.0, "low": 1.0, "high": 9.0, "n": n},
                },
            }
            (cell_dir / f"bot8-seat{seat}.json").write_text(json.dumps(bot_cell) + "\n", encoding="utf-8")
            (cell_dir / f"toy-seat{seat}.json").write_text(json.dumps(toy_cell) + "\n", encoding="utf-8")
        calls.clear()
        out_v2 = root / "out-v2"
        run_panel(
            "toy-run", v2_path, weights_local=weights, episodes=6, jobs=1,
            staged={"toy": opponent}, play=play, out_dir=out_v2,
            reports_root=reports, panel_reports_root=prior, binary=weights, check_sums=False)
        if any(member_id in ("bot8", "toy") for member_id, _seat in calls):
            raise SystemExit(f"panel self-test: a v1 cell was re-run on v2 ({calls})")
        if calls.count(("self", 0)) != 3:
            raise SystemExit(f"panel self-test: v2 reuse dropped the self-match ({calls})")
        copied = json.loads((out_v2 / "bot8-seat0.json").read_text(encoding="utf-8"))
        if copied["setup"].get("panel") != "v2" or copied["setup"].get("reused_from") != "v1":
            raise SystemExit(f"panel self-test: reused cell was {copied['setup']}")
        if copied["results"]["hp_differential"]["mean"] != 21.0:
            raise SystemExit("panel self-test: version reuse rewrote the margin")
        copied_toy = json.loads((out_v2 / "toy-seat1.json").read_text(encoding="utf-8"))
        if copied_toy["setup"].get("reused_from") != "v1" or copied_toy["results"]["hp_differential"]["mean"] != 7.0:
            raise SystemExit(f"panel self-test: policy reuse was {copied_toy['setup']}")

        # Same checkpoint sha, or the same run and step, skips that member.
        calls.clear()
        by_sha = json.loads(json.dumps(panel))
        by_sha["members"][1]["run"] = "other-run"
        by_sha["members"][1]["step"] = 99
        by_sha["members"][1]["bin_sha256"] = digest
        sha_dir = root / "by-sha"
        sha_dir.mkdir()
        sha_path = sha_dir / "v1.json"
        sha_path.write_text(json.dumps(by_sha) + "\n", encoding="utf-8")
        sha_out = root / "sha-out"
        run_panel(
            "toy-run", sha_path, weights_local=weights, episodes=6, jobs=1,
            staged={"toy": opponent}, play=play, out_dir=sha_out,
            binary=weights, check_sums=False)
        if any(member_id == "toy" for member_id, _seat in calls):
            raise SystemExit(f"panel self-test: a sha-matched member was played ({calls})")
        if not any(member_id == "bot8" for member_id, _seat in calls):
            raise SystemExit(f"panel self-test: skipping a member dropped the rest ({calls})")
        sha_summary = json.loads((sha_out / "summary.json").read_text(encoding="utf-8"))
        if sha_summary.get("skipped_members") != ["toy"] or list(sha_out.glob("toy-seat*.json")):
            raise SystemExit(f"panel self-test: sha skip was {sha_summary}")
        calls.clear()
        by_step = json.loads(json.dumps(panel))
        by_step["members"][1]["run"] = "toy-run"
        by_step["members"][1]["step"] = 0
        step_dir = root / "by-step"
        step_dir.mkdir()
        step_path = step_dir / "v1.json"
        step_path.write_text(json.dumps(by_step) + "\n", encoding="utf-8")
        step_out = root / "step-out"
        run_panel(
            "toy-run", step_path, weights_local=weights, episodes=6, jobs=1,
            staged={"toy": opponent}, play=play, out_dir=step_out,
            binary=weights, check_sums=False)
        if any(member_id == "toy" for member_id, _seat in calls):
            raise SystemExit(f"panel self-test: a step-matched member was played ({calls})")
        step_summary = json.loads((step_out / "summary.json").read_text(encoding="utf-8"))
        if step_summary.get("skipped_members") != ["toy"]:
            raise SystemExit(f"panel self-test: step skip was {step_summary}")
    print("PANEL SELF-TEST ok: a sha mismatch is refused; a matching ladder cell is not re-run; "
          "a v1 cell reused on v2 carries reused_from; a candidate that is a member is skipped")


def main() -> None:
    if "--self-test" in sys.argv[1:]:
        self_test()
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True, help="run id, or run_id@step; default the final checkpoint")
    parser.add_argument("--panel", type=Path, default=ROOT / "eval/panel/v1.json")
    parser.add_argument("--jobs", type=int, default=0, help="parallel (member, seat, seed) jobs; 0 uses nproc")
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--weights-local", type=Path, default=None,
                        help="candidate checkpoint already on disk; checked against the run's SHA256SUMS")
    args = parser.parse_args()
    run_panel(
        args.candidate, args.panel, jobs=args.jobs, out_dir=args.out_dir,
        weights_local=args.weights_local)


if __name__ == "__main__":
    main()
