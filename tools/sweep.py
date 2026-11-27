#!/usr/bin/env python3
"""F7 Task 17a. The sweep driver. Not a scheduler.

sweeps/<sweep-id>.jsonl is a pointer: one line per attempt (run id,
overrides, base commit, status, branch, timings, host). The manifest on
the run/<id> branch is authoritative. The two records will disagree if
this file is treated as the result; it is not.

The driver runs on this machine and only talks to a Host. It does not
know what the host is, and it does not import a provider. run_sweep takes
a Host; the default is LocalHost. An arm is a set of --section.key=value
overrides on the base commit. No arm writes env/config/fice.ini.
"""
from __future__ import annotations

import argparse
import configparser
import hashlib
import io
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import box_collect  # noqa: E402
import ema_form  # noqa: E402
import pad_obs  # noqa: E402
import pad_actions  # noqa: E402
import eval as eval_tool  # noqa: E402
import panel as panel_tool  # noqa: E402
import research  # noqa: E402
import run_manifest  # noqa: E402

NEAR = 0.02  # |entropy_in_range - 3.74| at or under this aborts the arm
# The last entropy row is what the abort reads. A remote poll tails this
# many bytes instead of the console, which is megabytes after 1B steps.
ENTROPY_TAIL = 65536
# Appendix C's run is 2–4 h. A hung arm ends here unless the sweep file
# sets wall_clock_s on the arm or the sweep. The deadline includes the
# ladder: --hours and this ceiling cover training plus the ladder, about
# 40 min per arm on the 32-core box a sweep rents (2.5 h on 12 cores).
# --reap at the deadline is the same fact it always was.
DEFAULT_WALL_S = 4 * 3600


class LocalHost:
    """This machine. gpu comes from nvidia-smi, cpu from lscpu."""

    def run(self, cmd: str):
        proc = subprocess.run(cmd, shell=True, cwd=ROOT, capture_output=True, text=True)
        return proc.returncode, proc.stdout, proc.stderr

    def put(self, local: str, remote: str) -> None:
        Path(remote).write_bytes(Path(local).read_bytes())

    def get(self, remote: str, local: str) -> None:
        Path(local).write_bytes(Path(remote).read_bytes())

    @property
    def gpu(self) -> str:
        rc, out, _ = self.run("nvidia-smi --query-gpu=name --format=csv,noheader")
        return out.strip().splitlines()[0] if rc == 0 and out.strip() else "none"

    @property
    def cpu(self) -> str:
        _, out, _ = self.run("lscpu")
        for line in out.splitlines():
            if line.startswith("Model name:"):
                return line.split(":", 1)[1].strip()
        return "unknown"

    @property
    def vcpu(self) -> int:
        _, out, _ = self.run("nproc")
        return int(out.strip() or "0")


def canon_hash(overrides: dict) -> str:
    # Same bytes canon_json.py writes for an object, without that tool's
    # rounds guard. The guard stays on logs; determinism.sh depends on it.
    blob = json.dumps(overrides, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def head_sha() -> str:
    proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return proc.stdout.strip()


def manifest_commit(run_id: str) -> str:
    for ref in (f"run/{run_id}:eval/runs/{run_id}.json",
                f"origin/run/{run_id}:eval/runs/{run_id}.json"):
        show = subprocess.run(["git", "show", ref], cwd=ROOT, capture_output=True)
        if show.returncode == 0:
            return json.loads(show.stdout.decode()).get("commit") or ""
    return ""


def ini_values(commit: str) -> dict | None:
    show = subprocess.run(
        ["git", "show", f"{commit}:env/config/fice.ini"],
        cwd=ROOT, capture_output=True)
    if show.returncode != 0:
        return None
    lines = []
    for line in show.stdout.decode().splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith(";"):
            continue
        lines.append(line)
    parser = configparser.ConfigParser()
    parser.read_string("\n".join(lines))
    return {section: dict(parser.items(section)) for section in parser.sections()}


def budget_steps(overrides: dict, base_commit: str) -> str:
    """The step count the index and the manifest record. An override wins.
    An arm that sets none is the pinned ini's train.total_timesteps, not 0."""
    raw = (overrides or {}).get("train.total_timesteps")
    if raw is None or str(raw).strip() == "":
        ini = ini_values(base_commit) or {}
        raw = (ini.get("train") or {}).get("total_timesteps")
        if raw is None:
            raise SystemExit(
                f"refused: {base_commit} has no train.total_timesteps and the arm does not set one")
    return str(raw).replace("_", "")


def scheduled_checkpoint_step(overrides: dict, base_commit: str = "") -> int:
    """The last step the trainer saves: whole batches of the budget.

    vec.total_agents and train.horizon come from the arm, then the pin's
    ini, then the fice defaults 8192 and 64."""
    steps = int(budget_steps(overrides, base_commit))
    ini = {}
    agents_raw = (overrides or {}).get("vec.total_agents")
    horizon_raw = (overrides or {}).get("train.horizon")
    if agents_raw is None or horizon_raw is None:
        ini = ini_values(base_commit) or {}
    if agents_raw is None:
        agents_raw = (ini.get("vec") or {}).get("total_agents", "8192")
    if horizon_raw is None:
        horizon_raw = (ini.get("train") or {}).get("horizon", "64")
    batch = int(str(agents_raw).replace("_", "")) * int(str(horizon_raw).replace("_", ""))
    if batch <= 0:
        raise SystemExit("scheduled checkpoint: batch is 0")
    return (steps // batch) * batch


def trainer_exit_code(status: str) -> str | None:
    prefix = "failed: trainer exit "
    if isinstance(status, str) and status.startswith(prefix):
        code = status[len(prefix):].strip()
        return code or None
    return None


def collect_after_exit(status: str, checkpoint_present: bool) -> tuple[str, str | None]:
    """A finished scheduled checkpoint is collected even when the process
    was killed afterwards. The exit code is the flag on the record."""
    code = trainer_exit_code(status)
    if code is not None and code != "0" and checkpoint_present:
        return "ok", code
    return status, None


def scheduled_checkpoint_present(host, run_id: str, step: int) -> bool:
    name = f"{step:016d}.bin"
    remote = getattr(host, "remote_root", None)
    if remote:
        path = f"{remote}/third_party/PufferLib/checkpoints/fice/{run_id}/{name}"
        fn = getattr(host, "path_exists", None)
        return bool(fn(path)) if fn else False
    return (ROOT / "third_party/PufferLib/checkpoints/fice" / run_id / name).is_file()


# ARCHITECTURE_IMPLEMENTATION.md Stage 1 (Tasks 1.1 and 1.2): neutral
# clears all three key slots, and every round resets recurrent state,
# decision phase and latched keys. A pin on one side of this commit and a
# pin on the other train and ladder under different control contracts, so
# the same overrides are not the same arm.
CONTROL_CONTRACT = "ee17d905ea185137bf2e78dce655d6c4b9ebe5be"


def control_contract(commit: str) -> int | None:
    """2 when the commit contains Stage 1, 1 when it does not, None when
    git cannot tell (an unknown commit)."""
    probe = subprocess.run(
        ["git", "merge-base", "--is-ancestor", CONTROL_CONTRACT, commit],
        cwd=ROOT, capture_output=True)
    if probe.returncode == 0:
        return 2
    if probe.returncode == 1:
        return 1
    return None


def obs_spec_at(commit: str) -> int | None:
    """FICE_OBS_SPEC_VERSION at that commit, or None when git cannot show
    engine/fice.h or the define is absent."""
    commit = commit.removesuffix("-dirty")
    show = subprocess.run(
        ["git", "show", f"{commit}:engine/fice.h"],
        cwd=ROOT, capture_output=True, text=True)
    if show.returncode != 0:
        return None
    match = re.search(r"^#define FICE_OBS_SPEC_VERSION\s+(\d+)\s*$", show.stdout, re.M)
    return int(match.group(1)) if match else None


def same_committed_config(left: str, right: str) -> bool:
    """The same override dict on two inis is not the same arm, and neither
    is the same ini on two control contracts or two observation specs. A
    missing ini, an unknown commit, or an unreadable spec cannot be told
    apart, so it counts as the same and the duplicate is refused."""
    # A box manifest names its pin with "-dirty" (the sweep file and the
    # frozen proposal are on the box's tree); the pin is the commit.
    left, right = left.removesuffix("-dirty"), right.removesuffix("-dirty")
    a, b = ini_values(left), ini_values(right)
    if a is None or b is None:
        return True
    ca, cb = control_contract(left), control_contract(right)
    if ca is not None and cb is not None and ca != cb:
        return False
    sa, sb = obs_spec_at(left), obs_spec_at(right)
    if sa is not None and sb is not None and sa != sb:
        return False
    return a == b


def console_overrides(run_id: str) -> dict:
    """The flags the box actually passed, from the console's COMMAND line.
    --base.run_id is the arm's name, not an override."""
    ref = f"origin/run/{run_id}:eval/runs/{run_id}/{run_id}.console"
    show = subprocess.run(["git", "show", ref], cwd=ROOT, capture_output=True, text=True)
    if show.returncode != 0:
        raise SystemExit(f"{run_id}: console could not be read: {show.stderr.strip()}")
    line = show.stdout.splitlines()[0] if show.stdout else ""
    match = re.search(r'COMMAND="([^"]*)"', line)
    if not match:
        raise SystemExit(f"{run_id}: console has no COMMAND")
    overrides = {}
    for token in shlex.split(match.group(1)):
        if not token.startswith("--") or "=" not in token[2:]:
            continue
        key, value = token[2:].split("=", 1)
        if key == "base.run_id":
            continue
        overrides[key] = value
    return overrides


_RUN_BRANCH_PROPOSALS: list[tuple[str, dict]] | None = None


def _cat_file_batch(specs: list[str]) -> list[bytes | None]:
    """One git process for many blobs. A missing spec is None."""
    if not specs:
        return []
    proc = subprocess.run(
        ["git", "cat-file", "--batch"],
        cwd=ROOT, input=("\n".join(specs) + "\n").encode(),
        capture_output=True)
    data = proc.stdout
    out: list[bytes | None] = []
    index = 0
    for _spec in specs:
        if index >= len(data):
            out.append(None)
            continue
        newline = data.find(b"\n", index)
        if newline < 0:
            out.append(None)
            break
        header = data[index:newline]
        index = newline + 1
        if header.endswith(b" missing"):
            out.append(None)
            continue
        parts = header.split()
        try:
            size = int(parts[-1])
        except (ValueError, IndexError):
            out.append(None)
            continue
        out.append(data[index:index + size])
        index += size
        if index < len(data) and data[index:index + 1] == b"\n":
            index += 1
    return out


def run_branch_proposals() -> list[tuple[str, dict]]:
    """Proposals embedded in run/<id> manifests. The e8 canary's proposal
    lives on origin/run and is not checked out under eval/research."""
    global _RUN_BRANCH_PROPOSALS
    if _RUN_BRANCH_PROPOSALS is not None:
        return _RUN_BRANCH_PROPOSALS
    listed = subprocess.run(
        ["git", "for-each-ref", "--format=%(refname)",
         "refs/heads/run", "refs/remotes/origin/run"],
        cwd=ROOT, capture_output=True, text=True)
    refs = listed.stdout.splitlines() if listed.returncode == 0 else []
    refs.sort(key=lambda ref: (0 if ref.startswith("refs/heads/run/") else 1, ref))
    ids: list[str] = []
    specs: list[str] = []
    for ref in refs:
        if ref.startswith("refs/heads/run/"):
            run_id = ref[len("refs/heads/run/"):]
        elif ref.startswith("refs/remotes/origin/run/"):
            run_id = ref[len("refs/remotes/origin/run/"):]
        else:
            continue
        if not run_id or "/" in run_id:
            continue
        ids.append(run_id)
        specs.append(f"{ref}:eval/runs/{run_id}.json")
    rows: list[tuple[str, dict]] = []
    seen: set[str] = set()
    for run_id, blob in zip(ids, _cat_file_batch(specs)):
        if blob is None or run_id in seen:
            continue
        try:
            manifest = json.loads(blob.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        proposal = manifest.get("proposal") if isinstance(manifest, dict) else None
        if isinstance(proposal, dict):
            rows.append((run_id, proposal))
            seen.add(run_id)
    _RUN_BRANCH_PROPOSALS = rows
    return rows


def superseded_ids() -> set[str]:
    """Arms a later proposal replaces. judged_run skips these."""
    found: set[str] = set()

    def take(data: object) -> None:
        if not isinstance(data, dict):
            return
        old = data.get("supersedes")
        if isinstance(old, str) and old.strip():
            found.add(old.strip())

    research_root = ROOT / "eval/research"
    if research_root.is_dir():
        for prop in research_root.glob("*/proposal.json"):
            try:
                take(json.loads(prop.read_text(encoding="utf-8")))
            except (OSError, json.JSONDecodeError):
                continue
    for _run_id, proposal in run_branch_proposals():
        take(proposal)
    return found


def judged_run(overrides: dict, base_commit: str = "") -> str | None:
    """Run id of an already-judged arm with this override set, if there is one.

    The same flags on a different committed ini are a different arm. Task 15
    changed hp_shaping and gae_lambda, so an empty override set is f7-run
    only against that run's ini. An arm named by a later proposal's
    supersedes field is skipped, so the later run is the one a duplicate
    is compared against.
    """
    want = canon_hash(overrides)
    base = base_commit or head_sha()
    skip = superseded_ids()

    def hit(run_id: str) -> str | None:
        if run_id in skip:
            return None
        prior = manifest_commit(run_id)
        if prior and base and not same_committed_config(prior, base):
            return None
        return run_id

    research_root = ROOT / "eval/research"
    if research_root.is_dir():
        # Every proposal that names an override set, including the two
        # f7-17a arms the driver wrote and never collected. A missing
        # verdict does not make the arm invisible.
        for prop in sorted(research_root.glob("*/proposal.json")):
            got = json.loads(prop.read_text(encoding="utf-8")).get("overrides")
            if isinstance(got, dict) and canon_hash(got) == want:
                found = hit(prop.parent.name)
                if found:
                    return found
    for index in (ROOT / "sweeps").glob("*.jsonl"):
        for line in index.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") != "collected":
                continue
            if not (research_root / row["run_id"] / "verdict.json").is_file():
                continue
            if canon_hash(row["overrides"]) == want:
                found = hit(row["run_id"])
                if found:
                    return found
    for run_id, proposal in run_branch_proposals():
        got = proposal.get("overrides")
        if isinstance(got, dict) and canon_hash(got) == want:
            found = hit(run_id)
            if found:
                return found
    return None


def already_collected(run_id: str) -> bool:
    """run/<id> with a valid manifest, from the local branch or the remote."""
    for ref in (f"run/{run_id}:eval/runs/{run_id}.json",
                f"origin/run/{run_id}:eval/runs/{run_id}.json"):
        show = subprocess.run(["git", "show", ref], cwd=ROOT, capture_output=True)
        if show.returncode == 0:
            return not run_manifest.validate(json.loads(show.stdout.decode()))
    return False


def append_index(sweep_id: str, row: dict, root: Path | None = None) -> None:
    path = (root or ROOT) / "sweeps" / f"{sweep_id}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def bind_overrides(arm: dict) -> dict:
    """The arm's overrides are what ran. The proposal's copy is the same
    object, written here, so the hash later arms are checked against is
    the run and not a second field that can drift."""
    proposal = dict(arm.get("proposal") or {})
    ran = arm.get("overrides")
    if not isinstance(ran, dict):
        raise SystemExit(f"refused before build: {arm.get('id')}: arm overrides must be an object")
    if "overrides" in proposal and proposal["overrides"] != ran:
        raise SystemExit(
            f"refused before build: {arm.get('id')}: proposal overrides differ from the overrides the arm runs")
    proposal["overrides"] = dict(ran)
    return proposal


def freeze(run_id: str, proposal: dict, root: Path | None = None) -> Path:
    """Write the proposal before the arm starts. A second launch with a
    different block is a refusal; the same bytes are left alone."""
    dest = (root or ROOT) / "eval/research" / run_id / "proposal.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(proposal, indent=2) + "\n"
    if dest.exists() and dest.read_text(encoding="utf-8") != blob:
        raise SystemExit(f"{run_id}: proposal already frozen and differs")
    if not dest.exists():
        dest.write_text(blob, encoding="utf-8")
    return dest


_FROZEN_RUN = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)@([0-9]+)$")


def parse_frozen_run(spec: str) -> tuple[str, int]:
    text = str(spec).strip()
    if text.endswith(".ema") or ".ema@" in text or text.endswith(".ema.bin"):
        raise SystemExit(
            f"selfplay.frozen_run {spec!r} is an EMA checkpoint; "
            "an EMA file is not a pool member")
    match = _FROZEN_RUN.fullmatch(text)
    if not match:
        raise SystemExit(f"selfplay.frozen_run {spec!r} is not <run_id>@<step>")
    return match.group(1), int(match.group(2))


_BOT_ENTRY = re.compile(r"^bot:([0-9]+)$")


def parse_frozen_entry(spec: str) -> dict:
    """A frozen_runs entry is <run_id>@<step> or bot:<id>, in that list's order."""
    text = str(spec).strip()
    bot = _BOT_ENTRY.fullmatch(text)
    if bot:
        bot_id = int(bot.group(1))
        limit = eval_tool.num_bots()
        if bot_id >= limit:
            raise SystemExit(
                f"selfplay.frozen_runs bot id {bot_id} is not 0..{limit - 1}")
        return {"kind": "bot", "id": bot_id}
    if text.startswith("bot:"):
        raise SystemExit(
            f"selfplay.frozen_runs {text!r} is not bot:<id> with id in "
            f"0..{eval_tool.num_bots() - 1}")
    run_id, step = parse_frozen_run(text)
    return {"kind": "policy", "run": run_id, "step": step}


def parse_frozen_runs(spec: str) -> list[str]:
    parts = [part.strip() for part in str(spec).split(",")]
    if not parts or any(part == "" for part in parts):
        raise SystemExit(
            f"selfplay.frozen_runs {spec!r} is not "
            "<run_id>@<step> or bot:<id>, ...")
    for part in parts:
        parse_frozen_entry(part)
    # 18.3c. An all-bot list is allowed: the trainer loads no file for it and the slots' networks copy the run's epoch-0 checkpoint.
    return parts


def frozen_path_token(item: dict) -> str:
    """The trainer's frozen_path token. A bot slot is bot:<id>, not a file."""
    if item.get("kind") == "bot":
        return f"bot:{item['id']}"
    return item["path"]


def _sums_digest(text: str, rel: str) -> str | None:
    for line in text.splitlines():
        parts = line.strip().split(None, 1)
        if len(parts) == 2 and parts[1].strip().lstrip("*") == rel:
            return parts[0].strip().lower()
    return None


def resolve_frozen_run(spec: str, run, stage_root: str = "/tmp/oice-frozen") -> dict:
    """Fetch origin/run/<id> where `run` executes and stage that checkpoint.

    The .bin must be listed in that branch's SHA256SUMS and match. The
    sidecar must be the blob beside it on the same commit. Run branches
    written so far do not list the sidecar in SHA256SUMS; a line that is
    present is checked the same way as the .bin.
    """
    run_id, step = parse_frozen_run(spec)
    ref = f"origin/run/{run_id}"
    rc, out, err = run(f"git fetch origin {shlex.quote('run/' + run_id)}")
    if rc != 0:
        detail = (err or out).strip()
        raise SystemExit(
            f"selfplay.frozen_run {spec}: git fetch origin run/{run_id} failed: {detail}")
    name = f"{step:016d}.bin"
    bin_rel = f"eval/runs/{run_id}/checkpoints/{name}"
    side_rel = bin_rel[:-4] + ".json"
    sums_rel = f"eval/runs/{run_id}/SHA256SUMS"
    rc, sums, err = run(f"git show {shlex.quote(ref + ':' + sums_rel)}")
    if rc != 0:
        raise SystemExit(
            f"selfplay.frozen_run {spec}: origin/run/{run_id} has no {sums_rel}")
    rc, _, _ = run(f"git cat-file -e {shlex.quote(ref + ':' + bin_rel)}")
    if rc != 0:
        raise SystemExit(
            f"selfplay.frozen_run {spec}: {bin_rel} is not on origin/run/{run_id}")
    rc, _, _ = run(f"git cat-file -e {shlex.quote(ref + ':' + side_rel)}")
    if rc != 0:
        raise SystemExit(
            f"selfplay.frozen_run {spec}: sidecar {side_rel} is not on origin/run/{run_id}")
    recorded_bin = _sums_digest(sums, bin_rel)
    if recorded_bin is None:
        raise SystemExit(
            f"selfplay.frozen_run {spec}: {bin_rel} is not in origin/run/{run_id}'s SHA256SUMS")
    stage = f"{str(stage_root).rstrip('/')}/{run_id}"
    rc, out, err = run(
        f"rm -rf {shlex.quote(stage)} && mkdir -p {shlex.quote(stage)} && "
        f"git archive {shlex.quote(ref)} {shlex.quote(bin_rel)} {shlex.quote(side_rel)} "
        f"| tar -x -C {shlex.quote(stage)}")
    if rc != 0:
        raise SystemExit(
            f"selfplay.frozen_run {spec}: could not stage {bin_rel}: {(err or out).strip()}")
    bin_path = f"{stage}/{bin_rel}"
    side_path = f"{stage}/{side_rel}"

    def digest(path: str) -> str:
        rc, hashed, herr = run(f"sha256sum {shlex.quote(path)}")
        if rc != 0 or not hashed.strip():
            raise SystemExit(
                f"selfplay.frozen_run {spec}: sha256sum {path} failed: {(herr or hashed).strip()}")
        return hashed.split()[0].strip().lower()

    got_bin = digest(bin_path)
    got_side = digest(side_path)
    if got_bin != recorded_bin:
        raise SystemExit(
            f"selfplay.frozen_run {spec}: sha256 mismatch for {bin_rel}: "
            f"got {got_bin}, SHA256SUMS {recorded_bin}")
    recorded_side = _sums_digest(sums, side_rel)
    if recorded_side is not None and got_side != recorded_side:
        raise SystemExit(
            f"selfplay.frozen_run {spec}: sha256 mismatch for {side_rel}: "
            f"got {got_side}, SHA256SUMS {recorded_side}")
    return {
        "run": run_id,
        "step": step,
        "path": bin_path,
        "sha256": got_bin,
        "sidecar_sha256": got_side,
    }


def _encoder_name(value: object) -> str:
    if value is None or str(value).strip() in ("", "linear"):
        return "linear"
    return str(value).strip()


def learner_arch(overrides: dict, base_commit: str = "") -> dict:
    """The architecture init_run has to match. num_layers is 4 when the
    arm and fice.ini omit it, which is config/default.ini."""
    ini = ini_values(base_commit) if base_commit else None
    if ini is None:
        ini = ini_values("HEAD") or {}
    policy = ini.get("policy") or {}
    spec = arm_obs_spec(overrides, base_commit)
    hidden = (overrides or {}).get("policy.hidden_size", policy.get("hidden_size", "256"))
    layers = (overrides or {}).get("policy.num_layers", policy.get("num_layers", "4"))
    encoder = (overrides or {}).get("policy.encoder", policy.get("encoder", "linear"))
    width = pad_obs.obs_width(spec)
    try:
        hidden_n = int(str(hidden).replace("_", ""))
        layers_n = int(str(layers).replace("_", ""))
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"train.init_run: learner architecture is not integral ({exc})") from exc
    if width is None:
        raise SystemExit(f"train.init_run: learner obs_spec {spec} has no width")
    return {
        "obs_spec": spec,
        "obs_size": width,
        "hidden_size": hidden_n,
        "num_layers": layers_n,
        "encoder": _encoder_name(encoder),
    }


def obs_pads_to(member_spec: int, learner_spec: int) -> bool:
    """Whether a member of `member_spec` can be padded up to `learner_spec` (zero columns on the
    first layer). A lower spec is a prefix of the next except v7 (Task 16.1c): v7 is v4 plus the
    hold block at 516, so only v2 to v4 pad to it; v5 and v6 carry the projection there."""
    if member_spec == learner_spec:
        return True
    if member_spec > learner_spec:
        return False
    if learner_spec == 7:
        return member_spec <= 4
    if learner_spec in (8, 9):  # Task 16.10a / 18.2a: v3 plus a block at 264; only v2 and v3 are prefixes
        return member_spec <= 3
    return True


def init_arch_problem(label: str, side: dict, learner: dict) -> str | None:
    """The architecture matches exactly. A lower obs_spec at its own width is allowed (Task 16.2):
    resolve_init_run pads its first layer up to the learner's spec, the way a pool member is padded
    (zeros leave the function unchanged on the old prefix). A higher spec is refused."""
    try:
        spec = int(side["obs_spec"])
        size = int(side["obs_size"])
        hidden = int(side["hidden_size"])
        layers = int(side["num_layers"])
    except (KeyError, TypeError, ValueError):
        return f"train.init_run {label}: sidecar is missing obs_spec, obs_size, hidden_size, or num_layers"
    if any(isinstance(side.get(key), bool) for key in ("obs_spec", "obs_size", "hidden_size", "num_layers")):
        return f"train.init_run {label}: sidecar is missing obs_spec, obs_size, hidden_size, or num_layers"
    encoder = _encoder_name(side.get("encoder"))
    pads = (spec < learner["obs_spec"] and obs_pads_to(spec, learner["obs_spec"])
            and size == pad_obs.obs_width(spec))
    if ((spec != learner["obs_spec"] or size != learner["obs_size"]) and not pads
            or hidden != learner["hidden_size"] or layers != learner["num_layers"]
            or encoder != learner["encoder"]):
        return (
            f"train.init_run {label}: obs_spec {spec} obs_size {size} "
            f"hidden_size {hidden} num_layers {layers} encoder {encoder}, "
            f"learner is obs_spec {learner['obs_spec']} obs_size {learner['obs_size']} "
            f"hidden_size {learner['hidden_size']} num_layers {learner['num_layers']} "
            f"encoder {learner['encoder']}")
    return None


def resolve_init_run(spec: str, run, learner: dict, stage_root: str = "/tmp/oice-init",
                     act_mode: str | None = None, pad_script: str = "tools/pad_obs.py",
                     act_pad_script: str = "tools/pad_actions.py") -> dict:
    """Stage one checkpoint the way resolve_frozen_run does, through `run`.

    The staged sidecar is read through `run` and must match the learner (a lower obs_spec is
    padded up, Task 16.2; a higher one is refused).
    """
    staged = resolve_frozen_run(spec, run, stage_root=stage_root)
    side_path = staged["path"][:-4] + ".json"
    rc, out, err = run(f"cat {shlex.quote(side_path)}")
    if rc != 0:
        raise SystemExit(
            f"train.init_run {spec}: cannot read sidecar: {(err or out).strip()}")
    try:
        side = json.loads(out)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"train.init_run {spec}: sidecar is not JSON: {exc}") from exc
    if not isinstance(side, dict):
        raise SystemExit(f"train.init_run {spec}: sidecar is not an object")
    problem = init_arch_problem(spec, side, learner)
    if problem:
        raise SystemExit(problem)
    if int(side["obs_spec"]) < int(learner["obs_spec"]):
        # Task 16.2. v3 to v6: the first layer grows, then (below) the head. In that order.
        staged = pad_staged_member(staged, int(learner["obs_spec"]), run, pad_script)
    if act_mode:
        # Warm for a hold arm, masked for its control; the head is 46 wide either way.
        staged = pad_staged_actions(staged, run, act_mode, f"train.init_run {spec}", act_pad_script)
    return staged


def arm_run_cadence(overrides: dict, base_commit: str = "") -> tuple[str, int]:
    """The run's env.cadence_mode (absent is the pin's ini, then repeat) and env.use_live_control (absent is the ini, then 0)."""
    overrides = overrides or {}
    ini = None
    cadence = overrides.get("env.cadence_mode")
    live = overrides.get("env.use_live_control")
    if cadence is None or str(cadence).strip() == "" or live is None or str(live).strip() == "":
        ini = (ini_values(base_commit) if base_commit else None) or ini_values("HEAD") or {}
    env = (ini or {}).get("env") or {}
    if cadence is None or str(cadence).strip() == "":
        cadence = env.get("cadence_mode", "repeat")
    if live is None or str(live).strip() == "":
        live = env.get("use_live_control", "0")
    try:
        live_value = 1 if float(str(live).strip()) != 0 else 0
    except ValueError:
        live_value = 1 if str(live).strip().lower() in ("true", "yes", "on") else 0
    return str(cadence).strip(), live_value


def member_cadence_problem(what: str, label: str, side: dict, cadence: str, live: int) -> str | None:
    """18.3c.1. A checkpoint plays at the run's cadence. cadence_mode (absent is repeat) and use_live_control (absent is false) in the
    sidecar must equal env.cadence_mode and env.use_live_control. The wording is pufferl.cu's sidecar_cadence_check."""
    member = side.get("cadence_mode", "repeat")
    if not isinstance(member, str):
        return f"{what}: {label} cadence_mode is not a string"
    member_live = side.get("use_live_control", False)
    if not isinstance(member_live, bool):
        return f"{what}: {label} use_live_control is not true or false"
    if member != cadence:
        return f"{what}: {label} has cadence_mode {member}, this run's env.cadence_mode is {cadence}"
    if int(member_live) != live:
        return f"{what}: {label} has use_live_control {int(member_live)}, this run's env.use_live_control is {live}"
    return None


def init_run_problem(overrides: dict, base_commit: str = "", member_sidecar=None) -> str | None:
    """Dry-run. A missing sidecar raises, the way a missing pool member does.
    A spec or architecture mismatch is the string refuse_before_build prints."""
    raw = (overrides or {}).get("train.init_run")
    if raw is None or str(raw).strip() == "":
        return None
    text = str(raw).strip()
    if text.startswith("bot:"):
        return f"train.init_run {text} is not a checkpoint"
    try:
        run_id, step = parse_frozen_run(text)
    except SystemExit as exc:
        return str(exc).replace("selfplay.frozen_run", "train.init_run")
    reader = member_sidecar or read_member_sidecar
    side = reader(run_id, step)
    problem = init_arch_problem(text, side, learner_arch(overrides, base_commit))
    if problem:
        return problem
    cadence, live = arm_run_cadence(overrides, base_commit)
    return member_cadence_problem("train.init_run", text, side, cadence, live)


def member_obs_problem(label: str, side: dict, learner_spec: int) -> str | None:
    """What frozen_opponent_check would still refuse after a lower spec is padded.

    A member below the learner, at that spec's own width, pads up and then
    matches. A higher spec, or a width that is not that spec's width, does not.
    """
    try:
        member_spec = int(side["obs_spec"])
        member_size = int(side["obs_size"])
    except (KeyError, TypeError, ValueError):
        return f"selfplay.frozen_runs {label}: sidecar is missing obs_spec or obs_size"
    if isinstance(side.get("obs_spec"), bool) or isinstance(side.get("obs_size"), bool):
        return f"selfplay.frozen_runs {label}: sidecar is missing obs_spec or obs_size"
    width = pad_obs.obs_width(member_spec)
    if width is None or member_size != width:
        return (
            f"selfplay.frozen_runs {label}: obs_size {member_size} is not "
            f"the width of obs_spec {member_spec}")
    if not obs_pads_to(member_spec, learner_spec):
        return (
            f"selfplay.frozen_runs {label}: obs_spec {member_spec} cannot be padded to "
            f"the learner's obs_spec {learner_spec} (above it, v5/v6 under v7, or v4 to v7 under v8)")
    return None


def pad_staged_member(entry: dict, learner_spec: int, run,
                      pad_script: str = "tools/pad_obs.py") -> dict:
    """Pad a staged member in its stage directory and point at the new pair.

    The stage is wherever `run` executes (the box), so the sidecar read,
    the pad and the hashes all go through `run`. The source file stays
    where the SHA256SUMS check read it. An equal spec is already the
    learner's width and is not rewritten. pad_script is relative to
    where `run` executes (the box's checkout).
    """
    label = f"{entry['run']}@{entry['step']}"
    src_bin = entry["path"]
    side_rel = src_bin[:-4] + ".json"
    rc, out, err = run(f"cat {shlex.quote(side_rel)}")
    if rc != 0:
        raise SystemExit(f"selfplay.frozen_runs {label}: cannot read {side_rel}: {(err or out).strip()}")
    try:
        side = json.loads(out)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"selfplay.frozen_runs {label}: sidecar is not JSON: {exc}") from exc
    if not isinstance(side, dict):
        raise SystemExit(f"selfplay.frozen_runs {label}: sidecar is not an object")
    problem = member_obs_problem(label, side, learner_spec)
    if problem:
        raise SystemExit(problem)
    if int(side["obs_spec"]) == learner_spec:
        return entry
    parent, name = src_bin.rsplit("/", 1)
    dst_bin = f"{parent}/padded/{name}"
    dst_side = dst_bin[:-4] + ".json"
    rc, out, err = run(
        f"python3 {shlex.quote(pad_script)} --pad "
        f"{shlex.quote(src_bin)} {shlex.quote(dst_bin)} {int(learner_spec)}")
    if rc != 0:
        raise SystemExit(f"selfplay.frozen_runs {label}: pad failed: {(err or out).strip()}")
    try:
        origin = json.loads(out.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise SystemExit(f"selfplay.frozen_runs {label}: pad printed {out!r}") from exc

    def digest(path: str) -> str:
        rc, hashed, herr = run(f"sha256sum {shlex.quote(path)}")
        if rc != 0 or not hashed.strip():
            raise SystemExit(
                f"selfplay.frozen_runs {label}: sha256sum {path} failed: {(herr or hashed).strip()}")
        return hashed.split()[0].strip().lower()

    padded = dict(entry)
    padded["path"] = dst_bin
    padded["sha256"] = digest(dst_bin)
    padded["sidecar_sha256"] = digest(dst_side)
    padded["padded_from"] = origin
    return padded


def pin_has_hold_head(base_commit: str) -> bool:
    """Task 16.2. True when this pin's trainer has the 46-wide action head (its fice.ini has
    env.hold_actions). Every member and init file must then be 46 wide."""
    if not base_commit:
        return False
    parsed = ini_values(base_commit)
    return bool(parsed) and "hold_actions" in (parsed.get("env") or {})


def hold_actions_on(overrides: dict) -> bool:
    raw = str((overrides or {}).get("env.hold_actions", "0")).strip().lower()
    return raw not in ("0", "", "false", "no", "off")


def pad_staged_actions(entry: dict, run, mode: str, label: str,
                       pad_script: str = "tools/pad_actions.py") -> dict:
    """Task 16.2. A 42-wide staged file (no act_sizes in the sidecar means 42) becomes the 46-wide
    head the trainer now has: masked (a pool member or a no-hold control) or warm (a hold arm's
    warm start). The pad runs where `run` executes, in act46/ beside the staged file, after any
    observation pad. A file that is already 46 wide is left alone."""
    src_bin = entry["path"]
    src_side = src_bin[:-4] + ".json"
    rc, out, err = run(f"cat {shlex.quote(src_side)}")
    if rc != 0:
        raise SystemExit(f"{label}: cannot read {src_side}: {(err or out).strip()}")
    try:
        side = json.loads(out)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{label}: sidecar is not JSON: {exc}") from exc
    if not isinstance(side, dict):
        raise SystemExit(f"{label}: sidecar is not an object")
    sizes = side.get("act_sizes")
    if sizes == [pad_actions.NEW_ACT]:
        return entry
    if sizes not in (None, [pad_actions.OLD_ACT]):
        raise SystemExit(f"{label}: act_sizes {sizes} is not [{pad_actions.OLD_ACT}] or [{pad_actions.NEW_ACT}]")
    parent, name = src_bin.rsplit("/", 1)
    dst_bin = f"{parent}/act46/{name}"
    dst_side = dst_bin[:-4] + ".json"
    rc, out, err = run(
        f"mkdir -p {shlex.quote(parent + '/act46')} && python3 {shlex.quote(pad_script)} pad "
        f"{shlex.quote(src_bin)} {shlex.quote(src_side)} {shlex.quote(dst_bin)} {shlex.quote(dst_side)} "
        f"--mode {shlex.quote(mode)}")
    if rc != 0:
        raise SystemExit(f"{label}: action pad failed: {(err or out).strip()}")
    try:
        origin = json.loads(out)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"{label}: action pad printed {out!r}") from exc

    def digest(path: str) -> str:
        rc, hashed, herr = run(f"sha256sum {shlex.quote(path)}")
        if rc != 0 or not hashed.strip():
            raise SystemExit(f"{label}: sha256sum {path} failed: {(herr or hashed).strip()}")
        return hashed.split()[0].strip().lower()

    padded = dict(entry)
    padded["path"] = dst_bin
    padded["sha256"] = digest(dst_bin)
    padded["sidecar_sha256"] = digest(dst_side)
    padded["act_padded_from"] = origin
    return padded


def resolve_frozen_runs(spec: str, run, stage_root: str = "/tmp/oice-frozen",
                        pool_mode: str | None = None, obs_spec: int | None = None,
                        pad_script: str = "tools/pad_obs.py",
                        act_head: bool = False,
                        act_pad_script: str = "tools/pad_actions.py") -> list[dict]:
    """Each entry resolves the way frozen_run does, into its own stage
    directory, and the list stays in the order the arm wrote.

    Grow pads a member whose sidecar spec is below obs_spec, after the
    SHA256SUMS check, and the trainer path is the padded pair. Frozen
    mode leaves the staged file alone (Task 9.1c's gather)."""
    resolved = []
    root = str(stage_root).rstrip("/")
    grow = str(pool_mode) == "grow"
    for index, part in enumerate(parse_frozen_runs(spec)):
        entry = parse_frozen_entry(part)
        if entry["kind"] == "bot":
            resolved.append({"kind": "bot", "id": entry["id"]})
            continue
        staged = resolve_frozen_run(part, run, stage_root=f"{root}/{index}")
        if grow:
            if obs_spec is None:
                raise SystemExit("resolve_frozen_runs: grow needs the learner obs_spec")
            staged = pad_staged_member(staged, int(obs_spec), run, pad_script)
        if act_head:
            staged = pad_staged_actions(staged, run, "masked", f"selfplay.frozen_runs {part}",
                                        act_pad_script)
        resolved.append(staged)
    return resolved


# Task 8.3. The same sentence the trainer prints.
GROW_ONE_ARCH = (
    "selfplay.pool_mode grow needs one architecture for the learner and the pool (Task 8.7)"
)


def architecture_override_problem(overrides: dict, base_commit: str = "") -> str | None:
    """policy.hidden_size / num_layers / encoder may differ from a frozen pool.
    grow still needs one architecture, and is refused before build.
    encoder is linear or mlp (Task 8.4). Missing means linear."""
    overrides = overrides or {}
    encoder = overrides.get("policy.encoder")
    if encoder is not None and str(encoder) not in ("linear", "mlp"):
        return f"policy.encoder {encoder!r} is not linear or mlp"
    if ("policy.hidden_size" not in overrides and "policy.num_layers" not in overrides
            and "policy.encoder" not in overrides):
        return None
    mode = overrides.get("selfplay.pool_mode")
    if mode is None and base_commit:
        parsed = ini_values(base_commit)
        if parsed is not None:
            mode = (parsed.get("selfplay") or {}).get("pool_mode")
    if mode is None:
        mode = "frozen"
    if str(mode) == "grow":
        # 18.3c. An own-snapshot pool (selfplay.pool_slots, no frozen list) is the learner's own architecture by construction.
        slots = str(overrides.get("selfplay.pool_slots", "0")).strip()
        listed = any(str(overrides.get(key, "")).strip() for key in ("selfplay.frozen_run", "selfplay.frozen_runs"))
        if slots not in ("", "0") and not listed:
            return None
        return GROW_ONE_ARCH
    return None


def obs_spec_override_problem(overrides: dict) -> str | None:
    """Task 8.6b / 9.1c. env.obs_spec is 3, 4, 5, 6, 7, 8 or 9. Absent is the ini default."""
    raw = (overrides or {}).get("env.obs_spec")
    if raw is None:
        return None
    if str(raw) not in ("3", "4", "5", "6", "7", "8", "9"):
        return f"env.obs_spec {raw!r} is not 3, 4, 5, 6, 7, 8 or 9"
    return None


RESET_KEYS = ("env.reset_archive", "env.reset_share", "env.reset_burnin", "env.reset_mode")
RESET_REFUSED_WITH = (
    ("selfplay.minimax_coef", "selfplay.minimax_coef > 0"),
    ("base.reset_every_horizon", "base.reset_every_horizon = 1"),
    ("train.decision_loss", "train.decision_loss = 1"),
    ("train.distil_coef", "train.distil_coef > 0"),
)


LEARNER_ROWS_REFUSED_WITH = RESET_REFUSED_WITH


def learner_rows_override_problem(overrides: dict) -> str | None:
    """17.1a. train.learner_rows_only is 0 or 1; train.learner_rows_value is 0 or 1 and 0 needs the first on. On, it is
    the forced-row mask of 14.3b and has its limits: the GPU env is the trainer's check, the loss options are here."""
    overrides = overrides or {}
    values = {}
    for key in ("train.learner_rows_only", "train.learner_rows_value"):
        if key in overrides:
            if str(overrides[key]) not in ("0", "1"):
                return f"{key} {overrides[key]!r} is not 0 or 1"
            values[key] = str(overrides[key])
    only = values.get("train.learner_rows_only", "0")
    if only == "0":
        if values.get("train.learner_rows_value") == "0":
            return "train.learner_rows_value 0 needs train.learner_rows_only 1"
        return None
    for key, label in LEARNER_ROWS_REFUSED_WITH:
        value = overrides.get(key)
        if value is None:
            continue
        try:
            on = float(value) > 0
        except (TypeError, ValueError):
            return f"{key} {value!r} is not a number"
        if on:
            return f"train.learner_rows_only is refused with {label}"
    return None


def v2_ppo_override_problem(overrides: dict) -> str | None:
    """18.2b. train.norm_adv and train.mask_draining_frames are 0 or 1; train.reward_clip is a number above 0. The
    draining mask is the cc cadence's: it needs env.cadence_mode cc and train.learner_rows_only 1 in the same arm (the
    defaults, repeat and 0, count as absent), and the trainer refuses it too."""
    overrides = overrides or {}
    for key in ("train.norm_adv", "train.mask_draining_frames"):
        if key in overrides and str(overrides[key]) not in ("0", "1"):
            return f"{key} {overrides[key]!r} is not 0 or 1"
    if "train.reward_clip" in overrides:
        try:
            clip = float(overrides["train.reward_clip"])
        except (TypeError, ValueError):
            return f"train.reward_clip {overrides['train.reward_clip']!r} is not a number"
        if not clip > 0.0 or clip != clip or clip == float("inf"):
            return f"train.reward_clip {overrides['train.reward_clip']!r} must be a finite number above 0"
    if str(overrides.get("train.mask_draining_frames", "0")) == "1":
        if str(overrides.get("env.cadence_mode", "repeat")) != "cc":
            return "train.mask_draining_frames 1 needs env.cadence_mode cc"
        if str(overrides.get("train.learner_rows_only", "0")) != "1":
            return "train.mask_draining_frames 1 needs train.learner_rows_only 1"
    return None


def resmlp_override_problem(overrides: dict) -> str | None:
    """18.2c3. DESIGN_RESMLP.md section 7, the trainer's messages. policy.arch is mingru or resmlp; priv_critic,
    priv_critic_legal_only and aux_pred_coef each need the keys they sit on; a resmlp run is refused with the MinGRU teacher
    features. An absent key is its default (mingru, 0)."""
    overrides = overrides or {}
    arch = str(overrides.get("policy.arch", "mingru"))
    if arch not in ("mingru", "resmlp"):
        return f"policy.arch {arch!r} is not mingru or resmlp"
    for key in ("train.priv_critic", "train.priv_critic_legal_only"):
        if key in overrides and str(overrides[key]) not in ("0", "1"):
            return f"{key} {overrides[key]!r} is not 0 or 1"
    aux = 0.0
    if "train.aux_pred_coef" in overrides:
        try:
            aux = float(overrides["train.aux_pred_coef"])
        except (TypeError, ValueError):
            return f"train.aux_pred_coef {overrides['train.aux_pred_coef']!r} is not a number"
        if aux != aux or aux < 0.0:
            return f"train.aux_pred_coef {aux:g} is negative"
    resmlp = arch == "resmlp"
    rows_only = str(overrides.get("train.learner_rows_only", "0")) == "1"
    rows_value = str(overrides.get("train.learner_rows_value", "1")) == "1"
    priv = str(overrides.get("train.priv_critic", "0")) == "1"
    legal = str(overrides.get("train.priv_critic_legal_only", "0")) == "1"
    if resmlp:
        if str(overrides.get("env.obs_spec", "3")) != "9":
            return "policy.arch resmlp needs env.obs_spec 9"
        if str(overrides.get("env.hold_actions", "0")) not in ("0", "0.0"):
            return "policy.arch resmlp needs env.hold_actions 0"
        for key, label in (("train.distil_coef", "train.distil_coef > 0"), ("train.anchor_coef", "train.anchor_coef > 0"),
                           ("selfplay.minimax_coef", "selfplay.minimax_coef > 0")):
            try:
                if float(overrides.get(key, 0)) > 0:
                    return f"policy.arch resmlp is refused with {label}"
            except (TypeError, ValueError):
                return f"{key} {overrides.get(key)!r} is not a number"
        if str(overrides.get("train.decision_loss", "0")) == "1":
            return "policy.arch resmlp is refused with train.decision_loss 1"
    if priv and not (resmlp and rows_only and rows_value):
        return "train.priv_critic 1 needs policy.arch resmlp, train.learner_rows_only 1 and train.learner_rows_value 1"
    if legal and not priv:
        return "train.priv_critic_legal_only 1 needs train.priv_critic 1"
    if aux > 0.0 and not (resmlp and rows_only):
        return "train.aux_pred_coef above 0 needs policy.arch resmlp and train.learner_rows_only 1"
    return None


ANCHOR_KEYS = ("train.anchor_run", "train.anchor_coef", "train.anchor_coef_end", "train.anchor_model_path")


def anchor_override_problem(overrides: dict) -> str | None:
    """17.7a. train.anchor_run (run@step) names the anchor policy; train.anchor_coef is the start coefficient and
    train.anchor_coef_end (default 0) the end of a linear decay over train.total_timesteps. Off (no key, or a coefficient
    of 0 with no run) adds nothing. On, the run is needed, the coefficients are non-negative numbers, and the options the
    trainer refuses with it are refused here. train.anchor_model_path is the staged file the launch passes; it is never an
    override."""
    overrides = overrides or {}
    if not any(key in overrides for key in ANCHOR_KEYS):
        return None
    if "train.anchor_model_path" in overrides:
        return "train.anchor_model_path is resolved from train.anchor_run; do not set it"
    values = {}
    for key in ("train.anchor_coef", "train.anchor_coef_end"):
        if key in overrides:
            try:
                values[key] = float(overrides[key])
            except (TypeError, ValueError):
                return f"{key} {overrides[key]!r} is not a number"
            if not (values[key] >= 0.0) or values[key] == float("inf"):
                return f"{key} {overrides[key]!r} is not a finite number of at least 0"
    run = str(overrides.get("train.anchor_run", "")).strip()
    coef = values.get("train.anchor_coef", 0.0)
    if coef == 0.0:
        if run:
            return "train.anchor_run needs train.anchor_coef above 0"
        if values.get("train.anchor_coef_end", 0.0) > 0.0:
            return "train.anchor_coef_end needs train.anchor_coef above 0"
        return None
    if not run:
        return "train.anchor_coef above 0 needs train.anchor_run (run@step)"
    if run.startswith("bot:"):
        return f"train.anchor_run {run} is not a checkpoint"
    for key, label in LEARNER_ROWS_REFUSED_WITH:
        value = overrides.get(key)
        if value is None:
            continue
        try:
            on = float(value) > 0
        except (TypeError, ValueError):
            return f"{key} {value!r} is not a number"
        if on:
            return f"train.anchor_coef is refused with {label}"
    if "env.reset_share" in overrides:
        try:
            if float(overrides["env.reset_share"]) > 0:
                return "train.anchor_coef is refused with env.reset_share > 0"
        except (TypeError, ValueError):
            return f"env.reset_share {overrides['env.reset_share']!r} is not a number"
    if hold_actions_on(overrides):
        return "train.anchor_coef is refused with env.hold_actions (the anchor net has no hold logits)"
    return None


def anchor_arch_problem(label: str, side: dict, learner: dict) -> str | None:
    """17.7a. The anchor is the learner's architecture. Its observation is the learner's row, or, under a v8 learner, a v3
    net's 264-column prefix (v8 is v3 plus an appended block, FICE_OBS_V8_BLOCK = FICE_OBS_V3_SIZE). It is never padded."""
    try:
        spec = int(side["obs_spec"])
        size = int(side["obs_size"])
        hidden = int(side["hidden_size"])
        layers = int(side["num_layers"])
    except (KeyError, TypeError, ValueError):
        return f"train.anchor_run {label}: sidecar is missing obs_spec, obs_size, hidden_size, or num_layers"
    encoder = _encoder_name(side.get("encoder"))
    same = spec == learner["obs_spec"] and size == learner["obs_size"]
    prefix = learner["obs_spec"] in (8, 9) and spec == 3 and size == pad_obs.obs_width(3)
    if (not (same or prefix) or hidden != learner["hidden_size"] or layers != learner["num_layers"]
            or encoder != learner["encoder"]):
        return (f"train.anchor_run {label}: obs_spec {spec} obs_size {size} hidden_size {hidden} num_layers {layers} "
                f"encoder {encoder}, learner is obs_spec {learner['obs_spec']} obs_size {learner['obs_size']} "
                f"hidden_size {learner['hidden_size']} num_layers {learner['num_layers']} encoder {learner['encoder']} "
                "(the anchor is the same spec, or a v3 net under a v8 learner)")
    return None


def anchor_run_problem(overrides: dict, base_commit: str = "", member_sidecar=None) -> str | None:
    """Dry-run of the anchor's checkpoint, the way init_run_problem checks the warm start."""
    run = str((overrides or {}).get("train.anchor_run", "")).strip()
    if not run:
        return None
    try:
        run_id, step = parse_frozen_run(run)
    except SystemExit as exc:
        return str(exc).replace("selfplay.frozen_run", "train.anchor_run")
    reader = member_sidecar or read_member_sidecar
    side = reader(run_id, step)
    problem = anchor_arch_problem(run, side, learner_arch(overrides, base_commit))
    if problem:
        return problem
    cadence, live = arm_run_cadence(overrides, base_commit)
    return member_cadence_problem("train.anchor_run", run, side, cadence, live)


def resolve_anchor_run(spec: str, run, learner: dict, stage_root: str = "/tmp/oice-anchor", pad_head: bool = False,
                       act_pad_script: str = "tools/pad_actions.py") -> dict:
    """Stage the anchor's checkpoint where `run` executes, check its sidecar, and (when the pin has the 46-wide head) pad a
    42-wide file to it masked, as a pool member is. No observation pad: the trainer reads the prefix."""
    staged = resolve_frozen_run(spec, run, stage_root=stage_root)
    side_path = staged["path"][:-4] + ".json"
    rc, out, err = run(f"cat {shlex.quote(side_path)}")
    if rc != 0:
        raise SystemExit(f"train.anchor_run {spec}: cannot read sidecar: {(err or out).strip()}")
    try:
        side = json.loads(out)
    except json.JSONDecodeError as exc:
        raise SystemExit(f"train.anchor_run {spec}: sidecar is not JSON: {exc}") from exc
    if not isinstance(side, dict):
        raise SystemExit(f"train.anchor_run {spec}: sidecar is not an object")
    problem = anchor_arch_problem(spec, side, learner)
    if problem:
        raise SystemExit(problem)
    if pad_head:
        staged = pad_staged_actions(staged, run, "masked", f"train.anchor_run {spec}", act_pad_script)
    return staged


def reset_override_problem(overrides: dict, root: Path | None = None) -> str | None:
    """14.3b. env.reset_share > 0 restores archived positions at episode resets.
    Off (absent or 0) adds nothing. On, the table must be a train-split table
    written by tools/reset_archive.py, and the loss options the forced-row mask
    was not built for are refused."""
    overrides = overrides or {}
    present = [key for key in RESET_KEYS if key in overrides]
    if not present:
        return None
    raw = overrides.get("env.reset_share", "0")
    try:
        share = float(raw)
    except (TypeError, ValueError):
        return f"env.reset_share {raw!r} is not a number"
    if share < 0 or share >= 1:
        return f"env.reset_share {raw!r} is not in [0, 1)"
    if share == 0:
        extra = [key for key in present if key != "env.reset_share"]
        if extra:
            return f"{', '.join(extra)} is set but env.reset_share is 0"
        return None
    burnin = overrides.get("env.reset_burnin", "32")
    if str(burnin) not in ("0", "32", "64"):
        return f"env.reset_burnin {burnin!r} is not 32, 64 or 0 (the full prefix)"
    mode = overrides.get("env.reset_mode", "0")
    if str(mode) not in ("0", "1"):
        return f"env.reset_mode {mode!r} is not 0 (targeted) or 1 (broad)"
    for key, label in RESET_REFUSED_WITH:
        value = overrides.get(key)
        if value is None:
            continue
        try:
            on = float(value) > 0
        except (TypeError, ValueError):
            return f"{key} {value!r} is not a number"
        if on:
            return f"env.reset_share > 0 is refused with {label}"
    archive = overrides.get("env.reset_archive")
    if not archive:
        return "env.reset_share > 0 needs env.reset_archive"
    table = Path(str(archive))
    if not table.is_absolute():
        table = (root or ROOT) / table
    sidecar = Path(str(table) + ".json")
    if not table.is_file() or not sidecar.is_file():
        return f"env.reset_archive {archive!r} or its .json sidecar is missing"
    try:
        info = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return f"{sidecar.name} is not readable JSON"
    if info.get("split") != "train":
        return f"{sidecar.name} is not a train-split table"
    if hashlib.sha256(table.read_bytes()).hexdigest() != info.get("sha256"):
        return f"{table.name} does not match the sha256 in {sidecar.name}"
    if (info.get("audit") or {}).get("training_allowed") is not True:
        return f"{sidecar.name} does not record a training_allowed archive"
    return None


def arm_pool_mode(overrides: dict, base_commit: str = "") -> str:
    """The pool the trainer will build. An override wins; otherwise the pin's ini."""
    mode = (overrides or {}).get("selfplay.pool_mode")
    if mode is None and base_commit:
        parsed = ini_values(base_commit)
        if parsed is not None:
            mode = (parsed.get("selfplay") or {}).get("pool_mode")
    if mode is None:
        mode = "frozen"
    return str(mode)


def arm_obs_spec(overrides: dict, base_commit: str = "") -> int:
    """The learner's env.obs_spec. Absent is the pin's ini, then 3."""
    raw = (overrides or {}).get("env.obs_spec")
    if raw is None or str(raw).strip() == "":
        ini = ini_values(base_commit) if base_commit else None
        if ini is None:
            ini = ini_values("HEAD") or {}
        raw = ((ini or {}).get("env") or {}).get("obs_spec", "3")
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise SystemExit(f"env.obs_spec {raw!r} is not 3, 4, 5, 6, 7, 8 or 9") from exc


def read_member_sidecar(run_id: str, step: int) -> dict:
    """The sidecar on origin/run/<id>, without staging the weights."""
    rel = f"eval/runs/{run_id}/checkpoints/{step:016d}.json"
    show = subprocess.run(
        ["git", "show", f"origin/run/{run_id}:{rel}"],
        cwd=ROOT, capture_output=True)
    if show.returncode != 0:
        detail = show.stderr.decode(errors="replace").strip()
        raise SystemExit(
            f"selfplay.frozen_runs {run_id}@{step}: sidecar {rel} "
            f"is not on origin/run/{run_id}" + (f": {detail}" if detail else ""))
    try:
        parsed = json.loads(show.stdout.decode())
    except json.JSONDecodeError as exc:
        raise SystemExit(
            f"selfplay.frozen_runs {run_id}@{step}: sidecar is not JSON: {exc}") from exc
    if not isinstance(parsed, dict):
        raise SystemExit(f"selfplay.frozen_runs {run_id}@{step}: sidecar is not an object")
    return parsed


def grow_obs_problem(overrides: dict, base_commit: str = "", member_sidecar=None) -> str | None:
    """A grow arm whose padded members would still fail frozen_opponent_check.

    A lower spec is fine: resolve_frozen_runs pads it. The check is that
    post-padding state, so a dry-run refuses what the trainer would refuse.
    """
    if arm_pool_mode(overrides, base_commit) != "grow":
        return None
    raw_runs = (overrides or {}).get("selfplay.frozen_runs")
    if raw_runs is None or str(raw_runs).strip() == "":
        return None
    reader = member_sidecar or read_member_sidecar
    learner = arm_obs_spec(overrides, base_commit)
    cadence, live = arm_run_cadence(overrides, base_commit)
    for part in parse_frozen_runs(str(raw_runs)):
        entry = parse_frozen_entry(part)
        if entry["kind"] == "bot":
            continue
        side = reader(entry["run"], entry["step"])
        label = f"{entry['run']}@{entry['step']}"
        problem = member_obs_problem(label, side, learner)
        if problem:
            return problem
        problem = member_cadence_problem("selfplay.frozen_runs", label, side, cadence, live)
        if problem:
            return problem
    return None


def _hist_envs_per_buffer(overrides: dict) -> int | None:
    """Reviewer 10.7c: pufferl.cu's hist_count for one buffer, from
    vec.total_agents / num_buffers / hist_policy_percent (overrides, else
    env/config/fice.ini). The s33c control's seven opponents passed the dry
    run and died at trainer start: 1024 is not a multiple of 14."""
    import configparser
    ini = configparser.ConfigParser(inline_comment_prefixes=("#",))
    ini.read(ROOT / "env/config/fice.ini")
    def get(key: str) -> str | None:
        value = overrides.get(f"vec.{key}")
        if value is None and ini.has_option("vec", key):
            value = ini.get("vec", key)
        return None if value is None else str(value)
    try:
        agents = int(get("total_agents"))
        buffers = int(get("num_buffers"))
        pct = float(get("hist_policy_percent"))
    except (TypeError, ValueError):
        return None
    if buffers <= 0 or agents % (2 * buffers) != 0:
        return None
    envs = agents // buffers // 2
    return envs - (envs - int(pct * envs))


FROZEN_MAX_OPPONENTS = 8


def frozen_override_problem(overrides: dict) -> str | None:
    """A box path in the arm is not a reproducible reference. frozen_run is.
    frozen_runs is the same reference, once per opponent. The two together
    would not say which list the trainer loaded."""
    mode = overrides.get("selfplay.pool_mode")
    if mode is not None and str(mode) not in ("frozen", "grow"):
        return f"selfplay.pool_mode {mode!r} is not frozen or grow"
    cap = overrides.get("selfplay.pool_capacity")
    if cap is not None:
        size = _as_int(cap)
        if size is None or size <= 0:
            return f"selfplay.pool_capacity {cap!r} is not a positive integer"
    pfsp = overrides.get("selfplay.pfsp_p")
    if pfsp is not None:
        try:
            pfsp_value = float(pfsp)
        except (TypeError, ValueError):
            return f"selfplay.pfsp_p {pfsp!r} is not a number"
        if not math.isfinite(pfsp_value) or pfsp_value < 0:
            return f"selfplay.pfsp_p {pfsp!r} is negative"
        if pfsp_value > 0 and str(mode) != "grow":
            return "selfplay.pfsp_p needs selfplay.pool_mode grow"
    floor = overrides.get("selfplay.pfsp_floor")
    if floor is not None:
        try:
            if not math.isfinite(float(floor)) or float(floor) < 0:
                return f"selfplay.pfsp_floor {floor!r} is negative"
        except (TypeError, ValueError):
            return f"selfplay.pfsp_floor {floor!r} is not a number"
    argmax = overrides.get("selfplay.frozen_argmax")
    if argmax is not None and str(argmax) not in ("0", "1"):
        return f"selfplay.frozen_argmax {argmax!r} is not 0 or 1"
    if "selfplay.frozen_path" in overrides:
        return (
            "selfplay.frozen_path is a box path, not a reproducible reference; "
            "set selfplay.frozen_run=<run_id>@<step>")
    raw_run = overrides.get("selfplay.frozen_run")
    raw_runs = overrides.get("selfplay.frozen_runs")
    has_run = raw_run is not None and str(raw_run).strip() != ""
    has_runs = raw_runs is not None and str(raw_runs).strip() != ""
    if has_run and has_runs:
        return "selfplay.frozen_run and selfplay.frozen_runs are both set"
    slots_raw = overrides.get("selfplay.pool_slots")
    pool_slots = 0
    if slots_raw is not None and str(slots_raw).strip() not in ("", "0"):
        pool_slots = _as_int(slots_raw) or 0
        if pool_slots < 1 or pool_slots > FROZEN_MAX_OPPONENTS:
            return f"selfplay.pool_slots {slots_raw!r} is not 1 to {FROZEN_MAX_OPPONENTS}"
        if str(mode) != "grow":
            return "selfplay.pool_slots needs selfplay.pool_mode grow"
        if has_run or has_runs:
            return "selfplay.pool_slots is for an empty selfplay.frozen_runs (own-snapshot slots)"
    if str(mode) == "grow" and not has_run and not has_runs and not pool_slots:
        return "selfplay.pool_mode grow needs selfplay.frozen_runs or selfplay.pool_slots"
    anchors = 0
    if has_runs:
        try:
            anchors = len(parse_frozen_runs(str(raw_runs)))
        except SystemExit as exc:
            return str(exc)
    elif has_run:
        try:
            parse_frozen_run(str(raw_run))
        except SystemExit as exc:
            return str(exc)
        anchors = 1
    # Reviewer 10.7c: pufferl.cu's SELFPLAY_MAX_HIST. The s33 canary's nine
    # members passed the dry run and died at trainer start.
    if anchors > FROZEN_MAX_OPPONENTS:
        return (f"selfplay.frozen_runs has {anchors} opponents; the trainer "
                f"takes at most {FROZEN_MAX_OPPONENTS} (pufferl.cu SELFPLAY_MAX_HIST)")
    if pool_slots:
        anchors = pool_slots   # the slots are the opponents the recipe envs divide among
    if anchors:
        hist = _hist_envs_per_buffer(overrides)
        recipe = hist
        share_raw = (overrides or {}).get("selfplay.population_share")
        if hist is not None and share_raw not in (None, "", "0", "0.0"):
            try:
                recipe = hist - int(float(share_raw) * hist + 0.5)
            except (TypeError, ValueError):
                recipe = hist
        if recipe is not None and recipe % (2 * anchors) != 0:
            return (f"selfplay.frozen_runs has {anchors} opponents; a buffer's {recipe} recipe envs "
                    f"are not a multiple of {2 * anchors} (pufferl.cu, both seats per opponent)")
    size = _as_int(cap) if cap is not None else None
    if str(mode) == "grow" and size is not None and anchors and size <= anchors and not pool_slots:
        return f"selfplay.pool_capacity {size} is not above the {anchors} anchors"
    search = overrides.get("selfplay.frozen_search")
    share_problem = _frozen_search_share_problem(overrides)
    if share_problem is not None:
        return share_problem
    if search is not None and str(search).strip() != "":
        return _frozen_search_problem(overrides, str(search).strip(), has_run, has_runs)
    return None


def _frozen_action_repeat(overrides: dict) -> tuple[int | None, str | None]:
    """L is checked against this. An override wins; otherwise fice.ini."""
    raw = overrides.get("env.action_repeat")
    if raw is None or str(raw).strip() == "":
        parser = configparser.ConfigParser()
        parser.read(ROOT / "env/config/fice.ini")
        raw = parser.get("env", "action_repeat", fallback="4")
    repeat = _as_int(raw)
    if repeat is None or repeat < 1:
        return None, f"env.action_repeat {raw!r} is not a positive integer"
    return repeat, None


def _frozen_search_problem(overrides: dict, spec: str, has_run: bool, has_runs: bool) -> str | None:
    """Task 12.1. Empty is handled by the caller. One frozen_run, hist 1,
    argmax off, P <= N, and L inside the decision interval."""
    parts = [part.strip() for part in spec.split(",")]
    if len(parts) != 5 or any(part == "" for part in parts):
        return f"selfplay.frozen_search {spec!r} is not K,N,H,P,L"
    try:
        k, n, h, p, lead = (int(part) for part in parts)
    except ValueError:
        return f"selfplay.frozen_search {spec!r} is not K,N,H,P,L"
    if k < 1 or n < 1 or h < 0 or p < 1:
        return f"selfplay.frozen_search {spec!r} needs K>=1, N>=1, H>=0, P>=1"
    if p > n:
        return f"selfplay.frozen_search P {p} is above N {n}"
    repeat, repeat_problem = _frozen_action_repeat(overrides)
    if repeat_problem is not None:
        return repeat_problem
    if lead < 0 or lead >= repeat:
        return f"selfplay.frozen_search L {lead} is not in 0..{repeat - 1}"
    if has_runs:
        return "selfplay.frozen_search needs selfplay.frozen_run, not selfplay.frozen_runs"
    if not has_run:
        return "selfplay.frozen_search needs exactly one selfplay.frozen_run"
    if str(overrides.get("selfplay.frozen_argmax")) == "1":
        return "selfplay.frozen_search refuses selfplay.frozen_argmax 1"
    hist = overrides.get("vec.hist_policy_percent")
    try:
        hist_value = float(hist)
    except (TypeError, ValueError):
        hist_value = None
    if hist_value != 1.0:
        return "selfplay.frozen_search needs vec.hist_policy_percent 1.0"
    # 12.2 launch 1 (2026-10-29): at the ini's 8 threads a searching
    # opponent trained at 1.6K SPS (17 h per 100M) on a 384-thread box.
    if str(overrides.get("vec.num_threads") or "").strip() != "auto":
        return "selfplay.frozen_search needs vec.num_threads auto"
    return None


def frozen_search_in_share(env_id: int, num_envs: int, share: float) -> bool:
    """Same rule as fice_frozen_search_in_share. Share 1 is every env id."""
    if num_envs < 1 or env_id < 0 or env_id >= num_envs:
        return False
    if not (share > 0.0) or share > 1.0:
        return False
    if share == 1.0:
        return True
    return env_id < int(share * float(num_envs))


def _frozen_search_share_problem(overrides: dict) -> str | None:
    """0 < share ≤ 1, and only beside frozen_search. Absent is 1."""
    raw = overrides.get("selfplay.frozen_search_share")
    if raw is None or str(raw).strip() == "":
        return None
    search = overrides.get("selfplay.frozen_search")
    if search is None or str(search).strip() == "":
        return "selfplay.frozen_search_share needs selfplay.frozen_search"
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return f"selfplay.frozen_search_share {raw!r} is not in (0, 1]"
    if not math.isfinite(value) or not (value > 0.0 and value <= 1.0):
        return f"selfplay.frozen_search_share {raw!r} is not in (0, 1]"
    return None


def annotate_frozen_search(proposal: dict, spec: str, sha256: str, share: object = None) -> None:
    """The launch records the setting, the share and the frozen bin. collect
    copies this proposal into the manifest unchanged. An omitted share is 1,
    the set of envs searched before the share existed."""
    text = str(spec).strip()
    if text == "":
        return
    if not isinstance(sha256, str) or len(sha256) != 64:
        raise SystemExit("frozen_search proposal needs the frozen bin sha256")
    if share is None or str(share).strip() == "":
        recorded = "1"
    else:
        recorded = str(share).strip()
        problem = _frozen_search_share_problem({
            "selfplay.frozen_search": text,
            "selfplay.frozen_search_share": recorded,
        })
        if problem is not None:
            raise SystemExit(problem)
    proposal["frozen_search"] = text
    proposal["frozen_bin_sha256"] = sha256
    proposal["frozen_search_share"] = recorded


def dry_run_s43(path: Path | None = None) -> dict:
    """14.5a2. Validate the eight pre-registered arms. Does not train."""
    path = path or (ROOT / "sweeps" / "s43.json")
    raw = path.read_text(encoding="utf-8")
    if "s39b2" in raw:
        raise SystemExit("s43 names s39b2")
    document = json.loads(raw)
    arms = document.get("arms")
    if not isinstance(arms, list) or len(arms) != 8:
        raise SystemExit("s43 needs 8 arms")
    families = ("ship_plain", "ship_searched", "checkpoint_mixture", "configuration_mixture")
    ship = "s41c-ctl-d14-s101@99614720"
    pick = "s39d-gen2-d14-s77@299892736"
    scratch = "s39e-gen2-d14-s78@299892736"
    for index, arm in enumerate(arms):
        family = families[index // 2]
        lineage = "L1" if index % 2 == 0 else "L2"
        seed = 111 + index
        expect = f"s43{'abcdefgh'[index]}-atk-{family}-{lineage}-s{seed}"
        if arm.get("id") != expect:
            raise SystemExit(f"s43 arm {index} id is {arm.get('id')}, expected {expect}")
        overrides = arm.get("overrides") or {}
        problem = frozen_override_problem(overrides)
        if problem:
            raise SystemExit(f"{expect}: {problem}")
        proposal = arm.get("proposal") or {}
        # freeze() writes the proposal at launch and does not hash it.
        # Hashing the two override objects after this equality cannot fail.
        if proposal.get("overrides") != overrides:
            raise SystemExit(f"{expect}: proposal overrides differ from the arm")
        parent = "s41c-ctl-d14-s101" if lineage == "L1" else "s39e-gen2-d14-s78"
        init = ship if lineage == "L1" else scratch
        if proposal.get("parent") != parent or overrides.get("train.init_run") != init:
            raise SystemExit(f"{expect}: parent {proposal.get('parent')} init {overrides.get('train.init_run')}")
        if str(overrides.get("base.seed")) != str(seed):
            raise SystemExit(f"{expect}: seed {overrides.get('base.seed')}")
        if family == "checkpoint_mixture":
            if overrides.get("selfplay.frozen_runs") != f"{ship},{pick}":
                raise SystemExit(f"{expect}: frozen_runs {overrides.get('selfplay.frozen_runs')}")
            if str(overrides.get("selfplay.pool_mode")) != "frozen":
                raise SystemExit(f"{expect}: pool_mode is not frozen")
            if overrides.get("selfplay.frozen_search"):
                raise SystemExit(f"{expect}: checkpoint mixture must not search")
            if (proposal.get("predicts") or {}).get("vs") != "s41c+s39d uniform":
                raise SystemExit(f"{expect}: predicts.vs must name the mixture, not a ship cell")
        elif family == "configuration_mixture":
            if overrides.get("selfplay.frozen_run") != ship:
                raise SystemExit(f"{expect}: configuration mixture opponent is not the ship")
            if overrides.get("selfplay.frozen_search") != "3,4,16,4,1":
                raise SystemExit(f"{expect}: configuration mixture search {overrides.get('selfplay.frozen_search')}")
            if str(overrides.get("selfplay.frozen_search_share")) != "0.5":
                raise SystemExit(f"{expect}: share is not 0.5")
        elif family == "ship_searched":
            if overrides.get("selfplay.frozen_run") != ship or overrides.get("selfplay.frozen_search") != "3,4,16,4,1":
                raise SystemExit(f"{expect}: ship searched target is wrong")
            if "selfplay.frozen_search_share" in overrides:
                raise SystemExit(f"{expect}: ship searched sets a share; the default is 1")
        else:
            if overrides.get("selfplay.frozen_run") != ship or overrides.get("selfplay.frozen_search"):
                raise SystemExit(f"{expect}: ship plain target is wrong")
        bind_overrides(arm)
    refuse_before_build(arms, False, str(document.get("base_commit") or ""))
    return document


def frozen_panel_overlap(overrides: dict, panel_version: object) -> str | None:
    """Training against a member of this arm's panel scores the test set."""
    if not isinstance(panel_version, str) or not panel_tool.known_panel_version(panel_version):
        return None
    specs: list[str] = []
    raw_runs = overrides.get("selfplay.frozen_runs")
    raw_run = overrides.get("selfplay.frozen_run")
    if raw_runs is not None and str(raw_runs).strip() != "":
        specs.extend(parse_frozen_runs(str(raw_runs)))
    if raw_run is not None and str(raw_run).strip() != "":
        specs.append(str(raw_run).strip())
    if not specs:
        return None
    panel = panel_tool.load_panel(ROOT / "eval" / "panel" / f"{panel_version}.json")
    members = {
        (member["run"], member["step"]): member["id"]
        for member in panel["members"] if member.get("kind") == "policy"
    }
    for spec in specs:
        entry = parse_frozen_entry(spec)
        if entry["kind"] == "bot":
            continue
        member_id = members.get((entry["run"], entry["step"]))
        if member_id:
            return (
                f"{spec} is {panel_version} member {member_id}; "
                "it would train on the test set")
    return None


def trained_on_panel_bots(overrides: dict, panel_version: object) -> list[str]:
    """Bot entries that are members of this arm's panel. Policy overlap is
    still a refusal; these bots are allowed and named in the manifest so
    a later comparison can say which bot cells were trained on."""
    if not isinstance(panel_version, str) or not panel_tool.known_panel_version(panel_version):
        return []
    raw_runs = overrides.get("selfplay.frozen_runs")
    if raw_runs is None or str(raw_runs).strip() == "":
        return []
    panel = panel_tool.load_panel(ROOT / "eval" / "panel" / f"{panel_version}.json")
    by_rung = {
        member["rung"]: member["id"]
        for member in panel["members"] if member.get("kind") == "bot"
    }
    found: list[str] = []
    for spec in parse_frozen_runs(str(raw_runs)):
        entry = parse_frozen_entry(spec)
        if entry["kind"] != "bot":
            continue
        member_id = by_rung.get(entry["id"])
        if member_id and member_id not in found:
            found.append(member_id)
    return found


def hist_bot_seats(n: int, hist_count: int, slot_bot: list[int]) -> list[tuple[int, int, int]]:
    """Hist env j faces slot (j // 2) % N, learner on seat j % 2. A bot
    slot's bot seat is the other seat. slot_bot[i] < 0 is a policy slot.
    The patch's env_setup uses the same indexes."""
    if n < 1 or hist_count % (2 * n) != 0:
        raise SystemExit(
            f"hist placement: {hist_count} hist envs is not a multiple of {2 * n}")
    if len(slot_bot) != n:
        raise SystemExit(f"hist placement: {len(slot_bot)} slot bots for N={n}")
    rows = []
    for j in range(hist_count):
        slot = (j // 2) % n
        learner = j % 2
        bot_seat = -1 if slot_bot[slot] < 0 else 1 - learner
        rows.append((slot, learner, bot_seat))
    return rows


# Task 9.3j. Printed by the box: the cgroup quota, or "none" when it is unset.
_CORE_QUOTA = (
    "def quota():\n"
    "    try:\n"
    "        parts = open('/sys/fs/cgroup/cpu.max').read().split()\n"
    "        if parts and parts[0] != 'max':\n"
    "            q, p = int(parts[0]), int(parts[1])\n"
    "            if q > 0 and p > 0:\n"
    "                return max(1, q // p)\n"
    "    except (OSError, ValueError, IndexError):\n"
    "        pass\n"
    "    try:\n"
    "        q = int(open('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read())\n"
    "        p = int(open('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read())\n"
    "        if q > 0 and p > 0:\n"
    "            return max(1, q // p)\n"
    "    except (OSError, ValueError):\n"
    "        pass\n"
    "    return None\n"
    "n = quota()\n"
    "print('none' if n is None else n)\n"
)


def box_cores(run) -> int:
    """Effective cores on the machine `run` executes on. A cgroup quota
    wins over nproc. Neither read happens on this process."""
    rc, out, err = run("python3 -c " + shlex.quote(_CORE_QUOTA))
    text = (out or "").strip()
    if rc != 0:
        raise SystemExit(f"vec.num_threads: core count failed: {(err or out or '').strip()}")
    if text.isdigit():
        return int(text)
    if text != "none":
        raise SystemExit(f"vec.num_threads: core count said {text!r}")
    rc, out, err = run("nproc")
    text = (out or "").strip()
    if rc != 0 or not text.isdigit():
        raise SystemExit(f"vec.num_threads: nproc failed: {(err or out or '').strip()}")
    return int(text)


def resolve_num_threads(overrides: dict, run, base_commit: str = "") -> str | None:
    """None unless the arm says vec.num_threads = auto. Otherwise the
    count the trainer flag carries: quota or nproc, minus 2, rounded
    down to a multiple of vec.num_buffers. A floor of 0 becomes one
    multiple, so a tiny quota still gives each buffer a thread."""
    raw = (overrides or {}).get("vec.num_threads")
    if raw is None or str(raw).strip() != "auto":
        return None
    buffers = _as_int(_override_or_ini(
        overrides, base_commit, "vec.num_buffers", "vec", "num_buffers"))
    if buffers is None or buffers < 1:
        raise SystemExit("vec.num_threads: num_buffers is not a positive integer")
    threads = box_cores(run) - 2
    if threads < buffers:
        threads = buffers
    threads -= threads % buffers
    return str(threads)


def thread_overrides(overrides: dict, run, base_commit: str = "") -> dict:
    """The trainer command's overrides. auto is replaced; anything else,
    including an unset count, is unchanged."""
    out = dict(overrides or {})
    resolved = resolve_num_threads(out, run, base_commit)
    if resolved is not None:
        out["vec.num_threads"] = resolved
    return out


# 14P.1b. The 14P.1a screen adopted passive OpenMP waiting for full-search
# training on one host, by 0.1 points over the 5% bar. It stays off until a
# recheck on the sweep's usual host. The atomic spins in vec_thread_main and
# rollout_finish were not measured, so they are not replaced.
RUNTIME_WAIT = ("active", "passive")


def runtime_override_problem(overrides: dict) -> str | None:
    """Absent is today's launch. passive is an explicit arm override.
    Search threads are not a training setting: each training env already
    searches, so a second thread per decision has no spare core."""
    overrides = overrides or {}
    raw = overrides.get("runtime.omp_wait_policy")
    if raw is not None and str(raw) not in RUNTIME_WAIT:
        return f"runtime.omp_wait_policy {raw!r} is not active or passive"
    if "runtime.search_threads" in overrides:
        return ("runtime.search_threads is not a training setting; "
                "evaluation and the bridge choose it when a core is spare")
    return None


def thread_count_problem(overrides: dict, base_commit: str = "") -> str | None:
    """An explicit vec.num_threads is a positive integer and a whole number
    of buffers. auto is resolved later and already rounded. The count is
    not silently rounded here."""
    raw = (overrides or {}).get("vec.num_threads")
    if raw is None or str(raw).strip() == "auto":
        return None
    text = str(raw).strip()
    if not text.isdigit() or int(text) < 1:
        return f"vec.num_threads {raw!r} is not auto or a positive integer"
    threads = int(text)
    buffers = _as_int(_override_or_ini(
        overrides, base_commit, "vec.num_buffers", "vec", "num_buffers"))
    if buffers is not None and buffers > 0 and threads % buffers != 0:
        return (f"vec.num_threads {threads} is not a multiple of "
                f"vec.num_buffers {buffers}")
    return None


def thread_capacity_problem(threads: int, *, quota: int | None, affinity: int | None,
                            explicit: bool) -> str | None:
    """An explicit count above the quota or the affinity mask is refused.
    auto is today's formula and is not shrunk; oversubscription is recorded."""
    if not explicit:
        return None
    if quota is not None and threads > quota:
        return f"vec.num_threads {threads} exceeds the cgroup quota of {quota}"
    if affinity is not None and affinity > 0 and threads > affinity:
        return f"vec.num_threads {threads} exceeds the affinity set of {affinity}"
    return None


def search_threads_for(requested: int | None, effective: int) -> int:
    """14P.1b. `None` here is `--search-threads auto`, not an omitted flag.
    auto is 2 when this process's affinity ∩ quota has a spare CPU, else 1.
    An explicit count above 1 on a single CPU is refused, not lowered."""
    if effective < 1:
        raise SystemExit("search threads: the host reported no CPUs")
    if requested is None:
        return 2 if effective >= 2 else 1
    if requested < 1:
        raise SystemExit(f"search threads {requested} is below 1")
    if requested > 1 and effective < 2:
        raise SystemExit(
            f"search threads {requested} needs a spare core; this host has {effective}")
    return requested


def cli_search_threads(requested, effective: int) -> int:
    """An omitted flag is None and stays 1. auto uses search_threads_for.
    An integer is kept, except a count above 1 with no spare core."""
    if requested is None:
        return 1
    if requested == "auto":
        return search_threads_for(None, effective)
    return search_threads_for(int(requested), effective)


_CPU_COUNTS = (
    "import os\n"
    "from pathlib import Path\n"
    "aff = len(os.sched_getaffinity(0))\n"
    "quota = None\n"
    "try:\n"
    "    parts = Path('/sys/fs/cgroup/cpu.max').read_text().split()\n"
    "    if parts and parts[0] != 'max':\n"
    "        q, p = int(parts[0]), int(parts[1])\n"
    "        if q > 0 and p > 0:\n"
    "            quota = max(1, q // p)\n"
    "except (OSError, ValueError, IndexError):\n"
    "    pass\n"
    "if quota is None:\n"
    "    try:\n"
    "        q = int(Path('/sys/fs/cgroup/cpu/cpu.cfs_quota_us').read_text())\n"
    "        p = int(Path('/sys/fs/cgroup/cpu/cpu.cfs_period_us').read_text())\n"
    "        if q > 0 and p > 0:\n"
    "            quota = max(1, q // p)\n"
    "    except (OSError, ValueError):\n"
    "        pass\n"
    "effective = aff if quota is None else min(aff, quota)\n"
    "print('none' if quota is None else quota, aff, effective)\n"
)

_OMP_PROBE = (
    "import shutil, subprocess\n"
    "from pathlib import Path\n"
    "gcc = shutil.which('gcc')\n"
    "lib = None\n"
    "if gcc:\n"
    "    proc = subprocess.run([gcc, '-print-file-name=libgomp.so'],\n"
    "                          capture_output=True, text=True)\n"
    "    cand = (proc.stdout or '').strip()\n"
    "    if cand and cand != 'libgomp.so' and Path(cand).exists():\n"
    "        lib = cand\n"
    "print('libgomp' if lib else 'none')\n"
)


def host_cpu_counts(run) -> dict:
    """Quota, affinity and the smaller of the two. The quota cannot add a CPU."""
    rc, out, err = run("python3 -c " + shlex.quote(_CPU_COUNTS))
    text = (out or "").strip()
    parts = text.split()
    if rc != 0 or len(parts) != 3 or not parts[1].isdigit() or not parts[2].isdigit():
        raise SystemExit(f"runtime: cpu count failed: {(err or out or '').strip()}")
    quota = None if parts[0] == "none" else int(parts[0])
    if parts[0] != "none" and not parts[0].isdigit():
        raise SystemExit(f"runtime: cpu count said {text!r}")
    return {"quota": quota, "affinity": int(parts[1]), "effective": int(parts[2])}


def effective_cpu_count(run=None) -> int:
    if run is None:
        run = _local_shell
    return host_cpu_counts(run)["effective"]


def _local_shell(command: str):
    proc = subprocess.run(command, shell=True, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout, proc.stderr


def omp_runtime(run) -> dict:
    rc, out, err = run("python3 -c " + shlex.quote(_OMP_PROBE))
    text = (out or "").strip()
    if rc != 0:
        raise SystemExit(f"runtime: OpenMP probe failed: {(err or out or '').strip()}")
    if text == "libgomp":
        return {"identified": True, "name": "libgomp"}
    if text == "none":
        return {"identified": False, "name": None}
    raise SystemExit(f"runtime: OpenMP probe said {text!r}")


def gpu_present(run) -> bool:
    rc, out, _err = run("nvidia-smi -L")
    return rc == 0 and bool((out or "").strip())


def prefix_env(command: str, env: dict) -> str:
    """Env assignments in front of the trainer command. Empty leaves it unchanged."""
    if not env:
        return command
    parts = [f"{key}={shlex.quote(str(env[key]))}" for key in sorted(env)]
    return " ".join(parts) + " " + command


def runtime_for_arm(overrides: dict, run, base_commit: str = "") -> dict:
    """The launch env and the record copied onto the proposal, then the manifest.
    passive is applied only when libgomp and a GPU are both present. A miss
    refuses; the request is not dropped."""
    problem = runtime_override_problem(overrides)
    if problem:
        raise SystemExit(problem)
    problem = thread_count_problem(overrides, base_commit)
    if problem:
        raise SystemExit(problem)
    raw = (overrides or {}).get("vec.num_threads")
    explicit = raw is not None and str(raw).strip() != "auto"
    auto = str(raw or "").strip() == "auto"
    policy = str((overrides or {}).get("runtime.omp_wait_policy") or "active")
    resolved = thread_overrides(overrides, run, base_commit)
    # Absent threads and active waiting do not probe the host. auto, an
    # explicit count, and passive do: the count is checked, not shrunk.
    if explicit or auto or policy == "passive":
        counts = host_cpu_counts(run)
    else:
        counts = {"quota": None, "affinity": None, "effective": None}
    threads_text = str(resolved.get("vec.num_threads") or "")
    threads = int(threads_text) if threads_text.isdigit() else None
    if threads is not None:
        cap = thread_capacity_problem(
            threads, quota=counts["quota"], affinity=counts["affinity"], explicit=explicit)
        if cap:
            raise SystemExit(cap)
    env: dict = {}
    omp = {"identified": False, "name": None}
    if policy == "passive":
        omp = omp_runtime(run)
        if not omp["identified"]:
            raise SystemExit(
                "runtime.omp_wait_policy passive needs libgomp; "
                "this host's OpenMP runtime was not identified")
        if not gpu_present(run):
            raise SystemExit(
                "runtime.omp_wait_policy passive is the full-search training override "
                "and this host has no GPU")
        env = {"OMP_WAIT_POLICY": "passive"}
    return {
        "env": env,
        "overrides": resolved,
        "record": {
            "omp_wait_policy": policy,
            "applied": bool(env),
            "omp_runtime": omp["name"],
            "search_threads": "not_in_training",
            "spins": "unchanged",
            "threads": threads,
            "threads_explicit": explicit,
            "quota": counts["quota"],
            "affinity": counts["affinity"],
            "effective": counts["effective"],
            "oversubscribed": bool(threads and counts["affinity"] and threads > counts["affinity"]),
        },
    }


# The same folders and splits as tools/research14_population.SPLIT.
# Imported here as data so a launch does not load the bridge.
POPULATION_SPLIT = {
    "s32-exp-ship-s94": "train",
    "s40a2-exp-picksearch-frompick-s99": "train",
    "s34a2-exp-shipsearch-s95": "calibration",
    "s40b2-exp-picksearch-fromexp1-s99": "calibration",
    "s39b2-gen2-d14-s75": "reserved",
}


def population_split(run_id: str) -> str | None:
    if run_id.startswith("s43"):
        return "reserved"
    return POPULATION_SPLIT.get(run_id)


POPULATION_MAX_MEMBERS = 16   # engine/population.h POPULATION_MAX (4 before 18.3c)


def population_override_problem(overrides: dict, allow: tuple = ()) -> str | None:
    """14.5b-def. Absent or share 0 is off. On: 1 to 16 members (18.3c), each a train-split checkpoint or a bot:<id>.
    `allow` (16.10b) lists run ids whose calibration split is waived for this arm: the ticket trains against EXP1 on purpose and says so; a reserved
    member (s43) is never allowed."""
    overrides = overrides or {}
    raw_share = overrides.get("selfplay.population_share")
    raw_runs = overrides.get("selfplay.population_runs")
    has_runs = raw_runs is not None and str(raw_runs).strip() != ""
    if raw_share is None or str(raw_share).strip() in ("", "0", "0.0"):
        if has_runs:
            return "selfplay.population_runs is set while population_share is 0"
        return None
    try:
        share = float(raw_share)
    except (TypeError, ValueError):
        return f"selfplay.population_share {raw_share!r} is not a number"
    if not (0.0 < share <= 0.5):
        return f"selfplay.population_share {raw_share!r} is not in (0, 0.5]"
    if not has_runs:
        return "selfplay.population_share needs selfplay.population_runs"
    try:
        parts = parse_frozen_runs(str(raw_runs))
    except SystemExit as exc:
        return str(exc)
    if not 1 <= len(parts) <= POPULATION_MAX_MEMBERS:
        return (f"selfplay.population_runs has {len(parts)} members; "
                f"the trainer takes 1 to {POPULATION_MAX_MEMBERS}")
    frozen_ids = set()
    raw_frozen = overrides.get("selfplay.frozen_runs")
    if raw_frozen:
        for part in parse_frozen_runs(str(raw_frozen)):
            entry = parse_frozen_entry(part)
            if entry["kind"] != "bot":
                frozen_ids.add(entry["run"])
    hist = _hist_envs_per_buffer(overrides)
    if hist is not None:
        pop = int(share * hist + 0.5)
        if pop % (2 * len(parts)) != 0:
            return (f"selfplay.population_share {share} gives {pop} envs in a buffer of {hist}, "
                    f"not a multiple of {2 * len(parts)}")
    for part in parts:
        entry = parse_frozen_entry(part)
        if entry["kind"] == "bot":
            continue   # 18.3c. A bot member has no run to split, stage or compare with the frozen list
        run_id = entry["run"]
        if run_id in frozen_ids:
            return f"selfplay.population_runs {run_id} is also in frozen_runs"
        split = population_split(run_id)
        if split == "reserved" or (split == "calibration" and run_id not in allow):
            return f"selfplay.population_runs {run_id} is {split}"
    return None


def train_command(run_id: str, overrides: dict, command: str | None = None,
                  frozen_path: str | None = None,
                  num_policies: int | None = None,
                  init_path: str | None = None,
                  frozen_sha256: str | None = None,
                  population_path: str | None = None,
                  anchor_path: str | None = None) -> str:
    # frozen_run is the arm's reference. The trainer flag is the path the
    # box resolved, which is not an override and must not be recorded as one.
    # frozen_runs is the same, and the trainer's policy count is N + 1.
    # train.init_run is the same kind of reference for the warm start.
    puffer = {
        key: value for key, value in overrides.items()
        if key not in ("selfplay.frozen_run", "selfplay.frozen_runs", "train.init_run", "train.anchor_run")
        and not str(key).startswith("runtime.")
    }
    if num_policies is not None:
        puffer["vec.num_policies"] = str(num_policies)
    # The trainer's cwd is third_party/PufferLib. A repo-relative table
    # would not open. The sweep keeps the repo-relative path; the command
    # gets the absolute one.
    archive = puffer.get("env.reset_archive")
    if archive and not os.path.isabs(str(archive)):
        puffer["env.reset_archive"] = str((ROOT / str(archive)).resolve())
    flags = " ".join(f"--{key}={value}" for key, value in sorted(puffer.items()))
    # `command` is how the Task 26 check runs a shell script in place of
    # ./puffer. An arm that omits it trains.
    if frozen_path is None:
        line = f"{command or './puffer train'} --base.run_id={run_id} {flags}"
    else:
        line = f"{command or './puffer train'} --base.run_id={run_id}"
        if flags:
            line += " " + flags
        line += " --selfplay.frozen_path=" + shlex.quote(frozen_path)
    if population_path:
        line += " --selfplay.population_path=" + shlex.quote(population_path)
    if frozen_sha256:
        line += " --selfplay.frozen_sha256=" + shlex.quote(frozen_sha256)
    if init_path:
        line += " --train.init_model_path=" + shlex.quote(init_path)
    if anchor_path:
        line += " --train.anchor_model_path=" + shlex.quote(anchor_path)
    return line


def entropy_aborts(text: str) -> bool:
    cut = box_collect.LADDER_BOUNDARY_RE.search(text)
    head = text[:cut.start()] if cut else text
    vals = [float(m.group(2)) for m in box_collect.ENV_ROW_RE.finditer(box_collect.strip_ansi(head))
            if m.group(1) == "entropy_in_range"]
    return bool(vals) and abs(vals[-1] - 3.74) <= NEAR


def session_leader(pid: int) -> bool:
    """A pid restored from disk is ours only if it is still a session leader.
    Signal 0 succeeds on a zombie and on a recycled pid."""
    stat = Path(f"/proc/{pid}/stat")
    if not stat.exists():
        return False
    # comm is wrapped in parens and may contain spaces; state follows the last ')'.
    state = stat.read_text().rsplit(")", 1)[-1].split()[0]
    if state == "Z":
        return False
    try:
        return os.getsid(pid) == pid
    except OSError:
        return False


def launch(console: Path, sentinel: Path, command: str) -> subprocess.Popen:
    # start_new_session is setsid. A second setsid in the argv forks, exits,
    # and leaves Popen holding a zombie while the trainer sits in another session.
    wrapper = (f"{command} > {shlex.quote(str(console))} 2>&1; "
               f"echo $? > {shlex.quote(str(sentinel))}")
    return subprocess.Popen(
        ["bash", "-c", wrapper],
        cwd=ROOT / "third_party/PufferLib", start_new_session=True)


def stop(pid: int, sig: int, proc: subprocess.Popen | None, host=None) -> None:
    remote = proc is None and host is not None and getattr(host, "signal_group", None)
    if remote:
        host.signal_group(pid, sig)
        return
    try:
        os.killpg(pid, sig)
    except OSError:
        pass
    if proc is not None:
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait(timeout=3)
        return
    for _ in range(30):
        if not Path(f"/proc/{pid}").exists():
            return
        time.sleep(0.1)
    try:
        os.killpg(pid, signal.SIGKILL)
    except OSError:
        pass


def _exists(host, path: Path) -> bool:
    fn = getattr(host, "path_exists", None)
    return fn(str(path)) if fn else path.exists()


def _read(host, path: Path) -> str:
    fn = getattr(host, "read_text", None)
    return fn(str(path)) if fn else path.read_text(encoding="utf-8", errors="replace")


def _leader(host, pid: int) -> bool:
    fn = getattr(host, "leader_alive", None)
    return fn(pid) if fn else session_leader(pid)


def _entropy_text(host, console: Path) -> str:
    """The abort uses the last entropy row. On a box that row is at the
    end of a file poll would otherwise copy whole, every two seconds."""
    if getattr(host, "remote_root", None):
        rc, out, _err = host.run(
            f"tail -c {ENTROPY_TAIL} {shlex.quote(str(console))}")
        return out if rc == 0 else ""
    return _read(host, console)


def poll(pid: int, console: Path, sentinel: Path, deadline: float,
         proc: subprocess.Popen | None, host=None) -> str:
    while not _exists(host, sentinel):
        if _exists(host, console) and entropy_aborts(_entropy_text(host, console)):
            stop(pid, signal.SIGTERM, proc, host)
            return "aborted: entropy_in_range near 3.74"
        if time.time() >= deadline:
            # SIGTERM is not enough: the check's trainer ignores it.
            stop(pid, signal.SIGKILL, proc, host)
            return "aborted: wall clock"
        # The wrapper writes the sentinel and then exits. On a box those
        # are separate SSH calls, so the leader can be gone before the
        # sentinel check that opened this iteration. Read it once more.
        exited = proc.poll() is not None if proc is not None else not _leader(host, pid)
        if exited and _exists(host, sentinel):
            break
        if exited:
            return "failed: trainer exited without a sentinel"
        time.sleep(2)
    rc = _read(host, sentinel).strip()
    return "ok" if rc == "0" else f"failed: trainer exit {rc}"


def pin_has_gas_frames(base_commit: str) -> bool:
    """True when this pin's fice.ini already has env.gas_frames.
    puf_ini_put exits with 'missing key' if a --env.gas_frames override
    names a key the checked-out ini does not have. Every pin from before
    PHASE8 Task B1 is in that state. The capture on those pins is native
    without the flag, because the curriculum did not exist yet."""
    if not base_commit:
        return False
    parsed = ini_values(base_commit)
    if not parsed:
        return False
    return "gas_frames" in (parsed.get("env") or {})


# build.sh names the native binary [OUT] (TRAIN_BIN="$OUT"), so this
# does not replace ./puffer. Checked in third_party/PufferLib/build.sh.
TRAIN_BINARY = "./puffer"
FLOAT_BINARY = "./puffer_float"
AGREE_NAME = "gpu_actions.jsonl"
BF16_NAME = "gpu_actions_bf16.jsonl"
FLOAT_BUILD = "cd third_party/PufferLib && ./build.sh fice puffer_float --float"


def build_float_trainer(host) -> None:
    """Second binary for the gated capture. The training binary stays."""
    rc, out, err = host.run(FLOAT_BUILD)
    if rc != 0:
        raise SystemExit(f"float build failed:\n{err or out}")


def capture_agreement(host, run_id: str, checkpoint: str, base_commit: str = "",
                      *, binary: str = TRAIN_BINARY, filename: str = AGREE_NAME,
                      overrides: dict | None = None) -> str:
    """./puffer eval on the host, argmax actions, one seeded episode.
    The file comes home with the checkpoints. The float32 file is gated
    at 99% after fetch. The bf16 file is the same command with the
    training binary and is not gated."""
    root = host.remote_root
    out = f"{root}/eval/runs/{run_id}/{filename}"
    args = [
        "mkdir", "-p", shlex.quote(str(Path(out).parent)), "&&",
        "cd", "third_party/PufferLib", "&&",
        f"FICE_AGREE={shlex.quote(out)}",
        shlex.quote(binary), "eval", shlex.quote(checkpoint), "--headless",
        "--vec.total_agents=2", "--vec.num_buffers=1", "--vec.num_threads=1",
        # eval never enters run_train, which is what copies [policy] into the
        # hist sizes. One policy is the forward pass agree.py replays; a
        # historical-opponent slot is not.
        "--vec.num_policies=1",
        "--base.eval_episodes=1", "--env.seed=1",
    ]
    # Task 8.4. eval builds the net from [policy], not from the sidecar. An
    # arm that changes hidden_size, num_layers or encoder must say so here,
    # or a 512 checkpoint is captured through a 256 net (s22, 2026-10-12).
    # Task 8.6. The same for the observation width: without env.obs_spec a
    # spec-4 checkpoint is captured through 264-wide rows (s25, 2026-10-15,
    # agreement 0.045).
    for key, value in sorted((overrides or {}).items()):
        if key.startswith("policy.") or key == "env.obs_spec":
            args.append(shlex.quote(f"--{key}={value}"))
    # Fresh envs, num_bots 0. Without this an arm's gas_frames would coarsen
    # the capture's first decisions. Only a pin that already has the key can
    # take the override; an older pin would die in puf_ini_put.
    if pin_has_gas_frames(base_commit):
        args.append("--env.gas_frames=0")
    else:
        shown = base_commit or "unknown"
        print(
            f"capture: pin {shown} predates the curriculum; "
            "the capture is native")
    cmd = " ".join(args)
    rc, out_text, err = host.run(cmd)
    if rc != 0:
        raise SystemExit(f"capture failed:\n{err or out_text}")
    return out


def capture_detail(text: str) -> str:
    """One index line. The assert is the last line of the eval stderr."""
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    line = lines[-1] if lines else "capture failed"
    if len(line) > 200:
        line = line[:200]
    return f"failed: {line}"


def ladder_detail(text: str) -> str:
    """One index line. A ladder failure does not fail the arm."""
    lines = [line.strip() for line in str(text).splitlines() if line.strip()]
    line = lines[-1] if lines else "ladder failed"
    if len(line) > 200:
        line = line[:200]
    return f"failed: {line}"


LADDER_POLL_S = 60
LADDER_PROGRESS_S = 600
LADDER_SSH_MISSES = 10


# Task 11.1 (reviewer-revised). panel.py appends one line per finished
# payload to <out_dir>/progress.log: "done <i>/<total> <member> seat <s>
# seed <k> <seconds>s". A panel whose count has not moved for this long, or
# 4x its slowest payload, is stalled: the poller prints a diagnostic and
# kills it. Module globals so a self-test can shrink them.
PANEL_STALL_MIN_S = 20 * 60


def panel_progress_probe(out_dir: str) -> str:
    path = shlex.quote(out_dir.rstrip("/") + "/progress.log")
    return f"if [ -f {path} ]; then tail -n 1 {path}; else echo 'done 0/0 none 0.0s'; fi"


def parse_panel_progress(line: str) -> tuple[int, int, float]:
    """(completed, total, seconds of that payload); (0, 0, 0.0) if unreadable."""
    parts = line.split()
    if len(parts) < 3 or parts[0] != "done":
        return 0, 0, 0.0
    try:
        done, total = (int(part) for part in parts[1].split("/", 1))
        seconds = float(parts[-1].rstrip("s"))
    except (ValueError, IndexError):
        return 0, 0, 0.0
    return done, total, seconds


def panel_stall_diagnostic(host, pid: int, console: str, out_dir: str) -> str:
    """The panel's process tree, the box's CPU and memory pressure, and the
    last console and progress lines. Printed into the launcher's log, which
    outlives the box."""
    commands = [
        f"ps -o pid,ppid,pgid,stat,pcpu,rss,etime,wchan:20,cmd --sid {int(pid)} 2>/dev/null || true",
        "cat /proc/loadavg",
        "cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/cpu.stat 2>/dev/null || true",
        "free -m",
        f"tail -n 50 {shlex.quote(console)} 2>/dev/null || true",
        f"tail -n 50 {shlex.quote(out_dir.rstrip('/') + '/progress.log')} 2>/dev/null || true",
    ]
    chunks = []
    for command in commands:
        try:
            _rc, out, err = host.run(command)
        except SystemExit as exc:
            out, err = "", str(exc)
        chunks.append(f"$ {command}\n{out or err}")
    return "\n".join(chunks) + "\n"


def run_ladder_detached(host, run_id: str, command: str, deadline: float,
                        stage: str = "/tmp/oice-ladder", poll_s: float | None = None,
                        progress_s: float | None = None, sleep=time.sleep,
                        clock=time.time, label: str = "ladder",
                        progress: str | None = None, unit: str = "cells",
                        panel_out_dir: str | None = None) -> str:
    """Run a ladder on the box detached from the SSH session, and poll it.

    A synchronous `host.run` for a two-hour command is what the 22:23 box
    proved fatal: the port mapping dropped the idle session at about
    23:45, the parent's stdout lost its reader, its next print raised,
    the result loop stopped, and every cell after the first was thrown
    away while this machine waited on a dead socket until it was
    interrupted at 00:49. The trainer already detaches (start_trainer,
    console, sentinel); the ladder does the same. The command runs from
    the repo root. The match is the same shape of job and passes its own
    label, so its console and sentinel are not the ladder's. Returns
    "ok" or "failed: <the box's last line>"."""
    # Module globals read at call time, so a self-test can set them to 0.
    if poll_s is None:
        poll_s = LADDER_POLL_S
    if progress_s is None:
        progress_s = LADDER_PROGRESS_S
    console = f"{stage}/{label}.log"
    sentinel = f"{stage}/{label}.rc"
    out_dir = f"{host.remote_root.rstrip('/')}/eval/runs/{run_id}/ladder"
    if panel_out_dir is not None:
        progress = panel_progress_probe(panel_out_dir)
        unit = "payloads"
    if progress is None:
        progress = f"ls {shlex.quote(out_dir)} 2>/dev/null | grep -c seat || true"
    rc, out, err = host.run(f"mkdir -p {shlex.quote(stage)} && rm -f {shlex.quote(sentinel)}")
    if rc != 0:
        return ladder_detail(err or out or f"could not stage the {label}")
    pid = host.start_trainer(f"cd {shlex.quote(host.remote_root)} && {command}", console, sentinel)
    probe = (
        f"if [ -f {shlex.quote(sentinel)} ]; then cat {shlex.quote(sentinel)}; else echo none; fi; "
        f"{progress}")
    started = clock()
    reported = started
    misses = 0
    moved_at, moved_count, slowest = started, 0, 0.0
    while True:
        try:
            rc, text, err = host.run(probe)
        except SystemExit as exc:
            rc, text, err = 255, "", str(exc)
        if rc != 0:
            misses += 1
            if misses >= LADDER_SSH_MISSES:
                return ladder_detail(f"the box stopped answering ({err or text or rc})")
            sleep(poll_s)
            continue
        misses = 0
        lines = [line.strip() for line in text.splitlines()]
        status = lines[0] if lines else "none"
        count = lines[1] if len(lines) > 1 and lines[1] else "?"
        if panel_out_dir is not None:
            done, total, seconds = parse_panel_progress(count)
            count = f"{done}/{total or '?'}"
        if status != "none":
            if status == "0":
                print(f"{label} {run_id}: {count} {unit}, exit 0 after {int(clock() - started)}s")
                return "ok"
            rc, tail, _ = host.run(f"tail -n 5 {shlex.quote(console)}")
            said = [line for line in tail.splitlines() if line.strip()]
            return ladder_detail(said[-1] if said else f"{label} exit {status}")
        now = clock()
        stalled = False
        if panel_out_dir is not None:
            if done > moved_count:
                moved_count, moved_at = done, now
            slowest = max(slowest, seconds)
            stalled = now - moved_at >= max(PANEL_STALL_MIN_S, 4.0 * slowest)
        if now >= deadline or stalled:
            if panel_out_dir is not None:
                print(f"{label} {run_id}: {'stalled' if stalled else 'past the deadline'} "
                      f"at {count}; diagnostic follows")
                print(panel_stall_diagnostic(host, pid, console, panel_out_dir))
            host.signal_group(pid, signal.SIGKILL)
            if stalled and now < deadline:
                return ladder_detail(f"{label} stalled at {count} {unit}")
            return ladder_detail(f"{label} past the deadline with {count} {unit}")
        if now - reported >= progress_s:
            print(f"{label} {run_id}: {count} {unit} after {int(now - started)}s")
            reported = now
        sleep(poll_s)


LADDER_STAGE = "/tmp/oice-ladder"
MATCH_STAGE = "/tmp/oice-match"
PANEL_STAGE = "/tmp/oice-panel"


def stage_checkpoints(host, run_id: str, ref: str, stage: str = LADDER_STAGE) -> list[str]:
    """Stage the run's checkpoints directory out of `ref` on the box and
    return every .bin's staged path, sorted. The whole directory, not one
    file: fice_policy refuses a .bin whose .json sidecar is not beside
    it. The trainer's own checkpoints/fice/<id>/ has no sidecar; the
    sidecar is written at collect time onto run/<id>, which is why the
    first step-4 arm's ladder died on 2026-09-30 and this stages from the
    branch, the same way the ladder-only job always did. The last path is
    the final checkpoint; the one before it is the milestone."""
    checkpoints = f"eval/runs/{run_id}/checkpoints"
    rc, listing, err = host.run(
        f"git ls-tree -r --name-only {shlex.quote(ref)} {shlex.quote(checkpoints)}")
    bins = sorted(
        line.strip() for line in listing.splitlines() if line.strip().endswith(".bin"))
    bins = panel_tool.live_checkpoint_names(bins) + panel_tool.ema_checkpoint_names(bins)
    if rc != 0 or not panel_tool.live_checkpoint_names(bins):
        raise SystemExit(f"{ref} has no checkpoint:\n{err or listing}")
    for rel in bins:
        name = Path(rel).name
        if not name or name != Path(name).name:
            raise SystemExit(f"checkpoint path {rel!r} has no filename")
    rc, out, err = host.run(
        f"rm -rf {shlex.quote(stage)} && mkdir -p {shlex.quote(stage)} && "
        f"git archive {shlex.quote(ref)} {shlex.quote(checkpoints)} "
        f"| tar -x -C {shlex.quote(stage)}")
    if rc != 0:
        raise SystemExit(f"could not stage {checkpoints} from {ref}:\n{err or out}")
    staged = []
    for rel in bins:
        dest = f"{stage}/{rel}"
        sidecar = dest[:-4] + ".json" if dest.endswith(".bin") else dest + ".json"
        rc, out, err = host.run(f"test -f {shlex.quote(dest)} && test -f {shlex.quote(sidecar)}")
        if rc != 0:
            raise SystemExit(
                f"{rel} or its sidecar {Path(sidecar).name} is not on {ref}; the loader needs both")
        staged.append(dest)
    return staged


def staged_checkpoint(staged: list[str], label: str) -> str:
    """The label's checkpoint. A bare run id is the latest; @step is that file."""
    parsed = panel_tool.parse_candidate(label)
    names = [Path(path).name for path in staged]
    if parsed.step is None:
        live = panel_tool.live_checkpoint_names(names)
        if not live:
            raise SystemExit(f"{parsed.run_id} has no live checkpoint")
        for path in staged:
            if Path(path).name == live[-1]:
                return path
        raise SystemExit(f"{parsed.run_id} has no live checkpoint")
    name = panel_tool.checkpoint_name(parsed.step, parsed.ema)
    for path in staged:
        if Path(path).name == name:
            return path
    raise SystemExit(f"{parsed.run_id} has no checkpoint at step {parsed.step}")


def _label_parts(label: str) -> tuple[str, str, str | None]:
    """run id, report directory name, ladder suffix."""
    parsed = panel_tool.parse_candidate(label)
    directory = parsed.run_id if parsed.is_default else parsed.text
    return parsed.run_id, directory, parsed.suffix


FAST_LADDER_BOTS = "8,9"


def ladder_mode_problem(arm: dict) -> str | None:
    """An arm ladder is full or fast. Anything else is refused by name."""
    mode = arm.get("ladder", "full")
    if mode in ("full", "fast"):
        return None
    return f"ladder {mode!r} is not full or fast"


def ladder_eval_command(run_id: str, checkpoint: str, out_dir: str,
                        bots: str | None = None) -> str:
    """The eval.py --arm command. bots is the --bots list, omitted for a full ladder."""
    parts = [
        "python3", "-u", "tools/eval.py",
        "--arm", shlex.quote(run_id),
        "--weights-local", shlex.quote(checkpoint),
        "--out-dir", shlex.quote(out_dir),
    ]
    if bots:
        parts.extend(["--bots", shlex.quote(bots)])
    return " ".join(parts)


def ladder_remote(host, run_id: str, deadline: float | None = None,
                  bots: str | None = None) -> str:
    """After the checkpoint is on run/<id>, ladder it on the box into
    eval/runs/<id>/ladder/ and push that follow-up. The index value is
    `adopted N`, `failed: …`, or the caller’s `not attempted`. The
    checkpoint and its sidecar are staged out of the local run/<id> the
    collect just committed. The ladder runs detached and is polled; the
    deadline defaults to DEFAULT_WALL_S from now, the same ceiling an
    arm's training has."""
    real_id, _directory, suffix = _label_parts(run_id)
    root = host.remote_root.rstrip("/")
    out_dir = f"{root}/eval/runs/{real_id}/ladder"
    if suffix:
        out_dir += f"/{suffix}"
    if deadline is None:
        deadline = time.time() + DEFAULT_WALL_S
    try:
        checkpoint = staged_checkpoint(
            stage_checkpoints(host, real_id, f"run/{real_id}"), run_id)
        cmd = ladder_eval_command(run_id, checkpoint, out_dir, bots)
        progress = f"ls {shlex.quote(out_dir)} 2>/dev/null | grep -c seat || true"
        status = run_ladder_detached(host, real_id, cmd, deadline, progress=progress)
    except SystemExit as exc:
        return ladder_detail(exc)
    if status != "ok":
        return status
    follow = " ".join([
        "python3", "tools/box_collect.py",
        "--ladder-followup",
        "--run-id", shlex.quote(real_id),
        "--ladder", shlex.quote(out_dir),
    ])
    try:
        rc, out, err = host.run(follow)
    except SystemExit as exc:
        return ladder_detail(exc)
    if rc != 0:
        return ladder_detail(err or out)
    # The follow-up checks out run/<id>, commits the cells, and returns
    # the working tree to main. The ladder directory then exists only on
    # that branch, so find of out_dir reports "No such file" for a ladder
    # that just succeeded. Count the cells the branch actually has.
    ladder_rel = f"eval/runs/{real_id}/ladder" + (f"/{suffix}" if suffix else "")
    count_cmd = (
        f"git ls-tree -r --name-only {shlex.quote(f'run/{real_id}')} "
        f"{shlex.quote(ladder_rel)} | "
        f"grep -c {shlex.quote('bot[0-9]-seat[01].json')}")
    try:
        rc, listing, err = host.run(count_cmd)
    except SystemExit as exc:
        return ladder_detail(exc)
    try:
        n = int(listing.strip())
    except ValueError:
        return ladder_detail(err or listing or "ladder wrote no cells")
    if rc != 0 or n <= 0:
        return ladder_detail(err or listing or "ladder wrote no cells")
    return f"adopted {n}"


def checkpoint_keep(bins: list[str], tournament: bool = False) -> str:
    """Comma-separated names. The last two live checkpoints, or the last
    ten when the arm is a tournament, plus the last EMA file when one
    exists. An EMA file sorts after its live twin and is not the final
    checkpoint."""
    names = [Path(path).name for path in bins]
    live = panel_tool.live_checkpoint_names(names)
    if not live:
        raise SystemExit("checkpoint_keep: no live checkpoint")
    width = 10 if tournament else 2
    chosen = live[-width:]
    ema = panel_tool.ema_checkpoint_names(names)
    if ema:
        chosen.append(ema[-1])
    return ",".join(chosen)


def match_remote(host, run_id: str, overrides: dict, base_commit: str,
                 deadline: float | None = None) -> str:
    """Final checkpoint against the previous one, after the ladder.
    500 episodes per seat order, at the arm's delay and at frame cadence.
    One checkpoint is not a milestone pair: not attempted. A failure is
    an index field and does not fail the arm. Detached, with its own
    console and sentinel, because it is the same shape of job as the
    ladder."""
    if deadline is None:
        deadline = time.time() + DEFAULT_WALL_S
    try:
        staged = stage_checkpoints(host, run_id, f"run/{run_id}", MATCH_STAGE)
    except SystemExit as exc:
        return ladder_detail(exc)
    live = panel_tool.live_checkpoint_names([Path(path).name for path in staged])
    if len(live) < 2:
        return "not attempted"
    by_name = {Path(path).name: path for path in staged}
    final, previous = by_name[live[-1]], by_name[live[-2]]
    root = host.remote_root.rstrip("/")
    out_path = f"{root}/eval/runs/{run_id}/match.json"
    delay = _as_int(_override_or_ini(overrides, base_commit, "env.delay", "env", "delay"))
    if delay is None:
        delay = 14
    cmd = " ".join([
        "python3", "-u", "tools/eval_match.py",
        "--a", shlex.quote(final),
        "--b", shlex.quote(previous),
        "--episodes", "500",
        "--delay", str(delay),
        "--policy-cadence", "frame",
        "--out", shlex.quote(out_path),
    ])
    status = run_ladder_detached(
        host, run_id, cmd, deadline, stage=MATCH_STAGE, label="match",
        progress=f"test -s {shlex.quote(out_path)} && echo 1 || echo 0",
        unit="report")
    if status != "ok":
        return status
    follow = " ".join([
        "python3", "tools/box_collect.py",
        "--match-followup",
        "--run-id", shlex.quote(run_id),
        "--match", shlex.quote(out_path),
    ])
    try:
        rc, out, err = host.run(follow)
    except SystemExit as exc:
        return ladder_detail(exc)
    if rc != 0:
        return ladder_detail(err or out)
    return "ok"


def panel_commit(host, run_id: str, version: str, out_dir: str) -> str:
    """Push one candidate's cells. A panel of several candidates commits
    each run on its own, after that candidate's panel.py has finished.
    The branch is the run id; a non-default label's directory is the label."""
    real_id, directory, _suffix = _label_parts(run_id)
    follow = " ".join([
        "python3", "tools/box_collect.py",
        "--panel-followup",
        "--run-id", shlex.quote(real_id),
        "--panel-dir", shlex.quote(out_dir),
        "--panel-version", shlex.quote(version),
    ])
    try:
        rc, out, err = host.run(follow)
    except SystemExit as exc:
        return ladder_detail(exc)
    if rc != 0:
        return ladder_detail(err or out)
    panel_rel = f"eval/panel-reports/{version}/{directory}"
    count_cmd = (
        f"git ls-tree -r --name-only {shlex.quote(f'run/{real_id}')} "
        f"{shlex.quote(panel_rel)} | "
        f"grep -c {shlex.quote('-seat[01].json')}")
    try:
        rc, listing, err = host.run(count_cmd)
    except SystemExit as exc:
        return ladder_detail(exc)
    try:
        n = int(listing.strip())
    except ValueError:
        return ladder_detail(err or listing or "panel wrote no cells")
    if rc != 0 or n <= 0:
        return ladder_detail(err or listing or "panel wrote no cells")
    return f"adopted {n}"


def panel_start(host, run_id: str, version: str, *, jobs: int, stage: str, ref: str) -> dict:
    """Stage this candidate and start panel.py. Does not wait, so several
    candidates can run at once, each in its own stage directory."""
    if not panel_tool.known_panel_version(version):
        raise SystemExit(f"unknown panel version {version}")
    real_id, directory, _suffix = _label_parts(run_id)
    checkpoint = staged_checkpoint(
        stage_checkpoints(host, real_id, ref, stage=stage), run_id)
    root = host.remote_root.rstrip("/")
    out_dir = f"{root}/eval/panel-reports/{version}/{directory}"
    command = " ".join([
        "python3", "-u", "tools/panel.py",
        "--candidate", shlex.quote(directory),
        "--panel", shlex.quote(f"eval/panel/{version}.json"),
        "--weights-local", shlex.quote(checkpoint),
        "--out-dir", shlex.quote(out_dir),
        "--jobs", str(int(jobs)),
    ])
    console = f"{stage}/panel.log"
    sentinel = f"{stage}/panel.rc"
    rc, out, err = host.run(f"mkdir -p {shlex.quote(stage)} && rm -f {shlex.quote(sentinel)}")
    if rc != 0:
        raise SystemExit(ladder_detail(err or out or "could not stage the panel"))
    pid = host.start_trainer(
        f"cd {shlex.quote(host.remote_root)} && {command}", console, sentinel)
    return {
        "run_id": run_id, "pid": pid, "console": console, "sentinel": sentinel,
        "stage": stage, "out_dir": out_dir, "version": version,
    }


def panel_remote(host, run_id: str, version: str, deadline: float | None = None,
                 ref: str | None = None) -> str:
    """After the ladder, run panel.py and push eval/panel-reports/<version>/<id>/.
    A failure is an index field. The checkpoint is staged from `ref`, which
    is the local run branch after collect and origin/run/<id> for a
    panel-only rental."""
    if not panel_tool.known_panel_version(version):
        return ladder_detail(f"unknown panel version {version}")
    if deadline is None:
        deadline = time.time() + DEFAULT_WALL_S
    real_id, directory, _suffix = _label_parts(run_id)
    root = host.remote_root.rstrip("/")
    out_dir = f"{root}/eval/panel-reports/{version}/{directory}"
    try:
        checkpoint = staged_checkpoint(
            stage_checkpoints(host, real_id, ref or f"run/{real_id}"), run_id)
        cmd = " ".join([
            "python3", "-u", "tools/panel.py",
            "--candidate", shlex.quote(directory),
            "--panel", shlex.quote(f"eval/panel/{version}.json"),
            "--weights-local", shlex.quote(checkpoint),
            "--out-dir", shlex.quote(out_dir),
        ])
        status = run_ladder_detached(
            host, run_id, cmd, deadline, stage=PANEL_STAGE, label="panel",
            panel_out_dir=out_dir)
    except SystemExit as exc:
        return ladder_detail(exc)
    if status != "ok":
        return status
    return panel_commit(host, run_id, version, out_dir)


TOURNAMENT_STAGE = "/tmp/oice-tournament"


def tournament_remote(host, run_id: str, panel_version: str | None,
                      deadline: float | None = None) -> str:
    """After the ladder and the panel, round-robin the collected checkpoints
    and panel the live pick and the EMA file. A failure is an index field.
    The trainer directory has bare .bin files. The sidecars are written at
    collect time onto run/<id>, so the tournament stages that directory,
    the same way the ladder does. The tournament is detached."""
    if deadline is None:
        deadline = time.time() + DEFAULT_WALL_S
    root = host.remote_root.rstrip("/")
    out_path = f"{root}/eval/runs/{run_id}/tournament.json"
    try:
        staged = stage_checkpoints(host, run_id, f"run/{run_id}", stage=TOURNAMENT_STAGE)
    except SystemExit as exc:
        return ladder_detail(exc)
    collected = str(Path(staged[0]).parent)
    cmd = " ".join([
        "python3", "-u", "tools/run_tournament.py",
        "--run-dir", shlex.quote(collected),
        "--episodes", "200",
        "--seed", "1",
        "--out", shlex.quote(out_path),
    ])
    try:
        status = run_ladder_detached(
            host, run_id, cmd, deadline, stage=TOURNAMENT_STAGE, label="tournament",
            progress="echo 1", unit="report")
    except SystemExit as exc:
        return ladder_detail(exc)
    if status != "ok":
        return status
    try:
        rc, text, err = host.run(f"cat {shlex.quote(out_path)}")
    except SystemExit as exc:
        return ladder_detail(exc)
    if rc != 0 or not text.strip():
        return ladder_detail(err or text or "tournament wrote no report")
    try:
        report = json.loads(text)
    except json.JSONDecodeError as exc:
        return ladder_detail(f"tournament report: {exc}")
    follow = " ".join([
        "python3", "tools/box_collect.py",
        "--tournament-followup",
        "--run-id", shlex.quote(run_id),
        "--tournament", shlex.quote(out_path),
    ])
    try:
        rc, out, err = host.run(follow)
    except SystemExit as exc:
        return ladder_detail(exc)
    if rc != 0:
        return ladder_detail(err or out)
    pick = report.get("pick") or {}
    step = pick.get("step")
    ema = [row for row in report.get("candidates") or [] if row.get("ema")]
    if isinstance(step, bool) or not isinstance(step, int) or not ema:
        return ladder_detail("tournament report has no pick")
    ema_step = ema[-1].get("step")
    if isinstance(ema_step, bool) or not isinstance(ema_step, int):
        return ladder_detail("tournament report has no EMA candidate")
    version = panel_version or "v1"
    pick_panel = panel_remote(host, f"{run_id}@{step}", version)
    ema_panel = panel_remote(host, f"{run_id}@{ema_step}.ema", version)
    return f"pick {step}; panel {pick_panel}; ema {ema_panel}"


def redact_secrets(text: str) -> str:
    """GitHub tokens and credentials embedded in URLs, replaced before printing."""
    text = re.sub(r"(gh[pousr]_|github_pat_)[A-Za-z0-9_]+", "<redacted>", text)
    text = re.sub(r"://[^@/\s]+@", "://<redacted>@", text)
    for key in ("GITHUB_PAT", "VAST_API_KEY"):
        value = os.environ.get(key)
        if value:
            text = text.replace(value, "<redacted>")
    return text


def collect_remote(host, run_id: str, proposal: Path, console: Path,
                   overrides: dict, started: float, agree: bool = False,
                   base_commit: str = "", *, run_match: bool = False,
                   run_panel: str | None = None,
                   frozen: dict | None = None,
                   panel_bots: list[str] | None = None,
                   ladder_bots: str | None = None,
                   run_tournament: bool = False,
                   init_from: dict | None = None,
                   stages: Path | None = None) -> tuple[str, str, str, str, str, str]:
    """Collection runs on the box (D8) and pushes run/<id>. This machine
    verifies the sha256 afterwards, which is the provisioner's job."""
    root = host.remote_root
    puffer = f"{root}/third_party/PufferLib"
    rc, out, _ = host.run(f"git -C {shlex.quote(puffer)} rev-parse HEAD")
    pin = out.strip() or "unknown"
    rc, listing, _ = host.run(
        f"ls -1 {shlex.quote(puffer + '/checkpoints/fice/' + run_id)}/*.bin")
    bins = sorted(
        line.strip() for line in listing.splitlines() if line.strip().endswith(".bin"))
    live_bins = panel_tool.live_checkpoint_names(bins)
    if rc != 0 or not live_bins:
        return "failed: no checkpoint", "not attempted", "not attempted", "not attempted", "not attempted", "not attempted"
    remote_prop = f"{root}/eval/research/{run_id}/proposal.json"
    host.run(f"mkdir -p {shlex.quote(str(Path(remote_prop).parent))}")
    host.put(str(proposal), remote_prop)
    steps = budget_steps(overrides, base_commit)
    # The push is the backup. Capture is not collection: it runs after the
    # checkpoint is on run/<id>, and a crash there does not unpush it.
    cmd = " ".join([
        "python3", "tools/box_collect.py",
        "--run-id", shlex.quote(run_id),
        "--checkpoint-dir", shlex.quote(f"{puffer}/checkpoints/fice/{run_id}"),
        "--log-dir", shlex.quote(f"{puffer}/logs/fice"),
        "--console", shlex.quote(str(console)),
        "--keep", shlex.quote(checkpoint_keep(bins, tournament=run_tournament)),
        "--pufferlib-pin", shlex.quote(pin),
        "--gpu", shlex.quote(host.gpu), "--cpu", shlex.quote(host.cpu),
        "--vcpu", str(host.vcpu),
        "--total-timesteps", shlex.quote(steps),
        "--wall-clock-s", f"{time.time() - started:.1f}",
        "--proposal", shlex.quote(remote_prop),
    ])
    if stages is not None and stages.is_file():
        remote_stages = f"{root}/sweeps/out/{run_id}/stages.json"
        host.run(f"mkdir -p {shlex.quote(str(Path(remote_stages).parent))}")
        host.put(str(stages), remote_stages)
        cmd += " --stages " + shlex.quote(remote_stages)
    if frozen:
        if isinstance(frozen, list):
            cmd += " --frozen-opponents " + shlex.quote(json.dumps(frozen, sort_keys=True))
        else:
            cmd += " --frozen-opponent " + shlex.quote(json.dumps(frozen, sort_keys=True))
    if init_from:
        cmd += " --init-from " + shlex.quote(json.dumps(init_from, sort_keys=True))
    if panel_bots:
        cmd += " --trained-on-panel-bots " + shlex.quote(",".join(panel_bots))
    rc, out, err = host.run(cmd)
    if rc != 0:
        # The box is destroyed after this, so its error is only ever seen here
        # (s39b, s40a and s40b failed with nothing in the log). Credentials redacted.
        tail = "\n".join(((out or "") + "\n" + (err or "")).strip().splitlines()[-25:])
        print(f"{run_id}: box_collect exited {rc}; output tail:\n{redact_secrets(tail)}", flush=True)
        return "failed: collect", "not attempted", "not attempted", "not attempted", "not attempted", "not attempted"
    capture = "not attempted"
    if agree:
        try:
            # The training binary is already built. The gated capture is a
            # second, float32 binary; the bf16 capture keeps ./puffer.
            build_float_trainer(host)
            float_path = capture_agreement(
                host, run_id, live_bins[-1], base_commit,
                binary=FLOAT_BINARY, filename=AGREE_NAME, overrides=overrides)
            bf16_path = capture_agreement(
                host, run_id, live_bins[-1], base_commit,
                binary=TRAIN_BINARY, filename=BF16_NAME, overrides=overrides)
        except SystemExit as exc:
            capture = capture_detail(exc)
        else:
            follow = " ".join([
                "python3", "tools/box_collect.py",
                "--agree-followup",
                "--run-id", shlex.quote(run_id),
                "--agree", shlex.quote(float_path),
                "--agree-bf16", shlex.quote(bf16_path),
            ])
            rc, out, err = host.run(follow)
            capture = "ok" if rc == 0 else capture_detail(err or out)
    # After capture, whether or not the capture itself worked. A ladder
    # failure stays on this line and leaves the arm collected. The match
    # is the same when the arm asked for it: its failure is a field, not
    # an arm failure. An arm that does not set match runs no eval_match.
    # After capture, whether or not the capture itself worked. Ladder,
    # panel, and match failures stay on their own lines and leave the arm
    # collected. An arm that does not set panel or match runs neither.
    ladder = ladder_remote(host, run_id, bots=ladder_bots)
    if run_panel:
        panel = panel_remote(host, run_id, run_panel)
    else:
        panel = "not requested"
    if run_match:
        match = match_remote(host, run_id, overrides, base_commit)
    else:
        match = "not requested"
    if run_tournament:
        tournament = tournament_remote(host, run_id, run_panel)
    else:
        tournament = "not requested"
    return "collected", capture, ladder, panel, match, tournament


def collect(host: LocalHost, run_id: str, proposal: Path, console: Path,
            overrides: dict, started: float, agree: bool = False,
            base_commit: str = "", *, run_match: bool = False,
            run_panel: str | None = None,
            frozen: dict | None = None,
            panel_bots: list[str] | None = None,
            ladder_bots: str | None = None,
            run_tournament: bool = False,
            init_from: dict | None = None,
            stages: Path | None = None) -> tuple[str, str, str, str, str, str]:
    if getattr(host, "remote_root", None):
        return collect_remote(
            host, run_id, proposal, console, overrides, started, agree, base_commit,
            run_match=run_match, run_panel=run_panel, frozen=frozen,
            panel_bots=panel_bots, ladder_bots=ladder_bots,
            run_tournament=run_tournament, init_from=init_from, stages=stages)
    puffer = ROOT / "third_party/PufferLib"
    ckpt = puffer / "checkpoints/fice" / run_id
    bins = sorted(str(path) for path in ckpt.glob("*.bin") if not path.name.endswith(".train.bin"))
    if not bins:
        return "failed: no checkpoint", "not attempted", "not attempted", "not attempted", "not attempted", "not attempted"
    pin = subprocess.run(["git", "rev-parse", "HEAD"], cwd=puffer, capture_output=True, text=True)
    steps = budget_steps(overrides, base_commit)
    cmd = [
        sys.executable, str(ROOT / "tools/box_collect.py"),
        "--run-id", run_id, "--checkpoint-dir", str(ckpt),
        "--log-dir", str(puffer / "logs/fice"), "--console", str(console),
        "--keep", checkpoint_keep(bins, tournament=run_tournament), "--pufferlib-pin", pin.stdout.strip() or "unknown",
        "--gpu", host.gpu, "--cpu", host.cpu, "--vcpu", str(host.vcpu),
        "--total-timesteps", steps, "--wall-clock-s", f"{time.time() - started:.1f}",
        "--proposal", str(proposal), "--no-push",
    ]
    if stages is not None and stages.is_file():
        cmd.extend(["--stages", str(stages)])
    if frozen:
        if isinstance(frozen, list):
            cmd.extend(["--frozen-opponents", json.dumps(frozen, sort_keys=True)])
        else:
            cmd.extend(["--frozen-opponent", json.dumps(frozen, sort_keys=True)])
    if init_from:
        cmd.extend(["--init-from", json.dumps(init_from, sort_keys=True)])
    if panel_bots:
        cmd.extend(["--trained-on-panel-bots", ",".join(panel_bots)])
    proc = subprocess.run(cmd, cwd=ROOT)
    status = "collected" if proc.returncode == 0 else "failed: collect"
    # This path does not run the ladder or the panel. "not requested" is
    # an arm that did not ask; "not attempted" is one that did.
    match = "not requested" if status == "collected" and not run_match else "not attempted"
    panel = "not requested" if status == "collected" and not run_panel else "not attempted"
    tournament = "not requested" if status == "collected" and not run_tournament else "not attempted"
    return status, "not attempted", "not attempted", panel, match, tournament


# pufferl.cu run_train, the self-play branch. Quoted into the refusal so a
# rental is not how the assert gets discovered.
HIST_ASSERT = "selfplay requires vec.hist_policy_percent > 0"


def _as_float(value: object) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    try:
        return float(str(value).replace("_", ""))
    except (TypeError, ValueError):
        return None


def hist_selfplay_conflict(overrides: dict, base_commit: str) -> str | None:
    """Self-play on asserts hist_policy_percent > 0 before training.
    The override that sets it to 0, against a committed or overridden
    selfplay.enabled of 1, is that assert. Turning the machinery off
    forces the percent to 0 and does not assert: every env is then the
    current policy in both seats. That is the history ablation. The
    pool is this run's frozen checkpoints, not a second opponent."""
    if "vec.hist_policy_percent" not in overrides:
        return None
    hist = _as_float(overrides["vec.hist_policy_percent"])
    if hist is None or hist > 0:
        return None
    enabled = overrides.get("selfplay.enabled")
    if enabled is None and base_commit:
        parsed = ini_values(base_commit)
        if parsed is not None:
            enabled = parsed.get("selfplay", {}).get("enabled")
    enabled_n = _as_float(enabled)
    if enabled_n is None or enabled_n == 0:
        return None
    shown = str(enabled).strip()
    return (
        f"vec.hist_policy_percent is 0 while selfplay.enabled is {shown}: "
        f"\"{HIST_ASSERT}\"")


def _override_or_ini(overrides: dict, base_commit: str, override_key: str,
                     section: str, key: str) -> object:
    if override_key in (overrides or {}):
        return overrides[override_key]
    if not base_commit:
        return None
    parsed = ini_values(base_commit)
    if parsed is None:
        return None
    return (parsed.get(section) or {}).get(key)


def _as_int(value: object) -> int | None:
    number = _as_float(value)
    if number is None or number != int(number):
        return None
    return int(number)


def gas_curriculum_exceeds_run(overrides: dict, base_commit: str) -> str | None:
    """PHASE8.md Task B1. The curriculum is off at level 0, which starts at
    gas_frames. A run of total_timesteps / total_agents frames (the env's
    integer clock) never gets there when gas_frames is at least that long,
    and its final gas_level is not 0."""
    gas = _as_int(_override_or_ini(
        overrides, base_commit, "env.gas_frames", "env", "gas_frames"))
    if gas is None or gas <= 0:
        return None
    steps = _as_int(budget_steps(overrides, base_commit))
    agents = _as_int(_override_or_ini(
        overrides, base_commit, "vec.total_agents", "vec", "total_agents"))
    if steps is None or agents is None or agents <= 0:
        return (
            f"env.gas_frames is {gas} but total_timesteps / total_agents "
            "could not be read")
    frames = steps // agents
    if gas >= frames:
        return (
            f"env.gas_frames {gas} >= total_timesteps / total_agents "
            f"({steps} / {agents} = {frames}); the run would finish above level 0")
    return None


def _predicts_vs_problem(proposal: dict, earlier: set[str],
                         panel_version: str = "v1") -> str | None:
    predicts = proposal.get("predicts")
    if not isinstance(predicts, dict):
        return None
    vs = predicts.get("vs")
    if not isinstance(vs, str) or not vs.strip():
        return None
    metric = predicts.get("metric")
    if not isinstance(metric, str):
        metric = None
    return research.predicts_vs_unresolvable(vs, earlier, metric, panel_version)


# TEMPLATE.json's arm object, plus the keys run_arm and refuse_before_build read.
ARM_KEYS = {
    "id", "overrides", "proposal", "ladder", "panel", "match",
    "wall_clock_s", "command", "tournament", "population_allow",
}


def _supersedes_field(proposal: object) -> str | None:
    if not isinstance(proposal, dict):
        return None
    old = proposal.get("supersedes")
    if isinstance(old, str) and old.strip():
        return old.strip()
    return None


def recorded_supersedes(run_id: str) -> str | None:
    """supersedes on this arm's own proposal. The sweep file's copy is
    checked by the caller. Here: the frozen file, then the run branch."""
    path = ROOT / "eval" / "research" / run_id / "proposal.json"
    if path.is_file():
        try:
            found = _supersedes_field(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError):
            found = None
        if found:
            return found
    for branch_id, branch_proposal in run_branch_proposals():
        if branch_id == run_id:
            found = _supersedes_field(branch_proposal)
            if found:
                return found
    return None


def paired_supersede(old_ids: list[str] | None,
                     reasons: list[str] | None) -> dict[str, str] | None:
    """--supersede and --supersede-reason, zipped in the order given."""
    old_ids = list(old_ids or [])
    reasons = list(reasons or [])
    if not old_ids and not reasons:
        return None
    if len(old_ids) != len(reasons):
        raise SystemExit(
            "refused before build: --supersede and --supersede-reason "
            "must be given the same number of times")
    paired: dict[str, str] = {}
    for old, reason in zip(old_ids, reasons):
        if old in paired:
            raise SystemExit(f"refused before build: --supersede {old} was given twice")
        paired[old] = reason
    return paired


def refuse_before_build(arms: list[dict], repeat: bool, base_commit: str = "",
                        *, member_sidecar=None,
                        supersede: dict[str, str] | None = None) -> None:
    if repeat and supersede:
        raise SystemExit(
            "refused before build: --repeat and --supersede are different labels")
    supersede = dict(supersede or {})
    for old_id, reason in supersede.items():
        if not research.arm_recorded(old_id):
            raise SystemExit(
                f"refused before build: --supersede {old_id} "
                "is not a judged or proposed arm")
        if not isinstance(reason, str) or not reason.strip():
            raise SystemExit(
                f"refused before build: --supersede {old_id} has an empty reason")
    used: set[str] = set()
    declared = {arm.get("id") for arm in arms if isinstance(arm.get("id"), str)}
    earlier: set[str] = set()
    for arm in arms:
        unknown = sorted(set(arm) - ARM_KEYS)
        if unknown:
            raise SystemExit(
                f"refused before build: {arm.get('id')}: unknown arm key {unknown[0]}")
        tournament_flag = arm.get("tournament", False)
        if not isinstance(tournament_flag, bool):
            raise SystemExit(
                f"refused before build: {arm.get('id')}: tournament {tournament_flag!r} is not a bool")
        ladder_problem = ladder_mode_problem(arm)
        if ladder_problem:
            raise SystemExit(f"refused before build: {arm.get('id')}: {ladder_problem}")
        proposal = bind_overrides(arm)
        arm["proposal"] = proposal
        known = declared - {arm.get("id")}
        problems = research.validate_proposal(proposal, known)
        panel = arm.get("panel")
        if isinstance(panel, str):
            panel_version = panel
        else:
            panel_version = "v1"
        vs_problem = _predicts_vs_problem(proposal, earlier, panel_version)
        if vs_problem:
            problems.append(vs_problem)
        if panel is not None and not (
                isinstance(panel, str) and panel_tool.known_panel_version(panel)):
            problems.append(f"unknown panel version {panel!r}")
        arm_id = arm.get("id")
        if isinstance(arm_id, str):
            earlier.add(arm_id)
        if problems:
            raise SystemExit(f"refused before build: {arm.get('id')}: " + "; ".join(problems))
        conflict = hist_selfplay_conflict(arm.get("overrides") or {}, base_commit)
        if conflict:
            raise SystemExit(f"refused before build: {arm.get('id')}: {conflict}")
        gas_long = gas_curriculum_exceeds_run(arm.get("overrides") or {}, base_commit)
        if gas_long:
            raise SystemExit(f"refused before build: {arm.get('id')}: {gas_long}")
        obs_problem = obs_spec_override_problem(arm.get("overrides") or {})
        if obs_problem:
            raise SystemExit(f"refused before build: {arm.get('id')}: {obs_problem}")
        frozen_problem = frozen_override_problem(arm.get("overrides") or {})
        if frozen_problem:
            raise SystemExit(f"refused before build: {arm.get('id')}: {frozen_problem}")
        population_problem = population_override_problem(arm.get("overrides") or {},
                                                         tuple(arm.get("population_allow") or ()))
        if population_problem:
            raise SystemExit(f"refused before build: {arm.get('id')}: {population_problem}")
        rows_problem = learner_rows_override_problem(arm.get("overrides") or {})
        if rows_problem:
            raise SystemExit(f"refused before build: {arm.get('id')}: {rows_problem}")
        v2_problem = v2_ppo_override_problem(arm.get("overrides") or {})
        if v2_problem:
            raise SystemExit(f"refused before build: {arm.get('id')}: {v2_problem}")
        resmlp_problem = resmlp_override_problem(arm.get("overrides") or {})
        if resmlp_problem:
            raise SystemExit(f"refused before build: {arm.get('id')}: {resmlp_problem}")
        anchor_problem = anchor_override_problem(arm.get("overrides") or {})
        if anchor_problem:
            raise SystemExit(f"refused before build: {arm.get('id')}: {anchor_problem}")
        reset_problem = reset_override_problem(arm.get("overrides") or {})
        if reset_problem:
            raise SystemExit(f"refused before build: {arm.get('id')}: {reset_problem}")
        runtime_problem = runtime_override_problem(arm.get("overrides") or {})
        if runtime_problem:
            raise SystemExit(f"refused before build: {arm.get('id')}: {runtime_problem}")
        threads_problem = thread_count_problem(arm.get("overrides") or {}, base_commit)
        if threads_problem:
            raise SystemExit(f"refused before build: {arm.get('id')}: {threads_problem}")
        # Task 9.1f. Post-padding: a lower spec is padded, a higher spec is not.
        grow_obs = grow_obs_problem(
            arm.get("overrides") or {}, base_commit, member_sidecar)
        if grow_obs:
            raise SystemExit(f"refused before build: {arm.get('id')}: {grow_obs}")
        init_problem = init_run_problem(
            arm.get("overrides") or {}, base_commit, member_sidecar)
        if init_problem:
            raise SystemExit(f"refused before build: {arm.get('id')}: {init_problem}")
        anchor_run = anchor_run_problem(arm.get("overrides") or {}, base_commit, member_sidecar)
        if anchor_run:
            raise SystemExit(f"refused before build: {arm.get('id')}: {anchor_run}")
        arch_problem = architecture_override_problem(arm.get("overrides") or {}, base_commit)
        if arch_problem:
            raise SystemExit(f"refused before build: {arm.get('id')}: {arch_problem}")
        overlap = frozen_panel_overlap(arm.get("overrides") or {}, arm.get("panel"))
        if overlap:
            raise SystemExit(f"refused before build: {arm.get('id')}: {overlap}")
        prior = judged_run(arm["overrides"], base_commit)
        # The arm's own frozen proposal is this attempt, including one that
        # died after freeze. A different id with the same overrides is the
        # duplicate. --supersede is a code fix on a new pin: the parent stays
        # the sweep file's parent, and the old id is recorded separately.
        # A relaunch after the superseding run was collected makes judged_run
        # return this arm's own id. The sweep file still has no supersedes
        # key; the collected proposal does, on disk or on the run branch.
        if supersede:
            if prior == arm.get("id"):
                already = _supersedes_field(proposal) or recorded_supersedes(str(prior))
                if already in supersede:
                    prior = already
            if not prior or prior not in supersede or prior == arm.get("id"):
                named = ""
                if prior and prior != arm.get("id"):
                    named = f" (duplicates judged arm {prior})"
                raise SystemExit(
                    f"refused before build: {arm.get('id')} does not match a --supersede id{named}")
            prior_pin = manifest_commit(prior).removesuffix("-dirty")
            pin = (base_commit or "").removesuffix("-dirty")
            if not prior_pin or pin == prior_pin:
                raise SystemExit(
                    f"refused before build: {arm.get('id')} supersedes {prior} "
                    f"on the same pin {prior_pin or '(missing)'}")
            proposal["supersedes"] = prior
            proposal["supersede_reason"] = supersede[prior].strip()
            problems = research.validate_proposal(proposal, known)
            if problems:
                raise SystemExit(f"refused before build: {arm.get('id')}: " + "; ".join(problems))
            arm["proposal"] = proposal
            used.add(prior)
        elif prior and prior != arm.get("id") and not repeat:
            raise SystemExit(
                f"refused before build: {arm['id']} duplicates judged arm {prior} "
                "(pass --repeat to replicate)")
        elif prior and repeat:
            proposal["parent"] = prior
            proposal["replication"] = True
            problems = research.validate_proposal(proposal, known)
            if problems:
                raise SystemExit(f"refused before build: {arm['id']}: " + "; ".join(problems))
            arm["proposal"] = proposal
    unused = [old for old in supersede if old not in used]
    if unused:
        raise SystemExit(
            f"refused before build: --supersede {unused[0]} matches no arm")


def attach_console_tail(host, console: Path, row: dict) -> None:
    """A failed arm's console is on the box, and the box is destroyed
    after run_arm returns. Bring the tail home first."""
    cmd = f"tail -c 20000 {shlex.quote(str(console))}"
    try:
        rc, out, err = host.run(cmd)
    except (Exception, SystemExit) as exc:
        print(f"console tail failed: {exc}", flush=True)
        return
    if not out:
        if rc != 0:
            print(f"console tail failed: {err or rc}", flush=True)
        return
    row["console_tail"] = out
    print(out, flush=True)


def _arm_failed(status: str) -> bool:
    return status not in ("ok", "collected", "already-collected")


def _instance_key(host) -> str | None:
    """The Vast instance this host is, or "local" for this machine.
    A remote host with no id is not the box that wrote the files on disk."""
    ident = getattr(host, "instance_id", None)
    if ident is not None and str(ident) != "":
        return str(ident)
    if getattr(host, "remote_root", None):
        return None
    return "local"


def _same_instance(host, instance_path: Path) -> bool:
    key = _instance_key(host)
    if key is None or not instance_path.is_file():
        return False
    return instance_path.read_text(encoding="utf-8").strip() == key


def run_arm(host: LocalHost, sweep_id: str, base: str, arm: dict, wall_s: float,
           agree: bool = False, root: Path | None = None,
           build_stage: dict | None = None) -> tuple[str, str]:
    tree = root or ROOT
    run_id = arm["id"]
    row = {
        "run_id": run_id, "overrides": arm["overrides"], "base_commit": base,
        "branch": f"run/{run_id}",
        "host": {"gpu": host.gpu, "cpu": host.cpu, "vcpu": host.vcpu},
        "total_timesteps": budget_steps(arm.get("overrides") or {}, base),
    }
    if arm.get("ladder") == "fast":
        row["ladder_mode"] = "fast"
    if already_collected(run_id):
        row["status"] = "already-collected"
        row["capture"] = "not attempted"
        row["ladder"] = "not attempted"
        row["panel"] = "not attempted"
        row["match"] = "not attempted"
        row["tournament"] = "not attempted"
        append_index(sweep_id, row, tree)
        print(f"{run_id}: already-collected")
        return row["status"], row["capture"]
    work = tree / "sweeps" / "out" / run_id
    work.mkdir(parents=True, exist_ok=True)
    # The pid file stays on this machine. A remote console stays on the box,
    # which is what a dropped SSH has to survive.
    remote = getattr(host, "remote_root", None)
    if remote:
        console = Path(remote) / "sweeps" / "out" / run_id / "console"
        sentinel = Path(remote) / "sweeps" / "out" / run_id / "sentinel"
    else:
        console, sentinel = work / "console", work / "sentinel"
    pid_path = work / "pid"
    started_path = work / "started"
    instance_path = work / "instance"
    status = "failed"
    capture = "not attempted"
    ladder = "not attempted"
    panel = "not attempted"
    match = "not attempted"
    tournament = "not attempted"
    started = time.time()
    try:
        if remote:
            host.run(f"mkdir -p {shlex.quote(str(console.parent))}")
        proposal_body = bind_overrides(arm)
        runtime = runtime_for_arm(arm.get("overrides") or {}, host.run, base)
        # A proposal frozen before this record existed must still match.
        # A second launch keeps the bytes it froze, including the record.
        frozen_proposal = tree / "eval/research" / run_id / "proposal.json"
        if frozen_proposal.is_file():
            existing = json.loads(frozen_proposal.read_text(encoding="utf-8"))
            if "runtime" in existing:
                proposal_body["runtime"] = existing["runtime"]
        else:
            proposal_body["runtime"] = runtime["record"]
        frozen = None
        frozen_policies = None
        overrides = arm.get("overrides") or {}
        hold_head = pin_has_hold_head(base)
        search_spec = str(overrides.get("selfplay.frozen_search") or "").strip()
        if search_spec:
            raw_one = overrides.get("selfplay.frozen_run")
            if raw_one is None or str(raw_one).strip() == "":
                raise SystemExit(
                    f"{run_id}: selfplay.frozen_search needs selfplay.frozen_run")
            frozen = resolve_frozen_run(str(raw_one), host.run)
            if hold_head:
                frozen = pad_staged_actions(frozen, host.run, "masked", f"selfplay.frozen_run {raw_one}")
            annotate_frozen_search(
                proposal_body, search_spec, frozen.get("sha256"),
                overrides.get("selfplay.frozen_search_share"))
        proposal = freeze(run_id, proposal_body, tree)
        raw_frozen = overrides.get("selfplay.frozen_run")
        raw_runs = overrides.get("selfplay.frozen_runs")
        raw_population = overrides.get("selfplay.population_runs")
        raw_init = overrides.get("train.init_run")
        init_from = None
        if raw_init is not None and str(raw_init).strip() != "":
            init_from = resolve_init_run(
                str(raw_init), host.run, learner_arch(overrides, base),
                act_mode=(("warm" if hold_actions_on(overrides) else "masked") if hold_head else None))
        # 17.7a. The anchor is staged by the same `run` as the warm start; the trainer reads its path.
        anchor_from = None
        raw_anchor = overrides.get("train.anchor_run")
        if raw_anchor is not None and str(raw_anchor).strip() != "":
            anchor_from = resolve_anchor_run(str(raw_anchor), host.run, learner_arch(overrides, base), pad_head=hold_head)
        population = None
        if raw_runs is not None and str(raw_runs).strip() != "":
            frozen = resolve_frozen_runs(
                str(raw_runs), host.run,
                pool_mode=arm_pool_mode(overrides, base),
                obs_spec=arm_obs_spec(overrides, base), act_head=hold_head)
            frozen_policies = len(frozen) + 1
        elif frozen is None and raw_frozen is not None and str(raw_frozen).strip() != "":
            frozen = resolve_frozen_run(str(raw_frozen), host.run)
            if hold_head:
                frozen = pad_staged_actions(frozen, host.run, "masked", f"selfplay.frozen_run {raw_frozen}")
        if raw_population is not None and str(raw_population).strip() != "":
            population = resolve_frozen_runs(
                str(raw_population), host.run,
                # Reviewer fix 2026-11-18 (16.10b): a grow arm pads the population member like its pool members.
                pool_mode=arm_pool_mode(overrides, base), stage_root="/tmp/oice-population",
                obs_spec=arm_obs_spec(overrides, base), act_head=hold_head)
            frozen_policies = (len(frozen) if isinstance(frozen, list) else 1) + len(population) + 1
        # 18.3c. Own-snapshot slots: no frozen list, N slots, so N + 1 policies (plus the population).
        pool_slots_raw = overrides.get("selfplay.pool_slots")
        if pool_slots_raw is not None and str(pool_slots_raw).strip() not in ("", "0") and frozen is None:
            frozen_policies = int(pool_slots_raw) + 1 + (len(population) if isinstance(population, list) else 0)
        panel_bots = trained_on_panel_bots(overrides, arm.get("panel"))
        # started and pid are this instance's. A file from another box, or
        # from a launch that never recorded an instance, is not a resume:
        # its deadline is already past, and its pid can belong to anything.
        same = _same_instance(host, instance_path)
        if same and _exists(host, sentinel):
            if started_path.is_file():
                started = float(started_path.read_text(encoding="utf-8"))
            rc_text = _read(host, sentinel).strip()
            status = "ok" if rc_text == "0" else f"failed: trainer exit {rc_text}"
        elif (same and pid_path.is_file()
              and _leader(host, int(pid_path.read_text(encoding="utf-8")))):
            if started_path.is_file():
                started = float(started_path.read_text(encoding="utf-8"))
            deadline = started + wall_s
            pid = int(pid_path.read_text(encoding="utf-8"))
            print(f"{run_id}: resuming {pid}", flush=True)
            status = poll(pid, console, sentinel, deadline, None, host)
        else:
            started = time.time()
            started_path.write_text(str(started), encoding="utf-8")
            key = _instance_key(host)
            if key is not None:
                instance_path.write_text(key + "\n", encoding="utf-8")
            deadline = started + wall_s
            if isinstance(frozen, list):
                frozen_path = ",".join(frozen_path_token(item) for item in frozen)
            elif frozen:
                frozen_path = frozen["path"]
            else:
                frozen_path = None
            population_path = None
            if isinstance(population, list):
                population_path = ",".join(frozen_path_token(item) for item in population)
            command = prefix_env(train_command(
                run_id, runtime["overrides"],
                arm.get("command"),
                frozen_path, num_policies=frozen_policies,
                init_path=None if init_from is None else init_from["path"],
                anchor_path=None if anchor_from is None else anchor_from["path"],
                frozen_sha256=(frozen.get("sha256")
                               if search_spec and isinstance(frozen, dict) else None),
                population_path=population_path),
                runtime["env"])
            if remote:
                proc = None
                pid = host.start_trainer(command, str(console), str(sentinel))
            else:
                proc = launch(console, sentinel, command)
                pid = proc.pid
            pid_path.write_text(str(pid), encoding="utf-8")
            status = poll(pid, console, sentinel, deadline, proc, host)
        exit_code = trainer_exit_code(status)
        if exit_code is not None and exit_code != "0":
            step = scheduled_checkpoint_step(arm.get("overrides") or {}, base)
            if scheduled_checkpoint_present(host, run_id, step):
                row["trainer_exit"] = exit_code
                status = "ok"
        if status == "ok":
            stages = work / "stages.json"
            box_collect.write_launcher_stages(
                stages, {"build": build_stage} if build_stage else None)
            status, capture, ladder, panel, match, tournament = collect(
                host, run_id, proposal, console, arm["overrides"], started, agree, base,
                run_match=arm.get("match") is True,
                run_panel=arm.get("panel") if isinstance(arm.get("panel"), str) else None,
                frozen=frozen, panel_bots=panel_bots or None,
                ladder_bots=FAST_LADDER_BOTS if arm.get("ladder") == "fast" else None,
                run_tournament=arm.get("tournament") is True,
                init_from=init_from, stages=stages)
        return status, capture
    except BaseException as exc:
        detail = str(exc).replace("\n", " ")[:500]
        status = f"failed: {detail}"
        raise
    finally:
        if _arm_failed(status):
            attach_console_tail(host, console, row)
        row["status"] = status
        row["capture"] = capture
        row["ladder"] = ladder
        row["panel"] = panel
        row["match"] = match
        row["tournament"] = tournament
        row["seconds"] = round(time.time() - started, 1)
        append_index(sweep_id, row, tree)
        print(f"{run_id}: {status}")


def host_head(host) -> str:
    rc, out, err = host.run("git rev-parse HEAD")
    head = out.strip()
    if rc != 0 or not head:
        raise SystemExit(f"refused: host HEAD could not be read: {err or out}")
    return head


def require_base(host, spec: dict) -> str:
    """The manifest's commit is the host's HEAD. A file that names a
    different commit is refused, with both hashes, rather than recorded
    as if that commit had been checked out."""
    head = host_head(host)
    wanted = spec.get("base_commit") or ""
    if wanted and wanted != head:
        raise SystemExit(f"refused: base_commit {wanted} is not the host HEAD {head}")
    return wanted or head


def host_ini(host) -> bytes:
    """The ini the arm can actually write. On a remote host that is the
    box's file, not this machine's copy, which the arm never touches."""
    remote = getattr(host, "remote_root", None)
    if remote:
        return host.read_text(f"{remote}/env/config/fice.ini").encode()
    return (ROOT / "env/config/fice.ini").read_bytes()


def run_sweep(sweep: Path, repeat: bool = False, host=None,
              supersede: dict[str, str] | None = None) -> None:
    spec = json.loads(sweep.read_text(encoding="utf-8"))
    import reset_canary
    reset_canary.check_sweep_archives(spec)
    if spec.get("launch_allowed") is False:
        raise SystemExit(f"{sweep}: launch_allowed is false")
    host = host or LocalHost()
    before = host_ini(host)
    refuse_before_build(
        spec["arms"], repeat, spec.get("base_commit") or "", supersede=supersede)
    base = require_base(host, spec)
    build_t0 = time.monotonic()
    rc, out, err = host.run("bash tools/build_env.sh")
    build_stage = {"start_s": build_t0, "end_s": time.monotonic(),
                   "status": "ok" if rc == 0 else "failed"}
    if rc != 0:
        raise SystemExit("build failed, sweep stopped:\n" + (err or out))
    rc, _, _ = host.run("test -x third_party/PufferLib/puffer")
    if rc != 0:
        raise SystemExit("build finished; ./puffer is not on this host, sweep stopped")
    agreed = False
    remote = getattr(host, "remote_root", None)
    for arm in spec["arms"]:
        wall = float(arm.get("wall_clock_s", spec.get("wall_clock_s", DEFAULT_WALL_S)))
        _status, capture = run_arm(
            host, sweep.stem, base, arm, wall, agree=bool(remote) and not agreed,
            build_stage=build_stage)
        if capture == "ok":
            agreed = True
    if host_ini(host) != before:
        raise SystemExit("an arm wrote env/config/fice.ini")


def poll_self_test() -> None:
    """A sentinel written as the trainer exits is that exit's code.
    The entropy abort reads the last row, including one past 64KiB."""
    if entropy_aborts("entropy_in_range  3.740\nentropy_in_range  2.000\n"):
        raise SystemExit("sweep self-test: an early row near 3.74 aborted over a later one")

    class Race:
        def __init__(self):
            self.ready = False

        def path_exists(self, path: str) -> bool:
            return str(path).endswith("sentinel") and self.ready

        def leader_alive(self, pid: int) -> bool:
            self.ready = True
            return False

        def read_text(self, path: str) -> str:
            return "0\n"

    status = poll(
        424242, Path("/no/console"), Path("/no/sentinel"),
        time.time() + 60, None, Race())
    if status != "ok":
        raise SystemExit(f"sweep self-test: a sentinel written as the leader exited said {status!r}")

    class Gone:
        def __init__(self):
            self.ready = False

        def poll(self):
            self.ready = True
            return 0

        def path_exists(self, path: str) -> bool:
            return str(path).endswith("sentinel") and self.ready

        def read_text(self, path: str) -> str:
            return "0\n"

    gone = Gone()
    status = poll(
        424242, Path("/no/console"), Path("/no/sentinel"),
        time.time() + 60, gone, gone)
    if status != "ok":
        raise SystemExit(f"sweep self-test: a sentinel written as the process exited said {status!r}")

    class Local:
        def signal_group(self, pid: int, sig: int) -> None:
            return None

    with tempfile.TemporaryDirectory(prefix="oice-entropy-") as tmp:
        short = Path(tmp) / "console"
        short.write_text("entropy_in_range  3.740\nentropy_in_range  2.000\n", encoding="utf-8")
        status = poll(424242, short, short.parent / "sentinel", time.time() - 1, None, Local())
    if "entropy" in status:
        raise SystemExit(f"sweep self-test: a later row far from 3.74 aborted ({status})")

    prefix = "entropy_in_range  2.000\n" + ("\n" * 70000)
    blob = prefix + "entropy_in_range  3.740\n"
    if len(blob) <= ENTROPY_TAIL:
        raise SystemExit("sweep self-test: the long console is shorter than the tail")

    class Remote:
        remote_root = "/root/oice"

        def __init__(self):
            self.cmds = []

        def path_exists(self, path: str) -> bool:
            return str(path).endswith("console")

        def read_text(self, path: str) -> str:
            return prefix

        def run(self, cmd: str):
            self.cmds.append(cmd)
            if cmd.startswith(f"tail -c {ENTROPY_TAIL} "):
                return 0, blob[-ENTROPY_TAIL:], ""
            return 1, "", cmd

        def signal_group(self, pid: int, sig: int) -> None:
            return None

        def leader_alive(self, pid: int) -> bool:
            return True

    remote = Remote()
    status = poll(
        424242, Path("/root/oice/console"), Path("/root/oice/sentinel"),
        time.time() - 1, None, remote)
    if status != "aborted: entropy_in_range near 3.74":
        raise SystemExit(f"sweep self-test: a last row past the tail did not abort ({status})")
    if not any(cmd.startswith(f"tail -c {ENTROPY_TAIL} ") for cmd in remote.cmds):
        raise SystemExit(f"sweep self-test: entropy poll did not tail ({remote.cmds})")


def _fixture_arm(arm_id: str, overrides: dict, parent: str) -> dict:
    return {
        "id": arm_id,
        "overrides": dict(overrides),
        "proposal": {
            "hypothesis": "A synthetic arm for the supersede guard.",
            "predicts": {"metric": "M", "rung": 8, "direction": "increase",
                         "vs": "random-baseline"},
            "parent": parent,
        },
    }


def _supersede_fixture_self_test() -> None:
    """Task 9.3q. The cases use injected manifests. None of them reads a
    sweep file or a real run, so a collected superseding arm cannot
    change the result."""
    global run_branch_proposals, manifest_commit
    old_id = "q-old-arm"
    new_id = "q-new-arm"
    successor = "q-successor-arm"
    third_id = "q-third-arm"
    parent = "F7-002"
    reason = "a code fix on a new pin"
    overrides = {"base.seed": "9301"}
    old_pin = "a" * 40
    new_pin = "b" * 40
    saved_branches = run_branch_proposals
    saved_manifest = manifest_commit
    saved_recorded = research.arm_recorded
    pins = {old_id: old_pin}
    branches: list[tuple[str, dict]] = [(old_id, {
        "hypothesis": "The arm being replaced.",
        "predicts": {"metric": "M", "rung": 8, "direction": "increase",
                     "vs": "random-baseline"},
        "parent": parent,
        "overrides": dict(overrides),
    })]

    def fake_branches() -> list[tuple[str, dict]]:
        return list(branches)

    def fake_manifest(run_id: str) -> str:
        return pins.get(run_id, "")

    def fake_recorded(run_id: str) -> bool:
        if run_id in pins or run_id in {new_id, successor}:
            return True
        return False

    def arm() -> dict:
        return _fixture_arm(new_id, overrides, parent)

    def want_refuse(base: str, flagged: dict[str, str], needle: str) -> None:
        try:
            refuse_before_build([arm()], False, base, supersede=flagged)
        except SystemExit as exc:
            if needle not in str(exc):
                raise SystemExit(
                    f"sweep self-test: supersede said {exc}, wanted {needle!r}") from exc
        else:
            raise SystemExit(f"sweep self-test: supersede was accepted, wanted {needle!r}")

    run_branch_proposals = fake_branches
    manifest_commit = fake_manifest
    research.arm_recorded = fake_recorded
    try:
        accepted = arm()
        refuse_before_build([accepted], False, new_pin, supersede={old_id: reason})
        got = accepted["proposal"]
        if got.get("supersedes") != old_id or got.get("supersede_reason") != reason:
            raise SystemExit(f"sweep self-test: accepted proposal was {got}")
        if got.get("parent") != parent or got.get("replication"):
            raise SystemExit(
                f"sweep self-test: supersede rewrote the parent {got.get('parent')!r}")
        want_refuse(old_pin, {old_id: reason}, "same pin")
        want_refuse(new_pin, {old_id: "  "}, "empty reason")
        want_refuse(new_pin, {"q-missing-arm": reason}, "not a judged or proposed arm")
        branches.append((successor, {
            "hypothesis": "The arm that replaced the old one.",
            "predicts": {"metric": "M", "rung": 8, "direction": "increase",
                         "vs": "random-baseline"},
            "parent": parent,
            "overrides": dict(overrides),
            "supersedes": old_id,
            "supersede_reason": reason,
        }))
        pins[successor] = new_pin
        third = arm()
        third["id"] = third_id
        try:
            refuse_before_build([third], False, new_pin)
        except SystemExit as exc:
            text = str(exc)
            if successor not in text or old_id in text:
                raise SystemExit(
                    f"sweep self-test: a superseded duplicate said {exc}") from exc
        else:
            raise SystemExit("sweep self-test: a superseded duplicate was accepted")
        # The superseding run has been collected. Its proposal lives on the
        # run branch and names the old arm. The sweep file's copy does not.
        # The same id and the same flags are this attempt.
        branches[:] = [row for row in branches if row[0] != successor]
        branches.append((new_id, {
            "hypothesis": "The collected superseding run.",
            "predicts": {"metric": "M", "rung": 8, "direction": "increase",
                         "vs": "random-baseline"},
            "parent": parent,
            "overrides": dict(overrides),
            "supersedes": old_id,
            "supersede_reason": reason,
        }))
        pins[new_id] = new_pin
        relaunch = arm()
        refuse_before_build([relaunch], False, new_pin, supersede={old_id: reason})
        again = relaunch["proposal"]
        if again.get("supersedes") != old_id or again.get("parent") != parent:
            raise SystemExit(f"sweep self-test: a relaunch recorded {again}")
        if again.get("replication"):
            raise SystemExit("sweep self-test: a relaunch was marked a replication")
    finally:
        run_branch_proposals = saved_branches
        manifest_commit = saved_manifest
        research.arm_recorded = saved_recorded


def self_test() -> None:
    """base_commit and the ini are the host's, and a missing trainer stops
    after the build. The agreement bar is tools/agree.py's own test."""
    box_collect.self_test()
    # 18.2b. The v2 PPO keys: accepted off and on, and the draining mask refused without cc and learner_rows_only.
    assert v2_ppo_override_problem({}) is None
    assert v2_ppo_override_problem({"train.norm_adv": "1", "train.reward_clip": "2.0"}) is None
    assert v2_ppo_override_problem({"train.mask_draining_frames": "1", "env.cadence_mode": "cc",
                                    "train.learner_rows_only": "1"}) is None
    assert v2_ppo_override_problem({"train.mask_draining_frames": "1", "train.learner_rows_only": "1"}) is not None
    assert v2_ppo_override_problem({"train.mask_draining_frames": "1", "env.cadence_mode": "cc"}) is not None
    assert v2_ppo_override_problem({"train.reward_clip": "0"}) is not None
    # 18.2c3. The resmlp keys: accepted with their prerequisites, refused without.
    assert resmlp_override_problem({}) is None
    assert resmlp_override_problem({"policy.arch": "resmlp", "env.obs_spec": "9", "train.learner_rows_only": "1",
                                    "train.priv_critic": "1", "train.aux_pred_coef": "0.1"}) is None
    assert resmlp_override_problem({"train.priv_critic": "1"}) is not None
    assert resmlp_override_problem({"policy.arch": "resmlp"}) is not None
    # The detached ladder's poll loop sleeps between probes. Not here.
    global LADDER_POLL_S, LADDER_PROGRESS_S
    LADDER_POLL_S = 0
    LADDER_PROGRESS_S = 0

    class Host:
        def __init__(self):
            self.remote_root = "/root/oice"
            self.head = "aaa"
            self.ini = "committed\n"
            self.reads = []
            self.commands = []

        def run(self, cmd: str):
            self.commands.append(cmd)
            if "rev-parse" in cmd:
                return 0, self.head + "\n", ""
            if "build_env" in cmd:
                return 0, "", ""
            if "test -x" in cmd:
                return 1, "", ""
            return 0, "", ""

        def read_text(self, path: str) -> str:
            self.reads.append(path)
            if not path.endswith("env/config/fice.ini"):
                raise SystemExit(f"sweep self-test: read {path}")
            return self.ini

    host = Host()
    if require_base(host, {"base_commit": "aaa"}) != "aaa":
        raise SystemExit("sweep self-test: a matching base was refused")
    try:
        require_base(host, {"base_commit": "bbb"})
    except SystemExit as exc:
        text = str(exc)
        if "bbb" not in text or "aaa" not in text:
            raise SystemExit(f"sweep self-test: mismatch did not name both ({text})")
    else:
        raise SystemExit("sweep self-test: a mismatched base was accepted")
    before = host_ini(host)
    if host.reads != ["/root/oice/env/config/fice.ini"]:
        raise SystemExit(f"sweep self-test: ini was not the host file ({host.reads})")
    host.ini = "tampered\n"
    try:
        if host_ini(host) != before:
            raise SystemExit("an arm wrote env/config/fice.ini")
    except SystemExit as exc:
        if "fice.ini" not in str(exc):
            raise
    else:
        raise SystemExit("sweep self-test: a changed host ini was accepted")
    sweep = ROOT / "sweeps" / "f7-30-self.json"
    sweep.write_text(json.dumps({
        "base_commit": "aaa",
        "arms": [{
            "id": "f7-30-self",
            "overrides": {"train.total_timesteps": "1"},
            "proposal": {
                "hypothesis": "A fake arm for the stop-at-build check.",
                "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": "f7-run"},
                "parent": "F7-002",
            },
        }],
    }) + "\n", encoding="utf-8")
    host.ini = "committed\n"
    try:
        try:
            run_sweep(sweep, host=host)
        except SystemExit as exc:
            if "sweep stopped" not in str(exc):
                raise SystemExit(f"sweep self-test: stop was {exc}")
        else:
            raise SystemExit("sweep self-test: a host without ./puffer trained")
    finally:
        sweep.unlink(missing_ok=True)
    if any("puffer train" in cmd for cmd in host.commands):
        raise SystemExit("sweep self-test: training started without ./puffer")
    clash = {
        "id": "f7-30-clash",
        "overrides": {"train.total_timesteps": "1"},
        "proposal": {
            "hypothesis": "A clash.",
            "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": "f7-run"},
            "parent": "F7-002",
            "overrides": {"train.total_timesteps": "2"},
        },
    }
    try:
        refuse_before_build([clash], False)
    except SystemExit as exc:
        if "differ" not in str(exc):
            raise SystemExit(f"sweep self-test: override clash said {exc}")
    else:
        raise SystemExit("sweep self-test: disagreeing overrides were accepted")
    injected = bind_overrides({
        "id": "f7-30-inject",
        "overrides": {"train.total_timesteps": "1"},
        "proposal": {
            "hypothesis": "A fake arm for the override injection.",
            "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": "f7-run"},
            "parent": "F7-002",
        },
    })
    dest = freeze("f7-30-inject", injected)
    try:
        written = json.loads(dest.read_text(encoding="utf-8"))
        if written.get("overrides") != {"train.total_timesteps": "1"}:
            raise SystemExit("sweep self-test: freeze did not write the arm overrides")
    finally:
        dest.unlink(missing_ok=True)
        dest.parent.rmdir()
    box = json.loads((ROOT / "sweeps" / "f7-box2.json").read_text(encoding="utf-8"))
    ids = [arm["id"] for arm in box["arms"]]
    if ids[0] != "f7-17b-ctrl" or ids[-1] != "f7-17b-run" or len(ids) != 7:
        raise SystemExit(f"sweep self-test: box order is {ids}")
    for arm in box["arms"]:
        wall = arm.get("wall_clock_s")
        if not isinstance(wall, (int, float)) or float(wall) == DEFAULT_WALL_S:
            raise SystemExit(f"sweep self-test: {arm['id']} wall_clock_s is {wall}")
    if box["arms"][-1]["wall_clock_s"] <= box["arms"][0]["wall_clock_s"]:
        raise SystemExit("sweep self-test: the 1B arm is capped like a 100M arm")
    d14 = next(arm for arm in box["arms"] if arm["id"] == "f7-11-d14")
    if d14["proposal"].get("replication") is not True or d14["proposal"].get("parent") != "f7-17b-ctrl":
        raise SystemExit("sweep self-test: d14 is not a replication of the control")
    if "deliberately" not in d14["proposal"].get("rationale", ""):
        raise SystemExit("sweep self-test: d14 does not say the second run is deliberate")
    for run_id in ("f7-smoke2", "f7-shakedown", "f7-run"):
        prop = json.loads((ROOT / "eval/research" / run_id / "proposal.json").read_text(encoding="utf-8"))
        got = prop.get("overrides")
        want = console_overrides(run_id)
        if not isinstance(got, dict) or canon_hash(got) != canon_hash(want):
            raise SystemExit(f"sweep self-test: {run_id} overrides {got} are not the console set {want}")
        if "after the fact" not in prop.get("rationale", ""):
            raise SystemExit(f"sweep self-test: {run_id} does not say the overrides were added after the fact")
        for field in ("hypothesis", "predicts", "parent"):
            if field not in prop:
                raise SystemExit(f"sweep self-test: {run_id} lost {field}")
        if prop.get("retroactive") is not True:
            raise SystemExit(f"sweep self-test: {run_id} is no longer retroactive")
    replay = json.loads((ROOT / "sweeps" / "f7-17a.json").read_text(encoding="utf-8"))
    for arm in replay["arms"]:
        prop = json.loads((ROOT / "eval/research" / arm["id"] / "proposal.json").read_text(encoding="utf-8"))
        got = prop.get("overrides")
        if not isinstance(got, dict) or canon_hash(got) != canon_hash(arm["overrides"]):
            raise SystemExit(f"sweep self-test: {arm['id']} overrides {got} are not the sweep file")
        if "after the fact" not in prop.get("rationale", ""):
            raise SystemExit(f"sweep self-test: {arm['id']} does not say the overrides were added after the fact")
        seen = judged_run(arm["overrides"], replay["base_commit"])
        if seen != arm["id"]:
            raise SystemExit(f"sweep self-test: {arm['id']} is not visible to the duplicate guard ({seen})")
    again = console_overrides("f7-run")
    duplicate = {
        "id": "f7-run-again",
        "overrides": again,
        "proposal": {
            "hypothesis": "The committed config, proposed again.",
            "predicts": {"metric": "W", "rung": 8, "direction": "increase", "vs": "random-baseline"},
            "parent": "F7-001",
            "overrides": dict(again),
        },
    }
    base = manifest_commit("f7-run")
    want_hash = canon_hash(again)
    acceptable = []
    for prop in sorted((ROOT / "eval/research").glob("*/proposal.json")):
        got = json.loads(prop.read_text(encoding="utf-8")).get("overrides")
        if not isinstance(got, dict) or canon_hash(got) != want_hash:
            continue
        prior_id = prop.parent.name
        prior_commit = manifest_commit(prior_id)
        if prior_commit and base and not same_committed_config(prior_commit, base):
            continue
        acceptable.append(prior_id)
    if not acceptable:
        raise SystemExit("sweep self-test: nothing shares f7-run's override set")
    try:
        refuse_before_build([duplicate], False, base)
    except SystemExit as exc:
        text = str(exc)
        match = re.search(r"duplicates judged arm (\S+)", text)
        named = match.group(1) if match else ""
        if named not in acceptable or "repeat" not in text:
            raise SystemExit(
                f"sweep self-test: f7-run duplicate said {exc}; acceptable {acceptable}")
    else:
        raise SystemExit("sweep self-test: a duplicate of f7-run was accepted")
    _supersede_fixture_self_test()
    # Stage 1's contract: an old pin and a post-Stage-1 pin with the same
    # overrides are different arms; two old pins are still the same arm.
    old_pin = manifest_commit("f7-s4-d8-s75").removesuffix("-dirty")
    s75 = {"env.delay": "8", "base.seed": "75", "train.total_timesteps": "100000000"}
    if control_contract(old_pin) != 1 or control_contract(CONTROL_CONTRACT) != 2:
        raise SystemExit("sweep self-test: control_contract does not split at Stage 1")
    if obs_spec_at(CONTROL_CONTRACT) != 2:
        raise SystemExit("sweep self-test: Stage 1 pin is not observation spec 2")
    s2_pin = manifest_commit("s2-ctrlfix-d8-s75").removesuffix("-dirty")
    if obs_spec_at(s2_pin) != 2:
        raise SystemExit(
            f"sweep self-test: s2-ctrlfix-d8-s75 pin {s2_pin or '(missing)'} is not observation spec 2")
    if judged_run(s75, old_pin) != "f7-s4-d8-s75":
        raise SystemExit("sweep self-test: f7-s4-d8-s75 is not a duplicate on its own contract")
    # A post-Stage-1 arm with these overrides (the Stage 2 control) is a
    # duplicate of that arm, not of the old pin. None is fine too: it
    # means no contract-2 arm has been judged yet.
    later = judged_run(s75, CONTROL_CONTRACT)
    if later == "f7-s4-d8-s75":
        raise SystemExit("sweep self-test: an old-contract arm blocks the same overrides after Stage 1")
    if later is not None and control_contract(manifest_commit(later).removesuffix("-dirty")) != 2:
        raise SystemExit(
            f"sweep self-test: {later} matches post-Stage-1 overrides from another contract")
    pinned = box.get("base_commit") or ""
    hist0 = next(arm for arm in box["arms"] if arm["id"] == "f7-17b-hist0")
    want = {"train.total_timesteps": "100000000", "selfplay.enabled": "0"}
    if hist0["overrides"] != want:
        raise SystemExit(f"sweep self-test: hist0 overrides are {hist0['overrides']}")
    if "vec.hist_policy_percent" in hist0["overrides"]:
        raise SystemExit("sweep self-test: hist0 still sets hist_policy_percent")
    if hist0["proposal"].get("overrides") != hist0["overrides"]:
        raise SystemExit("sweep self-test: hist0 proposal overrides differ from the arm")
    hypothesis = (
        "Removing the frozen historical opponent increases M(3) on every measured seat "
        "against the 100M control.")
    if hist0["proposal"].get("hypothesis") != hypothesis:
        raise SystemExit("sweep self-test: hist0 hypothesis was rewritten")
    rationale = hist0["proposal"].get("rationale", "")
    if not rationale.startswith("F7-004's experiment.") or "Written before the arm runs." not in rationale:
        raise SystemExit("sweep self-test: hist0 rationale was rewritten")
    if "selfplay.enabled=0" not in rationale or "hist_policy_percent > 0" not in rationale:
        raise SystemExit("sweep self-test: hist0 rationale does not name the assert")
    if "current policy in both seats" not in rationale:
        raise SystemExit("sweep self-test: hist0 rationale does not say both seats are the current policy")
    bound = bind_overrides({
        "id": hist0["id"],
        "overrides": dict(hist0["overrides"]),
        "proposal": json.loads(json.dumps(hist0["proposal"])),
    })
    blob = json.dumps(bound, indent=2) + "\n"
    disk = (ROOT / "eval/research" / "f7-17b-hist0" / "proposal.json").read_text(encoding="utf-8")
    if disk != blob:
        raise SystemExit("sweep self-test: hist0 proposal.json is not what freeze would write")
    refuse_before_build(box["arms"], False, pinned)

    def flag_arm(arm_id: str, overrides: dict) -> dict:
        return {
            "id": arm_id,
            "overrides": overrides,
            "proposal": {
                "hypothesis": "A self-play flag check.",
                "predicts": {"metric": "M", "rung": 3, "direction": "increase", "vs": "f7-17b-ctrl"},
                "parent": "F7-004",
            },
        }

    refuse_before_build([flag_arm("f7-40-selfplay-off", {
        "selfplay.enabled": "0",
        "vec.hist_policy_percent": "0",
    })], False, pinned)
    try:
        refuse_before_build([flag_arm("f7-40-selfplay-on", {
            "selfplay.enabled": "1",
            "vec.hist_policy_percent": "0",
        })], False, "")
    except SystemExit as exc:
        if HIST_ASSERT not in str(exc):
            raise SystemExit(f"sweep self-test: overridden selfplay said {exc}")
    else:
        raise SystemExit("sweep self-test: hist 0 with an overridden selfplay.enabled=1 was accepted")
    try:
        refuse_before_build([flag_arm("f8-gas-too-long", {
            "env.gas_frames": "12207",
            "train.total_timesteps": "100000000",
        })], False, pinned)
    except SystemExit as exc:
        text = str(exc)
        if "gas_frames" not in text or "level 0" not in text:
            raise SystemExit(f"sweep self-test: a curriculum longer than the run said {exc}")
    else:
        raise SystemExit("sweep self-test: gas_frames covering the whole run was accepted")
    refuse_before_build([flag_arm("f8-gas-fits", {
        "env.gas_frames": "8000",
        "train.total_timesteps": "100000000",
    })], False, pinned)
    refuse_before_build([flag_arm("f8-gas-one-native-frame", {
        "env.gas_frames": "12206",
        "train.total_timesteps": "100000000",
    })], False, pinned)
    # Task 4.1. No denylist. The ini key is what makes --env.decision_mask
    # legal on the box (puf_ini_put exits on a missing key). This arm must
    # pass the same pre-build checks as any other override.
    refuse_before_build([flag_arm("f8-decision-mask", {
        "env.decision_mask": "1",
        "train.total_timesteps": "100000000",
    })], False, pinned)
    # A predicts.vs the judge cannot resolve is refused before build. The
    # name has to be in the message. random-baseline is the reserved
    # comparison, and an arm id only counts once it appears earlier in
    # this file.
    uniform = flag_arm("f8-vs-uniform", {
        "train.total_timesteps": "3",
        "base.seed": "73",
    })
    uniform["proposal"]["predicts"]["vs"] = "uniform-random"
    try:
        refuse_before_build([uniform], False, pinned)
    except SystemExit as exc:
        text = str(exc)
        if "uniform-random" not in text or "predicts.vs" not in text or "refused before build" not in text:
            raise SystemExit(f"sweep self-test: an unresolvable vs said {exc}")
    else:
        raise SystemExit("sweep self-test: vs uniform-random was accepted")
    random_ok = flag_arm("f8-vs-random", {
        "train.total_timesteps": "4",
        "base.seed": "74",
    })
    random_ok["proposal"]["predicts"]["vs"] = "random-baseline"
    refuse_before_build([random_ok], False, pinned)
    earlier = flag_arm("f8-vs-earlier", {
        "train.total_timesteps": "5",
        "base.seed": "71",
    })
    earlier["proposal"]["predicts"]["vs"] = "random-baseline"
    follows = flag_arm("f8-vs-follows", {
        "train.total_timesteps": "6",
        "base.seed": "72",
    })
    follows["proposal"]["predicts"]["vs"] = "f8-vs-earlier"
    refuse_before_build([earlier, follows], False, pinned)
    too_soon = flag_arm("f8-vs-too-soon", {
        "train.total_timesteps": "7",
        "base.seed": "70",
    })
    too_soon["proposal"]["predicts"]["vs"] = "f8-vs-follows"
    try:
        refuse_before_build([too_soon, follows], False, pinned)
    except SystemExit as exc:
        text = str(exc)
        if "f8-vs-follows" not in text or "predicts.vs" not in text:
            raise SystemExit(f"sweep self-test: a later arm as vs said {exc}")
    else:
        raise SystemExit("sweep self-test: a vs that names a later arm was accepted")
    unknown_panel = flag_arm("f8-panel-unknown", {
        "train.total_timesteps": "8",
        "base.seed": "80",
    })
    unknown_panel["panel"] = "v9"
    try:
        refuse_before_build([unknown_panel], False, pinned)
    except SystemExit as exc:
        if "v9" not in str(exc) or "panel" not in str(exc):
            raise SystemExit(f"sweep self-test: an unknown panel version said {exc}")
    else:
        raise SystemExit("sweep self-test: panel version v9 was accepted")
    panel_v2 = flag_arm("f8-panel-v2", {
        "train.total_timesteps": "6303",
        "base.seed": "6303",
    })
    panel_v2["panel"] = "v2"
    refuse_before_build([panel_v2], False, pinned)
    no_reports = flag_arm("f8-panel-vs-missing", {
        "train.total_timesteps": "9",
        "base.seed": "81",
    })
    no_reports["panel"] = "v1"
    no_reports["proposal"]["predicts"]["metric"] = "panel_M"
    no_reports["proposal"]["predicts"]["vs"] = "no-panel-reports-run"
    try:
        refuse_before_build([no_reports], False, pinned)
    except SystemExit as exc:
        text = str(exc)
        if "no-panel-reports-run" not in text or "panel reports" not in text:
            raise SystemExit(f"sweep self-test: panel_M vs a run with no reports said {exc}")
    else:
        raise SystemExit("sweep self-test: panel_M vs a run with no reports was accepted")
    panel_first = flag_arm("f8-panel-first", {
        "train.total_timesteps": "10",
        "base.seed": "82",
    })
    panel_first["panel"] = "v1"
    panel_second = flag_arm("f8-panel-second", {
        "train.total_timesteps": "11",
        "base.seed": "83",
    })
    panel_second["panel"] = "v1"
    panel_second["proposal"]["predicts"]["metric"] = "panel_M"
    panel_second["proposal"]["predicts"]["vs"] = "f8-panel-first"
    refuse_before_build([panel_first, panel_second], False, pinned)

    class FlagHost:
        remote_root = "/root/oice"

        def __init__(self):
            self.cmds = []

        def run(self, cmd: str):
            self.cmds.append(cmd)
            return 0, "", ""

    pre_ini = ini_values(pinned) or {}
    if "gas_frames" in (pre_ini.get("env") or {}):
        raise SystemExit(
            "sweep self-test: the box pin already has env.gas_frames; "
            "the pre-curriculum capture case needs an older pin")
    pre_host = FlagHost()
    pre_out = io.StringIO()
    old_out = sys.stdout
    sys.stdout = pre_out
    try:
        capture_agreement(pre_host, "arm", "/ckpt.bin", pinned)
    finally:
        sys.stdout = old_out
    if len(pre_host.cmds) != 1 or "--env.gas_frames=0" in pre_host.cmds[0]:
        raise SystemExit(
            f"sweep self-test: a pre-B1 pin passed gas_frames ({pre_host.cmds})")
    pre_text = pre_out.getvalue()
    if "predates the curriculum" not in pre_text or "native" not in pre_text:
        raise SystemExit(
            f"sweep self-test: a pre-B1 pin did not say the capture is native ({pre_text!r})")
    if pre_text.count("\n") != 1:
        raise SystemExit(f"sweep self-test: the predates note was not one line ({pre_text!r})")

    # pin_has_gas_frames reads the module global. The committed ini does not
    # have the key until B1 is committed, so this stands in for that pin.
    # ini_with_gas calls the saved function, not the name, or the patch
    # would recurse.
    saved_ini = ini_values

    def ini_with_gas(commit: str):
        parsed = saved_ini(commit)
        if parsed is None:
            return None
        env = dict(parsed.get("env") or {})
        env["gas_frames"] = "0"
        parsed = dict(parsed)
        parsed["env"] = env
        return parsed

    sys.modules[__name__].ini_values = ini_with_gas
    post_host = FlagHost()
    post_out = io.StringIO()
    sys.stdout = post_out
    try:
        capture_agreement(post_host, "arm", "/ckpt.bin", pinned)
    finally:
        sys.stdout = old_out
        sys.modules[__name__].ini_values = saved_ini
    arch_host = FlagHost()
    sys.stdout = io.StringIO()
    try:
        capture_agreement(arch_host, "arm", "/ckpt.bin", pinned,
                          overrides={"policy.hidden_size": "512", "policy.encoder": "mlp",
                                     "train.ent_coef": "0.0003"})
    finally:
        sys.stdout = old_out
    arch_cmd = arch_host.cmds[0] if arch_host.cmds else ""
    if ("--policy.hidden_size=512" not in arch_cmd or "--policy.encoder=mlp" not in arch_cmd
            or "ent_coef" in arch_cmd):
        raise SystemExit(f"sweep self-test: the capture did not carry [policy] ({arch_cmd!r})")
    if len(post_host.cmds) != 1 or "--env.gas_frames=0" not in post_host.cmds[0]:
        raise SystemExit(
            f"sweep self-test: a pin with env.gas_frames omitted the flag ({post_host.cmds})")
    if "predates" in post_out.getvalue():
        raise SystemExit("sweep self-test: a post-B1 pin said it predates the curriculum")
    import agree
    agree.self_test()

    def cmd_assign(cmd: str, name: str) -> str:
        parts = shlex.split(cmd)
        if name.startswith("--"):
            for index, part in enumerate(parts):
                if part == name and index + 1 < len(parts):
                    return parts[index + 1]
        prefix = name + "="
        for part in parts:
            if part.startswith(prefix):
                return part[len(prefix):]
        raise SystemExit(f"sweep self-test: {name} missing from {cmd}")

    class CaptureHost:
        remote_root = "/root/oice"
        gpu = "g"
        cpu = "c"
        vcpu = 4

        def __init__(self, fail: bool, repo: Path | None = None):
            self.fail = fail
            self.repo = repo
            self.cmds = []
            self.payload = b'{"reset": 0, "action": 3, "obs": [1.0], "mask": [1]}\n'
            if repo is not None:
                self.remote_root = str(repo)

        def put(self, *_args):
            return None

        def run(self, cmd: str):
            self.cmds.append(cmd)
            if "rev-parse" in cmd:
                return 0, "abc\n", ""
            if cmd.startswith("ls -1"):
                names = list(self._checkpoint_names())
                if getattr(self, "allow_tournament", False):
                    names.append("0000000000000002.ema.bin")
                # Task 9.2f. The trainer directory is bare .bin files.
                self.trainer_bins = list(names)
                root = "/root/oice/third_party/PufferLib/checkpoints/fice/arm"
                return 0, "".join(f"{root}/{name}\n" for name in names), ""
            if "tournament.rc" in cmd:
                self.tournament_probes = getattr(self, "tournament_probes", 0) + 1
                if self.tournament_probes == 1:
                    return 0, "none\n0\n", ""
                return 0, "0\n1\n", ""
            if cmd.startswith("cat ") and "tournament.json" in cmd:
                return 0, json.dumps({
                    "pick": {"name": "0000000000000002.bin", "step": 2, "mean_m": 1.0},
                    "candidates": [
                        {"name": "0000000000000001.bin", "step": 1, "ema": False},
                        {"name": "0000000000000002.bin", "step": 2, "ema": False},
                        {"name": "0000000000000002.ema.bin", "step": 2, "ema": True},
                    ],
                }), ""
            if "tournament-followup" in cmd:
                return 0, "", ""
            if "FICE_AGREE" in cmd:
                if "--vec.num_policies=1" not in cmd:
                    raise SystemExit(f"sweep self-test: capture omitted num_policies=1 ({cmd})")
                if self.fail:
                    raise SystemExit(
                        "capture failed:\n" + ("x" * 400) + "\n"
                        "Assertion `!(num_policies > 1 && (hist_hidden <= 0 || hist_layers <= 0))` failed.")
                # The eval writes the capture. The followup hashes that file.
                dest = Path(cmd_assign(cmd, "FICE_AGREE"))
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(self.payload)
            if "agree-followup" in cmd:
                try:
                    bf16 = cmd_assign(cmd, "--agree-bf16") if "--agree-bf16" in cmd else None
                    box_collect.agree_followup(
                        cmd_assign(cmd, "--run-id"), Path(cmd_assign(cmd, "--agree")), False, "origin",
                        bf16=Path(bf16) if bf16 else None)
                except SystemExit as exc:
                    return 1, "", str(exc)
            if "eval.py" in cmd and "--arm" in cmd:
                raise SystemExit(f"sweep self-test: the ladder ran synchronously ({cmd})")
            if "panel.rc" in cmd and "progress.log" in cmd:
                self.panel_probes = getattr(self, "panel_probes", 0) + 1
                if self.panel_probes == 1:
                    return 0, "none\ndone 0/14 toy seat 0 seed 1 0.0s\n", ""
                return 0, "0\ndone 14/14 toy seat 0 seed 1 0.0s\n", ""
            if "panel-followup" in cmd:
                return 0, "", ""
            if cmd.startswith("git ls-tree") and "panel-reports" in cmd:
                return 0, "14\n", ""
            if cmd.startswith("git ls-tree") and "/ladder" in cmd:
                # The follow-up has returned the tree to main. The count
                # reads the branch, so it still sees the twenty cells.
                return 0, "20\n", ""
            if cmd.startswith("git ls-tree"):
                if "run/arm" not in cmd or "origin/run/arm" in cmd:
                    raise SystemExit(f"sweep self-test: the ladder staged from {cmd!r}, not the local run/arm")
                lines = []
                listing = list(self._checkpoint_names())
                if getattr(self, "allow_tournament", False):
                    listing = [
                        "0000000000000001.bin",
                        "0000000000000002.bin",
                        "0000000000000002.ema.bin",
                    ] + listing
                for name in listing:
                    lines.append(f"eval/runs/arm/checkpoints/{name}")
                    lines.append(f"eval/runs/arm/checkpoints/{name[:-4]}.json")
                return 0, "\n".join(lines) + "\n", ""
            if cmd.startswith("test -f"):
                # A sidecar check against the trainer directory fails. The
                # collected stage is /tmp/oice-tournament/eval/runs/...
                if "checkpoints/fice/" in cmd and ".json" in cmd:
                    return 1, "", ""
                return 0, "", ""
            if "match.rc" in cmd and "echo none" in cmd:
                self.match_probes = getattr(self, "match_probes", 0) + 1
                if self.match_probes == 1:
                    return 0, "none\n0\n", ""
                rc = "1" if getattr(self, "fail_match", False) else "0"
                return 0, f"{rc}\n1\n", ""
            if "ladder.rc" in cmd and "grep -c seat" in cmd:
                # The detached ladder's sentinel and cell count. The first
                # probe finds it running; the second finds it done.
                self.probes = getattr(self, "probes", 0) + 1
                if self.probes == 1:
                    return 0, "none\n7\n", ""
                rc = "1" if getattr(self, "fail_ladder", False) else "0"
                return 0, f"{rc}\n20\n", ""
            if cmd.startswith("tail -n"):
                if getattr(self, "fail_match", False) and getattr(self, "match_probes", 0):
                    return 0, "eval_match: missing milestone checkpoint\n", ""
                return 0, "eval: env_eval exited 1 on bot 3 seat 0 seed 2: ladder broke\n", ""
            if "ladder-followup" in cmd:
                # box_collect checks the cells in and checks main back out.
                # A find of the ladder directory after this is the Stage 2
                # failure: the directory exists only on the run branch.
                self.tree_on_main = True
                return 0, "", ""
            if "bot*-seat" in cmd or (cmd.startswith("find ") and "ladder" in cmd):
                if getattr(self, "tree_on_main", False):
                    root = self.remote_root.rstrip("/")
                    return 1, "", (
                        f"find: '{root}/eval/runs/arm/ladder': No such file or directory\n")
                return 0, "20\n", ""
            return 0, "", ""

        def _checkpoint_names(self) -> list[str]:
            if getattr(self, "n_bins", 1) >= 2:
                return ["a-prev.bin", "b-final.bin"]
            return ["final.bin"]

        def start_trainer(self, command: str, console: str, sentinel: str) -> int:
            self.launched = getattr(self, "launched", []) + [command]
            if getattr(self, "allow_tournament", False):
                self.cmds.append(command)
                return 4747
            if "panel.py" in command:
                name = self._checkpoint_names()[-1]
                staged = f"/tmp/oice-ladder/eval/runs/arm/checkpoints/{name}"
                if ("--candidate arm" not in command or "eval/panel/v1.json" not in command
                        or "eval/panel-reports/v1/arm" not in command or staged not in command
                        or not command.startswith("cd /root/oice &&")):
                    raise SystemExit(
                        f"sweep self-test: the panel was not the staged checkpoint ({command!r})")
                self.cmds.append(command)
                return 4545
            if "eval_match.py" in command:
                final = "/tmp/oice-match/eval/runs/arm/checkpoints/b-final.bin"
                previous = "/tmp/oice-match/eval/runs/arm/checkpoints/a-prev.bin"
                if (f"--a {final}" not in command or f"--b {previous}" not in command
                        or "--episodes 500" not in command or "--delay 8" not in command
                        or "--policy-cadence frame" not in command
                        or "/eval/runs/arm/match.json" not in command
                        or not command.startswith("cd /root/oice &&")):
                    raise SystemExit(
                        f"sweep self-test: the match was not the milestone pair ({command!r})")
                self.cmds.append(command)
                return 4343
            if "eval.py" not in command or "--arm" not in command:
                raise SystemExit(f"sweep self-test: start_trainer got {command!r}")
            name = self._checkpoint_names()[-1]
            want = f"--weights-local /tmp/oice-ladder/eval/runs/arm/checkpoints/{name}"
            if want not in command or "checkpoints/fice/" in command:
                raise SystemExit(
                    f"sweep self-test: the ladder was not handed the staged checkpoint ({command!r})")
            self.cmds.append(command)
            return 4242

        def signal_group(self, pid: int, sig: int) -> None:
            self.signalled = getattr(self, "signalled", []) + [(pid, sig)]

    failed = CaptureHost(True)
    try:
        status, capture, ladder, panel, match, tournament = collect_remote(
            failed, "arm", Path("/tmp/oice-proposal.json"), Path("/tmp/oice-console"),
            {"train.total_timesteps": "1"}, time.time(), agree=True)
    except SystemExit as exc:
        raise SystemExit(f"sweep self-test: a capture crash stopped collection ({exc})") from None
    if status != "collected" or not capture.startswith("failed: Assertion") or "\n" in capture:
        raise SystemExit(f"sweep self-test: capture crash said {status!r} {capture!r}")
    if ladder != "adopted 20":
        raise SystemExit(
            f"sweep self-test: after follow-up left the tree on main the ladder was {ladder!r}")
    if match != "not requested" or panel != "not requested":
        raise SystemExit(f"sweep self-test: an arm without match recorded {match!r} {panel!r}")
    if any("eval_match.py" in cmd for cmd in failed.cmds):
        raise SystemExit("sweep self-test: an arm without match issued eval_match.py")
    if any("panel.py" in cmd for cmd in failed.cmds):
        raise SystemExit("sweep self-test: an arm without panel issued panel.py")
    if any("run_tournament.py" in cmd or "tournament-followup" in cmd for cmd in failed.cmds):
        raise SystemExit("sweep self-test: an arm without tournament issued one")
    if tournament != "not requested":
        raise SystemExit(f"sweep self-test: an arm without tournament recorded {tournament!r}")
    if len(capture) > 220 or "stop the phase" in capture or "xxxx" in capture:
        raise SystemExit(f"sweep self-test: capture text was not one short line ({capture!r})")
    import vast
    cap_id = "f7-39-capture"
    cap_index = ROOT / "sweeps" / f"{cap_id}.jsonl"
    try:
        append_index(cap_id, {"run_id": "arm", "status": status, "capture": capture})
        if vast._collected(cap_id) != ["arm"]:
            raise SystemExit("sweep self-test: a capture-failed arm was not collected")
    finally:
        cap_index.unlink(missing_ok=True)
    collect_at = next(i for i, cmd in enumerate(failed.cmds) if "box_collect.py" in cmd and "agree-followup" not in cmd)
    eval_at = next(i for i, cmd in enumerate(failed.cmds) if "FICE_AGREE" in cmd)
    if collect_at > eval_at:
        raise SystemExit("sweep self-test: capture ran before the checkpoint was pushed")
    build_at = next((i for i, cmd in enumerate(failed.cmds) if cmd == FLOAT_BUILD), None)
    if build_at is None or build_at > eval_at:
        raise SystemExit("sweep self-test: the float build was not before the capture")
    if any("agree-followup" in cmd for cmd in failed.cmds):
        raise SystemExit("sweep self-test: a failed capture was committed")
    ladder_at = next(i for i, cmd in enumerate(failed.cmds) if "eval.py" in cmd and "--arm" in cmd)
    if ladder_at < eval_at:
        raise SystemExit("sweep self-test: the ladder ran before capture")
    if cmd_assign(failed.cmds[collect_at], "--keep") != "final.bin":
        raise SystemExit(
            f"sweep self-test: one checkpoint was kept as {cmd_assign(failed.cmds[collect_at], '--keep')!r}")
    broke = CaptureHost(False)
    broke.fail_ladder = True
    status, capture, ladder, panel, match, tournament = collect_remote(
        broke, "arm", Path("/tmp/oice-proposal.json"), Path("/tmp/oice-console"),
        {"train.total_timesteps": "1"}, time.time(), agree=False)
    if status != "collected" or not ladder.startswith("failed:"):
        raise SystemExit(f"sweep self-test: a ladder failure failed the arm ({status!r} {ladder!r})")
    if "ladder broke" not in ladder or "bot 3 seat 0" not in ladder:
        raise SystemExit(f"sweep self-test: a failed ladder did not carry the box's last line ({ladder!r})")
    if not getattr(broke, "launched", None) or "cd /root/oice &&" not in broke.launched[0]:
        raise SystemExit(f"sweep self-test: the ladder was not started detached from the repo root ({getattr(broke, 'launched', None)!r})")
    if match != "not requested" or panel != "not requested":
        raise SystemExit(f"sweep self-test: an arm without match recorded {match!r} {panel!r}")
    if any("eval_match.py" in cmd for cmd in broke.cmds):
        raise SystemExit("sweep self-test: an arm without match issued eval_match.py")
    if any("panel.py" in cmd for cmd in broke.cmds):
        raise SystemExit("sweep self-test: an arm without panel issued panel.py")

    skipped = CaptureHost(False)
    skipped.n_bins = 2
    status, _capture, ladder, panel, match, tournament = collect_remote(
        skipped, "arm", Path("/tmp/oice-proposal.json"), Path("/tmp/oice-console"),
        {"train.total_timesteps": "1", "env.delay": "8"}, time.time(), agree=False)
    if status != "collected" or ladder != "adopted 20" or match != "not requested" or panel != "not requested":
        raise SystemExit(
            f"sweep self-test: two checkpoints without match were {status!r} {ladder!r} {panel!r} {match!r}")
    if any("eval_match.py" in cmd for cmd in skipped.cmds):
        raise SystemExit("sweep self-test: an arm without match issued eval_match.py")
    if any("panel.py" in cmd for cmd in skipped.cmds):
        raise SystemExit("sweep self-test: an arm without panel issued panel.py")
    follow_at = next(i for i, cmd in enumerate(skipped.cmds) if "ladder-followup" in cmd)
    count_cmds = [cmd for cmd in skipped.cmds if cmd.startswith("git ls-tree") and "/ladder" in cmd]
    if len(count_cmds) != 1 or skipped.cmds.index(count_cmds[0]) < follow_at or not skipped.tree_on_main:
        raise SystemExit(
            "sweep self-test: the ladder was not counted from the run branch after the tree returned to main")

    lone = CaptureHost(False)
    status, _capture, ladder, panel, match, tournament = collect_remote(
        lone, "arm", Path("/tmp/oice-proposal.json"), Path("/tmp/oice-console"),
        {"train.total_timesteps": "1"}, time.time(), agree=False, run_match=True)
    if ladder != "adopted 20" or match != "not attempted" or panel != "not requested":
        raise SystemExit(
            f"sweep self-test: one checkpoint with match set was {ladder!r} {panel!r} {match!r}")
    if any("eval_match.py" in cmd for cmd in lone.cmds):
        raise SystemExit("sweep self-test: one checkpoint issued eval_match.py")

    pair = CaptureHost(False)
    pair.n_bins = 2
    pair.fail_match = True
    status, _capture, ladder, panel, match, tournament = collect_remote(
        pair, "arm", Path("/tmp/oice-proposal.json"), Path("/tmp/oice-console"),
        {"train.total_timesteps": "1", "env.delay": "8"}, time.time(), agree=False,
        run_match=True)
    if status != "collected" or _arm_failed(status):
        raise SystemExit(f"sweep self-test: a match failure failed the arm ({status!r})")
    if ladder != "adopted 20":
        raise SystemExit(f"sweep self-test: the match ran in place of the ladder ({ladder!r})")
    if not match.startswith("failed:") or "missing milestone checkpoint" not in match:
        raise SystemExit(f"sweep self-test: a failed match did not carry the last line ({match!r})")
    collect_cmd = next(
        cmd for cmd in pair.cmds
        if "box_collect.py" in cmd and "followup" not in cmd)
    if cmd_assign(collect_cmd, "--keep") != "a-prev.bin,b-final.bin":
        raise SystemExit(
            f"sweep self-test: two checkpoints were kept as {cmd_assign(collect_cmd, '--keep')!r}")
    ladder_cmds = [cmd for cmd in pair.cmds if "tools/eval.py" in cmd and "--arm" in cmd]
    match_cmds = [cmd for cmd in pair.cmds if "eval_match.py" in cmd]
    if (len(match_cmds) != 1 or not ladder_cmds
            or pair.cmds.index(match_cmds[0]) < pair.cmds.index(ladder_cmds[0])):
        raise SystemExit(
            "sweep self-test: an arm with match set did not issue exactly one eval_match.py after the ladder")
    if any("match-followup" in cmd for cmd in pair.cmds):
        raise SystemExit("sweep self-test: a failed match was committed")
    if panel != "not requested" or any("panel.py" in cmd for cmd in pair.cmds):
        raise SystemExit(f"sweep self-test: an arm without panel recorded {panel!r}")

    paneled = CaptureHost(False)
    status, _capture, ladder, panel, match, tournament = collect_remote(
        paneled, "arm", Path("/tmp/oice-proposal.json"), Path("/tmp/oice-console"),
        {"train.total_timesteps": "1"}, time.time(), agree=False, run_panel="v1")
    if status != "collected" or ladder != "adopted 20" or panel != "adopted 14" or match != "not requested":
        raise SystemExit(
            f"sweep self-test: a panel arm was {status!r} {ladder!r} {panel!r} {match!r}")
    ladder_cmds = [cmd for cmd in paneled.cmds if "tools/eval.py" in cmd and "--arm" in cmd]
    panel_cmds = [cmd for cmd in paneled.cmds if "panel.py" in cmd]
    if (len(panel_cmds) != 1 or not ladder_cmds
            or paneled.cmds.index(panel_cmds[0]) < paneled.cmds.index(ladder_cmds[0])):
        raise SystemExit("sweep self-test: panel.py did not run once, after the ladder")
    if not any("panel-followup" in cmd for cmd in paneled.cmds):
        raise SystemExit("sweep self-test: a finished panel was not committed")
    if tournament != "not requested" or any("run_tournament.py" in cmd for cmd in paneled.cmds):
        raise SystemExit("sweep self-test: a panel arm without tournament ran one")

    tourney = CaptureHost(False)
    tourney.allow_tournament = True
    status, _capture, ladder, panel, match, tournament = collect_remote(
        tourney, "arm", Path("/tmp/oice-proposal.json"), Path("/tmp/oice-console"),
        {"train.total_timesteps": "1"}, time.time(), agree=False,
        run_panel="v1", run_tournament=True)
    if status != "collected" or not tournament.startswith("pick 2;"):
        raise SystemExit(f"sweep self-test: a tournament arm was {status!r} {tournament!r}")
    tourney_cmds = [cmd for cmd in tourney.cmds if "run_tournament.py" in cmd]
    follow_cmds = [cmd for cmd in tourney.cmds if "tournament-followup" in cmd]
    panel_cmds = [cmd for cmd in tourney.cmds if "panel.py" in cmd and "--candidate" in cmd]
    if len(tourney_cmds) != 1 or "--episodes 200" not in tourney_cmds[0] or "--seed 1" not in tourney_cmds[0]:
        raise SystemExit(f"sweep self-test: the tournament command was {tourney_cmds!r}")
    collected = "/tmp/oice-tournament/eval/runs/arm/checkpoints"
    trainer = "third_party/PufferLib/checkpoints/fice/arm"
    if f"--run-dir {collected}" not in tourney_cmds[0] or trainer in tourney_cmds[0]:
        raise SystemExit(
            f"sweep self-test: the tournament was not the collected directory ({tourney_cmds!r})")
    bare = getattr(tourney, "trainer_bins", [])
    if not bare or any(not name.endswith(".bin") for name in bare):
        raise SystemExit(f"sweep self-test: the trainer directory was not bare bins ({bare!r})")
    if any(name.endswith(".json") for name in bare):
        raise SystemExit(f"sweep self-test: the trainer directory had a sidecar ({bare!r})")
    if len(follow_cmds) != 1 or "--tournament " not in follow_cmds[0]:
        raise SystemExit(f"sweep self-test: the tournament followup was {follow_cmds!r}")
    if tourney.cmds.index(follow_cmds[0]) < tourney.cmds.index(tourney_cmds[0]):
        raise SystemExit("sweep self-test: the followup ran before the tournament")
    pick_cmd = next((cmd for cmd in panel_cmds if "--candidate arm@2 " in cmd or cmd.endswith("--candidate arm@2")), None)
    ema_cmd = next((cmd for cmd in panel_cmds if "arm@2.ema" in cmd), None)
    if pick_cmd is None or ema_cmd is None:
        raise SystemExit(f"sweep self-test: the two panel labels were {panel_cmds!r}")
    if tourney.cmds.index(pick_cmd) < tourney.cmds.index(follow_cmds[0]):
        raise SystemExit("sweep self-test: the pick panel ran before the followup")
    kept = cmd_assign(next(
        cmd for cmd in tourney.cmds
        if "box_collect.py" in cmd and "followup" not in cmd), "--keep")
    if not kept.endswith("0000000000000002.ema.bin") or "final.bin" not in kept:
        raise SystemExit(f"sweep self-test: a tournament keep was {kept!r}")

    class DetachedHost:
        """The poll loop's view of a box: probes that fail, then run, then end."""
        remote_root = "/root/oice"

        def __init__(self, answers: list):
            self.answers = list(answers)
            self.cmds: list[str] = []
            self.signalled: list[tuple[int, int]] = []

        def run(self, cmd: str):
            self.cmds.append(cmd)
            if "ladder.rc" in cmd and "grep -c seat" in cmd:
                answer = self.answers.pop(0) if self.answers else (0, "none\n0\n", "")
                return answer
            if cmd.startswith("tail -n"):
                return 0, "\n\neval: env_eval exited 1 on bot 8 seat 1 seed 3: segfault\n", ""
            return 0, "", ""

        def start_trainer(self, command: str, console: str, sentinel: str) -> int:
            self.cmds.append(f"detached: {command}")
            return 777

        def signal_group(self, pid: int, sig: int) -> None:
            self.signalled.append((pid, sig))

    flaky = DetachedHost([(255, "", "ssh: connect timed out"), (255, "", "ssh: connect timed out"),
                          (0, "none\n3\n", ""), (0, "0\n20\n", "")])
    status = run_ladder_detached(
        flaky, "arm", "python3 -u tools/eval.py --arm arm", time.time() + 3600,
        poll_s=0, progress_s=0, sleep=lambda _s: None)
    if status != "ok":
        raise SystemExit(f"sweep self-test: two missed probes ended the ladder ({status!r})")
    if not any(cmd.startswith("detached: cd /root/oice && python3 -u tools/eval.py") for cmd in flaky.cmds):
        raise SystemExit(f"sweep self-test: the ladder was not detached ({flaky.cmds!r})")
    dead = DetachedHost([(255, "", "gone")] * LADDER_SSH_MISSES)
    status = run_ladder_detached(
        dead, "arm", "python3 -u tools/eval.py --arm arm", time.time() + 3600,
        poll_s=0, progress_s=0, sleep=lambda _s: None)
    if not status.startswith("failed:") or "stopped answering" not in status:
        raise SystemExit(f"sweep self-test: a box that never answered said {status!r}")
    crashed = DetachedHost([(0, "none\n5\n", ""), (0, "139\n5\n", "")])
    status = run_ladder_detached(
        crashed, "arm", "python3 -u tools/eval.py --arm arm", time.time() + 3600,
        poll_s=0, progress_s=0, sleep=lambda _s: None)
    if status != "failed: eval: env_eval exited 1 on bot 8 seat 1 seed 3: segfault":
        raise SystemExit(f"sweep self-test: a crashed ladder said {status!r}")
    late = DetachedHost([(0, "none\n12\n", "")] * 5)
    status = run_ladder_detached(
        late, "arm", "python3 -u tools/eval.py --arm arm", time.time() - 1,
        poll_s=0, progress_s=0, sleep=lambda _s: None)
    if not status.startswith("failed:") or "deadline" not in status or "12 cells" not in status:
        raise SystemExit(f"sweep self-test: a ladder past its deadline said {status!r}")
    if late.signalled != [(777, int(signal.SIGKILL))]:
        raise SystemExit(f"sweep self-test: the late ladder was not killed ({late.signalled!r})")
    # Reviewer 11.1. A panel whose progress stops is killed as stalled,
    # with the diagnostic, before the deadline. One that keeps moving is not.
    class PanelHost(DetachedHost):
        def run(self, cmd: str):
            self.cmds.append(cmd)
            if "panel.rc" in cmd and "progress.log" in cmd:
                return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
            return 0, "", ""

    ticks = iter(range(0, 10 ** 6, 60))
    stuck = PanelHost([(0, "none\ndone 3/90 g999-s75 seat 0 seed 1 100.0s\n", "")])
    status = run_ladder_detached(
        stuck, "arm", "python3 -u tools/panel.py", time.time() + 10 ** 7, stage=PANEL_STAGE,
        label="panel", poll_s=0, progress_s=10 ** 9, sleep=lambda _s: None,
        clock=lambda: next(ticks), panel_out_dir="/root/oice/eval/panel-reports/v4/arm")
    if status != "failed: panel stalled at 3/90 payloads":
        raise SystemExit(f"sweep self-test: a stalled panel said {status!r}")
    if stuck.signalled != [(777, int(signal.SIGKILL))]:
        raise SystemExit(f"sweep self-test: the stalled panel was not killed ({stuck.signalled!r})")
    if not any(cmd.startswith("ps -o") and "--sid 777" in cmd for cmd in stuck.cmds):
        raise SystemExit(f"sweep self-test: the stall diagnostic did not run ({stuck.cmds!r})")
    stall_polls = sum(1 for cmd in stuck.cmds if "progress.log" in cmd and "panel.rc" in cmd)
    if stall_polls * 60 < PANEL_STALL_MIN_S:
        raise SystemExit(f"sweep self-test: the panel was called stalled after {stall_polls} polls")
    ticks = iter(range(0, 10 ** 6, 600))
    moving = PanelHost([(0, f"none\ndone {i}/90 g999-s75 seat 0 seed 1 100.0s\n", "")
                        for i in range(1, 9)] + [(0, "0\ndone 90/90 self seat 0 seed 3 1.0s\n", "")])
    status = run_ladder_detached(
        moving, "arm", "python3 -u tools/panel.py", time.time() + 10 ** 7, stage=PANEL_STAGE,
        label="panel", poll_s=0, progress_s=10 ** 9, sleep=lambda _s: None,
        clock=lambda: next(ticks), panel_out_dir="/root/oice/eval/panel-reports/v4/arm")
    if status != "ok" or moving.signalled:
        raise SystemExit(f"sweep self-test: a moving panel said {status!r} ({moving.signalled!r})")
    repo_dir = tempfile.TemporaryDirectory()
    old_root = box_collect.ROOT
    try:
        repo = Path(repo_dir.name)

        def git(*args: str) -> None:
            proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
            if proc.returncode != 0:
                raise SystemExit(f"sweep self-test: git {' '.join(args)} failed: {proc.stderr}")

        git("init", "-b", "main")
        git("config", "user.email", "sweep-self-test@example.com")
        git("config", "user.name", "sweep-self-test")
        git("config", "commit.gpgsign", "false")
        git("commit", "--allow-empty", "-m", "init")
        git("checkout", "-b", "run/arm")
        git("commit", "--allow-empty", "-m", "run branch")
        git("checkout", "main")
        box_collect.ROOT = repo
        ok_host = CaptureHost(False, repo)
        status, capture, ladder, panel, match, tournament = collect_remote(
            ok_host, "arm", Path("/tmp/oice-proposal.json"), Path("/tmp/oice-console"),
            {"train.total_timesteps": "1"}, time.time(), agree=True)
        if status != "collected" or capture != "ok" or ladder != "adopted 20" or panel != "not requested" or match != "not requested":
            raise SystemExit(
                f"sweep self-test: a capture that wrote a file said {status!r} {capture!r} {ladder!r} {panel!r} {match!r}")
        follow_at = next(i for i, cmd in enumerate(ok_host.cmds) if "agree-followup" in cmd)
        agree_cmds = [cmd for cmd in ok_host.cmds if "FICE_AGREE" in cmd]
        if len(agree_cmds) != 2:
            raise SystemExit(f"sweep self-test: expected two captures, saw {agree_cmds!r}")
        if follow_at < ok_host.cmds.index(agree_cmds[-1]):
            raise SystemExit("sweep self-test: the capture commit preceded the eval")
        build_at = next((i for i, cmd in enumerate(ok_host.cmds) if cmd == FLOAT_BUILD), None)
        if build_at is None or build_at > ok_host.cmds.index(agree_cmds[0]):
            raise SystemExit("sweep self-test: the float build was not before the capture")
        if "./puffer_float" not in agree_cmds[0] or "gpu_actions_bf16.jsonl" in agree_cmds[0]:
            raise SystemExit(f"sweep self-test: the float capture was {agree_cmds[0]!r}")
        if "puffer_float" in agree_cmds[1] or "gpu_actions_bf16.jsonl" not in agree_cmds[1]:
            raise SystemExit(f"sweep self-test: the bf16 capture was {agree_cmds[1]!r}")
        if "--float" not in ok_host.cmds[build_at]:
            raise SystemExit(f"sweep self-test: the float build was {ok_host.cmds[build_at]!r}")
        show = subprocess.run(
            ["git", "show", "run/arm:eval/runs/arm/gpu_actions.jsonl"],
            cwd=repo, capture_output=True)
        if show.returncode != 0 or show.stdout != ok_host.payload:
            raise SystemExit(
                "sweep self-test: capture was not committed where the eval wrote it "
                f"({show.returncode} {show.stderr!r})")
        show_bf16 = subprocess.run(
            ["git", "show", "run/arm:eval/runs/arm/gpu_actions_bf16.jsonl"],
            cwd=repo, capture_output=True)
        if show_bf16.returncode != 0 or show_bf16.stdout != ok_host.payload:
            raise SystemExit(
                "sweep self-test: the bf16 capture was not committed "
                f"({show_bf16.returncode} {show_bf16.stderr!r})")
        sums = subprocess.run(
            ["git", "show", "run/arm:eval/runs/arm/SHA256SUMS"],
            cwd=repo, capture_output=True, text=True)
        digest = hashlib.sha256(ok_host.payload).hexdigest()
        for name in ("gpu_actions.jsonl", "gpu_actions_bf16.jsonl"):
            if f"{digest}  eval/runs/arm/{name}" not in sums.stdout:
                raise SystemExit(f"sweep self-test: capture hash missing for {name} ({sums.stdout!r})")
        git("checkout", "run/arm")
        ckpt_rel = "eval/runs/arm/checkpoints/final.bin"
        ckpt = repo / ckpt_rel
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        ckpt_bytes = b"checkpoint-bytes-v1"
        ckpt.write_bytes(ckpt_bytes)
        ckpt_digest = hashlib.sha256(ckpt_bytes).hexdigest()
        sums_file = repo / "eval/runs/arm/SHA256SUMS"
        sums_file.write_text(
            sums_file.read_text(encoding="utf-8") + f"{ckpt_digest}  {ckpt_rel}\n",
            encoding="utf-8")
        git("add", ckpt_rel, "eval/runs/arm/SHA256SUMS")
        git("commit", "-m", "checkpoint")
        before = subprocess.run(
            ["git", "rev-parse", "HEAD:eval/runs/arm/checkpoints/final.bin"],
            cwd=repo, capture_output=True, text=True)
        git("checkout", "main")
        ladder_src = repo / "ladder-src"
        ladder_src.mkdir()
        for name in ("bot0-seat0.json", "bot0-seat1.json"):
            (ladder_src / name).write_text("{}\n", encoding="utf-8")
        box_collect.ladder_followup("arm", ladder_src, False, "origin")
        after = subprocess.run(
            ["git", "cat-file", "blob", "run/arm:eval/runs/arm/checkpoints/final.bin"],
            cwd=repo, capture_output=True)
        if after.returncode != 0 or after.stdout != ckpt_bytes:
            raise SystemExit("sweep self-test: the ladder commit changed the checkpoint")
        if before.stdout.strip() == "":
            raise SystemExit("sweep self-test: the checkpoint was not on the branch before the ladder")
        names = subprocess.run(
            ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", "run/arm"],
            cwd=repo, capture_output=True, text=True)
        committed = {line for line in names.stdout.splitlines() if line}
        expected = {
            "eval/runs/arm/SHA256SUMS",
            "eval/runs/arm/ladder/bot0-seat0.json",
            "eval/runs/arm/ladder/bot0-seat1.json",
        }
        if committed != expected:
            raise SystemExit(f"sweep self-test: the ladder commit was {committed}")
        summed = subprocess.run(
            ["git", "show", "run/arm:eval/runs/arm/SHA256SUMS"],
            cwd=repo, capture_output=True, text=True)
        cell_digest = hashlib.sha256(b"{}\n").hexdigest()
        if f"{cell_digest}  eval/runs/arm/ladder/bot0-seat0.json" not in summed.stdout:
            raise SystemExit(f"sweep self-test: ladder hash missing ({summed.stdout!r})")
        if f"{ckpt_digest}  {ckpt_rel}" not in summed.stdout:
            raise SystemExit("sweep self-test: the ladder sums dropped the checkpoint")
        match_bytes = b'{"source": "match"}\n'
        match_src = repo / "match-src.json"
        match_src.write_bytes(match_bytes)
        cell_before = subprocess.run(
            ["git", "rev-parse", "run/arm:eval/runs/arm/ladder/bot0-seat0.json"],
            cwd=repo, capture_output=True, text=True)
        box_collect.match_followup("arm", match_src, False, "origin")
        after_match = subprocess.run(
            ["git", "cat-file", "blob", "run/arm:eval/runs/arm/checkpoints/final.bin"],
            cwd=repo, capture_output=True)
        if after_match.returncode != 0 or after_match.stdout != ckpt_bytes:
            raise SystemExit("sweep self-test: the match commit changed the checkpoint")
        cell_after = subprocess.run(
            ["git", "rev-parse", "run/arm:eval/runs/arm/ladder/bot0-seat0.json"],
            cwd=repo, capture_output=True, text=True)
        if cell_after.stdout != cell_before.stdout:
            raise SystemExit("sweep self-test: the match commit changed a ladder cell")
        match_names = subprocess.run(
            ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", "run/arm"],
            cwd=repo, capture_output=True, text=True)
        match_committed = {line for line in match_names.stdout.splitlines() if line}
        match_expected = {
            "eval/runs/arm/SHA256SUMS",
            "eval/runs/arm/match.json",
        }
        if match_committed != match_expected:
            raise SystemExit(f"sweep self-test: the match commit was {match_committed}")
        match_sums = subprocess.run(
            ["git", "show", "run/arm:eval/runs/arm/SHA256SUMS"],
            cwd=repo, capture_output=True, text=True)
        match_digest = hashlib.sha256(match_bytes).hexdigest()
        if f"{match_digest}  eval/runs/arm/match.json" not in match_sums.stdout:
            raise SystemExit(f"sweep self-test: match hash missing ({match_sums.stdout!r})")
        if f"{ckpt_digest}  {ckpt_rel}" not in match_sums.stdout:
            raise SystemExit("sweep self-test: the match sums dropped the checkpoint")
        if f"{cell_digest}  eval/runs/arm/ladder/bot0-seat0.json" not in match_sums.stdout:
            raise SystemExit("sweep self-test: the match sums dropped a ladder cell")
        shown = subprocess.run(
            ["git", "show", "run/arm:eval/runs/arm/match.json"],
            cwd=repo, capture_output=True)
        if shown.stdout != match_bytes:
            raise SystemExit("sweep self-test: match.json on the branch is not the report")
    finally:
        box_collect.ROOT = old_root
        repo_dir.cleanup()

    class Boom:
        remote_root = "/root/oice"
        gpu = "g"
        cpu = "c"
        vcpu = 1

        def __init__(self):
            self.cmds = []

        def run(self, cmd: str):
            self.cmds.append(cmd)
            if cmd.startswith("tail -c 20000 "):
                return 0, "selfplay requires vec.hist_policy_percent > 0\n", ""
            raise RuntimeError("arm blew up")

    boom = Boom()
    boom_id = "f7-39-raise"
    boom_arm = {
        "id": boom_id,
        "overrides": {"train.total_timesteps": "1"},
        "proposal": {
            "hypothesis": "An arm that raises.",
            "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": "f7-run"},
            "parent": "F7-002",
        },
    }
    with tempfile.TemporaryDirectory(prefix="oice-sweep-") as tmp:
        base = Path(tmp)
        try:
            run_arm(boom, boom_id, "abc", boom_arm, 1.0, root=base)
        except RuntimeError:
            pass
        else:
            raise SystemExit("sweep self-test: a raising arm was accepted")
        index = base / "sweeps" / f"{boom_id}.jsonl"
        rows = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not rows or rows[-1].get("run_id") != boom_id or "arm blew up" not in rows[-1].get("status", ""):
            raise SystemExit(f"sweep self-test: a raising arm left {rows}")
        tail = rows[-1].get("console_tail", "")
        if "selfplay requires vec.hist_policy_percent > 0" not in tail:
            raise SystemExit(f"sweep self-test: a failed arm left no console tail ({rows[-1]!r})")
        if not any(cmd.startswith("tail -c 20000 ") for cmd in boom.cmds):
            raise SystemExit(f"sweep self-test: console tail was not tailed ({boom.cmds})")

    def _stale_arm(run_id: str) -> dict:
        return {
            "id": run_id,
            "overrides": {"train.total_timesteps": "1"},
            "proposal": {
                "hypothesis": "A stale started file is not this instance.",
                "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": "f7-run"},
                "parent": "F7-002",
            },
        }

    class Box:
        remote_root = "/root/oice"
        gpu = "g"
        cpu = "c"
        vcpu = 1

        def __init__(self, instance_id: str):
            self.instance_id = instance_id
            self.launched = []
            self.signalled = []
            self.sentinel_ready = False

        def run(self, cmd: str):
            if cmd.startswith("mkdir ") or cmd.startswith("tail -c "):
                return 0, "", ""
            raise RuntimeError(cmd)

        def path_exists(self, path: str) -> bool:
            return path.endswith("/sentinel") and self.sentinel_ready

        def read_text(self, path: str) -> str:
            if path.endswith("/sentinel") and self.sentinel_ready:
                return "1\n"
            raise FileNotFoundError(path)

        def leader_alive(self, pid: int) -> bool:
            return int(pid) == 424242

        def signal_group(self, pid: int, sig: int) -> None:
            self.signalled.append((int(pid), int(sig)))

        def start_trainer(self, command: str, console: str, sentinel: str) -> int:
            self.launched.append(command)
            self.sentinel_ready = True
            return 9999

    fresh_id = "f7-42-stale"
    resume_id = "f7-42-resume"
    with tempfile.TemporaryDirectory(prefix="oice-sweep-") as tmp:
        base = Path(tmp)
        fresh_dir = base / "sweeps" / "out" / fresh_id
        fresh_dir.mkdir(parents=True, exist_ok=True)
        (fresh_dir / "started").write_text(str(time.time() - 86400), encoding="utf-8")
        (fresh_dir / "pid").write_text("424242", encoding="utf-8")
        fresh = Box("box-new")
        printed = io.StringIO()
        old_out = sys.stdout
        sys.stdout = printed
        try:
            run_arm(fresh, fresh_id, "abc", _stale_arm(fresh_id), 100.0, root=base)
        finally:
            sys.stdout = old_out
        text = printed.getvalue()
        if "resuming" in text:
            raise SystemExit("sweep self-test: a stale pid was resumed")
        if not fresh.launched or fresh.signalled:
            raise SystemExit(
                f"sweep self-test: stale state was not a fresh launch ({fresh.launched} {fresh.signalled})")
        rows = [json.loads(line) for line in (base / "sweeps" / f"{fresh_id}.jsonl").read_text().splitlines() if line.strip()]
        if rows[-1]["seconds"] > 30 or "trainer exit 1" not in rows[-1]["status"]:
            raise SystemExit(f"sweep self-test: a fresh launch left {rows[-1]}")
        started_now = float((fresh_dir / "started").read_text(encoding="utf-8"))
        if time.time() >= started_now + 100 or time.time() - started_now > 30:
            raise SystemExit("sweep self-test: a fresh launch kept a deadline in the past")
        if (fresh_dir / "instance").read_text(encoding="utf-8").strip() != "box-new":
            raise SystemExit("sweep self-test: the instance file is not this box")

        resume_dir = base / "sweeps" / "out" / resume_id
        resume_dir.mkdir(parents=True, exist_ok=True)
        (resume_dir / "started").write_text(str(time.time() - 86400), encoding="utf-8")
        (resume_dir / "pid").write_text("424242", encoding="utf-8")
        (resume_dir / "instance").write_text("box-same\n", encoding="utf-8")
        resume = Box("box-same")
        printed = io.StringIO()
        sys.stdout = printed
        try:
            run_arm(resume, resume_id, "abc", _stale_arm(resume_id), 100.0, root=base)
        finally:
            sys.stdout = old_out
        text = printed.getvalue()
        if "resuming 424242" not in text or resume.launched:
            raise SystemExit(f"sweep self-test: the same instance did not resume ({text!r} {resume.launched})")
        if resume.signalled != [(424242, signal.SIGKILL)]:
            raise SystemExit(f"sweep self-test: resume did not signal its own pid ({resume.signalled})")

    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    pinned = budget_steps({}, head)
    if pinned != str((ini_values(head) or {}).get("train", {}).get("total_timesteps", "")).replace("_", ""):
        raise SystemExit(f"sweep self-test: empty overrides did not read the ini ({pinned})")
    if budget_steps({"train.total_timesteps": "5"}, head) != "5":
        raise SystemExit("sweep self-test: an override lost to the ini")
    empty_id = "f7-43-budget"
    empty_arm = {
        "id": empty_id,
        "overrides": {},
        "proposal": {
            "hypothesis": "An empty override takes the ini budget.",
            "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": "f7-run"},
            "parent": "F7-002",
        },
    }

    class Die:
        remote_root = "/root/oice"
        gpu = "g"
        cpu = "c"
        vcpu = 1

        def run(self, _cmd: str):
            raise RuntimeError("stop before train")

    with tempfile.TemporaryDirectory(prefix="oice-sweep-") as tmp:
        base = Path(tmp)
        try:
            run_arm(Die(), empty_id, head, empty_arm, 1.0, root=base)
        except RuntimeError:
            pass
        else:
            raise SystemExit("sweep self-test: an empty-override arm trained")
        rows = [json.loads(line) for line in (base / "sweeps" / f"{empty_id}.jsonl").read_text().splitlines() if line.strip()]
        if not rows or rows[-1].get("total_timesteps") != pinned or rows[-1].get("overrides") != {}:
            raise SystemExit(f"sweep self-test: the index row did not take the ini ({rows[-1]!r})")
        if rows[-1].get("ladder") != "not attempted":
            raise SystemExit(f"sweep self-test: an uncollected arm recorded a ladder ({rows[-1]!r})")
        if rows[-1].get("match") != "not attempted":
            raise SystemExit(f"sweep self-test: an uncollected arm recorded a match ({rows[-1]!r})")
        if rows[-1].get("panel") != "not attempted":
            raise SystemExit(f"sweep self-test: an uncollected arm recorded a panel ({rows[-1]!r})")
    budget_host = CaptureHost(False)
    _status, _capture, budget_ladder, budget_panel, budget_match, budget_tournament = collect_remote(
        budget_host, "arm", Path("/tmp/oice-proposal.json"), Path("/tmp/oice-console"),
        {}, time.time(), agree=False, base_commit=head)
    if budget_ladder != "adopted 20" or budget_panel != "not requested" or budget_match != "not requested":
        raise SystemExit(
            f"sweep self-test: the ladder after collect was {budget_ladder!r} {budget_panel!r} {budget_match!r}")
    clause3 = json.loads((ROOT / "sweeps" / "f7-clause3.json").read_text(encoding="utf-8"))
    wanted = [arm for arm in clause3["arms"] if arm.get("id") == "f7-c3-d8-s73"]
    if len(wanted) != 1 or wanted[0].get("match") is not True:
        raise SystemExit("sweep self-test: f7-c3-d8-s73 does not set match")
    collect_cmd = next(
        cmd for cmd in budget_host.cmds if "box_collect.py" in cmd and "agree-followup" not in cmd)
    if f"--total-timesteps {pinned}" not in collect_cmd:
        raise SystemExit(
            f"sweep self-test: the manifest budget was not the ini ({collect_cmd})")
    frozen_self_test()
    pad_obs.self_test()
    poll_self_test()
    print("SWEEP SELF-TEST ok: a mismatched commit is refused; the ini is the host's; a stale box is not resumed")


def _frozen_proposal() -> dict:
    return {
        "hypothesis": "A frozen opponent arm.",
        "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": "f7-run"},
        "parent": "F7-002",
    }


def frozen_self_test() -> None:
    """frozen_run resolves on a fake origin. A missing step and a sha
    mismatch are refused. A box path in the arm is refused."""
    path_arm = {
        "id": "s6-frozen-path",
        "overrides": {"selfplay.frozen_path": "/tmp/not-a-reference.bin"},
        "proposal": _frozen_proposal(),
    }
    try:
        refuse_before_build([path_arm], False)
    except SystemExit as exc:
        if "reproducible" not in str(exc) or "frozen_path" not in str(exc):
            raise SystemExit(f"sweep self-test: a direct frozen_path said {exc}")
    else:
        raise SystemExit("sweep self-test: a direct frozen_path was accepted")
    bad_form = {
        "id": "s6-frozen-form",
        "overrides": {"selfplay.frozen_run": "opp"},
        "proposal": _frozen_proposal(),
    }
    try:
        refuse_before_build([bad_form], False)
    except SystemExit as exc:
        if "<run_id>@<step>" not in str(exc):
            raise SystemExit(f"sweep self-test: a bad frozen_run said {exc}")
    else:
        raise SystemExit("sweep self-test: frozen_run without a step was accepted")
    mixed = {
        "id": "s6-frozen-both",
        "overrides": {
            "selfplay.frozen_run": "opp@7",
            "selfplay.frozen_runs": "opp@7,opp2@7",
        },
        "proposal": _frozen_proposal(),
    }
    try:
        refuse_before_build([mixed], False)
    except SystemExit as exc:
        if "both set" not in str(exc):
            raise SystemExit(f"sweep self-test: frozen_run with frozen_runs said {exc}")
    else:
        raise SystemExit("sweep self-test: frozen_run and frozen_runs together were accepted")
    overlap = {
        "id": "s6-frozen-overlap",
        "panel": "v2",
        "overrides": {
            "selfplay.frozen_runs": "s3-obsv3-d8-s75@1,s6-exp-s75-s93@99614720",
            "train.total_timesteps": "6304",
            "base.seed": "6304",
        },
        "proposal": _frozen_proposal(),
    }
    try:
        refuse_before_build([overlap], False)
    except SystemExit as exc:
        text = str(exc)
        if "test set" not in text or "s6-exp-s75-s93@99614720" not in text:
            raise SystemExit(f"sweep self-test: training on a panel member said {exc}")
    else:
        raise SystemExit("sweep self-test: training on a panel member was accepted")
    bot_and_member = {
        "id": "s6-frozen-bot-and-member",
        "panel": "v2",
        "overrides": {
            "selfplay.frozen_runs": "s6-exp-s75-s93@99614720,bot:8",
            "train.total_timesteps": "6304",
            "base.seed": "6304",
        },
        "proposal": _frozen_proposal(),
    }
    try:
        refuse_before_build([bot_and_member], False)
    except SystemExit as exc:
        text = str(exc)
        if "test set" not in text or "s6-exp-s75-s93@99614720" not in text:
            raise SystemExit(f"sweep self-test: a bot beside a panel member said {exc}")
    else:
        raise SystemExit("sweep self-test: a policy panel member beside a bot was accepted")
    for bad, needle in (
            (f"bot:{eval_tool.num_bots()}", f"bot id {eval_tool.num_bots()}"),   # the first id past the enum
            ("bot:", "bot:"),
            ("bot:x", "bot:x"),
            (f"opp@7,bot:{eval_tool.num_bots()}", f"bot id {eval_tool.num_bots()}"),
    ):
        try:
            parse_frozen_runs(bad)
        except SystemExit as exc:
            if needle not in str(exc):
                raise SystemExit(f"sweep self-test: frozen_runs {bad!r} said {exc}")
        else:
            raise SystemExit(f"sweep self-test: frozen_runs {bad!r} was accepted")
    # 18.3c. An all-bot list parses (the trainer copies the epoch-0 checkpoint into its slot networks), and up to 16 population
    # members may be bots.
    if parse_frozen_runs("bot:154,bot:155") != ["bot:154", "bot:155"]:
        raise SystemExit("sweep self-test: an all-bot frozen_runs list was refused")
    league = {"selfplay.population_share": "0.25", "vec.total_agents": "512", "vec.num_buffers": "1",
              "vec.hist_policy_percent": "0.75",
              "selfplay.population_runs": ",".join(f"bot:{154 + i % 6}" for i in range(6))}
    if population_override_problem(league) is not None:
        raise SystemExit(f"sweep self-test: six bot members were refused: {population_override_problem(league)}")
    if "takes 1 to 16" not in (population_override_problem(dict(league, **{
            "selfplay.population_runs": ",".join(["bot:154"] * 17)})) or ""):
        raise SystemExit("sweep self-test: 17 population members were accepted")
    own = {"selfplay.pool_mode": "grow", "selfplay.pool_slots": "4", "vec.total_agents": "512", "vec.num_buffers": "1",
           "vec.hist_policy_percent": "0.75"}
    if frozen_override_problem(own) is not None:
        raise SystemExit(f"sweep self-test: an own-snapshot pool was refused: {frozen_override_problem(own)}")
    if "needs selfplay.pool_mode grow" not in (frozen_override_problem(dict(own, **{"selfplay.pool_mode": "frozen"})) or ""):
        raise SystemExit("sweep self-test: pool_slots without grow was accepted")
    held = {
        "id": "s10-botleague-dry",
        "panel": "v3",
        "overrides": {
            "selfplay.frozen_runs": "s3-obsv3-d8-s75@99614720,bot:8",
            "train.total_timesteps": "6304",
            "base.seed": "6410",
            "vec.hist_policy_percent": "1.0",
        },
        "proposal": _frozen_proposal(),
    }
    try:
        refuse_before_build([held], False)
    except SystemExit as exc:
        raise SystemExit(f"sweep self-test: a dry-run with bot:8 was refused ({exc})")
    if trained_on_panel_bots(held["overrides"], "v3") != ["bot8"]:
        raise SystemExit(
            "sweep self-test: bot:8 was not recorded as panel member bot8 "
            f"({trained_on_panel_bots(held['overrides'], 'v3')})")
    both = trained_on_panel_bots(
        {"selfplay.frozen_runs": "opp@1,bot:9,bot:8"}, "v2")
    if both != ["bot9", "bot8"]:
        raise SystemExit(f"sweep self-test: panel bots were {both}")
    quiet = trained_on_panel_bots({"selfplay.frozen_runs": "opp@1,bot:3"}, "v2")
    if quiet:
        raise SystemExit(f"sweep self-test: bot:3 was treated as a panel member ({quiet})")
    seats = hist_bot_seats(3, 12, [-1, -1, 8])
    bot_rows = [row for row in seats if row[0] == 2]
    if not bot_rows or any(bot_seat != 1 - learner for _slot, learner, bot_seat in bot_rows):
        raise SystemExit(f"sweep self-test: bot-slot seats were {bot_rows}")
    if {learner for _slot, learner, _bot in bot_rows} != {0, 1}:
        raise SystemExit(f"sweep self-test: a bot slot missed a learner seat ({bot_rows})")
    if any(bot_seat != -1 for slot, _learner, bot_seat in seats if slot != 2):
        raise SystemExit(f"sweep self-test: a policy slot grew a bot seat ({seats})")

    repo_dir = tempfile.TemporaryDirectory()
    bare_dir = tempfile.TemporaryDirectory()
    stage_dir = tempfile.TemporaryDirectory()
    repo = Path(repo_dir.name)
    bare = Path(bare_dir.name)

    def git(*args: str) -> None:
        proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True)
        if proc.returncode != 0:
            raise SystemExit(f"sweep self-test: git {' '.join(args)} failed: {proc.stderr}")

    def run(cmd: str):
        proc = subprocess.run(cmd, shell=True, cwd=repo, capture_output=True, text=True)
        return proc.returncode, proc.stdout, proc.stderr

    def commit_run(run_id: str, step: int, payload: bytes, *, bin_sha: str | None = None,
                   side_sha: str | None = None, list_side: bool = True,
                   side: str | None = None) -> tuple[str, str]:
        git("checkout", "-B", f"run/{run_id}")
        folder = repo / "eval/runs" / run_id / "checkpoints"
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{step:016d}"
        bin_path = folder / f"{name}.bin"
        side_path = folder / f"{name}.json"
        bin_path.write_bytes(payload)
        if side is None:
            side = '{"obs_spec": 3, "obs_size": 264, "hidden_size": 256, "num_layers": 4}\n'
        side_path.write_text(side, encoding="utf-8")
        got_bin = hashlib.sha256(payload).hexdigest()
        got_side = hashlib.sha256(side_path.read_bytes()).hexdigest()
        bin_rel = f"eval/runs/{run_id}/checkpoints/{name}.bin"
        side_rel = f"eval/runs/{run_id}/checkpoints/{name}.json"
        lines = [f"{bin_sha or got_bin}  {bin_rel}\n"]
        if list_side:
            lines.append(f"{side_sha or got_side}  {side_rel}\n")
        (repo / "eval/runs" / run_id / "SHA256SUMS").write_text("".join(lines), encoding="utf-8")
        git("add", "-A")
        git("commit", "-m", run_id)
        return got_bin, got_side

    git("init", "-b", "main")
    git("config", "user.email", "sweep-self-test@example.com")
    git("config", "user.name", "sweep-self-test")
    git("config", "commit.gpgsign", "false")
    git("commit", "--allow-empty", "-m", "init")
    bin_sha, side_sha = commit_run("opp", 7, b"weights")
    bin2, side2 = commit_run("opp2", 7, b"weights-2")
    commit_run("bad", 7, b"weights", bin_sha="0" * 64)
    commit_run("nosidehash", 7, b"weights-b", list_side=False)
    narrow_n = pad_obs.weight_count(264, 8, 1, pad_obs.act_n(), False)
    narrow_sha, _narrow_side = commit_run(
        "narrow", 7, b"\x00" * (narrow_n * 4),
        side='{"hidden_size": 8, "num_layers": 1, "obs_size": 264, "obs_spec": 3}\n')
    commit_run(
        "high", 7, b"nope",
        side='{"hidden_size": 8, "num_layers": 1, "obs_size": 728, "obs_spec": 5}\n')
    git("init", "--bare", str(bare))
    git("remote", "add", "origin", str(bare))
    git("push", "-q", "origin", "run/opp", "run/opp2", "run/bad", "run/nosidehash",
        "run/narrow", "run/high")
    git("checkout", "main")
    for name in ("opp", "opp2", "bad", "nosidehash", "narrow", "high"):
        git("branch", "-D", f"run/{name}")
        git("update-ref", "-d", f"refs/remotes/origin/run/{name}")

    got = resolve_frozen_run("opp@7", run, stage_root=stage_dir.name)
    if (got["run"] != "opp" or got["step"] != 7 or got["sha256"] != bin_sha
            or got["sidecar_sha256"] != side_sha
            or not got["path"].endswith("/eval/runs/opp/checkpoints/0000000000000007.bin")
            or not Path(got["path"]).is_file()):
        raise SystemExit(f"sweep self-test: frozen_run resolved to {got}")
    staged_side = Path(got["path"]).with_suffix(".json")
    if not staged_side.is_file():
        raise SystemExit("sweep self-test: the sidecar was not staged beside the checkpoint")
    try:
        resolve_frozen_run("opp@8", run, stage_root=stage_dir.name)
    except SystemExit as exc:
        if "not on origin" not in str(exc) or "0000000000000008.bin" not in str(exc):
            raise SystemExit(f"sweep self-test: a missing step said {exc}")
    else:
        raise SystemExit("sweep self-test: a missing step was accepted")
    try:
        resolve_frozen_run("bad@7", run, stage_root=stage_dir.name)
    except SystemExit as exc:
        if "sha256 mismatch" not in str(exc):
            raise SystemExit(f"sweep self-test: a sha mismatch said {exc}")
    else:
        raise SystemExit("sweep self-test: a sha mismatch was accepted")
    unlisted = resolve_frozen_run("nosidehash@7", run, stage_root=stage_dir.name)
    if unlisted["sha256"] != hashlib.sha256(b"weights-b").hexdigest():
        raise SystemExit(f"sweep self-test: a sidecar absent from SHA256SUMS resolved to {unlisted}")

    command = train_command(
        "arm", {"selfplay.frozen_run": "opp@7", "train.total_timesteps": "1"},
        frozen_path=got["path"])
    if ("selfplay.frozen_run" in command or "--train.total_timesteps=1" not in command
            or f"--selfplay.frozen_path={got['path']}" not in command):
        raise SystemExit(f"sweep self-test: the trainer command was {command!r}")
    plain = train_command("arm", {"train.total_timesteps": "1"})
    if plain != "./puffer train --base.run_id=arm --train.total_timesteps=1":
        raise SystemExit(f"sweep self-test: an arm without frozen_run changed command ({plain!r})")
    league = resolve_frozen_runs("opp@7,opp2@7", run, stage_root=stage_dir.name)
    if [item["run"] for item in league] != ["opp", "opp2"]:
        raise SystemExit(f"sweep self-test: frozen_runs order was {league}")
    if league[0]["sha256"] != bin_sha or league[1]["sha256"] != bin2 or league[1]["sidecar_sha256"] != side2:
        raise SystemExit(f"sweep self-test: frozen_runs hashes were {league}")
    if league[0]["path"] == league[1]["path"] or not Path(league[1]["path"]).is_file():
        raise SystemExit(f"sweep self-test: frozen_runs paths were {league}")
    joined = ",".join(item["path"] for item in league)
    league_cmd = train_command(
        "arm", {"selfplay.frozen_runs": "opp@7,opp2@7", "train.total_timesteps": "1"},
        frozen_path=joined, num_policies=3)
    if ("selfplay.frozen_runs" in league_cmd or "--vec.num_policies=3" not in league_cmd
            or f"--selfplay.frozen_path={joined}" not in league_cmd
            or league_cmd.find(league[0]["path"]) > league_cmd.find(league[1]["path"])):
        raise SystemExit(f"sweep self-test: the league command was {league_cmd!r}")
    mixed = resolve_frozen_runs("opp@7,bot:8,opp2@7", run, stage_root=stage_dir.name)
    if ([item.get("kind", "policy") for item in mixed] != ["policy", "bot", "policy"]
            or mixed[1] != {"kind": "bot", "id": 8}
            or mixed[0]["run"] != "opp" or mixed[2]["run"] != "opp2"
            or mixed[0]["sha256"] != bin_sha or mixed[2]["sha256"] != bin2):
        raise SystemExit(f"sweep self-test: a mixed frozen_runs resolved to {mixed}")
    mixed_joined = ",".join(frozen_path_token(item) for item in mixed)
    mixed_cmd = train_command(
        "arm", {"selfplay.frozen_runs": "opp@7,bot:8,opp2@7", "train.total_timesteps": "1"},
        frozen_path=mixed_joined, num_policies=4)
    if ("--vec.num_policies=4" not in mixed_cmd or "bot:8" not in mixed_cmd
            or mixed_cmd.find(mixed[0]["path"]) > mixed_cmd.find("bot:8")
            or mixed_cmd.find("bot:8") > mixed_cmd.find(mixed[2]["path"])):
        raise SystemExit(f"sweep self-test: the mixed command was {mixed_cmd!r}")

    # The stage lives where run executes (the box), so the pad must go
    # through run. The s28a canary failed when it read the VM's disk.
    via_run: list[str] = []

    def recording_run(cmd: str):
        via_run.append(cmd)
        return run(cmd)

    grown = resolve_frozen_runs(
        "narrow@7,bot:8", recording_run, stage_root=stage_dir.name + "/grow",
        pool_mode="grow", obs_spec=5, pad_script=str(ROOT / "tools/pad_obs.py"))
    if ([item.get("kind", "policy") for item in grown] != ["policy", "bot"]
            or grown[1] != {"kind": "bot", "id": 8}):
        raise SystemExit(f"sweep self-test: a padded grow list was {grown}")
    grown_side = json.loads(Path(grown[0]["path"]).with_suffix(".json").read_text(encoding="utf-8"))
    if (grown_side.get("obs_spec") != 5 or grown_side.get("obs_size") != 728
            or grown[0].get("padded_from") != grown_side.get("padded_from")
            or grown[0]["padded_from"].get("obs_spec") != 3
            or grown[0]["padded_from"].get("obs_size") != 264
            or grown[0]["padded_from"].get("sha256") != narrow_sha
            or "/padded/" not in grown[0]["path"]
            or not grown[0]["path"].endswith("/padded/0000000000000007.bin")):
        raise SystemExit(f"sweep self-test: the padded member was {grown[0]} sidecar {grown_side}")
    if not any(" --pad " in cmd for cmd in via_run):
        raise SystemExit(f"sweep self-test: the pad did not run on the host ({via_run})")
    source_bin = Path(grown[0]["path"]).parent.parent / "0000000000000007.bin"
    if hashlib.sha256(source_bin.read_bytes()).hexdigest() != narrow_sha:
        raise SystemExit("sweep self-test: padding replaced the staged source")
    kept = resolve_frozen_runs(
        "narrow@7", run, stage_root=stage_dir.name + "/frozen",
        pool_mode="frozen", obs_spec=5)
    kept_side = json.loads(Path(kept[0]["path"]).with_suffix(".json").read_text(encoding="utf-8"))
    if ("padded_from" in kept[0] or "/padded/" in kept[0]["path"]
            or kept_side.get("obs_spec") != 3 or kept[0]["sha256"] != narrow_sha):
        raise SystemExit(f"sweep self-test: frozen mode padded the member ({kept[0]})")
    # Task 16.2. The 46-wide head: a 42-wide member is padded masked on the host, after any
    # observation pad; a warm start is padded warm; a 46-wide file is left alone.
    act_cmds: list[str] = []

    def act_run(cmd: str):
        act_cmds.append(cmd)
        return run(cmd)

    both = resolve_frozen_runs(
        "narrow@7,bot:8", act_run, stage_root=stage_dir.name + "/act",
        pool_mode="grow", obs_spec=5, pad_script=str(ROOT / "tools/pad_obs.py"), act_head=True,
        act_pad_script=str(ROOT / "tools/pad_actions.py"))
    both_side = json.loads(Path(both[0]["path"]).with_suffix(".json").read_text(encoding="utf-8"))
    if (both[1] != {"kind": "bot", "id": 8} or "/padded/act46/" not in both[0]["path"]
            or both_side.get("act_sizes") != [46] or both_side.get("hold_actions") is not False
            or both_side.get("obs_spec") != 5 or both[0]["act_padded_from"].get("mode") != "masked"):
        raise SystemExit(f"sweep self-test: the act-padded member was {both[0]} sidecar {both_side}")
    if not any("tools/pad_actions.py" in cmd and "--mode masked" in cmd for cmd in act_cmds):
        raise SystemExit(f"sweep self-test: the action pad did not run on the host ({act_cmds})")
    plain = resolve_frozen_runs(
        "narrow@7", run, stage_root=stage_dir.name + "/act-frozen", pool_mode="frozen", obs_spec=3,
        act_head=True, act_pad_script=str(ROOT / "tools/pad_actions.py"))
    plain_side = json.loads(Path(plain[0]["path"]).with_suffix(".json").read_text(encoding="utf-8"))
    if "/padded/" in plain[0]["path"] or "/act46/" not in plain[0]["path"] or plain_side.get("obs_spec") != 3:
        raise SystemExit(f"sweep self-test: a frozen member's act pad was {plain[0]}")
    warm = pad_staged_actions(
        resolve_frozen_run("narrow@7", run, stage_root=stage_dir.name + "/act-warm"), run, "warm", "warm test",
        str(ROOT / "tools/pad_actions.py"))
    warm_side = json.loads(Path(warm["path"]).with_suffix(".json").read_text(encoding="utf-8"))
    if warm_side.get("hold_actions") is not True or pad_staged_actions(warm, run, "masked", "again", str(ROOT / "tools/pad_actions.py")) != warm:
        raise SystemExit(f"sweep self-test: the warm pad was {warm_side}")
    # Task 16.2. A v3, 42-wide init becomes v7 (572), then 46 wide: obs pad first, action pad second.
    v7_learner = {"obs_spec": 7, "obs_size": 572, "hidden_size": 8, "num_layers": 1, "encoder": "linear"}
    chain_cmds: list[str] = []

    def chain_run(cmd: str):
        chain_cmds.append(cmd)
        return run(cmd)

    for mode in ("warm", "masked"):
        init46 = resolve_init_run(
            "narrow@7", chain_run, v7_learner, stage_root=stage_dir.name + "/init-v7-" + mode,
            act_mode=mode, pad_script=str(ROOT / "tools/pad_obs.py"),
            act_pad_script=str(ROOT / "tools/pad_actions.py"))
        init_side = json.loads(Path(init46["path"]).with_suffix(".json").read_text(encoding="utf-8"))
        if ("/padded/act46/" not in init46["path"] or init_side.get("obs_spec") != 7
                or init_side.get("obs_size") != 572 or init_side.get("act_sizes") != [46]
                or init_side.get("hold_actions") is not (mode == "warm")
                or init46["act_padded_from"].get("mode") != mode):
            raise SystemExit(f"sweep self-test: the v7 {mode} init was {init46} sidecar {init_side}")
    pad_at = [i for i, cmd in enumerate(chain_cmds) if " --pad " in cmd and "pad_obs.py" in cmd]
    act_at = [i for i, cmd in enumerate(chain_cmds) if "pad_actions.py" in cmd and " pad " in cmd]
    if not pad_at or not act_at or min(pad_at) > min(act_at):
        raise SystemExit(f"sweep self-test: the init chain was not obs pad then action pad ({chain_cmds})")
    if init_arch_problem("narrow@7", {"obs_spec": 3, "obs_size": 264, "hidden_size": 8, "num_layers": 1}, v7_learner):
        raise SystemExit("sweep self-test: a v3 init was refused for a v7 learner")
    if not init_arch_problem("x", {"obs_spec": 3, "obs_size": 300, "hidden_size": 8, "num_layers": 1}, v7_learner):
        raise SystemExit("sweep self-test: a v3 init at the wrong width was accepted")
    for bad in (5, 6):
        if not init_arch_problem("x", {"obs_spec": bad, "obs_size": pad_obs.obs_width(bad), "hidden_size": 8,
                                      "num_layers": 1}, v7_learner):
            raise SystemExit(f"sweep self-test: a v{bad} init was accepted for a v7 learner (not a prefix)")
    if obs_pads_to(6, 7) or obs_pads_to(5, 7) or not obs_pads_to(4, 7) or not obs_pads_to(3, 6) or obs_pads_to(7, 6):
        raise SystemExit("sweep self-test: obs_pads_to")
    if not member_obs_problem("m", {"obs_spec": 5, "obs_size": 728}, 7) or member_obs_problem("m", {"obs_spec": 4, "obs_size": 516}, 7):
        raise SystemExit("sweep self-test: member_obs_problem for a v7 learner")
    # Task 16.10a. A v8 learner is v3 plus the block at 264: v2 and v3 members and inits pad to it, v4 to v7 are
    # refused (their 264 onward is key history, the legality mask or the projection).
    v8_learner = {"obs_spec": 8, "obs_size": 280, "hidden_size": 8, "num_layers": 1, "encoder": "linear"}
    if init_arch_problem("x", {"obs_spec": 3, "obs_size": 264, "hidden_size": 8, "num_layers": 1}, v8_learner):
        raise SystemExit("sweep self-test: a v3 init was refused for a v8 learner")
    for bad in (4, 5, 6, 7):
        width = pad_obs.obs_width(bad)
        if not init_arch_problem("x", {"obs_spec": bad, "obs_size": width, "hidden_size": 8, "num_layers": 1},
                                 v8_learner):
            raise SystemExit(f"sweep self-test: a v{bad} init was accepted for a v8 learner")
        if not member_obs_problem("m", {"obs_spec": bad, "obs_size": width}, 8):
            raise SystemExit(f"sweep self-test: a v{bad} pool member was accepted under a v8 learner")
    for good in (2, 3):
        if member_obs_problem("m", {"obs_spec": good, "obs_size": pad_obs.obs_width(good)}, 8):
            raise SystemExit(f"sweep self-test: a v{good} pool member was refused under a v8 learner")
    if member_obs_problem("m", {"obs_spec": 8, "obs_size": 280}, 8) or obs_pads_to(8, 7) or obs_pads_to(7, 8):
        raise SystemExit("sweep self-test: v8 member rules")
    # Task 18.2a. A v9 learner is v3 plus a block at 264 as well: v2 and v3 pad to it, v4 to v8 are refused.
    v9_learner = {"obs_spec": 9, "obs_size": 752, "hidden_size": 8, "num_layers": 1, "encoder": "linear"}
    if init_arch_problem("x", {"obs_spec": 3, "obs_size": 264, "hidden_size": 8, "num_layers": 1}, v9_learner):
        raise SystemExit("sweep self-test: a v3 init was refused for a v9 learner")
    for bad in (4, 5, 6, 7, 8):
        if not init_arch_problem("x", {"obs_spec": bad, "obs_size": pad_obs.obs_width(bad), "hidden_size": 8,
                                       "num_layers": 1}, v9_learner):
            raise SystemExit(f"sweep self-test: a v{bad} init was accepted for a v9 learner")
        if not member_obs_problem("m", {"obs_spec": bad, "obs_size": pad_obs.obs_width(bad)}, 9):
            raise SystemExit(f"sweep self-test: a v{bad} pool member was accepted under a v9 learner")
    if member_obs_problem("m", {"obs_spec": 9, "obs_size": 752}, 9) or obs_pads_to(9, 8) or obs_pads_to(8, 9):
        raise SystemExit("sweep self-test: v9 member rules")
    if obs_spec_override_problem({"env.obs_spec": "9"}) or not obs_spec_override_problem({"env.obs_spec": "10"}):
        raise SystemExit("sweep self-test: env.obs_spec 9 is the last accepted spec")
    if hold_actions_on({}) or hold_actions_on({"env.hold_actions": "0"}) or not hold_actions_on({"env.hold_actions": "1"}):
        raise SystemExit("sweep self-test: hold_actions_on")
    try:
        resolve_frozen_runs(
            "high@7", run, stage_root=stage_dir.name + "/high",
            pool_mode="grow", obs_spec=3, pad_script=str(ROOT / "tools/pad_obs.py"))
    except SystemExit as exc:
        if "above" not in str(exc) or "obs_spec 5" not in str(exc):
            raise SystemExit(f"sweep self-test: a higher-spec member said {exc}")
    else:
        raise SystemExit("sweep self-test: a higher-spec member was staged")
    pad_config: dict = {}
    box_collect.record_frozen_opponents(pad_config, json.dumps(grown))
    recorded_pad = pad_config.get("frozen_opponents")
    if (not isinstance(recorded_pad, list) or len(recorded_pad) != 2
            or recorded_pad[0].get("padded_from") != grown[0]["padded_from"]
            or recorded_pad[0].get("path") != grown[0]["path"]
            or recorded_pad[1] != {"kind": "bot", "id": 8}
            or "run" in recorded_pad[0]):
        raise SystemExit(f"sweep self-test: the padded manifest was {recorded_pad}")

    # Task 9.3w. init_run is staged by the same `run` as a pool member.
    # A command that names this checkout read the local disk.
    init_cmds: list[str] = []

    def recording_init(cmd: str):
        init_cmds.append(cmd)
        if str(ROOT) in cmd:
            raise SystemExit(f"sweep self-test: init_run read the local disk ({cmd})")
        return run(cmd)

    init_learner = learner_arch({})
    staged_init = resolve_init_run(
        "opp@7", recording_init, init_learner, stage_root=stage_dir.name + "/init")
    if (staged_init["run"] != "opp" or staged_init["sha256"] != bin_sha
            or not staged_init["path"].endswith("/0000000000000007.bin")):
        raise SystemExit(f"sweep self-test: init_run resolved to {staged_init}")
    if not any("git archive" in cmd for cmd in init_cmds):
        raise SystemExit(f"sweep self-test: init_run did not archive through run ({init_cmds})")
    if not any(cmd.startswith("git show ") for cmd in init_cmds):
        raise SystemExit(f"sweep self-test: init_run did not show through run ({init_cmds})")
    if not any(cmd.startswith("sha256sum ") for cmd in init_cmds):
        raise SystemExit(f"sweep self-test: init_run did not hash through run ({init_cmds})")
    if not any(cmd.startswith("cat ") for cmd in init_cmds):
        raise SystemExit(f"sweep self-test: init_run did not read the sidecar through run ({init_cmds})")
    init_cmd = train_command(
        "arm", {"train.init_run": "opp@7", "train.total_timesteps": "1"},
        init_path=staged_init["path"])
    if ("train.init_run" in init_cmd
            or f"--train.init_model_path={staged_init['path']}" not in init_cmd
            or "--train.total_timesteps=1" not in init_cmd):
        raise SystemExit(f"sweep self-test: the warm-start command was {init_cmd!r}")
    try:
        resolve_init_run(
            "high@7", recording_init, init_learner, stage_root=stage_dir.name + "/init-high")
    except SystemExit as exc:
        if "obs_spec 5" not in str(exc) or "train.init_run" not in str(exc):
            raise SystemExit(f"sweep self-test: a spec-5 init said {exc}")
    else:
        raise SystemExit("sweep self-test: a spec-5 init was staged")
    try:
        resolve_init_run("opp@8", recording_init, init_learner, stage_root=stage_dir.name + "/init-miss")
    except SystemExit as exc:
        if "not on origin" not in str(exc):
            raise SystemExit(f"sweep self-test: a missing init said {exc}")
    else:
        raise SystemExit("sweep self-test: a missing init was staged")
    init_config: dict = {}
    box_collect.record_init_from(init_config, json.dumps(staged_init, sort_keys=True))
    recorded_init = init_config.get("init_from")
    if (not isinstance(recorded_init, dict) or recorded_init.get("sha256") != bin_sha
            or recorded_init.get("path") != staged_init["path"]):
        raise SystemExit(f"sweep self-test: config.init_from was {recorded_init}")

    config: dict = {"selfplay": {"enabled": "1"}}
    box_collect.record_frozen_opponent(config, json.dumps(got, sort_keys=True))
    recorded = config.get("frozen_opponent")
    if not isinstance(recorded, dict) or recorded.get("path") != got["path"] or recorded.get("sha256") != bin_sha:
        raise SystemExit(f"sweep self-test: config.frozen_opponent was {recorded}")
    try:
        box_collect.record_frozen_opponent({}, "{}")
    except SystemExit as exc:
        if "sha256" not in str(exc):
            raise SystemExit(f"sweep self-test: an empty frozen record said {exc}")
    else:
        raise SystemExit("sweep self-test: an empty frozen record was accepted")
    listed = [{
        "path": item["path"], "sha256": item["sha256"], "sidecar_sha256": item["sidecar_sha256"],
    } for item in league]
    opponents: dict = {}
    box_collect.record_frozen_opponents(opponents, json.dumps(listed))
    got_list = opponents.get("frozen_opponents")
    if (not isinstance(got_list, list) or len(got_list) != 2
            or got_list[0].get("path") != league[0]["path"]
            or got_list[1].get("sha256") != bin2
            or got_list[1].get("sidecar_sha256") != side2):
        raise SystemExit(f"sweep self-test: config.frozen_opponents was {got_list}")
    named = [
        {"path": mixed[0]["path"], "sha256": mixed[0]["sha256"],
         "sidecar_sha256": mixed[0]["sidecar_sha256"]},
        {"kind": "bot", "id": 8},
        {"path": mixed[2]["path"], "sha256": mixed[2]["sha256"],
         "sidecar_sha256": mixed[2]["sidecar_sha256"]},
    ]
    named_config: dict = {}
    box_collect.record_frozen_opponents(named_config, json.dumps(named))
    box_collect.record_trained_on_panel_bots(named_config, "bot8")
    got_named = named_config.get("frozen_opponents")
    if (not isinstance(got_named, list) or got_named[1] != {"kind": "bot", "id": 8}
            or named_config.get("trained_on_panel_bots") != ["bot8"]):
        raise SystemExit(f"sweep self-test: the bot manifest was {named_config}")
    grow_ok = {
        "selfplay.pool_mode": "grow", "selfplay.pool_capacity": "64",
        "selfplay.frozen_runs": "s10-botleague-d8-s73@99614720,bot:8",
    }
    if frozen_override_problem(dict(grow_ok, **{"selfplay.pfsp_p": "2"})) is not None:
        raise SystemExit("sweep self-test: pfsp_p 2 on grow was refused")
    if "needs selfplay.pool_mode grow" not in (frozen_override_problem(
            {"selfplay.pfsp_p": "2", "selfplay.frozen_runs": grow_ok["selfplay.frozen_runs"]}) or ""):
        raise SystemExit("sweep self-test: pfsp_p without grow was not refused")
    if "negative" not in (frozen_override_problem(dict(grow_ok, **{"selfplay.pfsp_floor": "-1"})) or ""):
        raise SystemExit("sweep self-test: a negative pfsp_floor was not refused")
    if frozen_override_problem(grow_ok) is not None:
        raise SystemExit("sweep self-test: pool_mode grow was refused")
    bare = frozen_override_problem({"selfplay.pool_mode": "grow"})
    if bare is None or "frozen_runs" not in bare:
        raise SystemExit(f"sweep self-test: grow without anchors said {bare!r}")
    tight = dict(grow_ok, **{"selfplay.pool_capacity": "2"})
    tight_problem = frozen_override_problem(tight)
    if tight_problem is None or "anchors" not in tight_problem:
        raise SystemExit(f"sweep self-test: capacity at the anchor count said {tight_problem!r}")
    nine = dict(grow_ok, **{"selfplay.frozen_runs": ",".join(
        [f"s10-botleague-d8-s73@{99614720 + i}" for i in range(7)] + ["bot:8", "bot:9"])})
    nine_problem = frozen_override_problem(nine)
    if nine_problem is None or "at most 8" not in nine_problem:
        raise SystemExit(f"sweep self-test: nine frozen opponents said {nine_problem!r}")
    eight = dict(grow_ok, **{"vec.hist_policy_percent": "1.0", "selfplay.frozen_runs": ",".join(
        [f"s10-botleague-d8-s73@{99614720 + i}" for i in range(6)] + ["bot:8", "bot:9"])})
    if frozen_override_problem(eight) is not None:
        raise SystemExit("sweep self-test: eight frozen opponents were refused")
    seven = dict(grow_ok, **{"vec.hist_policy_percent": "1.0", "selfplay.frozen_runs": ",".join(
        [f"s10-botleague-d8-s73@{99614720 + i}" for i in range(5)] + ["bot:8", "bot:9"])})
    seven_problem = frozen_override_problem(seven)
    if seven_problem is None or "not a multiple of 14" not in seven_problem:
        raise SystemExit(f"sweep self-test: seven frozen opponents said {seven_problem!r}")
    bad_mode = frozen_override_problem({"selfplay.pool_mode": "quick"})
    if bad_mode is None or "quick" not in bad_mode:
        raise SystemExit(f"sweep self-test: pool_mode quick said {bad_mode!r}")
    s10 = {
        "env.delay": "8",
        "train.total_timesteps": "100000000",
        "base.seed": "73",
        "vec.hist_policy_percent": "1.0",
        "selfplay.frozen_runs": (
            "s3-obsv3-d8-s75@99614720,s3-obsv3-d8-s76@99614720,"
            "s6-exp-s75-s91@99614720,s6-exp-s75-s92@99614720,"
            "s7-league-d8-s73@99614720,s7-league-d8-s75@99614720,bot:8,bot:9"
        ),
    }
    if architecture_override_problem(s10) is not None or frozen_override_problem(s10) is not None:
        raise SystemExit("sweep self-test: the s10 recipe at 256 was refused")
    if obs_spec_override_problem({}) is not None:
        raise SystemExit("sweep self-test: a missing env.obs_spec was refused")
    # 14.3b. Off adds nothing; on needs a train-split table and a plain loss.
    if reset_override_problem({}) is not None or reset_override_problem({"env.reset_share": "0"}) is not None:
        raise SystemExit("sweep self-test: reset off was refused")
    if reset_override_problem({"env.reset_share": "0.3"}) is None:
        raise SystemExit("sweep self-test: reset_share without a table was accepted")
    if reset_override_problem({"env.reset_share": "1.5", "env.reset_archive": "x"}) is None:
        raise SystemExit("sweep self-test: reset_share 1.5 was accepted")
    if reset_override_problem({"env.reset_share": "1", "env.reset_archive": "x"}) is None:
        raise SystemExit("sweep self-test: reset_share 1 was accepted")
    if reset_override_problem({"env.reset_share": "1.0", "env.reset_archive": "x"}) is None:
        raise SystemExit("sweep self-test: reset_share 1.0 was accepted")
    if reset_override_problem({"env.reset_share": "0.3", "env.reset_burnin": "16",
                               "env.reset_archive": "x"}) is None:
        raise SystemExit("sweep self-test: reset_burnin 16 was accepted")
    for refused_key in ("selfplay.minimax_coef", "train.decision_loss", "train.distil_coef"):
        if reset_override_problem({"env.reset_share": "0.3", "env.reset_archive": "x",
                                   refused_key: "1"}) is None:
            raise SystemExit(f"sweep self-test: reset_share with {refused_key} was accepted")
    if obs_spec_override_problem({"env.obs_spec": "3"}) is not None:
        raise SystemExit("sweep self-test: env.obs_spec 3 was refused")
    if obs_spec_override_problem({"env.obs_spec": "4"}) is not None:
        raise SystemExit("sweep self-test: env.obs_spec 4 was refused")
    if obs_spec_override_problem({"env.obs_spec": "5"}) is not None:
        raise SystemExit("sweep self-test: env.obs_spec 5 was refused")
    if obs_spec_override_problem({"env.obs_spec": "2"}) is None:
        raise SystemExit("sweep self-test: env.obs_spec 2 was accepted")
    spec5 = train_command("s27", {"env.obs_spec": "5", "train.total_timesteps": "100000000"})
    if "--env.obs_spec=5" not in spec5:
        raise SystemExit(f"sweep self-test: env.obs_spec 5 did not reach the trainer: {spec5}")
    spec4 = train_command("s25", {"env.obs_spec": "4", "train.total_timesteps": "100000000"})
    if "--env.obs_spec=4" not in spec4:
        raise SystemExit(f"sweep self-test: env.obs_spec did not reach the trainer: {spec4}")
    if frozen_override_problem({"selfplay.frozen_argmax": "0"}) is not None:
        raise SystemExit("sweep self-test: frozen_argmax 0 was refused")
    if frozen_override_problem({"selfplay.frozen_argmax": "1"}) is not None:
        raise SystemExit("sweep self-test: frozen_argmax 1 was refused")
    if frozen_override_problem({"selfplay.frozen_argmax": "2"}) is None:
        raise SystemExit("sweep self-test: frozen_argmax 2 was accepted")
    search_ok = {
        "selfplay.frozen_search": "3,4,16,4,1",
        "selfplay.frozen_run": "s23-gen2-d8-s77@299892736",
        "vec.hist_policy_percent": "1.0",
        "vec.num_threads": "auto",
    }
    if frozen_override_problem(search_ok) is not None:
        raise SystemExit("sweep self-test: frozen_search 3,4,16,4,1 was refused")
    if frozen_override_problem(dict(search_ok, **{"selfplay.frozen_search": ""})) is not None:
        raise SystemExit("sweep self-test: an empty frozen_search was refused")
    if frozen_override_problem({"selfplay.frozen_search": "3,4,16,4,1"}) is None:
        raise SystemExit("sweep self-test: frozen_search with no opponent was accepted")
    if frozen_override_problem(dict(search_ok, **{
            "selfplay.frozen_runs": "s23-gen2-d8-s77@299892736"})) is None:
        raise SystemExit("sweep self-test: frozen_search with frozen_runs was accepted")
    several = dict(search_ok)
    several.pop("selfplay.frozen_run")
    several["selfplay.frozen_runs"] = "s23-gen2-d8-s77@299892736,s23-gen2-d8-s77@299892737"
    if frozen_override_problem(several) is None:
        raise SystemExit("sweep self-test: frozen_search with two opponents was accepted")
    if frozen_override_problem(dict(search_ok, **{"selfplay.frozen_argmax": "1"})) is None:
        raise SystemExit("sweep self-test: frozen_search with frozen_argmax 1 was accepted")
    if frozen_override_problem(dict(search_ok, **{"selfplay.frozen_search": "3,4,16,5,1"})) is None:
        raise SystemExit("sweep self-test: frozen_search P above N was accepted")
    if frozen_override_problem(dict(search_ok, **{"selfplay.frozen_search": "3,4,16,4,4"})) is None:
        raise SystemExit("sweep self-test: frozen_search L at action_repeat was accepted")
    if frozen_override_problem(dict(search_ok, **{"vec.num_threads": "8"})) is None:
        raise SystemExit("sweep self-test: frozen_search at 8 threads was accepted")
    if frozen_override_problem(dict(search_ok, **{"vec.hist_policy_percent": "0.2"})) is None:
        raise SystemExit("sweep self-test: frozen_search at hist 0.2 was accepted")
    if frozen_override_problem(dict(search_ok, **{"env.action_repeat": "8",
                                                  "selfplay.frozen_search": "3,4,16,4,4"})) is not None:
        raise SystemExit("sweep self-test: frozen_search L 4 at action_repeat 8 was refused")
    noted = {}
    annotate_frozen_search(noted, "3,4,16,4,1", "a" * 64)
    if (noted.get("frozen_search") != "3,4,16,4,1" or noted.get("frozen_bin_sha256") != "a" * 64
            or noted.get("frozen_search_share") != "1"):
        raise SystemExit("sweep self-test: frozen_search proposal fields were not recorded")
    half = {}
    annotate_frozen_search(half, "3,4,16,4,1", "a" * 64, "0.5")
    if half.get("frozen_search_share") != "0.5":
        raise SystemExit("sweep self-test: frozen_search_share 0.5 was not recorded")
    if frozen_override_problem(dict(search_ok, **{"selfplay.frozen_search_share": "0.5"})) is not None:
        raise SystemExit("sweep self-test: frozen_search_share 0.5 was refused")
    if frozen_override_problem(dict(search_ok, **{"selfplay.frozen_search_share": "1"})) is not None:
        raise SystemExit("sweep self-test: frozen_search_share 1 was refused")
    if frozen_override_problem(dict(search_ok, **{"selfplay.frozen_search_share": "0"})) is None:
        raise SystemExit("sweep self-test: frozen_search_share 0 was accepted")
    if frozen_override_problem(dict(search_ok, **{"selfplay.frozen_search_share": "1.1"})) is None:
        raise SystemExit("sweep self-test: frozen_search_share 1.1 was accepted")
    if frozen_override_problem({"selfplay.frozen_search_share": "0.5"}) is None:
        raise SystemExit("sweep self-test: a share without frozen_search was accepted")
    share_cmd = train_command(
        "s43", dict(search_ok, **{"selfplay.frozen_search_share": "0.5"}))
    if "--selfplay.frozen_search_share=0.5" not in share_cmd:
        raise SystemExit(f"sweep self-test: frozen_search_share did not reach the trainer: {share_cmd}")
    selected = [i for i in range(8) if frozen_search_in_share(i, 8, 0.5)]
    if selected != [0, 1, 2, 3]:
        raise SystemExit(f"sweep self-test: share 0.5 selected {selected}")
    if [i for i in range(8) if frozen_search_in_share(i, 8, 1.0)] != list(range(8)):
        raise SystemExit("sweep self-test: share 1 did not select every env")
    dry_run_s43()
    import reset_canary
    import defender_prep
    s44 = reset_canary.validate()
    defender_prep.validate()
    import hold_prep
    import repeat_prep
    s47 = repeat_prep.validate()
    refuse_before_build(s47["arms"], False, str(s47.get("base_commit") or ""))
    s46 = hold_prep.validate()
    refuse_before_build(s46["arms"], False, str(s46.get("base_commit") or ""))
    refuse_before_build(s44["arms"], False, str(s44.get("base_commit") or ""))
    archive_cmd = train_command(
        "s44", {"env.reset_archive": "eval/research/14.3b/reset_table.txt"})
    archive_abs = str((ROOT / "eval/research/14.3b/reset_table.txt").resolve())
    if f"--env.reset_archive={archive_abs}" not in archive_cmd:
        raise SystemExit(
            f"sweep self-test: reset_archive stayed relative in the trainer command: {archive_cmd}")
    untouched = {"overrides": {}}
    annotate_frozen_search(untouched, "", "a" * 64)
    if "frozen_search" in untouched:
        raise SystemExit("sweep self-test: an empty frozen_search wrote proposal fields")
    ini = configparser.ConfigParser()
    ini.read(ROOT / "env/config/fice.ini")
    if ini.get("selfplay", "frozen_search", fallback=None) not in ("", None):
        raise SystemExit("sweep self-test: fice.ini frozen_search is not empty")
    if ini.get("selfplay", "frozen_sha256", fallback=None) not in ("", None):
        raise SystemExit("sweep self-test: fice.ini frozen_sha256 is not empty")
    if ini.get("selfplay", "frozen_search_share", fallback=None) != "1":
        raise SystemExit("sweep self-test: fice.ini frozen_search_share is not 1")
    search_cmd = train_command(
        "s12", search_ok, frozen_path="checkpoints/fice/ship.bin",
        frozen_sha256="ab" * 32)
    if "--selfplay.frozen_search=3,4,16,4,1" not in search_cmd:
        raise SystemExit(f"sweep self-test: frozen_search did not reach the trainer: {search_cmd}")
    if "--selfplay.frozen_sha256=" + ("ab" * 32) not in search_cmd:
        raise SystemExit(f"sweep self-test: frozen_sha256 did not reach the trainer: {search_cmd}")
    greedy = train_command("s24g", dict(s10, **{"selfplay.frozen_argmax": "1"}))
    if "--selfplay.frozen_argmax=1" not in greedy:
        raise SystemExit(f"sweep self-test: frozen_argmax did not reach the trainer: {greedy}")
    wide = dict(s10, **{"policy.hidden_size": "512"})
    if architecture_override_problem(wide) is not None:
        raise SystemExit("sweep self-test: hidden 512 on a frozen pool was refused")
    grow_wide = dict(wide, **{"selfplay.pool_mode": "grow", "selfplay.pool_capacity": "64"})
    grow_msg = architecture_override_problem(grow_wide)
    if grow_msg != GROW_ONE_ARCH:
        raise SystemExit(f"sweep self-test: grow at 512 said {grow_msg!r}")
    layers_grow = dict(s10, **{"selfplay.pool_mode": "grow", "policy.num_layers": "4",
                               "selfplay.pool_capacity": "64"})
    if architecture_override_problem(layers_grow) != GROW_ONE_ARCH:
        raise SystemExit("sweep self-test: grow with num_layers was not refused")
    mlp = dict(s10, **{"policy.encoder": "mlp"})
    if architecture_override_problem(mlp) is not None:
        raise SystemExit("sweep self-test: encoder mlp on a frozen pool was refused")
    if architecture_override_problem(dict(s10, **{"policy.encoder": "linear"})) is not None:
        raise SystemExit("sweep self-test: encoder linear on a frozen pool was refused")
    bad_enc = architecture_override_problem(dict(s10, **{"policy.encoder": "gru"}))
    if bad_enc is None or "gru" not in bad_enc:
        raise SystemExit(f"sweep self-test: encoder gru said {bad_enc!r}")
    mlp_grow = dict(mlp, **{"selfplay.pool_mode": "grow", "selfplay.pool_capacity": "64"})
    if architecture_override_problem(mlp_grow) != GROW_ONE_ARCH:
        raise SystemExit("sweep self-test: grow with encoder mlp was not refused")

    def _pad_arm(run_spec: str, learner: str) -> dict:
        return {
            "id": f"pad-{learner}-{run_spec.split('@')[0]}",
            "overrides": {
                "selfplay.pool_mode": "grow",
                "selfplay.pool_capacity": "8",
                "selfplay.frozen_runs": run_spec,
                "env.obs_spec": learner,
                "train.total_timesteps": "3",
                "base.seed": "91091",
            },
            "proposal": _frozen_proposal(),
        }

    def _sides(table: dict):
        def read(run_id: str, step: int) -> dict:
            return table[(run_id, step)]
        return read

    low_ok = _pad_arm("pad-low@7", "5")
    refuse_before_build([low_ok], False, member_sidecar=_sides({
        ("pad-low", 7): {"obs_spec": 3, "obs_size": 264},
    }))
    high_arm = _pad_arm("pad-high@7", "3")
    try:
        refuse_before_build([high_arm], False, member_sidecar=_sides({
            ("pad-high", 7): {"obs_spec": 5, "obs_size": 728},
        }))
    except SystemExit as exc:
        if "obs_spec 5" not in str(exc) or "above" not in str(exc) or "pad-high@7" not in str(exc):
            raise SystemExit(f"sweep self-test: a spec-5 member under spec 3 said {exc}")
    else:
        raise SystemExit("sweep self-test: a spec-5 member under a spec-3 learner was accepted")
    wide_bad = _pad_arm("pad-wide@7", "5")
    try:
        refuse_before_build([wide_bad], False, member_sidecar=_sides({
            ("pad-wide", 7): {"obs_spec": 3, "obs_size": 200},
        }))
    except SystemExit as exc:
        if "obs_size 200" not in str(exc):
            raise SystemExit(f"sweep self-test: a bad member width said {exc}")
    else:
        raise SystemExit("sweep self-test: a bad member width was accepted")
    init_ok = {
        "id": "s30-init-ok",
        "overrides": {
            "train.init_run": "opp@7",
            "train.total_timesteps": "3",
            "base.seed": "9301",
        },
        "proposal": _frozen_proposal(),
    }
    refuse_before_build([init_ok], False, member_sidecar=_sides({
        ("opp", 7): {
            "obs_spec": 3, "obs_size": 264, "hidden_size": 256, "num_layers": 4,
        },
    }))
    init_high = {
        "id": "s30-init-high",
        "overrides": {
            "train.init_run": "high@7",
            "train.total_timesteps": "3",
            "base.seed": "9302",
        },
        "proposal": _frozen_proposal(),
    }
    try:
        refuse_before_build([init_high], False, member_sidecar=_sides({
            ("high", 7): {
                "obs_spec": 5, "obs_size": 728, "hidden_size": 256, "num_layers": 4,
            },
        }))
    except SystemExit as exc:
        if "obs_spec 5" not in str(exc) or "train.init_run" not in str(exc):
            raise SystemExit(f"sweep self-test: a spec-5 init dry-run said {exc}")
    else:
        raise SystemExit("sweep self-test: a spec-5 init into a spec-3 learner was accepted")
    s28 = json.loads((ROOT / "sweeps/s28a.json").read_text(encoding="utf-8"))
    s28_problem = grow_obs_problem(s28["arms"][0]["overrides"], s28.get("base_commit") or "")
    if s28_problem:
        raise SystemExit(f"sweep self-test: s28a would be refused ({s28_problem})")
    print("FROZEN OPPONENT SELF-TEST ok: frozen_run resolves; a missing step and a sha mismatch are refused; "
          "frozen_runs resolves in order; a bot slot is named; "
          "grow pads a lower spec and refuses a higher one")
    _ladder_mode_self_test()
    _panel_v4_overlap_self_test()
    _ema_checkpoint_self_test()


def _ladder_mode_self_test() -> None:
    fast = ladder_eval_command("arm", "/tmp/w.bin", "eval/runs/arm/ladder", FAST_LADDER_BOTS)
    if "--bots 8,9" not in fast:
        raise SystemExit(f"sweep self-test: fast ladder command was {fast}")
    full = ladder_eval_command("arm", "/tmp/w.bin", "eval/runs/arm/ladder")
    if "--bots" in full:
        raise SystemExit(f"sweep self-test: a full ladder command named bots ({full})")
    if ladder_mode_problem({"ladder": "fast"}) is not None:
        raise SystemExit("sweep self-test: ladder fast was refused")
    if ladder_mode_problem({}) is not None:
        raise SystemExit("sweep self-test: a missing ladder key was refused")
    try:
        refuse_before_build([{"id": "toy", "ladder": "quick", "overrides": {}}], False)
    except SystemExit as exc:
        if "quick" not in str(exc):
            raise SystemExit(f"sweep self-test: a bad ladder mode said {exc}")
    else:
        raise SystemExit("sweep self-test: ladder quick was accepted")
    spec = json.loads((ROOT / "sweeps/s10.json").read_text(encoding="utf-8"))
    for arm in spec["arms"]:
        arm["ladder"] = "fast"
    refuse_before_build(spec["arms"], True, spec.get("base_commit") or "")
    print("LADDER MODE SELF-TEST ok: fast adds --bots 8,9; quick is refused by name")


def _panel_v4_overlap_self_test() -> None:
    """s10's pool is not in panel v4. Adding g999-s75's checkpoint is refused."""
    spec = json.loads((ROOT / "sweeps/s10.json").read_text(encoding="utf-8"))
    overrides = spec["arms"][0]["overrides"]
    if frozen_panel_overlap(overrides, "v4") is not None:
        raise SystemExit(
            f"sweep self-test: s10's pool overlaps panel v4 ({frozen_panel_overlap(overrides, 'v4')})")
    extra = "s5-g999-d8-s75@99614720"
    widened = dict(overrides)
    widened["selfplay.frozen_runs"] = overrides["selfplay.frozen_runs"] + "," + extra
    problem = frozen_panel_overlap(widened, "v4")
    if problem is None or extra not in problem or "g999-s75" not in problem:
        raise SystemExit(f"sweep self-test: v4 overlap said {problem!r}")
    print("PANEL V4 OVERLAP SELF-TEST ok: s10 with panel v4 passes; g999-s75 is refused")


def _ema_checkpoint_self_test() -> None:
    ini = (ROOT / "env/config/fice.ini").read_text(encoding="utf-8")
    if "ema_decay = 0" not in ini:
        raise SystemExit("sweep self-test: fice.ini does not carry train.ema_decay 0")
    if "minimax_coef = 0" not in ini:
        raise SystemExit("sweep self-test: fice.ini does not carry selfplay.minimax_coef 0")
    try:
        parse_frozen_run("s26@123.ema")
    except SystemExit as exc:
        if "EMA" not in str(exc):
            raise SystemExit(f"sweep self-test: an EMA frozen run said {exc}")
    else:
        raise SystemExit("sweep self-test: an EMA frozen run was accepted")
    names = [
        "/tmp/oice/0000000000000001.bin",
        "/tmp/oice/0000000000000002.bin",
        "/tmp/oice/0000000000000002.ema.bin",
    ]
    kept = checkpoint_keep(names).split(",")
    if kept != ["0000000000000001.bin", "0000000000000002.bin", "0000000000000002.ema.bin"]:
        raise SystemExit(f"sweep self-test: keep was {kept}")
    wide = [f"/tmp/oice/{step:016d}.bin" for step in range(1, 13)]
    wide.append("/tmp/oice/0000000000000012.ema.bin")
    tournament = checkpoint_keep(wide, tournament=True).split(",")
    if tournament[:10] != [f"{step:016d}.bin" for step in range(3, 13)] or tournament[-1] != "0000000000000012.ema.bin":
        raise SystemExit(f"sweep self-test: tournament keep was {tournament}")
    if staged_checkpoint(names, "toy") != names[1]:
        raise SystemExit("sweep self-test: a default label picked the EMA file")
    if staged_checkpoint(names, "toy@2.ema") != names[2]:
        raise SystemExit("sweep self-test: @2.ema did not pick the EMA file")
    if staged_checkpoint(names, "toy@1") != names[0]:
        raise SystemExit("sweep self-test: @1 did not pick the live file")
    print("EMA CHECKPOINT SELF-TEST ok: default picks are live; .ema is kept and is not a pool member")
    ema_form.self_test()
    _distil_threads_self_test()
    try:
        refuse_before_build([{"id": "toy", "tournament": "yes", "overrides": {}, "proposal": {}}], False)
    except SystemExit as exc:
        if "not a bool" not in str(exc):
            raise SystemExit(f"sweep self-test: a non-bool tournament said {exc}")
    else:
        raise SystemExit("sweep self-test: tournament 'yes' was accepted")
    try:
        refuse_before_build([{"id": "toy", "tournamnet": True, "overrides": {}, "proposal": {}}], False)
    except SystemExit as exc:
        if "unknown arm key" not in str(exc):
            raise SystemExit(f"sweep self-test: an unknown arm key said {exc}")
    else:
        raise SystemExit("sweep self-test: an unknown arm key was accepted")


def _distil_threads_self_test() -> None:
    """Task 9.3j. auto is resolved by the run callback, so a quota on the
    box beats nproc, and the local disk is never read."""
    def recorder(quota: str, nproc_out: str, calls: list):
        def run(command: str):
            if str(ROOT) in command:
                raise SystemExit("sweep self-test: thread probe used the local disk")
            if command.startswith("python3 -c "):
                return 0, quota + "\n", ""
            if command == "nproc":
                calls.append(command)
                return 0, nproc_out + "\n", ""
            raise SystemExit(f"sweep self-test: unexpected thread probe {command!r}")
        return run

    def check(quota: str, nproc_out: str, buffers: str, want: str, nproc_used: bool) -> None:
        calls: list = []
        got = resolve_num_threads(
            {"vec.num_threads": "auto", "vec.num_buffers": buffers},
            recorder(quota, nproc_out, calls))
        if got != want or bool(calls) != nproc_used:
            raise SystemExit(
                f"sweep self-test: quota {quota} nproc {nproc_out} buffers {buffers} "
                f"resolved {got!r} (nproc calls {len(calls)}), want {want}")

    check("6", "128", "4", "4", False)
    check("20", "128", "4", "16", False)
    check("none", "18", "4", "16", True)
    # cores - 2 floors below one buffer's worth. Ask for one multiple.
    check("2", "128", "4", "4", False)

    def boom(_command: str):
        raise SystemExit("sweep self-test: a numeric thread count probed the box")

    if resolve_num_threads({}, boom) is not None:
        raise SystemExit("sweep self-test: an unset thread count resolved")
    if resolve_num_threads({"vec.num_threads": "8"}, boom) is not None:
        raise SystemExit("sweep self-test: a numeric thread count resolved")

    plain = train_command("s30a", {"train.distil_coef": "0"})
    if "num_threads" in plain:
        raise SystemExit(f"sweep self-test: coef 0 invented threads: {plain}")
    resolved = train_command("s30a", {"vec.num_threads": "4"})
    if "--vec.num_threads=4" not in resolved or "auto" in resolved:
        raise SystemExit(f"sweep self-test: resolved threads missing: {resolved}")
    every = train_command("s30a", {"env.distil_every": "32", "train.distil_coef": "0.5"})
    if "--env.distil_every=32" not in every:
        raise SystemExit(f"sweep self-test: distil_every missing: {every}")

    arm = {"vec.num_threads": "auto", "vec.num_buffers": "4"}
    copied = thread_overrides(arm, recorder("6", "128", []))
    if arm["vec.num_threads"] != "auto" or copied["vec.num_threads"] != "4":
        raise SystemExit("sweep self-test: auto leaked into the recorded overrides")
    _runtime_self_test()


def _runtime_self_test() -> None:
    """14P.1b. The wait override is off unless the arm asks. passive is
    refused without libgomp or a GPU. Search threads are an eval choice."""
    if runtime_override_problem({}) is not None:
        raise SystemExit("sweep self-test: runtime off was refused")
    if runtime_override_problem({"runtime.omp_wait_policy": "active"}) is not None:
        raise SystemExit("sweep self-test: runtime active was refused")
    bad = runtime_override_problem({"runtime.omp_wait_policy": "spin"})
    if bad is None or "spin" not in bad:
        raise SystemExit(f"sweep self-test: runtime spin said {bad!r}")
    training = runtime_override_problem({"runtime.search_threads": "2"})
    if training is None or "not a training setting" not in training:
        raise SystemExit(f"sweep self-test: training search threads said {training!r}")
    if thread_count_problem({"vec.num_threads": "auto", "vec.num_buffers": "4"}) is not None:
        raise SystemExit("sweep self-test: auto threads were refused")
    split = thread_count_problem({"vec.num_threads": "6", "vec.num_buffers": "4"})
    if split is None or "not a multiple" not in split:
        raise SystemExit(f"sweep self-test: 6 threads on 4 buffers said {split!r}")
    if thread_count_problem({"vec.num_threads": "8", "vec.num_buffers": "4"}) is not None:
        raise SystemExit("sweep self-test: 8 threads on 4 buffers were refused")
    if thread_count_problem({"vec.num_threads": "0"}) is None:
        raise SystemExit("sweep self-test: 0 threads were accepted")
    over_quota = thread_capacity_problem(32, quota=6, affinity=128, explicit=True)
    if over_quota is None or "quota" not in over_quota:
        raise SystemExit(f"sweep self-test: 32 threads on quota 6 said {over_quota!r}")
    over_mask = thread_capacity_problem(16, quota=None, affinity=8, explicit=True)
    if over_mask is None or "affinity" not in over_mask:
        raise SystemExit(f"sweep self-test: 16 threads on affinity 8 said {over_mask!r}")
    if thread_capacity_problem(120, quota=122, affinity=8, explicit=False) is not None:
        raise SystemExit("sweep self-test: auto was refused for exceeding affinity")
    if search_threads_for(None, 8) != 2 or search_threads_for(None, 1) != 1:
        raise SystemExit("sweep self-test: spare-core search threads")
    if search_threads_for(1, 1) != 1 or search_threads_for(4, 8) != 4:
        raise SystemExit("sweep self-test: explicit search threads changed")
    if cli_search_threads(None, 8) != 1:
        raise SystemExit("sweep self-test: an omitted --search-threads was not 1")
    if cli_search_threads("auto", 1) != 1 or cli_search_threads("auto", 2) != 2:
        raise SystemExit("sweep self-test: --search-threads auto did not follow the spare core")
    if cli_search_threads("auto", 8) != 2 or cli_search_threads(4, 8) != 4:
        raise SystemExit("sweep self-test: auto or an explicit count changed")
    if cli_search_threads(1, 1) != 1:
        raise SystemExit("sweep self-test: explicit 1 changed")
    try:
        search_threads_for(2, 1)
    except SystemExit as exc:
        if "spare" not in str(exc):
            raise SystemExit(f"sweep self-test: one-core search threads said {exc}")
    else:
        raise SystemExit("sweep self-test: 2 search threads on 1 CPU were accepted")
    try:
        cli_search_threads(2, 1)
    except SystemExit as exc:
        if "spare" not in str(exc):
            raise SystemExit(f"sweep self-test: cli 2 threads on 1 CPU said {exc}")
    else:
        raise SystemExit("sweep self-test: cli 2 threads on 1 CPU were accepted")
    bare = train_command("s30a", {"vec.num_threads": "4"})
    if prefix_env(bare, {}) != bare:
        raise SystemExit("sweep self-test: an empty runtime env changed the command")
    asked = train_command("s30a", {"vec.num_threads": "4", "runtime.omp_wait_policy": "passive"})
    if "runtime." in asked or "--vec.num_threads=4" not in asked:
        raise SystemExit(f"sweep self-test: runtime key reached the trainer: {asked}")
    wrapped = prefix_env(asked, {"OMP_WAIT_POLICY": "passive"})
    if not wrapped.startswith("OMP_WAIT_POLICY=passive "):
        raise SystemExit(f"sweep self-test: passive was not prefixed: {wrapped}")

    def fake(quota_line: str, omp: str, gpu: str):
        def run(command: str):
            if command.startswith("python3 -c ") and "sched_getaffinity" in command:
                return 0, quota_line + "\n", ""
            if command.startswith("python3 -c ") and "libgomp" in command:
                return 0, omp + "\n", ""
            if command.startswith("python3 -c ") and "cpu.max" in command:
                return 0, "none\n", ""
            if command == "nproc":
                return 0, "16\n", ""
            if command == "nvidia-smi -L":
                return (0, "GPU 0\n", "") if gpu == "yes" else (1, "", "no device")
            raise SystemExit(f"sweep self-test: unexpected runtime probe {command!r}")
        return run

    off = runtime_for_arm({"vec.num_threads": "8", "vec.num_buffers": "4"},
                          fake("none 16 16", "libgomp", "yes"))
    if off["env"] or off["record"]["omp_wait_policy"] != "active" or off["record"]["applied"]:
        raise SystemExit(f"sweep self-test: runtime off applied something: {off}")
    if off["record"]["spins"] != "unchanged" or off["record"]["search_threads"] != "not_in_training":
        raise SystemExit(f"sweep self-test: runtime record changed the spins or training search: {off['record']}")
    if prefix_env("train", off["env"]) != "train":
        raise SystemExit("sweep self-test: off path is not the bare command")
    try:
        runtime_for_arm({"runtime.omp_wait_policy": "passive", "vec.num_threads": "8",
                         "vec.num_buffers": "4"}, fake("none 16 16", "none", "yes"))
    except SystemExit as exc:
        if "libgomp" not in str(exc):
            raise SystemExit(f"sweep self-test: missing libgomp said {exc}")
    else:
        raise SystemExit("sweep self-test: passive without libgomp was accepted")
    try:
        runtime_for_arm({"runtime.omp_wait_policy": "passive", "vec.num_threads": "8",
                         "vec.num_buffers": "4"}, fake("none 16 16", "libgomp", "no"))
    except SystemExit as exc:
        if "no GPU" not in str(exc):
            raise SystemExit(f"sweep self-test: passive without a GPU said {exc}")
    else:
        raise SystemExit("sweep self-test: passive without a GPU was accepted")
    on = runtime_for_arm({"runtime.omp_wait_policy": "passive", "vec.num_threads": "8",
                          "vec.num_buffers": "4"}, fake("none 16 16", "libgomp", "yes"))
    if on["env"] != {"OMP_WAIT_POLICY": "passive"} or not on["record"]["applied"]:
        raise SystemExit(f"sweep self-test: passive was not applied: {on}")
    try:
        runtime_for_arm({"vec.num_threads": "32", "vec.num_buffers": "4"},
                        fake("6 128 6", "libgomp", "yes"))
    except SystemExit as exc:
        if "quota" not in str(exc):
            raise SystemExit(f"sweep self-test: explicit threads over quota said {exc}")
    else:
        raise SystemExit("sweep self-test: 32 threads on quota 6 were accepted")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", nargs="?", type=Path)
    parser.add_argument("--repeat", action="store_true",
                        help="an exact duplicate is a replication of the judged arm")
    parser.add_argument("--supersede", action="append", default=None,
                        help="judged arm this sweep replaces after a code fix; "
                             "pair each one with --supersede-reason")
    parser.add_argument("--supersede-reason", action="append", default=None,
                        help="why that arm is superseded; one per --supersede, in order")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if args.sweep is None:
        parser.error("pass a sweep file, or --self-test")
    if args.repeat and (args.supersede or args.supersede_reason):
        parser.error("--repeat and --supersede are different labels")
    run_sweep(args.sweep, args.repeat,
              supersede=paired_supersede(args.supersede, args.supersede_reason))


if __name__ == "__main__":
    main()
