#!/usr/bin/env python3
"""F7 Task 19: the research record. Three times, three artifacts.

A proposal is frozen before an arm runs. The manifest is what the run wrote.
A verdict is written after, and it names the manifest's sha256 so the order
can be checked. Task 23 is why a stamp in the write-up is not that freeze.

Exactly three fields are required: hypothesis, predicts, parent. predicts is
the object Task 18 scores, not a sentence. parent resolves to a heading in
PHASE7.md or to a run that has a research directory or a manifest. A missing
origin/run/<id> manifest is a refusal (the ref is named, git's stderr is
kept); a hash that disagrees with a ref that is present is a failure.
proposer and rationale are recorded when present; a validator with more
required fields gets filled with padding.

The five box-day runs were not pre-registered. Their records are marked
retroactive and parented inside F7-001..F7-003. F7-003 has no arm: it was
read off the box ladder, not proposed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
RESEARCH = ROOT / "eval" / "research"

REQUIRED = ("hypothesis", "predicts", "parent")
# The reserved comparison against eval/baseline.json. compare.py --vs
# random-baseline is the only name a proposal may use for it.
RANDOM_BASELINE = "random-baseline"
METRICS = {
    "W", "M", "panel_M",
    "entropy_in_range", "episode_length", "attacks_landed_per_round",
    "fireballs_per_round", "time_cornered", "attacks_into_block", "mean_distance",
}
DIRECTIONS = {"increase", "decrease"}
FINDING_ID = re.compile(r"^F7-\d{3}$")
LOWER_FINDING = re.compile(r"^f7-(\d{3})$")
RUN_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
HEADING = re.compile(r"^#+\s.*`(F7-\d{3})`", re.MULTILINE)

# Parents are the finding each run is filed under. F7-003 is in the allowed
# range and is not used: no arm was run to test the wrapper disagreement.
BOX_DAY = {
    "f7-smoke2": "F7-001",
    "f7-shakedown": "F7-001",
    "f7-run": "F7-001",
    "f7-abl-hp1": "F7-002",
    "f7-abl-hp1-lam99": "F7-002",
}


def validate_proposal(proposal: dict, known_runs: set[str] | None = None) -> list[str]:
    """Empty means the proposal can be frozen. A missing required field is
    named in the message (Task 19's check). `known_runs` are arm ids declared
    in the same sweep that have not collected yet."""
    if not isinstance(proposal, dict):
        return ["proposal must be an object"]
    errors = []
    for field in REQUIRED:
        if field not in proposal:
            errors.append(f"missing required field {field!r}")
    hypothesis = proposal.get("hypothesis")
    if "hypothesis" in proposal and (not isinstance(hypothesis, str) or not hypothesis.strip()):
        errors.append("hypothesis must be one or two sentences")
    parent = proposal.get("parent")
    if "parent" in proposal:
        if not isinstance(parent, str):
            errors.append(f"parent {parent!r} is not a finding id (F7-NNN) or a run id")
        elif known_runs and parent in known_runs:
            pass
        else:
            missing = parent_missing(parent)
            if missing:
                errors.append(missing)
    predicts = proposal.get("predicts")
    if "predicts" in proposal:
        errors.extend(_predicts_errors(predicts))
    if "retroactive" in proposal and not isinstance(proposal["retroactive"], bool):
        errors.append("retroactive must be a boolean")
    if "proposer" in proposal and (not isinstance(proposal["proposer"], str) or not proposal["proposer"].strip()):
        errors.append("proposer must name who made the proposal")
    if "supersedes" in proposal or "supersede_reason" in proposal:
        old = proposal.get("supersedes")
        reason = proposal.get("supersede_reason")
        if not isinstance(old, str) or not RUN_ID.match(old):
            errors.append("supersedes must name a judged or proposed arm")
        elif not arm_recorded(old):
            errors.append(f"supersedes {old!r} is not a judged or proposed arm")
        if not isinstance(reason, str) or not reason.strip():
            errors.append("supersede_reason must be non-empty")
    return errors


def _predicts_errors(predicts: object) -> list[str]:
    if not isinstance(predicts, dict):
        return ["predicts must be an object {metric, rung, direction, vs}, not prose"]
    errors = []
    for key in ("metric", "rung", "direction", "vs"):
        if key not in predicts:
            errors.append(f"predicts missing {key!r}")
    metric = predicts.get("metric")
    if "metric" in predicts and metric not in METRICS:
        errors.append(f"predicts metric {metric!r} is not in {sorted(METRICS)}")
    rung = predicts.get("rung")
    if "rung" in predicts and (not isinstance(rung, int) or isinstance(rung, bool) or not 0 <= rung <= 9):
        errors.append(f"predicts rung {rung!r} is not an integer 0..9")
    direction = predicts.get("direction")
    if "direction" in predicts and direction not in DIRECTIONS:
        errors.append(f"predicts direction {direction!r} is not increase or decrease")
    vs = predicts.get("vs")
    if "vs" in predicts and (not isinstance(vs, str) or not vs.strip()):
        errors.append("predicts vs must name the run or reference being compared")
    return errors


def adopted_ladder(run_id: str) -> bool:
    """eval/reports/f7/<id> is the ladder the VM adopted. A directory with
    no cell is not that."""
    directory = ROOT / "eval" / "reports" / "f7" / run_id
    return directory.is_dir() and any(directory.glob("*.json"))


def arm_recorded(run_id: str) -> bool:
    """A judged or proposed arm: a local research record, or a manifest."""
    if not isinstance(run_id, str) or not RUN_ID.match(run_id):
        return False
    directory = RESEARCH / run_id
    if (directory / "proposal.json").is_file() or (directory / "verdict.json").is_file():
        return True
    for ref in (f"run/{run_id}:eval/runs/{run_id}.json", manifest_ref(run_id)):
        probe = subprocess.run(["git", "cat-file", "-e", ref], cwd=ROOT, capture_output=True)
        if probe.returncode == 0:
            return True
    return False


def fetchable_run(run_id: str) -> bool:
    """origin/run/<id> is present locally. The sweep box fetches that ref
    before it ladders; a name that is not there cannot be compared."""
    if not RUN_ID.match(run_id):
        return False
    probe = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", f"refs/remotes/origin/run/{run_id}"],
        cwd=ROOT, capture_output=True)
    return probe.returncode == 0


def panel_reports_present(run_id: str, version: str = "v1") -> bool:
    """eval/panel-reports/<version>/<id> here, or the same directory on the run branch.
    The version is the one the proposal names. An unnamed proposal is v1."""
    if not isinstance(version, str) or not version or "/" in version or version.startswith("."):
        return False
    directory = ROOT / "eval" / "panel-reports" / version / run_id
    if directory.is_dir() and any(directory.glob("*-seat*.json")):
        return True
    if not RUN_ID.match(run_id):
        return False
    probe = subprocess.run(
        ["git", "cat-file", "-e", f"origin/run/{run_id}:eval/panel-reports/{version}/{run_id}"],
        cwd=ROOT, capture_output=True)
    return probe.returncode == 0


def predicts_vs_unresolvable(vs: str, earlier_arms: set[str], metric: str | None = None,
                             panel_version: str = "v1") -> str | None:
    """None when --judge will be able to name this comparison. Otherwise
    the refusal, which names predicts.vs. An arm later in the same sweep
    file is not a reference: it has not been measured when this one is
    proposed. Historical proposals are not re-checked here; the box-day
    records say uniform-random and were scored by hand.

    panel_M is scored from panel reports. A run that only has a ladder is
    not that comparison."""
    if metric == "panel_M":
        if vs in earlier_arms:
            return None
        if panel_reports_present(vs, panel_version):
            return None
        return f"predicts.vs {vs!r} has no panel reports (eval/panel-reports/{panel_version}/{vs})"
    if vs == RANDOM_BASELINE or vs in earlier_arms:
        return None
    # 14.5b checkpoint mixture. Each member keeps half the hist envs for the
    # run. This is not a ladder and not the ship cell; a panel_M comparison
    # still has to name a run with panel reports.
    if vs == "s41c+s39d uniform":
        return None
    if adopted_ladder(vs) or fetchable_run(vs):
        return None
    return (
        f"predicts.vs {vs!r} is not an adopted ladder (eval/reports/f7/{vs}), "
        f"an earlier arm in this sweep, or {RANDOM_BASELINE}")


def validate_verdict(verdict: dict) -> list[str]:
    if not isinstance(verdict, dict):
        return ["verdict must be an object"]
    errors = []
    # next_arms is optional. An empty list would assert there is nothing to
    # follow up, which a failed prediction usually contradicts. The person
    # judging supplies them, and a missing field means they supplied none.
    for field in ("prediction", "interpretation", "manifest_sha256"):
        if field not in verdict:
            errors.append(f"verdict missing {field!r}")
    prediction = verdict.get("prediction")
    if "prediction" in verdict and prediction not in ("held", "failed"):
        errors.append(f"verdict prediction {prediction!r} is not held or failed")
    text = verdict.get("interpretation")
    if "interpretation" in verdict and (not isinstance(text, str) or not text.strip()):
        errors.append("verdict interpretation must be a paragraph")
    arms = verdict.get("next_arms")
    if "next_arms" in verdict and (not isinstance(arms, list) or not all(isinstance(a, str) for a in arms)):
        errors.append("verdict next_arms must be a list of strings")
    digest = verdict.get("manifest_sha256")
    if "manifest_sha256" in verdict and (not isinstance(digest, str) or len(digest) != 64):
        errors.append("verdict manifest_sha256 must be the manifest file's sha256")
    if "retroactive" in verdict and not isinstance(verdict["retroactive"], bool):
        errors.append("retroactive must be a boolean")
    return errors


def manifest_ref(run_id: str) -> str:
    return f"origin/run/{run_id}:eval/runs/{run_id}.json"


def finding_ids() -> set[str]:
    return set(HEADING.findall((ROOT / "PHASE7.md").read_text(encoding="utf-8")))


def parent_missing(parent: str) -> str | None:
    """None when parent names a heading or a run. Otherwise which thing was
    not found. A lowercase f7-NNN is the finding-id typo, not a run id."""
    lower = LOWER_FINDING.match(parent)
    if lower:
        upper = f"F7-{lower.group(1)}"
        message = f"parent {parent!r} was not found as a run; the finding id is {upper!r}"
        if upper not in finding_ids():
            message += f"; {upper!r} was not found: no heading in PHASE7.md"
        return message
    if FINDING_ID.match(parent):
        if parent not in finding_ids():
            return f"parent {parent!r} was not found: no heading in PHASE7.md"
        return None
    if not RUN_ID.match(parent):
        return f"parent {parent!r} was not found: not a finding id (F7-NNN) or a run id"
    if (RESEARCH / parent).is_dir() or (ROOT / "eval" / "runs" / f"{parent}.json").is_file():
        return None
    for ref in (f"run/{parent}:eval/runs/{parent}.json", manifest_ref(parent)):
        probe = subprocess.run(["git", "cat-file", "-e", ref], cwd=ROOT, capture_output=True)
        if probe.returncode == 0:
            return None
    return f"parent {parent!r} was not found: no eval/research/{parent}/ and no manifest"


def manifest_lookup(run_id: str) -> tuple[str | None, str | None]:
    """(sha256, None) when the ref is present. (None, refusal) when git
    cannot show it. The refusal names the ref and keeps git's stderr."""
    ref = manifest_ref(run_id)
    blob = subprocess.run(["git", "show", ref], cwd=ROOT, capture_output=True)
    if blob.returncode != 0:
        detail = blob.stderr.decode("utf-8", errors="replace").rstrip()
        return None, f"refused: {ref} is absent ({detail})"
    return hashlib.sha256(blob.stdout).hexdigest(), None


def hash_mismatch(run_id: str, recorded: object, live: str) -> str | None:
    """A present ref whose bytes disagree with the verdict is a failure."""
    if recorded != live:
        return (f"{run_id}: verdict manifest_sha256 does not match the ref "
                f"{manifest_ref(run_id)} ({recorded} != {live})")
    return None


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def check_box_day() -> tuple[list[str], list[str]]:
    errors: list[str] = []
    refusals: list[str] = []
    for run_id, parent in BOX_DAY.items():
        directory = RESEARCH / run_id
        proposal_path = directory / "proposal.json"
        verdict_path = directory / "verdict.json"
        if not proposal_path.is_file() or not verdict_path.is_file():
            errors.append(f"{run_id}: missing proposal.json or verdict.json")
            continue
        proposal = _load(proposal_path)
        verdict = _load(verdict_path)
        errors.extend(f"{run_id} proposal: {item}" for item in validate_proposal(proposal))
        errors.extend(f"{run_id} verdict: {item}" for item in validate_verdict(verdict))
        if proposal.get("retroactive") is not True or verdict.get("retroactive") is not True:
            errors.append(f"{run_id}: retroactive is not true on both records")
        if proposal.get("parent") != parent:
            errors.append(f"{run_id}: parent {proposal.get('parent')!r}, expected {parent}")
        if parent not in {"F7-001", "F7-002", "F7-003"}:
            errors.append(f"{run_id}: parent {parent} is outside F7-001..F7-003")
        if not proposal.get("proposer"):
            errors.append(f"{run_id}: proposer is empty")
        live, refusal = manifest_lookup(run_id)
        if refusal:
            refusals.append(f"{run_id}: {refusal}")
            continue
        mismatch = hash_mismatch(run_id, verdict.get("manifest_sha256"), live)
        if mismatch:
            errors.append(mismatch)
    return errors, refusals


def self_test() -> None:
    """A proposal missing any of the three required fields is rejected, and
    the message names the field. A prose predicts is rejected too."""
    good = {
        "hypothesis": "M(8) increases once the reward is dense.",
        "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": "f7-run"},
        "parent": "F7-002",
    }
    problems = validate_proposal(good)
    if problems:
        raise SystemExit("research.py self-test: a complete proposal was rejected: " + "; ".join(problems))
    for field in REQUIRED:
        broken = {key: value for key, value in good.items() if key != field}
        message = "; ".join(validate_proposal(broken))
        if field not in message:
            raise SystemExit(
                f"research.py self-test: dropping {field!r} produced {message!r}, "
                "which does not name the field")
    prose = dict(good)
    prose["predicts"] = "M(8) should go up"
    message = "; ".join(validate_proposal(prose))
    if "predicts" not in message:
        raise SystemExit(f"research.py self-test: prose predicts produced {message!r}")
    # Task 25: each dangling parent names the thing that was not found.
    dangling = {
        "f7-002": "F7-002",
        "F7-042": "PHASE7.md",
        "f7-999": "F7-999",
        "typo": "manifest",
    }
    for parent, needle in dangling.items():
        message = "; ".join(validate_proposal({**good, "parent": parent}))
        if "not found" not in message or needle not in message:
            raise SystemExit(
                f"research.py self-test: parent {parent!r} produced {message!r}, "
                f"which does not say what was not found ({needle})")
    if validate_proposal(good):
        raise SystemExit("research.py self-test: F7-002 stopped resolving")
    live, refusal = manifest_lookup("f7-run")
    if live is not None:
        bad = hash_mismatch("f7-run", "0" * 64, live)
        if not bad:
            raise SystemExit("research.py self-test: a disagreeing hash against a present ref was not a failure")
        if hash_mismatch("f7-run", live, live):
            raise SystemExit("research.py self-test: a matching hash was a failure")
    elif refusal is None or "origin/run/f7-run:eval/runs/f7-run.json" not in refusal:
        raise SystemExit(f"research.py self-test: missing ref was not a refusal ({refusal!r})")
    missing = predicts_vs_unresolvable("no-such-panel-run", set(), "panel_M")
    if missing is None or "no-such-panel-run" not in missing or "panel reports" not in missing:
        raise SystemExit(f"research.py self-test: a panel_M vs with no reports said {missing!r}")
    if predicts_vs_unresolvable("no-such-panel-run", {"no-such-panel-run"}, "panel_M") is not None:
        raise SystemExit("research.py self-test: an earlier arm was refused as a panel_M reference")
    if predicts_vs_unresolvable(RANDOM_BASELINE, set(), "panel_M") is None:
        raise SystemExit("research.py self-test: panel_M vs random-baseline was accepted")
    if predicts_vs_unresolvable("s41c+s39d uniform", set()) is not None:
        raise SystemExit("research.py self-test: the 14.5b mixture label was refused")
    if predicts_vs_unresolvable("s41c+s39d uniform", set(), "panel_M") is None:
        raise SystemExit("research.py self-test: the mixture label was accepted as panel_M")
    replaced = dict(good)
    replaced["supersedes"] = "f7-run"
    replaced["supersede_reason"] = "a code fix on a new pin"
    if validate_proposal(replaced):
        raise SystemExit("research.py self-test: superseding f7-run was rejected")
    unknown = dict(replaced)
    unknown["supersedes"] = "not-a-real-arm-93p"
    message = "; ".join(validate_proposal(unknown))
    if "not a judged or proposed arm" not in message:
        raise SystemExit(f"research.py self-test: an unknown supersedes said {message!r}")
    empty_reason = dict(replaced)
    empty_reason["supersede_reason"] = "  "
    message = "; ".join(validate_proposal(empty_reason))
    if "supersede_reason" not in message:
        raise SystemExit(f"research.py self-test: an empty supersede reason said {message!r}")
    reason_only = dict(good)
    reason_only["supersede_reason"] = "a code fix"
    message = "; ".join(validate_proposal(reason_only))
    if "supersedes" not in message:
        raise SystemExit(f"research.py self-test: a reason without an id said {message!r}")
    present = "f7-panel-metric-self"
    directory = ROOT / "eval" / "panel-reports" / "v1" / present
    directory.mkdir(parents=True)
    (directory / "bot8-seat0.json").write_text("{}\n", encoding="utf-8")
    try:
        if predicts_vs_unresolvable(present, set(), "panel_M") is not None:
            raise SystemExit("research.py self-test: a run with panel reports was refused")
        if predicts_vs_unresolvable(present, set(), "panel_M", "v2") is None:
            raise SystemExit("research.py self-test: v1 reports satisfied a v2 comparison")
    finally:
        for path in directory.glob("*"):
            path.unlink()
        directory.rmdir()
        parent = directory.parent
        if parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
            grand = parent.parent
            if grand.is_dir() and not any(grand.iterdir()):
                grand.rmdir()
    print("RESEARCH SELF-TEST ok: a missing hypothesis, predicts, or parent is named; "
          "a dangling parent says what was not found")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check:
        parser.error("pass --check")
    self_test()
    errors, refusals = check_box_day()
    for line in refusals:
        print(line, file=sys.stderr)
    if errors:
        raise SystemExit("research record:\n  " + "\n  ".join(errors))
    print("research record ok: five retroactive box-day proposals and verdicts")


if __name__ == "__main__":
    main()
