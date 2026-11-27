#!/usr/bin/env python3
"""F6 Task 4: the run manifest (Appendix B). A checkpoint whose training
configuration is not recorded cannot be compared to anything, and
comparisons are the entire output of this phase -- a run without a
manifest did not happen (F6 D6).

`config` is the trainer's own *resolved* values, never a diff against
config/default.ini: a diff stops meaning anything the moment the PufferLib
pin moves (PLAN.md SS5 already expects one rebase). pufferl.cu writes
exactly this -- every section, every key, as the trainer actually read it,
not as the ini files on disk say -- to `<log_dir>/<run_id>.ini`
(`third_party/PufferLib/src/pufferl.cu:3273-3280`), in the same
`[section]\\nkey = value` shape `configparser` already reads.

There is no equivalent on-disk file for the dashboard's final numbers
(`puf_dashboard_print` only writes the terminal); `--final-json` takes a
small hand-written file with whatever the operator read off the box's last
screen, per RUNNING_ON_GPU.md's "## F6 training runs" step 4.
"""
from __future__ import annotations

import argparse
import configparser
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = 1

REQUIRED_TOP = ("schema", "run_id", "commit", "pufferlib", "obs_spec", "abi", "bots_md",
                "hardware", "config", "budget", "final", "checkpoints", "notes")
REQUIRED_HARDWARE = ("gpu", "cpu", "vcpu")
REQUIRED_BUDGET = ("total_timesteps", "wall_clock_s", "sps")
REQUIRED_CHECKPOINT = ("step", "path", "sidecar", "sha256")


def validate(manifest: dict) -> list[str]:
    """Returns a list of problems; empty means the manifest matches
    Appendix B's shape. Deliberately loose on `config`'s and `final`'s
    inner keys -- those are whatever the run actually used/reported, not a
    fixed set this script should be pinning down a second time."""
    errors = []
    for key in REQUIRED_TOP:
        if key not in manifest:
            errors.append(f"missing top-level key {key!r}")
    if manifest.get("schema") != SCHEMA:
        errors.append(f"schema {manifest.get('schema')!r}, expected {SCHEMA}")
    hardware = manifest.get("hardware", {})
    for key in REQUIRED_HARDWARE:
        if key not in hardware:
            errors.append(f"hardware missing {key!r}")
    budget = manifest.get("budget", {})
    for key in REQUIRED_BUDGET:
        if key not in budget:
            errors.append(f"budget missing {key!r}")
    if not isinstance(manifest.get("config"), dict):
        errors.append("config must be an object of the trainer's resolved values")
    elif not manifest.get("config") and manifest.get("reconstructed") is not True:
        # prfeedback.md S6: --log-dir/--checkpoint-dir are both optional, so
        # nothing else stopped a manifest with no resolved config and no
        # checkpoints from validating -- precisely the "did not happen" case
        # D6 exists to catch. The three spike manifests are the one
        # legitimate exception (reconstructed from FINDINGS.md prose, not a
        # live trainer run) and say so explicitly.
        errors.append("config is empty; a real run must record the trainer's resolved config "
                       "(pass --log-dir), or set reconstructed: true if this predates that")
    if not isinstance(manifest.get("final"), dict):
        errors.append("final must be an object of dashboard metrics")
    checkpoints = manifest.get("checkpoints")
    if not isinstance(checkpoints, list):
        errors.append("checkpoints must be a list")
    else:
        for i, entry in enumerate(checkpoints):
            for key in REQUIRED_CHECKPOINT:
                if key not in entry:
                    errors.append(f"checkpoints[{i}] missing {key!r}")
    return errors


def git_head() -> str:
    status = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.strip()
    return head + ("-dirty" if status.strip() else "")


def obs_spec_version() -> int:
    text = (ROOT / "engine/OBS_SPEC.md").read_text(encoding="utf-8")
    match = re.search(r"^version:\s*(\d+)", text, re.MULTILINE)
    if not match:
        raise RuntimeError("OBS_SPEC.md has no version: line")
    return int(match.group(1))


def abi_version() -> int:
    text = (ROOT / "engine/fice.h").read_text(encoding="utf-8")
    match = re.search(r"#define FICE_ABI_VERSION (\d+)", text)
    if not match:
        raise RuntimeError("engine/fice.h has no FICE_ABI_VERSION")
    return int(match.group(1))


def bots_md_version() -> int:
    text = (ROOT / "engine/BOTS.md").read_text(encoding="utf-8")
    match = re.search(r"^version:\s*(\d+)", text, re.MULTILINE)
    if not match:
        raise RuntimeError("BOTS.md has no version: line")
    return int(match.group(1))


def _engine_constant(pattern: str) -> int:
    text = (ROOT / "engine/fice.h").read_text(encoding="utf-8")
    match = re.search(pattern, text)
    if not match:
        raise RuntimeError(f"engine/fice.h has no match for {pattern!r}")
    return int(match.group(1))


def obs_size() -> int:
    return _engine_constant(r"#define FICE_OBS_SIZE (\d+)")


def obs_v3_size() -> int:
    return _engine_constant(r"#define FICE_OBS_V3_SIZE (\d+)")


def obs_v4_size() -> int:
    return _engine_constant(r"#define FICE_OBS_V4_SIZE (\d+)")


def obs_v5_size() -> int:
    return _engine_constant(r"#define FICE_OBS_V5_SIZE (\d+)")


def run_obs(config: dict | None) -> tuple[int, int]:
    """Spec and row width the run trained. Missing env.obs_spec is 3,
    Task 8.6b's default. 4 is FICE_OBS_V4_SIZE. 5 is the 728-float vector."""
    raw = ((config or {}).get("env") or {}).get("obs_spec", "3")
    try:
        spec = int(str(raw).strip())
    except (TypeError, ValueError) as exc:
        raise RuntimeError(f"env.obs_spec {raw!r} is not 3, 4, 5, 6, 7, 8 or 9") from exc
    if spec == 3:
        return 3, obs_v3_size()
    if spec == 4:
        return 4, obs_v4_size()
    if spec == 5:
        return 5, obs_v5_size()
    if spec == 6:
        return 6, obs_size()
    if spec == 7:
        return 7, obs_v4_size() + _engine_constant(r"#define FICE_OBS_BLOCK_W (\d+)")
    if spec == 8:
        return 8, obs_v3_size() + _engine_constant(r"#define FICE_OBS_READ_W (\d+)")
    if spec == 9:
        return 9, _engine_constant(r"#define FICE_OBS_V9_SIZE (\d+)")
    raise RuntimeError(f"env.obs_spec {spec} is not 3, 4, 5, 6, 7, 8 or 9")


def num_issuable() -> int:
    return _engine_constant(r"#define FICE_NUM_ISSUABLE (\d+)")


def num_macros() -> int:
    """Task 16.1b. The trainer's action head: 42 motion actions plus the four holds."""
    return num_issuable() + _engine_constant(r"#define FICE_NUM_HOLDS (\d+)")


def resolved_config_from_ini(ini_path: Path) -> dict:
    """Parses <log_dir>/<run_id>.ini -- pufferl.cu's own resolved dump, not
    a second copy of what the committed config/*.ini files say."""
    text = ini_path.read_text(encoding="utf-8")
    text = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    parser = configparser.ConfigParser()
    parser.read_string(text)
    return {section: dict(parser.items(section)) for section in parser.sections()}


def _checkpoint_step(bin_path: Path) -> int | None:
    name = bin_path.name
    if name.endswith(".ema.bin"):
        digits = name[: -len(".ema.bin")]
    elif name.endswith(".bin"):
        digits = name[:-4]
    else:
        digits = bin_path.stem
    return int(digits) if digits.isdigit() else None


def write_sidecar(bin_path: Path, config: dict, run_id: str, commit: str) -> Path:
    """Writes bin_path's mandatory sidecar (engine/fice_policy.c's
    <name>.bin -> <name>.json convention) if one isn't already there.

    prfeedback.md M3: pufferl.cu writes %016ld.bin and nothing else --
    there is no second fwrite, no sidecar emitter anywhere in this
    project's tools/bridge/engine except test/smoke fixtures -- so every
    real checkpoint needed this or fice_policy_load would refuse all of
    them. hidden_size/num_layers come from the trainer's own resolved
    config (config's the same dict this manifest records, from --log-dir's
    <run_id>.ini, never a second guess); act_sizes/abi are engine constants.
    obs_size and obs_spec are the row the run trained (Task 8.6b).
    "sampling": "sample" matches what
    training actually did (pufferl.cu's sample_logits, not argmax --
    prfeedback.md M1)."""
    sidecar_path = bin_path.with_suffix(".json")
    if sidecar_path.exists():
        return sidecar_path
    try:
        hidden_size = int(config["policy"]["hidden_size"])
        num_layers = int(config["policy"]["num_layers"])
    except KeyError as exc:
        raise RuntimeError(
            f"{bin_path}: no sidecar and the resolved config has no [policy] {exc} to fabricate "
            "one from -- pass --log-dir so <run_id>.ini's [policy] section is available") from exc
    arch = str(config["policy"].get("arch", "mingru"))
    if arch not in ("mingru", "resmlp"):
        raise RuntimeError(f"{bin_path}: policy.arch {arch!r} is not mingru or resmlp")
    encoder = str(config["policy"].get("encoder", "linear"))
    if encoder not in ("linear", "mlp"):
        raise RuntimeError(f"{bin_path}: policy.encoder {encoder!r} is not linear or mlp")
    # Task 8.4. Missing encoder means linear, and a linear sidecar keeps
    # the wire abi. mlp records abi + 1 so a loader from before this task
    # refuses the file.
    # Task 8.6b. The sidecar records the spec and width that ran, not the
    # maximum the engine can emit.
    # Task 16.1b. The trainer's head is 46 wide now, so the file is a hold-ABI checkpoint
    # (abi + 2, or + 3 with the mlp encoder) and says whether the run's net may pick the
    # holds: env.hold_actions in the resolved config, absent is 0.
    sidecar_abi = abi_version() + (3 if encoder == "mlp" else 2)
    if arch == "resmlp":
        sidecar_abi = abi_version() + 4   # 18.2c3. FICE_ABI_RESMLP
    run_spec, run_width = run_obs(config)
    hold_raw = str(((config or {}).get("env") or {}).get("hold_actions", "0")).strip().lower()
    hold_actions = hold_raw not in ("0", "", "false", "no", "off")
    sidecar = {
        "obs_size": run_width, "hidden_size": hidden_size, "num_layers": num_layers,
        "act_sizes": [num_macros()], "hold_actions": hold_actions, "obs_spec": run_spec,
        "abi": sidecar_abi,
        "sampling": "sample", "run_id": run_id,
        "global_step": _checkpoint_step(bin_path),
        "commit": commit,
    }
    if bin_path.name.endswith(".ema.bin"):
        sidecar["weights"] = "ema"
    if arch == "resmlp":
        # 18.2c3. DESIGN_RESMLP.md section 1. The mlp stem is part of the arch, so there is no encoder field. value_row is zero
        # when a separate critic trained (the decoder's value row is then exactly zero), and the last three fields are provenance.
        train = (config or {}).get("train") or {}
        priv = str(train.get("priv_critic", "0")).strip().lower() not in ("0", "", "false", "no", "off")
        sidecar["arch"] = "resmlp"
        sidecar["value_row"] = "zero" if priv else "fused"
        sidecar["priv_critic"] = 1 if priv else 0
        sidecar["priv_critic_legal_only"] = 1 if str(train.get("priv_critic_legal_only", "0")).strip() not in ("0", "") else 0
        sidecar["aux_pred_coef"] = float(train.get("aux_pred_coef", 0.0) or 0.0)
    elif encoder != "linear":
        sidecar["encoder"] = encoder
    # 18.1c. A cc run says so, and whether the live control entry was on; the default (repeat, off) keeps the old file.
    env_cfg = (config or {}).get("env") or {}
    cadence = str(env_cfg.get("cadence_mode", "repeat")).strip().lower()
    if cadence == "cc":
        sidecar["cadence_mode"] = "cc"
        live = str(env_cfg.get("use_live_control", "0")).strip().lower() not in ("0", "", "false", "no", "off")
        sidecar["use_live_control"] = live
    sidecar_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return sidecar_path


def checkpoints_from_dir(checkpoint_dir: Path, config: dict, run_id: str, commit: str) -> list[dict]:
    """Walks checkpoint_dir for *.bin, pairing each with its mandatory
    sidecar (writing one via write_sidecar if it isn't already there) and a
    sha256 so a manifest entry can be checked against the actual file
    later, not just trusted by path. Refuses (via write_sidecar's own
    RuntimeError) rather than recording a path to a sidecar that isn't
    there and can't be made (prfeedback.md S5): a manifest that lists an
    unloadable checkpoint should not validate."""
    entries = []
    for bin_path in sorted(checkpoint_dir.glob("*.bin")):
        if bin_path.name.endswith(".train.bin"):
            continue   # 18.2c3. The training-only block beside a checkpoint is not a policy and has no sidecar.
        step = int(bin_path.stem) if bin_path.stem.isdigit() else None
        sidecar = write_sidecar(bin_path, config, run_id, commit)
        digest = hashlib.sha256(bin_path.read_bytes()).hexdigest()
        entries.append({
            "step": step,
            "path": str(bin_path.relative_to(ROOT)) if bin_path.is_relative_to(ROOT) else str(bin_path),
            "sidecar": str(sidecar.relative_to(ROOT)) if sidecar.is_relative_to(ROOT) else str(sidecar),
            "sha256": digest,
        })
    return entries


SLOT_RE = re.compile(r"^selfplay slot (\d+) step (\d+) (\S+)", re.MULTILINE)
POOL_GROW_RE = re.compile(
    r"^selfplay pool_size (\d+) pinned (\d+) own (\d+)(?: capacity (\d+))?", re.MULTILINE)


PFSP_RE = re.compile(r"^selfplay pfsp step (\d+) size (\d+) (\S+)", re.MULTILINE)


def pfsp_last(text: str) -> dict | None:
    """Task 7.4b. The last pool win-rate vector the trainer printed, one
    value per pool entry in pool order. Absent unless pool_mode is grow."""
    found = PFSP_RE.findall(text or "")
    if not found:
        return None
    step, size, values = found[-1]
    return {"step": int(step), "pool_size": int(size),
            "w": [float(v) for v in values.split(",") if v]}


def slot_history(text: str) -> list[dict]:
    """Lines the trainer prints on every slot load. Absent on an old console."""
    rows = []
    for slot, step, path in SLOT_RE.findall(text or ""):
        rows.append({"slot": int(slot), "step": int(step), "checkpoint": path})
    return rows


def pool_report(text: str) -> dict | None:
    """The grow summary. A frozen run's `pool_size N` line is not this."""
    found = POOL_GROW_RE.findall(text or "")
    if not found:
        return None
    size, pinned, own, cap = found[-1]
    report = {"pool_size": int(size), "pinned": int(pinned), "own": int(own)}
    if cap:
        report["capacity"] = int(cap)
    return report


def build_manifest(run_id: str, hardware: dict, budget: dict, final: dict,
                    config: dict, checkpoints: list[dict], pufferlib_pin: str, notes: str,
                    commit: str | None = None, proposal: dict | None = None) -> dict:
    # `commit` defaults to the current HEAD, which is right for the CLI below
    # (called once, on the branch the training actually ran on) but wrong for
    # a caller who must be on a different branch by the time it calls this --
    # box_collect.py checks out run/<run_id> before writing anything (to avoid
    # colliding with untracked files on re-invocation), so its own git_head()
    # would drift forward every re-run instead of staying pinned to the
    # source commit the box's binary was built from. Pass it explicitly then.
    manifest = {
        "schema": SCHEMA,
        "run_id": run_id,
        "commit": commit if commit is not None else git_head(),
        "pufferlib": pufferlib_pin,
        "obs_spec": run_obs(config)[0] if (config or {}).get("env", {}).get("obs_spec") is not None
        else obs_spec_version(),
        "abi": abi_version(),
        "bots_md": bots_md_version(),
        "hardware": hardware,
        "config": config,
        "budget": budget,
        "final": final,
        "checkpoints": checkpoints,
        "notes": notes,
    }
    # Task 17a. The proposal was frozen before the arm started. Extra keys
    # stay valid (the three spike manifests have no proposal). Callers pass
    # the frozen object through; this function does not edit it.
    if proposal is not None:
        manifest["proposal"] = proposal
    return manifest


def write_manifest(manifest: dict) -> Path:
    """eval/runs/, unlike eval/reports/, is committed (F6 D6): the whole
    point of a manifest is that a milestone six weeks from now can be
    compared to this one, which a gitignored, regenerable file can't do."""
    errors = validate(manifest)
    if errors:
        raise SystemExit("manifest does not match Appendix B's schema:\n  " + "\n  ".join(errors))
    out_dir = ROOT / "eval/runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{manifest['run_id']}.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def check_all_committed() -> None:
    """`make run-manifest-check`, in `make gate`: every committed
    eval/runs/*.json must still validate against the schema. Cheap and
    catches an accidental hand-edit or a future schema change breaking an
    old manifest -- a manifest that stops validating did not happen either
    (F6 D6's rule applies just as much after the fact)."""
    paths = sorted((ROOT / "eval/runs").glob("*.json"))
    if not paths:
        print("no eval/runs/*.json to check", file=sys.stderr)
        return
    failed = False
    for path in paths:
        errors = validate(json.loads(path.read_text(encoding="utf-8")))
        if errors:
            failed = True
            print(f"{path.relative_to(ROOT)}: " + "; ".join(errors), file=sys.stderr)
        else:
            print(f"{path.relative_to(ROOT)}: OK")
    if failed:
        raise SystemExit(1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-all", action="store_true",
                         help="validate every committed eval/runs/*.json and exit")
    parser.add_argument("--run-id")
    parser.add_argument("--log-dir", type=Path, help="<log_dir>/<run_id>.ini is read for `config`")
    parser.add_argument("--checkpoint-dir", type=Path, help="walked for *.bin + their sidecars")
    parser.add_argument("--pufferlib-pin")
    parser.add_argument("--gpu")
    parser.add_argument("--cpu")
    parser.add_argument("--vcpu", type=int)
    parser.add_argument("--total-timesteps", type=int)
    parser.add_argument("--wall-clock-s", type=float)
    parser.add_argument("--sps", type=float)
    parser.add_argument("--final-json", type=Path,
                         help="hand-written {\"entropy_in_range\":..., \"episode_length\":..., \"perf\":...}, "
                              "transcribed from the dashboard's last screen (RUNNING_ON_GPU.md)")
    parser.add_argument("--notes", default="")
    args = parser.parse_args()

    if args.check_all:
        check_all_committed()
        return
    missing = [name for name, value in (
        ("--run-id", args.run_id), ("--pufferlib-pin", args.pufferlib_pin), ("--gpu", args.gpu),
        ("--cpu", args.cpu), ("--vcpu", args.vcpu), ("--total-timesteps", args.total_timesteps),
        ("--wall-clock-s", args.wall_clock_s), ("--sps", args.sps), ("--final-json", args.final_json),
    ) if value is None]
    if missing:
        parser.error(f"required unless --check-all: {', '.join(missing)}")

    config = resolved_config_from_ini(args.log_dir / f"{args.run_id}.ini") if args.log_dir else {}
    commit = git_head()
    checkpoints = (checkpoints_from_dir(args.checkpoint_dir, config, args.run_id, commit)
                   if args.checkpoint_dir else [])
    final = json.loads(args.final_json.read_text(encoding="utf-8"))
    manifest = build_manifest(
        run_id=args.run_id,
        hardware={"gpu": args.gpu, "cpu": args.cpu, "vcpu": args.vcpu},
        budget={"total_timesteps": args.total_timesteps, "wall_clock_s": args.wall_clock_s, "sps": args.sps},
        final=final, config=config, checkpoints=checkpoints,
        pufferlib_pin=args.pufferlib_pin, notes=args.notes, commit=commit,
    )
    path = write_manifest(manifest)
    print(f"wrote {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
