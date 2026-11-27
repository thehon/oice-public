"""14.3c prep. One engineering canary, three matched arms. Does not train.

The ordinary arm is s41c's delay-14 recipe continued from the ship
checkpoint for 190 epochs (99,614,720 agent-frames, all of them free).
The targeted and broad arms use the same recipe and the same seed. Their
budget is the smallest whole-epoch count that still clears those free
rows at twice the forced-row share of the 200M targeted smoke. A finished
arm is matched only inside the frozen band.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SWEEP_PATH = ROOT / "sweeps" / "s44.json"
PLAN_PATH = ROOT / "eval" / "research" / "14.3c" / "plan.json"
SMOKE_LOG = ROOT / "eval" / "research" / "14.3b" / "box" / "smoke200" / "smoke200_on.out"
ARCHIVE = "eval/research/14.3b/reset_table.txt"
SHIP = "s41c-ctl-d14-s101@99614720"
SHIP_RUN = "s41c-ctl-d14-s101"
POOL = (
    "s21-exp-s76-s91@99614720,s6-exp-s75-s92@99614720,"
    "s21-exp-s76-s93@99614720,s7-league-d8-s75@99614720,bot:8,bot:9,"
    "s39d-gen2-d14-s77@299892736,s3-obsv3-d8-s75@99614720"
)
# The delay-14 trainer geometry. One epoch is total_agents * horizon.
BATCH = 8192 * 64
ORDINARY_TIMESTEPS = 100_000_000
SEED = 121
REPLICATION_SEEDS = (122, 123, 124, 125, 126)
# Sum of the 86 cleared windows in the targeted 200,278,016-frame smoke.
# The stats-ini figures are window means; 19,004 is that mean, not this sum.
SMOKE_AGENT_STEPS = 200_278_016
SMOKE_FORCED_ENV_FRAMES = 1_592_412
SMOKE_REPLAY_ENV_FRAMES = 3_117_500
SMOKE_RESETS = 16_718
SMOKE_ORDINARY = 42_818
BASE_COMMIT = "012aa7bedd400b0ac1e6b6857ff1384cd9cde18d"
WALL_S = 10800
# Twice the smoke share. A trained continuation starts episodes more often
# than the fresh hist-0.2 smoke, so the smoke share alone has little slack.
SHARE_ALLOWANCE = 2
FREE_LO = 99_614_720
# 2.5% over the ordinary arm.
FREE_HI = 102_105_088
TABLE_SHA = "c40ff19e31646abfd2ffdf45481ec51832dd6eed2ee79268f7124fb325b2616b"
TABLE_ENTRIES = 19068

ARMS = (
    ("s44a-ord-d14-s121", "ordinary", None),
    ("s44b-tgt-d14-s121", "targeted", "0"),
    ("s44c-brd-d14-s121", "broad", "1"),
)


def forced_share() -> float:
    """Both seats are forced for each burn-in env frame."""
    return (SMOKE_FORCED_ENV_FRAMES * 2) / SMOKE_AGENT_STEPS


def ordinary_free_frames() -> int:
    epochs = ORDINARY_TIMESTEPS // BATCH
    return epochs * BATCH


def reset_timesteps() -> int:
    """Smallest whole-epoch budget that clears the ordinary arm at twice the smoke share."""
    free = ordinary_free_frames()
    share = SHARE_ALLOWANCE * forced_share()
    epochs = ORDINARY_TIMESTEPS // BATCH
    while epochs * BATCH * (1.0 - share) < free:
        epochs += 1
    return epochs * BATCH


def in_band(free_agent_frames: float) -> bool:
    return FREE_LO <= free_agent_frames <= FREE_HI


def smoke_window_sums(path: Path | None = None) -> dict:
    """Sum the cleared console windows. One line is one window, not a run total."""
    text = (path or SMOKE_LOG).read_text(encoding="utf-8", errors="replace")
    keys = (
        "reset_n", "reset_ordinary_n", "reset_replay_frames",
        "reset_forced_frames", "reset_free_frames",
    )
    sums = {}
    for key in keys:
        values = [float(item) for item in re.findall(rf"{key}\s+([0-9.]+)", text)]
        if not values:
            raise SystemExit(f"{key} is absent from {path or SMOKE_LOG}")
        sums[key] = sum(values)
        sums[key + "_windows"] = len(values)
    return sums


def _recipe(total: int, mode: str | None) -> dict:
    overrides = {
        "env.delay": "14",
        "vec.hist_policy_percent": "1.0",
        "selfplay.frozen_runs": POOL,
        "train.ent_coef": "0.0003",
        "selfplay.pool_mode": "grow",
        "base.checkpoint_interval": "10",
        "selfplay.opp_timeout_steps": "10000000",
        "base.seed": str(SEED),
        "train.total_timesteps": str(total),
        "selfplay.pfsp_p": "2",
        "train.init_run": SHIP,
    }
    if mode is not None:
        overrides["env.reset_archive"] = ARCHIVE
        overrides["env.reset_share"] = "0.3"
        overrides["env.reset_burnin"] = "32"
        overrides["env.reset_mode"] = mode
    return overrides


def _proposal(arm_id: str, kind: str, overrides: dict) -> dict:
    if kind == "ordinary":
        hypothesis = (
            "14.3c engineering canary, seed 121: s41c's delay-14 recipe continued "
            "from s41c-ctl-d14-s101@99614720 with resets off, for 99,614,720 free learning frames."
        )
        vs = SHIP_RUN
    elif kind == "targeted":
        hypothesis = (
            "14.3c engineering canary, seed 121: the same continuation with targeted "
            "resets at share 0.3 and burn-in 32 from the archive2 train table. "
            "The primary contrast is this arm minus the ordinary arm."
        )
        vs = ARMS[0][0]
    else:
        hypothesis = (
            "14.3c engineering canary, seed 121: the same continuation with broad "
            "resets at share 0.3 and burn-in 32 from the same train table. "
            "The secondary contrast is the targeted arm minus this arm."
        )
        vs = ARMS[0][0]
    return {
        "hypothesis": hypothesis,
        "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": vs},
        "parent": SHIP_RUN,
        "proposer": "14.3c prep, ARCHITECTURE_IMPLEMENTATION.md",
        "rationale": (
            "Pre-registered before launch. One paired seed, 121, shared by the three arms. "
            "This canary has no promotion claim. The scored checkpoint is the final scheduled "
            "step. Replication seeds 122-126 are reserved and are not in this sweep. "
            "14.0b phase 2 signed five seeds and labelled the reserved-family study exploratory."
        ),
        "overrides": overrides,
    }


def sweep_document() -> dict:
    reset_budget = reset_timesteps()
    arms = []
    for arm_id, kind, mode in ARMS:
        total = ORDINARY_TIMESTEPS if mode is None else reset_budget
        overrides = _recipe(total, mode)
        arms.append({
            "id": arm_id,
            "wall_clock_s": WALL_S,
            "panel": "v4",
            "ladder": "fast",
            "overrides": overrides,
            "proposal": _proposal(arm_id, kind, overrides),
        })
    return {
        "note": (
            "14.3c engineering canary. Three matched arms, seed 121, started from "
            "s41c-ctl-d14-s101@99614720. Ordinary, targeted, broad. One seed cannot "
            "promote. No launch until Henry's go."
        ),
        "base_commit": BASE_COMMIT,
        "launch_allowed": False,
        "arms": arms,
    }


def plan_document() -> dict:
    free = ordinary_free_frames()
    reset_budget = reset_timesteps()
    share = forced_share()
    return {
        "ticket": "14.3c",
        "role": "engineering_canary",
        "launch_allowed": False,
        "can_promote": False,
        "seed": SEED,
        "replication_seeds": list(REPLICATION_SEEDS),
        "replication": (
            "14.0b phase 2 signed 5 seeds per arm and labelled every reserved-family "
            "training study exploratory. Those seeds are frozen here and are not launched."
        ),
        "init_run": SHIP,
        "recipe": "s41c delay-14: grow, PFSP p 2, ent 0.0003, the s41c opponent list",
        "archive": ARCHIVE,
        "reset_share": 0.3,
        "reset_burnin": 32,
        "free_learning_frames": free,
        "arms": {
            "ordinary": {
                "id": ARMS[0][0], "reset_mode": None,
                "total_timesteps": ORDINARY_TIMESTEPS, "scored_step": free,
            },
            "targeted": {
                "id": ARMS[1][0], "reset_mode": 0,
                "total_timesteps": reset_budget, "scored_step": reset_budget,
            },
            "broad": {
                "id": ARMS[2][0], "reset_mode": 1,
                "total_timesteps": reset_budget, "scored_step": reset_budget,
            },
        },
        "budget": {
            "batch": BATCH,
            "ordinary_epochs": ORDINARY_TIMESTEPS // BATCH,
            "reset_epochs": reset_budget // BATCH,
            "smoke_agent_steps": SMOKE_AGENT_STEPS,
            "smoke_forced_env_frames": SMOKE_FORCED_ENV_FRAMES,
            "smoke_replay_env_frames": SMOKE_REPLAY_ENV_FRAMES,
            "smoke_resets": SMOKE_RESETS,
            "smoke_ordinary_episodes": SMOKE_ORDINARY,
            "smoke_source": (
                "sum of the cleared console windows in "
                "eval/research/14.3b/box/smoke200/smoke200_on.out"
            ),
            "share_allowance": SHARE_ALLOWANCE,
            "forced_agent_rows_in_smoke": SMOKE_FORCED_ENV_FRAMES * 2,
            "expected_free_at_reset_budget": round(
                reset_budget * (1.0 - SHARE_ALLOWANCE * share)),
            "matched_band": [FREE_LO, FREE_HI],
            "completion": (
                "The reset budget is the smallest whole-epoch count with "
                "epochs * 524288 * (1 - 2 * smoke_share) >= 99614720. Free "
                "agent-frames are the final step minus twice the sum of the "
                "cleared-window reset_forced_frames. An arm is matched when "
                "that count is in [99614720, 102105088]. An arm outside the "
                "band is unmatched: its contrast is not read, and it is not "
                "rerun with a new budget. The stats-ini value is a window "
                "mean. The final scheduled checkpoint is the only one scored."
            ),
        },
        "contrasts": {
            "primary": (
                "targeted minus ordinary, full-match M, equal weight over the eight "
                "s43 families, plain and searched reported separately, ordinary starts"
            ),
            "secondary": (
                "targeted minus broad, the same measurement, a declared secondary contrast"
            ),
            "mechanism": "archive continuations are a mechanism diagnostic",
            "canary_report": (
                "Familiar development opponents may be reported. This canary has no promotion claim."
            ),
        },
        "checkpoint_rule": "final scheduled checkpoint only",
        "wall_clock_s": WALL_S,
    }


def _dump(path: Path, document: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")


def write_files() -> None:
    _dump(SWEEP_PATH, sweep_document())
    _dump(PLAN_PATH, plan_document())


def validate() -> dict:
    """Read the sweep and the plan. Refuse a drift from the frozen canary."""
    sums = smoke_window_sums()
    if round(sums["reset_forced_frames"]) != SMOKE_FORCED_ENV_FRAMES:
        raise SystemExit(
            f"smoke forced frames {sums['reset_forced_frames']} "
            f"differ from the frozen {SMOKE_FORCED_ENV_FRAMES}")
    if round(sums["reset_replay_frames"]) != SMOKE_REPLAY_ENV_FRAMES:
        raise SystemExit("smoke replay frames differ from the frozen sum")
    if round(sums["reset_n"]) != SMOKE_RESETS or round(sums["reset_ordinary_n"]) != SMOKE_ORDINARY:
        raise SystemExit("smoke episode counts differ from the frozen sums")
    if sums["reset_forced_frames_windows"] != 86:
        raise SystemExit(f"smoke windows {sums['reset_forced_frames_windows']} are not 86")
    sweep = json.loads(SWEEP_PATH.read_text(encoding="utf-8"))
    plan = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    expected = sweep_document()
    if sweep != expected:
        raise SystemExit("sweeps/s44.json differs from the frozen canary")
    if plan != plan_document():
        raise SystemExit("eval/research/14.3c/plan.json differs from the frozen canary")
    if sweep.get("launch_allowed") is not False or plan.get("can_promote") is not False:
        raise SystemExit("the canary is marked launchable or promotable")
    raw = SWEEP_PATH.read_text(encoding="utf-8")
    for seed in REPLICATION_SEEDS:
        if f'"base.seed": "{seed}"' in raw:
            raise SystemExit(f"replication seed {seed} is in the canary sweep")
    for arm in sweep["arms"]:
        init = arm["overrides"]["train.init_run"]
        if init != SHIP:
            raise SystemExit(f"{arm['id']} starts from {init}")
        if "s42" in arm["id"] or "s42" in init:
            raise SystemExit(f"{arm['id']} names an s42 continuation")
    one_short = (reset_timesteps() // BATCH - 1) * BATCH
    if one_short * (1.0 - SHARE_ALLOWANCE * forced_share()) >= ordinary_free_frames():
        raise SystemExit("the reset budget is longer than twice the smoke share requires")
    check_table(ROOT / ARCHIVE)
    return sweep


def check_table(path: Path) -> None:
    """The file the trainer reads, against its sidecar and the frozen sha."""
    path = Path(path)
    sidecar = Path(str(path) + ".json")
    if not path.is_file() or not sidecar.is_file():
        raise SystemExit(f"reset table {path} or its sidecar is missing")
    try:
        info = json.loads(sidecar.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"{sidecar.name} is not readable JSON") from exc
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != info.get("sha256") or digest != TABLE_SHA:
        raise SystemExit(
            f"{path.name} sha256 {digest} is not the frozen train table {TABLE_SHA}")
    if info.get("split") != "train" or info.get("entries") != TABLE_ENTRIES:
        raise SystemExit(
            f"{sidecar.name} is not the train split of {TABLE_ENTRIES} entries")


def check_sweep_archives(spec: dict) -> None:
    """Every arm that names a reset table, before a build and before a launch refusal."""
    for arm in spec.get("arms") or []:
        archive = (arm.get("overrides") or {}).get("env.reset_archive")
        if not archive:
            continue
        path = Path(str(archive))
        if not path.is_absolute():
            path = ROOT / path
        check_table(path)


def _elapsed_seconds(token: str) -> float:
    parts = token.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    return float(token)


def _uptime_seconds(token: str) -> float:
    total = 0.0
    for value, unit in re.findall(r"(\d+)(ms|s|m|h)", token):
        scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}[unit]
        total += int(value) * scale
    return total


def _wall_seconds(text: str) -> float:
    elapsed = re.search(
        r"Elapsed \(wall clock\) time \([^)]*\): ([0-9:.]+)", text)
    if elapsed:
        return _elapsed_seconds(elapsed.group(1))
    uptimes = re.findall(r"Uptime\s+([0-9hms ]+)", text)
    if not uptimes:
        raise SystemExit("the log has no wall time")
    return _uptime_seconds(uptimes[-1].strip())


# pufferl.cu saves "%016ld.bin" from global_step, including the last epoch.
CHECKPOINT_NAME = re.compile(r"^(\d{16})\.bin$")
# A console sums only the windows it printed. The last partial window can
# stay unprinted, so the free-frame count is high by at most that window.
WINDOW_NOTE = (
    "console windows may miss a last partial window, "
    "which overstates free frames by at most one window"
)


def checkpoint_step(directory: Path) -> int:
    """The largest checkpoint step in checkpoints/fice/<run_id>/."""
    directory = Path(directory)
    steps = []
    if directory.is_dir():
        for path in directory.iterdir():
            match = CHECKPOINT_NAME.match(path.name)
            if match and path.is_file():
                steps.append(int(match.group(1)))
    if not steps:
        raise SystemExit(f"{directory}: no checkpoint")
    return max(steps)


def measure(path: Path, checkpoint_dir: Path | None = None, step: int | None = None,
            scheduled_step: int | None = None) -> dict:
    """Free agent-frames of a finished console.

    The final step is the largest checkpoint in `checkpoint_dir`, or `step`
    when the caller already has it. It must be the scheduled final step.
    Opponent-swap lines are not that step: s44 prints one every 10,000,000.
    """
    path = Path(path)
    if step is None:
        if checkpoint_dir is None:
            raise SystemExit(f"{path}: measure needs a checkpoint directory or an explicit step")
        step = checkpoint_step(checkpoint_dir)
    if scheduled_step is None:
        scheduled_step = reset_timesteps()
    if step != scheduled_step:
        raise SystemExit(
            f"checkpoint step {step} is not the scheduled final step {scheduled_step}")
    text = path.read_text(encoding="utf-8", errors="replace")
    sums = smoke_window_sums(path)
    forced = round(sums["reset_forced_frames"])
    free = step - 2 * forced
    report = {
        "final_step": step,
        "free_agent_frames": free,
        "replay_frames": round(sums["reset_replay_frames"]),
        "wall_s": _wall_seconds(text),
        "matched": in_band(free),
        "window_note": WINDOW_NOTE,
    }
    print(f"final_step {report['final_step']}")
    print(f"free_agent_frames {report['free_agent_frames']}")
    print(f"replay_frames {report['replay_frames']}")
    print(f"wall_s {report['wall_s']}")
    print(f"matched {str(report['matched']).lower()}")
    print(report["window_note"])
    return report


if __name__ == "__main__":
    import sys
    if "--write" in sys.argv:
        write_files()
    elif "--measure" in sys.argv:
        index = sys.argv.index("--measure")
        console = Path(sys.argv[index + 1])
        directory = None
        if "--checkpoints" in sys.argv:
            directory = Path(sys.argv[sys.argv.index("--checkpoints") + 1])
        elif "--run-id" in sys.argv:
            puffer = ROOT / "third_party" / "PufferLib"
            if "--puffer-root" in sys.argv:
                puffer = Path(sys.argv[sys.argv.index("--puffer-root") + 1])
            run_id = sys.argv[sys.argv.index("--run-id") + 1]
            directory = puffer / "checkpoints" / "fice" / run_id
        explicit = None
        if "--step" in sys.argv:
            explicit = int(sys.argv[sys.argv.index("--step") + 1])
        scheduled = None
        if "--scheduled" in sys.argv:
            scheduled = int(sys.argv[sys.argv.index("--scheduled") + 1])
        measure(console, checkpoint_dir=directory, step=explicit, scheduled_step=scheduled)
    else:
        validate()
        print("14.3c canary ok")
