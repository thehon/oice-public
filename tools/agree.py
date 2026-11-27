#!/usr/bin/env python3
"""F7 Task 30. CPU/GPU action agreement.

The box runs `./puffer eval` with FICE_AGREE set to a path. That writes
one JSON line per decision: observation, mask, argmax action, and whether
the recurrent state resets before the decision. This machine replays the
file through CheckpointPolicy forced to argmax. The bar is the forward
pass. Two different RNGs are not that comparison.

The gated file is the float32 capture, `gpu_actions.jsonl`. Below 99%
stops the phase. The training binary's capture, `gpu_actions_bf16.jsonl`,
is printed and not gated: bf16 near-ties are not a contract bug.

A row whose mask allows exactly one action is stepped, so later rows see
the same recurrent state, and left out of the rate. Forced frames would
otherwise inflate it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BAR = 0.99
ARTIFACT = "gpu_actions.jsonl"
BF16_ARTIFACT = "gpu_actions_bf16.jsonl"


def mask_choices(mask) -> int:
    """How many actions the mask allows. Nonzero entries count."""
    return sum(1 for bit in mask if bit)


def replay(rows: list[dict], act, reset) -> tuple[int, float, int]:
    """act(obs, mask) -> action. reset() is the recurrent-state clear.

    Returns (n, rate, excluded). Singleton masks are excluded from n and
    rate. They are still stepped."""
    if not rows:
        raise SystemExit("stop the phase: CPU/GPU agreement had no actions")
    hit = 0
    scored = 0
    excluded = 0
    for row in rows:
        if row.get("reset"):
            reset()
        got = act(row["obs"], row["mask"])
        if mask_choices(row["mask"]) == 1:
            excluded += 1
            continue
        scored += 1
        if int(got) == int(row["action"]):
            hit += 1
    if scored == 0:
        raise SystemExit("stop the phase: CPU/GPU agreement had no actions")
    return scored, hit / scored, excluded


def _excluded_suffix(excluded: int) -> str:
    return f" excluded={excluded}" if excluded else ""


def report(n: int, rate: float, excluded: int = 0) -> None:
    print(f"CPU/GPU agreement {rate:.4f} n={n}{_excluded_suffix(excluded)}")
    if rate < BAR:
        raise SystemExit(
            f"stop the phase: CPU/GPU action agreement {rate:.4f} on n={n} is below {BAR:.0%}")


def report_bf16(n: int, rate: float, excluded: int = 0) -> None:
    """The training binary's rate. Recorded. No bar."""
    print(
        f"CPU/GPU agreement (bf16, not gated) {rate:.4f} n={n}"
        f"{_excluded_suffix(excluded)}")


def _rows(actions: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in actions.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _with_policy(actions: Path, checkpoint: Path) -> tuple[int, float, int]:
    sys.path.insert(0, str(ROOT))
    from bridge.policy import CheckpointPolicy

    rows = _rows(actions)
    policy = CheckpointPolicy(str(checkpoint))
    try:
        policy.force_argmax()
        return replay(rows, policy.act, policy.reset)
    finally:
        policy.close()


def check(actions: Path, checkpoint: Path) -> None:
    n, rate, excluded = _with_policy(actions, checkpoint)
    report(n, rate, excluded)


def record_bf16(actions: Path, checkpoint: Path) -> None:
    n, rate, excluded = _with_policy(actions, checkpoint)
    report_bf16(n, rate, excluded)


def self_test() -> None:
    rows = [{"reset": 1, "obs": [0.0], "mask": [1, 1], "action": 0} for _ in range(100)]
    n, rate, excluded = replay(rows, lambda obs, mask: 0, lambda: None)
    if n != 100 or rate != 1.0 or excluded != 0:
        raise SystemExit(f"agree self-test: a perfect replay was {rate} n={n} excluded={excluded}")
    # Three forced rows and one real one. The forced actions disagree with
    # the policy; they must not move the rate. n is the one scored row.
    forced = [
        {"reset": 1, "obs": [0.0], "mask": [1, 0, 0], "action": 5},
        {"reset": 0, "obs": [0.0], "mask": [1], "action": 5},
        {"reset": 0, "obs": [0.0], "mask": [0, 1], "action": 5},
        {"reset": 0, "obs": [0.0], "mask": [1, 1], "action": 0},
    ]
    stepped = {"n": 0, "resets": 0}

    def act(obs, mask):
        stepped["n"] += 1
        return 0

    def reset():
        stepped["resets"] += 1

    n, rate, excluded = replay(forced, act, reset)
    if n != 1 or rate != 1.0 or excluded != 3 or stepped["n"] != 4 or stepped["resets"] != 1:
        raise SystemExit(
            "agree self-test: singleton masks scored "
            f"n={n} rate={rate} excluded={excluded} steps={stepped}")
    missed = [dict(row) for row in forced]
    missed[-1]["action"] = 1
    n, rate, excluded = replay(missed, lambda obs, mask: 0, lambda: None)
    if n != 1 or rate != 0.0 or excluded != 3:
        raise SystemExit(
            f"agree self-test: the scored row was not the whole rate ({rate} n={n} excluded={excluded})")
    try:
        report(100, 0.98)
    except SystemExit as exc:
        if "stop the phase" not in str(exc) or "0.9800" not in str(exc):
            raise SystemExit(f"agree self-test: low agreement said {exc}")
    else:
        raise SystemExit("agree self-test: 98% agreement was accepted")
    import io
    buf = io.StringIO()
    old = sys.stdout
    sys.stdout = buf
    try:
        report(1, 1.0, 3)
        report_bf16(100, 0.97)
    finally:
        sys.stdout = old
    text = buf.getvalue().splitlines()
    if text[:1] != ["CPU/GPU agreement 1.0000 n=1 excluded=3"]:
        raise SystemExit(f"agree self-test: excluded count was {text[:1]}")
    if text[1:] != ["CPU/GPU agreement (bf16, not gated) 0.9700 n=100"]:
        raise SystemExit(f"agree self-test: ungated line was {text[1:]}")
    sys.path.insert(0, str(ROOT))
    from bridge.fice import Engine
    engine = Engine()
    if not hasattr(engine._lib, "fice_policy_force_argmax"):
        raise SystemExit("agree self-test: argmax force is not in libfice")
    print("AGREE SELF-TEST ok: below 99% stops the phase")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compare", type=Path, help="gpu_actions.jsonl from the box")
    parser.add_argument("--checkpoint", type=Path, help="the checkpoint the box evaluated")
    parser.add_argument("--ungated", action="store_true",
                        help="print the bf16 rate and do not apply the 99% bar")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.compare or not args.checkpoint:
        parser.error("pass --compare and --checkpoint, or --self-test")
    if args.ungated:
        record_bf16(args.compare, args.checkpoint)
    else:
        check(args.compare, args.checkpoint)


if __name__ == "__main__":
    main()
