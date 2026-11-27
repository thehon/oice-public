#!/usr/bin/env python3
"""F6 Task 3: a tiny, deterministic checkpoint for exercising the harness
itself -- no GPU, no real training. Same fabrication idea as
engine/tests/test_policy.c (F6 Task 1), exposed here so Python-side tools
(tools/eval_match.py's smoke test) can prove milestone-vs-milestone and the
self-vs-self sanity check both work before any real checkpoint exists.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _constant(pattern: str) -> int:
    text = (ROOT / "engine/fice.h").read_text(encoding="utf-8")
    match = re.search(pattern, text)
    if not match:
        raise RuntimeError(f"engine/fice.h has no match for {pattern!r}")
    return int(match.group(1))


def fixture_spec() -> int:
    """The spec fabricated checkpoints carry: the current one, except that v8 (Task 16.10a) is capped at 7. A v8 row
    needs the opponent-reading tracker fed every frame, which the probe and replay tools that load these fixtures
    do not do; v8 is exercised by its own tests (tools/test_read_block.py, the row-replay and parity tests)."""
    return min(obs_spec_version(), 7)


def obs_size() -> int:
    """The row width of the fixture spec. Task 16.1c: v7 (spec 7) is v4 plus the 56-float block, not
    FICE_OBS_SIZE (the v6 row)."""
    version = fixture_spec()
    if version == 8:  # Task 16.10a: v3 plus the 16-float block
        return _constant(r"#define FICE_OBS_V3_SIZE (\d+)") + _constant(r"#define FICE_OBS_READ_W (\d+)")
    if version == 7:
        return _constant(r"#define FICE_OBS_V4_SIZE (\d+)") + _constant(r"#define FICE_OBS_BLOCK_W (\d+)")
    if version == 6:
        return _constant(r"#define FICE_OBS_SIZE (\d+)")
    raise RuntimeError(f"fabricate_checkpoint: no width for obs_spec {version}")


def num_issuable() -> int:
    return _constant(r"#define FICE_NUM_ISSUABLE (\d+)")


def obs_spec_version() -> int:
    text = (ROOT / "engine/OBS_SPEC.md").read_text(encoding="utf-8")
    match = re.search(r"^version:\s*(\d+)", text, re.MULTILINE)
    if not match:
        raise RuntimeError("OBS_SPEC.md has no version: line")
    return int(match.group(1))


def abi_version() -> int:
    return _constant(r"#define FICE_ABI_VERSION (\d+)")


def _align8(n: int) -> int:
    return (n + 7) & ~7


def weight_count(obs: int, hidden: int, layers: int, act_n: int, encoder: str = "linear") -> int:
    """Mirrors engine/fice_policy.c's own (deliberately unexported)
    alignment formula, which itself mirrors puffercpu.c's
    puffernet_weight_count -- restated independently, same as
    engine/tests/test_policy.c does, so this fabricator is not tautological
    against the loader it is meant to exercise.

    mlp adds fc2 (hidden x hidden) and the two LayerNorm vectors after fc1.
    """
    n = 0
    n = _align8(n + hidden * obs)
    if encoder == "mlp":
        n = _align8(n + hidden * hidden)
        n = _align8(n + hidden)
        n = _align8(n + hidden)
    n = _align8(n + (act_n + 1) * hidden)
    for _ in range(layers):
        n = _align8(n + 3 * hidden * hidden)
    return n


def fabricate(bin_path: Path, hidden: int = 16, layers: int = 2, run_id: str = "fabricated",
              sampling: str = "sample", encoder: str = "linear") -> Path:
    """Writes bin_path and its mandatory sidecar (bin_path with .bin ->
    .json). Weights are a fixed, deterministic pattern -- not random and
    not rand(): this is a harness fixture, not a trained policy, and its
    only job is to be a legal, loadable, reproducible architecture.

    sampling defaults to "sample", not "argmax": a real trained checkpoint
    is sampled (pufferl.cu's own sample_logits), and a fixture that always
    plays argmax draws the same match every episode, which is exactly what
    made eval-match-smoke's self-check vacuous -- one match reported n
    times, agreeing with 0.5 for a reason that had nothing to do with the
    harness being correct (prfeedback.md M1).
    """
    if encoder not in ("linear", "mlp"):
        raise ValueError(f"encoder {encoder!r} is not linear or mlp")
    obs, act = obs_size(), num_issuable()
    count = weight_count(obs, hidden, layers, act, encoder)
    with bin_path.open("wb") as f:
        for i in range(count):
            # sin(i * 0.7) rather than a short (i % 13) cycle: a period-13
            # pattern gives one decoder column a systematic edge, so nearly
            # every observation argmaxes (or softmax-peaks) on the same
            # action regardless of obs -- no variety to sample (same fix as
            # engine/tests/test_policy.c's write_weights, prfeedback.md S1).
            f.write(struct.pack("<f", math.sin(i * 0.7) * 0.5))
    sidecar = {
        "obs_size": obs, "hidden_size": hidden, "num_layers": layers, "act_sizes": [act],
        "obs_spec": fixture_spec(),
        "abi": abi_version() + 1 if encoder == "mlp" else abi_version(),
        "sampling": sampling,
        "run_id": run_id, "global_step": 0, "commit": "fabricated",
    }
    if encoder != "linear":
        sidecar["encoder"] = encoder
    json_path = bin_path.with_suffix(".json")
    json_path.write_text(json.dumps(sidecar, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return json_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("bin_path", type=Path)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--run-id", default="fabricated")
    parser.add_argument("--sampling", default="sample", choices=("sample", "argmax"))
    parser.add_argument("--encoder", default="linear", choices=("linear", "mlp"))
    args = parser.parse_args()
    args.bin_path.parent.mkdir(parents=True, exist_ok=True)
    json_path = fabricate(args.bin_path, args.hidden_size, args.num_layers, args.run_id,
                          args.sampling, args.encoder)
    print(f"wrote {args.bin_path} and {json_path}")


if __name__ == "__main__":
    main()
