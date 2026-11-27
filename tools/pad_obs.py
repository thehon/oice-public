#!/usr/bin/env python3
"""Task 9.1f. Pad a frozen member's fc1 so a grow pool can load it.

A v3 row is the first 264 columns of a v5 row. The first layer is
out[o] = sum_i x[i] * W[o * in + i] with no bias, so extending each row
of W with zeros leaves the function unchanged on that prefix. The rest
of the file (fc2, LayerNorm, decoder, MinGRU) is copied as it stands.

stdlib only. The box imports this module; the equivalence check imports
the bridge only when the self-test runs.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import random
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# The same table as obs_width_for_spec (Task 9.1c).
OBS_WIDTH = {2: 210, 3: 264, 4: 516, 5: 728, 6: 784, 7: 572, 8: 280, 9: 752}  # 6: 16.1b; 7: 16.1c; 8: 16.10a (v3 + 16); 9: 18.2a (v3 + 488)

# s3-obsv3-d8-s75's last committed checkpoint. The equivalence check
# pads this file, not a fabricated one.
REAL_RUN = "s3-obsv3-d8-s75"
REAL_STEP = 99614720
EQUIV_STEPS = 512


def obs_width(spec: int) -> int | None:
    return OBS_WIDTH.get(spec)


def align8(n: int) -> int:
    return (n + 7) & ~7


def act_n() -> int:
    text = (ROOT / "engine/fice.h").read_text(encoding="utf-8")
    match = re.search(r"^#define FICE_NUM_ISSUABLE (\d+)\s*$", text, re.M)
    if not match:
        raise SystemExit("pad_obs: engine/fice.h has no FICE_NUM_ISSUABLE")
    return int(match.group(1))


def weight_count(input_dim: int, hidden: int, layers: int, n_act: int, mlp: bool) -> int:
    """fice_weight_count. 8-float alignment after each block."""
    n = align8(hidden * input_dim)
    if mlp:
        n = align8(n + hidden * hidden)
        n = align8(n + hidden)
        n = align8(n + hidden)
    n = align8(n + (n_act + 1) * hidden)
    for _ in range(layers):
        n = align8(n + 3 * hidden * hidden)
    return n


def _whole(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise SystemExit(f"pad_obs: {label} is not an integer")
    return value


def _load_f32(blob: bytes, path: str) -> array.array:
    if len(blob) % 4:
        raise SystemExit(f"pad_obs: {path} is {len(blob)} bytes, not a whole number of floats")
    if sys.byteorder != "little":
        raise SystemExit("pad_obs: weight files are little-endian")
    vals = array.array("f")
    vals.frombytes(blob)
    return vals


def pad(src_bin: str, src_json: str, dst_bin: str, dst_json: str, to_spec: int) -> dict:
    """Write the padded pair. Returns padded_from for the sidecar and the manifest.

    The new sidecar is the old one with obs_spec and obs_size set to the
    target. sort_keys keeps those two keys ahead of padded_from: the C
    loader's first match for a key would otherwise read the source spec.
    """
    to_spec = _whole(to_spec, "to_spec")
    dst_width = obs_width(to_spec)
    if dst_width is None:
        raise SystemExit(f"pad_obs: obs_spec {to_spec} is not 2, 3, 4, 5, 6, 7, 8 or 9")
    if Path(src_bin).resolve() == Path(dst_bin).resolve():
        raise SystemExit(f"pad_obs: refusing to overwrite {src_bin}")
    try:
        side = json.loads(Path(src_json).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"pad_obs: cannot read sidecar {src_json}: {exc}") from exc
    if not isinstance(side, dict):
        raise SystemExit(f"pad_obs: {src_json} is not an object")
    try:
        src_spec = _whole(side["obs_spec"], "obs_spec")
        src_size = _whole(side["obs_size"], "obs_size")
        hidden = _whole(side["hidden_size"], "hidden_size")
        layers = _whole(side["num_layers"], "num_layers")
    except KeyError as exc:
        raise SystemExit(
            f"pad_obs: {src_json} is missing obs_spec, obs_size, hidden_size, or num_layers"
        ) from exc
    if src_spec >= to_spec:
        raise SystemExit(f"pad_obs: obs_spec {src_spec} is not below {to_spec}")
    # Task 16.1c. v7 is v4 plus the hold block at 516. v2 to v4 are its prefixes; v5 and v6 carry the
    # projected present at 516 and are not.
    if to_spec == 7 and src_spec > 4:
        raise SystemExit(f"pad_obs: obs_spec {src_spec} is not a prefix of obs_spec 7 (only 2, 3 and 4 are)")
    # Task 16.10a. v8 is v3 plus the block at 264: only v2 and v3 are its prefixes (v4 puts key history there).
    if to_spec == 8 and src_spec > 3:
        raise SystemExit(f"pad_obs: obs_spec {src_spec} is not a prefix of obs_spec 8 (only 2 and 3 are)")
    # Task 18.2a. v9 is v3 plus the block at 264: the same prefix rule.
    if to_spec == 9 and src_spec > 3:
        raise SystemExit(f"pad_obs: obs_spec {src_spec} is not a prefix of obs_spec 9 (only 2 and 3 are)")
    if to_spec not in (8, 9) and (src_spec == 7 or (src_spec >= 5 and to_spec != 6 and to_spec != 5)):
        raise SystemExit(f"pad_obs: obs_spec {src_spec} cannot be padded to {to_spec}")
    width = obs_width(src_spec)
    if width is None or src_size != width:
        raise SystemExit(
            f"pad_obs: obs_size {src_size} is not the width of obs_spec {src_spec}")
    if hidden <= 0 or layers <= 0:
        raise SystemExit(f"pad_obs: {src_json} hidden_size and num_layers must be positive")
    encoder = side.get("encoder", "linear")
    if not isinstance(encoder, str) or encoder not in ("linear", "mlp"):
        raise SystemExit(f"pad_obs: encoder {encoder!r} is not linear or mlp")
    mlp = encoder == "mlp"
    blob = Path(src_bin).read_bytes()
    acts = side.get("act_sizes") or [act_n()]   # 42 before Task 16.1b, 46 after
    act = _whole(acts[0], "act_sizes[0]")
    need = weight_count(src_size, hidden, layers, act, mlp)
    if len(blob) != need * 4:
        raise SystemExit(
            f"pad_obs: {src_bin} has {len(blob)} bytes, architecture needs {need * 4}")
    src = _load_f32(blob, src_bin)
    dst: array.array = array.array("f")
    for row in range(hidden):
        start = row * src_size
        dst.extend(src[start:start + src_size])
        dst.extend(array.array("f", [0.0]) * (dst_width - src_size))
    if len(dst) != hidden * dst_width:
        raise SystemExit("pad_obs: fc1 row copy did not land on the new width")
    while len(dst) < align8(len(dst)):
        dst.append(0.0)
    dst.extend(src[align8(hidden * src_size):])
    expect = weight_count(dst_width, hidden, layers, act, mlp)
    if len(dst) != expect:
        raise SystemExit(
            f"pad_obs: padded file is {len(dst)} floats, architecture needs {expect}")
    origin = {
        "obs_spec": src_spec,
        "obs_size": src_size,
        "sha256": hashlib.sha256(blob).hexdigest(),
    }
    side["obs_spec"] = to_spec
    side["obs_size"] = dst_width
    side["padded_from"] = origin
    text = json.dumps(side, indent=2, sort_keys=True) + "\n"
    if text.find('"obs_spec"') > text.find('"padded_from"'):
        raise SystemExit("pad_obs: padded_from precedes obs_spec; the loader would read the source")
    if text.find('"obs_size"') > text.find('"padded_from"'):
        raise SystemExit("pad_obs: padded_from precedes obs_size; the loader would read the source")
    Path(dst_bin).parent.mkdir(parents=True, exist_ok=True)
    Path(dst_bin).write_bytes(dst.tobytes())
    Path(dst_json).write_text(text, encoding="utf-8")
    return origin


def _fabricate(input_dim: int, hidden: int, layers: int, mlp: bool) -> array.array:
    n = weight_count(input_dim, hidden, layers, act_n(), mlp)
    return array.array("f", [((i * 17) % 1000) / 100.0 + 0.01 for i in range(n)])


def _mlp_self_test() -> None:
    """Only fc1 grows. The tail after the new alignment is the source tail."""
    hidden, layers = 4, 2
    src_in, dst_in = 264, 728
    src = _fabricate(src_in, hidden, layers, True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src_bin = root / "member.bin"
        src_json = root / "member.json"
        dst_bin = root / "padded.bin"
        dst_json = root / "padded.json"
        src_bin.write_bytes(src.tobytes())
        src_json.write_text(json.dumps({
            "obs_spec": 3, "obs_size": src_in, "hidden_size": hidden,
            "num_layers": layers, "encoder": "mlp", "abi": 3, "sampling": "sample",
            "act_sizes": [act_n()],
        }, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        origin = pad(str(src_bin), str(src_json), str(dst_bin), str(dst_json), 5)
        if origin != {
            "obs_spec": 3, "obs_size": src_in,
            "sha256": hashlib.sha256(src_bin.read_bytes()).hexdigest(),
        }:
            raise SystemExit(f"pad_obs self-test: padded_from was {origin}")
        side = json.loads(dst_json.read_text(encoding="utf-8"))
        if side["obs_spec"] != 5 or side["obs_size"] != dst_in or side["encoder"] != "mlp":
            raise SystemExit(f"pad_obs self-test: padded sidecar was {side}")
        if side["padded_from"] != origin:
            raise SystemExit("pad_obs self-test: sidecar padded_from does not match the return")
        dst = _load_f32(dst_bin.read_bytes(), str(dst_bin))
        for row in range(hidden):
            for col in range(src_in):
                if dst[row * dst_in + col] != src[row * src_in + col]:
                    raise SystemExit(f"pad_obs self-test: fc1 row {row} col {col} changed")
            for col in range(src_in, dst_in):
                if dst[row * dst_in + col] != 0.0:
                    raise SystemExit(f"pad_obs self-test: fc1 row {row} tail col {col} is not zero")
        for index in range(hidden * dst_in, align8(hidden * dst_in)):
            if dst[index] != 0.0:
                raise SystemExit("pad_obs self-test: the new fc1 alignment gap is not zero")
        src_tail = src[align8(hidden * src_in):]
        dst_tail = dst[align8(hidden * dst_in):]
        if list(src_tail) != list(dst_tail):
            raise SystemExit("pad_obs self-test: the blocks after fc1 changed")
        grown = align8(hidden * dst_in) - align8(hidden * src_in)
        if len(dst) - len(src) != grown:
            raise SystemExit(
                f"pad_obs self-test: the file grew by {len(dst) - len(src)} floats, fc1 grew by {grown}")
        try:
            pad(str(src_bin), str(src_json), str(root / "same.bin"), str(root / "same.json"), 3)
        except SystemExit as exc:
            if "not below" not in str(exc):
                raise SystemExit(f"pad_obs self-test: a same-spec pad said {exc}") from exc
        else:
            raise SystemExit("pad_obs self-test: padding to the same spec was accepted")
        wide = dict(json.loads(src_json.read_text(encoding="utf-8")))
        wide["obs_size"] = 200
        bad_json = root / "bad.json"
        bad_json.write_text(json.dumps(wide), encoding="utf-8")
        try:
            pad(str(src_bin), str(bad_json), str(root / "bad.bin"), str(root / "bad.out.json"), 5)
        except SystemExit as exc:
            if "obs_size 200" not in str(exc):
                raise SystemExit(f"pad_obs self-test: a bad width said {exc}") from exc
        else:
            raise SystemExit("pad_obs self-test: a bad width was accepted")
        short = root / "short.bin"
        short.write_bytes(src.tobytes()[:-4])
        try:
            pad(str(short), str(src_json), str(root / "short.out.bin"), str(root / "short.out.json"), 5)
        except SystemExit as exc:
            if "bytes" not in str(exc):
                raise SystemExit(f"pad_obs self-test: a short file said {exc}") from exc
        else:
            raise SystemExit("pad_obs self-test: a short file was accepted")


def _stage_real(dest: Path) -> Path:
    name = f"{REAL_STEP:016d}"
    rel_bin = f"eval/runs/{REAL_RUN}/checkpoints/{name}.bin"
    rel_json = rel_bin[:-4] + ".json"
    proc = subprocess.run(
        ["git", "archive", f"origin/run/{REAL_RUN}", rel_bin, rel_json],
        cwd=ROOT, capture_output=True)
    if proc.returncode != 0:
        detail = proc.stderr.decode(errors="replace").strip()
        raise SystemExit(
            f"pad_obs self-test: could not archive {REAL_RUN}@{REAL_STEP}: {detail}")
    extracted = subprocess.run(["tar", "-x", "-C", str(dest)], input=proc.stdout, capture_output=True)
    if extracted.returncode != 0:
        raise SystemExit(
            f"pad_obs self-test: tar failed: {extracted.stderr.decode(errors='replace').strip()}")
    return dest / rel_bin


def equivalence_self_test() -> float:
    """Padded v5 on random rows, original on the 264-prefix, through libfice.

    512 steps of one recurrent trajectory. Returns the max |logit| gap.
    """
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from bridge.fice import Engine, NUM_ISSUABLE, OBS_SIZE
    from bridge.policy import CheckpointPolicy

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        src_bin = _stage_real(root)
        dst_bin = root / "padded.bin"
        dst_json = root / "padded.json"
        origin = pad(str(src_bin), str(src_bin.with_suffix(".json")), str(dst_bin), str(dst_json), 5)
        if origin["obs_spec"] != 3 or origin["obs_size"] != 264:
            raise SystemExit(f"pad_obs self-test: the real member padded_from was {origin}")
        engine = Engine()
        narrow = CheckpointPolicy(str(src_bin), engine)
        wide = CheckpointPolicy(str(dst_bin), engine)
        if narrow.obs_spec != 3 or wide.obs_spec != 5:
            raise SystemExit(
                f"pad_obs self-test: loaded specs were {narrow.obs_spec} and {wide.obs_spec}")
        narrow.force_argmax()
        wide.force_argmax()
        mask = [1] * NUM_ISSUABLE
        rng = random.Random(1)
        gap = 0.0
        saw_tail = False
        for step in range(EQUIV_STEPS):
            row = [rng.uniform(-1.0, 1.0) for _ in range(OBS_SIZE)]
            if any(value != 0.0 for value in row[264:]):
                saw_tail = True
            narrow_action = narrow.act(row, mask)
            wide_action = wide.act(row, mask)
            if narrow_action != wide_action:
                raise SystemExit(
                    f"pad_obs self-test: step {step} action {narrow_action} != {wide_action}")
            left = narrow.last_logits()
            right = wide.last_logits()
            if len(left) != NUM_ISSUABLE or len(right) != NUM_ISSUABLE:
                raise SystemExit(f"pad_obs self-test: logits were {len(left)} and {len(right)}")
            for index, (a, b) in enumerate(zip(left, right)):
                delta = abs(a - b)
                if delta > gap:
                    gap = delta
                if delta > 1e-5:
                    raise SystemExit(
                        f"pad_obs self-test: step {step} logit {index} differs by {delta}")
        if not saw_tail:
            raise SystemExit("pad_obs self-test: every v5 tail was zero")
        narrow.close()
        wide.close()
    return gap


def self_test() -> None:
    _mlp_self_test()
    gap = equivalence_self_test()
    print(
        "PAD OBS SELF-TEST ok: an mlp member grows only fc1; "
        f"{REAL_RUN}@{REAL_STEP} padded to spec 5 matches on {EQUIV_STEPS} steps, "
        f"max |logit| {gap:.3e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--pad", nargs=3, metavar=("SRC_BIN", "DST_BIN", "TO_SPEC"),
                        help="pad SRC_BIN (sidecar beside it) into DST_BIN; prints padded_from")
    args = parser.parse_args()
    if args.pad:
        src_bin, dst_bin, to_spec = args.pad
        try:
            spec = int(to_spec)
        except ValueError:
            parser.error(f"TO_SPEC {to_spec!r} is not an integer")
        origin = pad(src_bin, src_bin[:-4] + ".json", dst_bin, dst_bin[:-4] + ".json", spec)
        print(json.dumps(origin, sort_keys=True))
        return
    if not args.self_test:
        parser.error("pass --self-test or --pad")
    self_test()


if __name__ == "__main__":
    main()
