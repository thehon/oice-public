#!/usr/bin/env python3
"""Task 16.1b. Pad a 42-wide checkpoint's decoder to the 46-wide action head.

The decoder is one Linear(hidden, act + 1) with no bias: rows 0 to act-1 are the
action logits and row `act` is the value. The four hold actions are new logits 42
to 45, so they go **in front of the value row**; the old value row becomes row 46,
and every tensor after the decoder moves (each block is aligned to 8 floats).
Appending the rows instead would turn the old value row into hold-back's logit.

Two modes:
  masked  rows 42 to 45 are zero and the sidecar says hold_actions false. The net can
          never pick a hold (the C policy ANDs the flag into every mask, and the
          trainer's env sets the seat's mask from the same field). It plays exactly
          like the unpadded file. This is what a pool member from an earlier run gets.
  warm    rows 42 to 45 copy the nearest tap's row (STAND_GUARD 8, CROUCH_GUARD 9,
          FORWARD_WALK 1, CROUCH 4) and hold_actions is true. A warm start then begins
          with each hold at its tap's own probability, not at logit 0 (16.1a item 6:
          zero rows would put 16.6% of s41c's probability on the four holds).

The sidecar gets act_sizes [46], the hold ABI number (FICE_ABI_HOLD, or
FICE_ABI_HOLD_MLP for the mlp encoder) so a loader from before 16.1b refuses it,
hold_actions, and padded_actions_from. Everything else is copied.

`check` plays a masked-padded file and its original through the C policy on
recorded observations and requires the same action, logits and value.

stdlib only except `check`, which needs the bridge.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OLD_ACT = 42
HOLDS = 4
NEW_ACT = OLD_ACT + HOLDS
TAP_ROWS = (8, 9, 1, 4)      # STAND_GUARD, CROUCH_GUARD, FORWARD_WALK, CROUCH


def align8(n: int) -> int:
    return (n + 7) & ~7


def _constant(name: str) -> int:
    text = (ROOT / "engine/fice.h").read_text(encoding="utf-8")
    match = re.search(rf"^#define {name} \(?FICE_ABI_VERSION \+ (\d+)\)?\s*$", text, re.M)
    if not match:
        raise SystemExit(f"pad_actions: engine/fice.h has no {name}")
    return 2 + int(match.group(1))


def abi_hold(mlp: bool) -> int:
    return _constant("FICE_ABI_HOLD_MLP" if mlp else "FICE_ABI_HOLD")


def layout(input_dim: int, hidden: int, layers: int, act: int, mlp: bool) -> dict:
    """Offsets (in floats) of fice_weight_count's blocks."""
    n = align8(hidden * input_dim)
    if mlp:
        n = align8(n + hidden * hidden)
        n = align8(n + hidden)
        n = align8(n + hidden)
    decoder = n
    n = align8(n + (act + 1) * hidden)
    tail = n
    for _ in range(layers):
        n = align8(n + 3 * hidden * hidden)
    return {"decoder": decoder, "tail": tail, "total": n}


def pad_weights(src: array.array, input_dim: int, hidden: int, layers: int, mlp: bool,
                warm: bool) -> array.array:
    old = layout(input_dim, hidden, layers, OLD_ACT, mlp)
    new = layout(input_dim, hidden, layers, NEW_ACT, mlp)
    if len(src) != old["total"]:
        raise SystemExit(f"pad_actions: {len(src)} floats, a 42-wide architecture needs {old['total']}")
    dst = array.array("f", src[:old["decoder"]])
    block = src[old["decoder"]:old["decoder"] + (OLD_ACT + 1) * hidden]
    dst.extend(block[:OLD_ACT * hidden])                               # logit rows 0..41
    for tap in TAP_ROWS:                                               # rows 42..45
        if warm:
            dst.extend(block[tap * hidden:(tap + 1) * hidden])
        else:
            dst.extend(array.array("f", [0.0]) * hidden)
    dst.extend(block[OLD_ACT * hidden:(OLD_ACT + 1) * hidden])         # the value row, now row 46
    dst.extend(array.array("f", [0.0]) * (new["tail"] - len(dst)))     # alignment pad
    dst.extend(src[old["tail"]:old["total"]])                          # every later tensor
    if len(dst) != new["total"]:
        raise SystemExit(f"pad_actions: padded file is {len(dst)} floats, needs {new['total']}")
    return dst


def pad(src_bin: str, src_json: str, dst_bin: str, dst_json: str, mode: str) -> dict:
    if mode not in ("masked", "warm"):
        raise SystemExit("pad_actions: mode is masked or warm")
    if Path(src_bin).resolve() == Path(dst_bin).resolve():
        raise SystemExit(f"pad_actions: refusing to overwrite {src_bin}")
    side = json.loads(Path(src_json).read_text(encoding="utf-8"))
    # A sidecar written before 16.1b has no act_sizes; that is 42 wide.
    if side.get("act_sizes", [OLD_ACT]) != [OLD_ACT]:
        raise SystemExit(f"pad_actions: {src_json} act_sizes {side.get('act_sizes')} is not [{OLD_ACT}]")
    hidden, layers, obs = int(side["hidden_size"]), int(side["num_layers"]), int(side["obs_size"])
    encoder = side.get("encoder", "linear")
    if encoder not in ("linear", "mlp"):
        raise SystemExit(f"pad_actions: encoder {encoder!r} is not linear or mlp")
    mlp = encoder == "mlp"
    blob = Path(src_bin).read_bytes()
    src = array.array("f")
    src.frombytes(blob)
    out = pad_weights(src, obs, hidden, layers, mlp, mode == "warm")
    Path(dst_bin).write_bytes(out.tobytes())
    side = dict(side)
    side["act_sizes"] = [NEW_ACT]
    side["abi"] = abi_hold(mlp)
    side["hold_actions"] = mode == "warm"
    side["padded_actions_from"] = {
        "sha256": hashlib.sha256(blob).hexdigest(), "mode": mode, "tap_rows": list(TAP_ROWS),
        "path": str(src_bin)}
    Path(dst_json).write_text(json.dumps(side, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return side["padded_actions_from"]


def check(src_bin: str, padded_bin: str, observations: list) -> dict:
    """The masked-padded file against its original on the C policy. Same action
    (greedy), same 42 logits, same value, bit for bit."""
    sys.path.insert(0, str(ROOT))
    from bridge.fice import Engine, NUM_ISSUABLE, NUM_MACROS
    import ctypes
    eng = Engine()
    a = eng.policy_load(src_bin)
    b = eng.policy_load(padded_bin)
    for handle in (a, b):
        eng.policy_force_argmax(handle)
    rng_a, rng_b = ctypes.c_uint(1), ctypes.c_uint(1)
    mask = [1] * NUM_MACROS
    same = bad = 0
    worst = 0.0
    for obs in observations:
        ra = eng.policy_act(a, obs, mask, rng_a)
        rb = eng.policy_act(b, obs, mask, rng_b)
        la = eng.policy_last_logits(a, macros=True)
        lb = eng.policy_last_logits(b, macros=True)
        va, vb = eng.policy_last_value(a), eng.policy_last_value(b)
        diff = max([abs(x - y) for x, y in zip(la[:NUM_ISSUABLE], lb[:NUM_ISSUABLE])] + [abs(va - vb)])
        worst = max(worst, diff)
        if ra == rb and ra < NUM_ISSUABLE and diff == 0.0:
            same += 1
        else:
            bad += 1
    eng.policy_free(a)
    eng.policy_free(b)
    return {"states": len(observations), "identical": same, "different": bad, "worst_abs_diff": worst}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    pad_p = sub.add_parser("pad")
    pad_p.add_argument("src_bin")
    pad_p.add_argument("src_json")
    pad_p.add_argument("dst_bin")
    pad_p.add_argument("dst_json")
    pad_p.add_argument("--mode", choices=("masked", "warm"), required=True)
    args = parser.parse_args(argv)
    print(json.dumps(pad(args.src_bin, args.src_json, args.dst_bin, args.dst_json, args.mode), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
