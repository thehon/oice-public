#!/usr/bin/env python3
"""Task 16.11c. One frozen uniform checkpoint average.

The reviewer supplies an ordered member list (a JSON file) and a destination. The tool validates the members and
writes one new actor export: a little-endian float32 `.bin` that is the elementwise mean of the members, its sidecar,
and a record of what went into it. It evaluates nothing and chooses nothing: membership, the destination name and any
comparison against the members are the reviewer's.

    {"schema_version": 1, "kind": "checkpoint_average", "run_id": "avg-example",
     "members": [{"weights": "eval/.../0000000090000000.bin", "weights_sha256": "<hex>"}, ...]}

    average_checkpoints.py MEMBERS.json DEST.bin

A member is accepted only if its hash is the one the list names, its sidecar is the validated shape the loader reads,
its file is exactly the size its architecture needs and every float is finite, and it shares with every other member
the whole layout contract: every sidecar key except the run's own (`run_id`, `global_step`, `commit`) must be
identical (abi, architecture, observation, action and sampling contracts, encoder, hold actions). The members must
come from one run (same `run_id`, and the same `commit`) unless the list says `"provenance": "declared_mixed"`.
Members that were padded (`padded_from`) are refused: average first, then pad.

The mean is accumulated per element in float64, in the listed order, divided by the member count and cast to float32
once, so the result does not depend on anything but the list. The sidecar copies the contract keys and carries
`averaged_from` (the method, each member's path, hashes, run and step); the record `DEST.average.json` adds the output
hashes, which a sidecar cannot hold about itself. The destination, its sidecar and its record must not exist
and must not be any member's file. Nothing here touches a source path.
"""
from __future__ import annotations

import argparse
import array
import hashlib
import json
import math
import os
import sys
from pathlib import Path

if __package__:
    from .pad_obs import weight_count
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from tools.pad_obs import weight_count

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = 1
KIND = "checkpoint_average"
METHOD = "uniform_elementwise_mean"
ACCUMULATION = "float64 sum in member order, divided by the member count, cast to float32 once"
RUN_KEYS = ("run_id", "global_step", "commit")
CONTRACT_REQUIRED = ("obs_size", "hidden_size", "num_layers", "act_sizes", "obs_spec", "abi", "sampling")
LIST_KEYS = ("schema_version", "kind", "run_id", "members")
OPTIONAL_LIST_KEYS = ("provenance",)
MEMBER_KEYS = ("weights", "weights_sha256")


class AverageRefused(ValueError):
    """The member list, a member or the destination is not acceptable."""


def sha256_bytes(blob):
    return hashlib.sha256(blob).hexdigest()


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def check_list(spec):
    if not isinstance(spec, dict) or not set(LIST_KEYS) <= set(spec) <= set(LIST_KEYS + OPTIONAL_LIST_KEYS):
        raise AverageRefused(f"the member list must have the keys {list(LIST_KEYS)} (and optionally "
                             f"{list(OPTIONAL_LIST_KEYS)})")
    if spec["schema_version"] != SCHEMA_VERSION or spec["kind"] != KIND:
        raise AverageRefused("schema_version/kind do not name a checkpoint_average list, schema 1")
    if not isinstance(spec["run_id"], str) or not spec["run_id"] or "/" in spec["run_id"]:
        raise AverageRefused("run_id must be a plain nonempty name")
    if spec.get("provenance", "same_run") not in ("same_run", "declared_mixed"):
        raise AverageRefused("provenance must be same_run or declared_mixed")
    members = spec["members"]
    if not isinstance(members, list) or len(members) < 2:
        raise AverageRefused("an average needs at least two members")
    seen = set()
    for index, member in enumerate(members):
        if not isinstance(member, dict) or set(member) != set(MEMBER_KEYS):
            raise AverageRefused(f"members[{index}] must have exactly {list(MEMBER_KEYS)}")
        digest = member["weights_sha256"]
        if not isinstance(digest, str) or len(digest) != 64 or set(digest) - set("0123456789abcdef"):
            raise AverageRefused(f"members[{index}].weights_sha256 is not a lowercase sha256")
        key = str(_resolve(member["weights"]).resolve())
        if key in seen:
            raise AverageRefused(f"members[{index}] repeats {member['weights']}")
        seen.add(key)
    return spec


def load_member(member, index):
    """One member read and checked on its own. Returns its parts."""
    path = _resolve(member["weights"])
    if not path.is_file():
        raise AverageRefused(f"member {index}: missing {member['weights']}")
    blob = path.read_bytes()
    if sha256_bytes(blob) != member["weights_sha256"]:
        raise AverageRefused(f"member {index}: {member['weights']} does not hash to the list's sha256")
    side_path = path.with_suffix(".json")
    if not side_path.is_file():
        raise AverageRefused(f"member {index}: no sidecar beside {member['weights']}")
    try:
        side = json.loads(side_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AverageRefused(f"member {index}: sidecar is not JSON: {exc}") from exc
    if not isinstance(side, dict):
        raise AverageRefused(f"member {index}: sidecar is not an object")
    missing = [k for k in CONTRACT_REQUIRED if k not in side]
    if missing:
        raise AverageRefused(f"member {index}: sidecar lacks {', '.join(missing)}")
    for key in ("obs_size", "hidden_size", "num_layers", "obs_spec", "abi"):
        if not _is_int(side[key]):
            raise AverageRefused(f"member {index}: sidecar {key} must be an integer")
    acts = side["act_sizes"]
    if not isinstance(acts, list) or len(acts) != 1 or not _is_int(acts[0]):
        raise AverageRefused(f"member {index}: act_sizes must be a one-element integer list")
    if side["sampling"] not in ("argmax", "sample"):
        raise AverageRefused(f"member {index}: sampling must be argmax or sample")
    if "padded_from" in side:
        raise AverageRefused(f"member {index}: padded members are refused; average first, then pad")
    encoder = side.get("encoder", "linear")
    if encoder not in ("linear", "mlp"):
        raise AverageRefused(f"member {index}: encoder {encoder!r} is not linear or mlp")
    need = weight_count(side["obs_size"], side["hidden_size"], side["num_layers"], acts[0], encoder == "mlp") * 4
    if len(blob) != need:
        raise AverageRefused(f"member {index}: {len(blob)} bytes, the architecture needs {need}")
    if sys.byteorder != "little":
        raise AverageRefused("weight files are little-endian")
    floats = array.array("f")
    floats.frombytes(blob)
    for position, value in enumerate(floats):
        if not math.isfinite(value):
            raise AverageRefused(f"member {index}: float {position} is not finite (a corrupted payload)")
    return {"path": path, "side_path": side_path, "sidecar": side, "floats": floats,
            "weights_sha256": member["weights_sha256"], "sidecar_sha256": sha256_bytes(side_path.read_bytes())}


def check_contract(members, provenance):
    """Every member shares the whole contract and, unless declared mixed, one run. Returns the contract keys."""
    first = members[0]["sidecar"]
    contract = {k: v for k, v in first.items() if k not in RUN_KEYS}
    for index, member in enumerate(members[1:], 1):
        other = {k: v for k, v in member["sidecar"].items() if k not in RUN_KEYS}
        if other != contract:
            differing = sorted(k for k in set(contract) | set(other) if contract.get(k) != other.get(k))
            raise AverageRefused(f"member {index} differs from member 0 in the contract: {', '.join(differing)}")
    if provenance == "same_run":
        for key in ("run_id", "commit"):
            values = {m["sidecar"].get(key) for m in members}
            if len(values) != 1:
                raise AverageRefused(f"members come from more than one {key} ({sorted(map(str, values))}); "
                                     "say \"provenance\": \"declared_mixed\" if that is intended")
    return contract


def mean(members):
    """The uniform elementwise mean, accumulated in member order in float64 and cast once."""
    count = len(members)
    out = array.array("f")
    columns = [m["floats"] for m in members]
    for values in zip(*columns):
        total = 0.0
        for value in values:
            total += value
        out.append(total / count)
    return out


def destination_paths(dest):
    dest = Path(dest)
    if dest.suffix != ".bin":
        raise AverageRefused("the destination must end in .bin")
    return dest, dest.with_suffix(".json"), dest.with_suffix(".average.json")


def build(spec, dest):
    """Validate, average and write. Returns the record that is also written beside the destination."""
    check_list(spec)
    paths = destination_paths(dest)
    members = [load_member(m, i) for i, m in enumerate(spec["members"])]
    contract = check_contract(members, spec.get("provenance", "same_run"))
    sources = {str(p.resolve()) for m in members for p in (m["path"], m["side_path"])}
    for path in paths:
        if path.exists() or path.is_symlink():
            raise AverageRefused(f"refusing: {path} already exists")
        if str(path.resolve()) in sources:
            raise AverageRefused(f"refusing: {path} is a member's own file")
    averaged = mean(members)
    blob = averaged.tobytes()
    expected = weight_count(contract["obs_size"], contract["hidden_size"], contract["num_layers"],
                            contract["act_sizes"][0], contract.get("encoder", "linear") == "mlp") * 4
    if len(blob) != expected:
        raise AverageRefused("internal: the averaged file is not the architecture's size")
    last = members[-1]["sidecar"]
    sidecar = dict(contract)
    sidecar.update({
        "run_id": spec["run_id"], "global_step": last.get("global_step", 0), "commit": last.get("commit", "unknown"),
        "averaged_from": {
            "method": METHOD, "accumulation": ACCUMULATION, "count": len(members),
            "provenance": spec.get("provenance", "same_run"),
            "members": [{"weights": str(m["path"].relative_to(ROOT)) if m["path"].is_relative_to(ROOT)
                         else str(m["path"]), "weights_sha256": m["weights_sha256"],
                         "sidecar_sha256": m["sidecar_sha256"], "member_run": m["sidecar"].get("run_id"),
                         "member_step": m["sidecar"].get("global_step"), "member_commit": m["sidecar"].get("commit")}
                        for m in members]}})
    side_text = json.dumps(sidecar, indent=2, sort_keys=True) + "\n"
    record = {"kind": "checkpoint_average_record", "run_id": spec["run_id"], "method": METHOD,
              "accumulation": ACCUMULATION, "members": sidecar["averaged_from"]["members"],
              "output": {"weights": str(paths[0]), "weights_sha256": sha256_bytes(blob), "bytes": len(blob),
                         "sidecar": str(paths[1]), "sidecar_sha256": sha256_bytes(side_text.encode())},
              "contract": contract}
    paths[0].parent.mkdir(parents=True, exist_ok=True)
    tmp = [p.with_name(p.name + ".tmp") for p in paths]
    try:
        tmp[0].write_bytes(blob)
        tmp[1].write_text(side_text, encoding="utf-8")
        tmp[2].write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        for src, final in zip(tmp, paths):
            os.link(src, final)  # fails if the destination appeared meanwhile: never overwrites
    finally:
        for src in tmp:
            src.unlink(missing_ok=True)
    if sha256_bytes(paths[0].read_bytes()) != record["output"]["weights_sha256"]:
        raise AverageRefused("the written file does not hash to the record")
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("members")
    parser.add_argument("dest")
    args = parser.parse_args(argv)
    try:
        record = build(json.loads(Path(args.members).read_text(encoding="utf-8")), args.dest)
    except (AverageRefused, OSError, ValueError) as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(record["output"], indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
