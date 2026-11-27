#!/usr/bin/env python3
"""Compare FiceFrame and pyftg-proto observation builders on F2 recordings."""
import gzip
import json
import struct
import subprocess
import tempfile
from pathlib import Path

from obs_lib import field_name, parse_dump

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ("smoke", "cov_guard_zen_zen", "cov_proj_nez_zen", "cov_rush_garnet_lud", "cov_air_lud_zen", "cov_throw_zen_garnet")
ATTACK = "<10i"
FIGHTER = "<12i4B10i"
PROJECTILE = "<B10i"

def gz_json(path):
    with gzip.open(path, "rt", encoding="utf-8") as f: return json.load(f)

def records(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [record for line in f if "delayed" in (record := json.loads(line))]

def pack_attack(a):
    h = a.get("current_hit_area", {})
    return (h.get("left", 0), h.get("right", 0), h.get("top", 0), h.get("bottom", 0), a.get("speed_x", 0), a.get("speed_y", 0), a.get("active", 0), a.get("current_frame", 0), a.get("hit_damage", 0), a.get("attack_type", 0))

def pack_fighter(f):
    a = f["attack_data"]
    base = (f["hp"], f["energy"], f["left"], f["right"], f["top"], f["bottom"], f["speed_x"], f["speed_y"], f["remaining_frame"], f["hit_count"], f["state"], f["action"], int(f["front"]), int(f["control"]), int(f["hit_confirm"]), int(not a["empty_flag"]))
    wire = struct.pack(FIGHTER, *base, *pack_attack(a))
    for p in f["projectile_attack"]: wire += struct.pack(PROJECTILE, int(not p["empty_flag"]), *pack_attack(p))
    return wire

def proto_wire(calls, frames):
    size = struct.calcsize(FIGHTER) + 3 * struct.calcsize(PROJECTILE)
    out = bytearray()
    for call in calls:
        d = call["delayed"]
        out += struct.pack("<Bii", int(d["empty_flag"]), d["current_frame_number"], frames)
        out += bytes(2 * size) if d["empty_flag"] else pack_fighter(d["character_data"][0]) + pack_fighter(d["character_data"][1])
    return out

def write_keys(fixture, output):
    log = gz_json(fixture / "java_log.json.gz")
    letters = (("key_a", "A"), ("key_b", "B"), ("key_c", "C"), ("key_up", "U"), ("key_down", "D"), ("key_left", "L"), ("key_right", "R"))
    with output.open("w", encoding="utf-8") as f:
        for r, round_frames in enumerate(log["rounds"]):
            for frame in round_frames:
                key = lambda player: "".join(letter for attr, letter in letters if frame[player].get(attr, False)) or "-"
                f.write(f"{r} {frame['current_frame']} {key('P1')} {key('P2')}\n")

def one_fixture(name, golden, expected=None, width=None, pair_prefix=None):
    root = ROOT / "fixtures" / name
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    calls = records(root / "agent_P1.jsonl.gz")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d); keys = d / "keys"; wire = d / "proto"
        write_keys(root, keys); wire.write_bytes(proto_wire(calls, meta["frames"]))
        command = [str(ROOT / "engine/build/obs_dump"), "--replay", "--chars", str(ROOT / "third_party/FightingICE7.1/data/characters"), "--c1", meta["c1"], "--c2", meta["c2"], "--frames", str(meta["frames"]), "--rounds", str(meta["rounds"]), "--keys", str(keys)]
        frame = parse_dump(subprocess.run(command, check=True, text=True, capture_output=True).stdout)
        proto = parse_dump(subprocess.run([
            str(ROOT / "engine/build/obs_dump"), "--proto", str(wire),
            "--chars", str(ROOT / "third_party/FightingICE7.1/data/characters"),
            "--c1", meta["c1"], "--c2", meta["c2"]], check=True, text=True, capture_output=True).stdout)
    if frame.keys() != proto.keys(): raise RuntimeError(f"{name}: caller output keys differ")
    # --proto cannot project. The v5 tail is replay-only, so the two
    # builders are compared on the v4 prefix (or the requested width).
    prefix = pair_prefix if pair_prefix is not None else (width if width is not None else 516)
    for key, left in frame.items():
        right = proto[key]
        if len(left) < prefix or len(right) < prefix:
            raise RuntimeError(f"{name}: frame/proto length {len(left)} vs {len(right)}, need {prefix}")
        if width is None:
            for i, value in enumerate(right[516:]):
                if struct.pack("<f", value) != struct.pack("<f", 0.0):
                    raise RuntimeError(f"{name}: proto tail element {516 + i} ({field_name(516 + i)}) is {value!r}")
        for i, (a, b) in enumerate(zip(left[:prefix], right[:prefix])):
            if struct.pack("<f", a) != struct.pack("<f", b):
                d = calls[key[0]]["delayed"]
                raise RuntimeError(f"{name} R{d['current_round']} F{d['current_frame_number']} element {i} ({field_name(i)}): frame={a!r} proto={b!r}")
    if width is not None:
        frame = {key: values[:width] for key, values in frame.items()}
    saved = [[c, s, list(v)] for (c, s), v in sorted(frame.items()) if c % 50 == 0]
    if expected is not None:
        actual = {(c, s): v for c, s, v in saved}
        for call, seat, vector in expected:
            fresh = actual.get((call, seat))
            if fresh is None: raise RuntimeError(f"{name}: golden call {call}, seat {seat} is absent")
            if len(fresh) != len(vector):
                raise RuntimeError(f"{name} golden call {call} seat {seat}: length {len(fresh)} vs {len(vector)}")
            for i, (a, b) in enumerate(zip(fresh, vector)):
                if struct.pack("<f", a) != struct.pack("<f", b):
                    raise RuntimeError(f"{name} golden call {call} seat {seat} element {i} ({field_name(i)}): fresh={a!r} saved={b!r}")
    return saved if golden else len(frame)

def main():
    import argparse
    parser = argparse.ArgumentParser(); parser.add_argument("--write-golden", action="store_true")
    args = parser.parse_args()
    subprocess.run(["make", "-C", str(ROOT / "engine"), "build/obs_dump"], check=True)
    data, total = {}, 0
    expected = None
    v3_expected = None
    v4_expected = None
    if not args.write_golden:
        with gzip.open(ROOT / "fixtures/obs_golden.json.gz", "rt", encoding="utf-8") as f: expected = json.load(f)
        if expected.get("version") != 5: raise RuntimeError("observation golden spec version is not 5")
        with gzip.open(ROOT / "fixtures/obs_golden_v4.json.gz", "rt", encoding="utf-8") as f: v4_expected = json.load(f)
        if v4_expected.get("version") != 4: raise RuntimeError("observation v4 golden spec version is not 4")
        with gzip.open(ROOT / "fixtures/obs_golden_v3.json.gz", "rt", encoding="utf-8") as f: v3_expected = json.load(f)
        if v3_expected.get("version") != 3: raise RuntimeError("observation v3 golden spec version is not 3")
    for name in FIXTURES:
        result = one_fixture(name, args.write_golden, None if expected is None else expected["vectors"][name])
        if args.write_golden: data[name] = result; total += len(result)
        else: total += result
    if v4_expected is not None:
        # Task 9.1a. Spec 4 is the first 516 floats. The v4 fixture is kept
        # beside the v5 one and is not rewritten by --write-golden.
        v4_total = 0
        for name in FIXTURES:
            vectors = v4_expected["vectors"][name]
            for call, seat, vector in vectors:
                if len(vector) != 516:
                    raise RuntimeError(f"{name} v4 golden call {call} seat {seat}: length {len(vector)}")
            one_fixture(name, False, vectors, width=516)
            v4_total += len(vectors)
        print(f"OBS V4 MATCH {v4_total} vectors")
    if v3_expected is not None:
        # Task 8.6b. Spec 3 is the first 264 floats. The v3 fixture is kept
        # beside the v4 one and is not rewritten by --write-golden.
        v3_total = 0
        for name in FIXTURES:
            vectors = v3_expected["vectors"][name]
            for call, seat, vector in vectors:
                if len(vector) != 264:
                    raise RuntimeError(f"{name} v3 golden call {call} seat {seat}: length {len(vector)}")
            one_fixture(name, False, vectors, width=264)
            v3_total += len(vectors)
        print(f"OBS V3 MATCH {v3_total} vectors")
    if args.write_golden:
        with (ROOT / "fixtures/obs_golden.json.gz").open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
                stream.write(json.dumps({"version": 5, "vectors": data}, separators=(",", ":")).encode())
    print(f"OBS MATCH {total} vectors")
    if not args.write_golden:
        # Task 9.1e. The twin is training's wire projection against
        # fice_proj_obs. Those share one function, so a mismatch is a
        # drift and fails the golden. stderr still names the fields the
        # wire path loses against the frame path; that list is not a failure.
        twin_mismatches = 0
        for name in FIXTURES:
            root = ROOT / "fixtures" / name
            meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
            with tempfile.TemporaryDirectory() as d:
                keys = Path(d) / "keys"
                write_keys(root, keys)
                command = [str(ROOT / "engine/build/obs_dump"), "--proj-twin",
                           "--chars", str(ROOT / "third_party/FightingICE7.1/data/characters"),
                           "--c1", meta["c1"], "--c2", meta["c2"],
                           "--frames", str(meta["frames"]), "--rounds", str(meta["rounds"]),
                           "--keys", str(keys)]
                result = subprocess.run(command, text=True, capture_output=True)
            if result.returncode != 0:
                raise RuntimeError(f"{name} proj-twin failed: {result.stderr.strip()}")
            line = result.stdout.strip()
            print(f"OBS PROJ TWIN {name} {line}")
            for detail in result.stderr.splitlines():
                parts = detail.split()
                if len(parts) >= 6 and parts[0] == "proj-twin":
                    field = int(parts[5])
                    label = field_name(field) if field < 210 else ("proj.valid" if field == 210 else "proj.delay")
                    print(f"OBS PROJ TWIN {name} {detail} ({label})")
            if "mismatches " in line:
                count = int(line.rsplit("mismatches ", 1)[1])
                if count != 0:
                    raise RuntimeError(f"{name} proj-twin mismatches {count}")
                twin_mismatches += count
        print(f"OBS PROJ TWIN mismatches {twin_mismatches}")

if __name__ == "__main__": main()
