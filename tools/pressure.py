"""tal-pressure-v1: the frozen 80-combination pressure family.

The C bot table in engine/fice_bot.c is generated from `combinations()` in
this order. The JSON manifests are immutable inputs: their `sha256` covers
the canonical combination list, and train/validation are disjoint.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

VERSION = "tal-pressure-v1"
VERSION_V2 = "tal-pressure-v2"
VERSION_V3 = "tal-pressure-v3"
ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "engine/pressure/tal-pressure-v1"
MANIFEST_DIR_V2 = ROOT / "engine/pressure/tal-pressure-v2"
MANIFEST_DIR_V3 = ROOT / "engine/pressure/tal-pressure-v3"
CALIBRATION = ROOT / "engine/pressure/calibration.json"

STYLE_ORDER = ("poke", "jump", "whiff", "throw")
STYLE_BASE = {"poke": 10, "jump": 58, "whiff": 74, "throw": 82}
STYLE_COUNT = {"poke": 48, "jump": 16, "whiff": 8, "throw": 8}


def _poke():
    for opener in ("STAND_B", "CROUCH_A", "CROUCH_B"):
        for follow in ("STAND_F_D_DFB", "STAND_D_DB_BB"):
            for distance in (170, 220):
                for wait in (0.0, 0.25):
                    for guard in (0.0, 0.5):
                        yield {"opener": opener, "follow": follow, "range": distance,
                               "p_wait": wait, "p_guard": guard}


def _jump():
    for low, high in ((260, 340), (320, 400)):
        for air in ("AIR_B", "AIR_DB"):
            for delay in (1, 2):
                for back in (0.0, 0.3):
                    yield {"jump_range": [low, high], "air": air,
                           "air_delay": delay, "p_back": back}


def _whiff():
    for hold in (280, 330):
        for margin in (8, 14):
            for punish in ("STAND_FB", "STAND_F_D_DFB"):
                yield {"hold_range": hold, "margin": margin, "punish": punish}


def _throw():
    for guard in (2, 4):
        for window in (150, 200):
            for chance in (0.3, 0.6):
                yield {"guard_decisions": guard, "throw_window": window,
                       "throw_prob": chance}


GENERATORS = {"poke": _poke, "jump": _jump, "whiff": _whiff, "throw": _throw}


def combinations(version: int = 1, calibration: dict | None = None) -> list[dict]:
    if version == 3:
        return _combinations_v3(calibration or load_calibration())
    if version == 2:
        return _combinations_v2(calibration or load_calibration())
    out = []
    for style in STYLE_ORDER:
        base = STYLE_BASE[style]
        rows = list(GENERATORS[style]())
        assert len(rows) == STYLE_COUNT[style]
        for index, params in enumerate(rows):
            out.append({"id": base + index, "style": style, "params": params})
    return out


def _contact(calibration: dict, name: str) -> int:
    entry = calibration["attacks"][name]
    if entry.get("max", -1) < 0:
        raise ValueError(f"calibration has no contact band for {name}")
    return int(entry["max"])


def _air_band(calibration: dict, air: str, delay: int, central: bool) -> list[int]:
    entry = calibration["air"][air][f"delay{delay}"]
    if entry.get("max", -1) < 0:
        raise ValueError(f"calibration has no band for {air} delay {delay}")
    lo, hi = int(entry["min"]), int(entry["max"])
    if not central:
        return [lo, hi]
    quarter = max(1, (hi - lo) // 4)
    return [lo + quarter, hi - quarter]


def _combinations_v2(calibration: dict) -> list[dict]:
    """The same 48/16/8/8 rows and ids as v1, with calibrated distances."""
    v1 = combinations(1)
    poke_max = {opener: _contact(calibration, opener)
                for opener in ("STAND_B", "CROUCH_A", "CROUCH_B")}
    ranges = {opener: sorted({max(0, int(round(0.75 * value))), value})
              for opener, value in poke_max.items()}
    throw_max = _contact(calibration, "THROW_A")
    throw_windows = sorted({max(1, int(round(0.75 * throw_max))), throw_max})
    whiff_max = {name: _contact(calibration, name) for name in ("STAND_FB", "STAND_F_D_DFB")}
    hold = {name: sorted({value, int(round(1.25 * value))}) for name, value in whiff_max.items()}
    out = []
    for item in v1:
        style, params = item["style"], dict(item["params"])
        if style == "poke":
            params["range"] = ranges[params["opener"]][
                0 if params["range"] == 170 else 1]
        elif style == "jump":
            central = params["jump_range"][1] == 400  # second v1 window is central
            params["jump_range"] = _air_band(calibration, params["air"],
                                              params["air_delay"], central)
        elif style == "whiff":
            params["hold_range"] = hold[params["punish"]][
                0 if params["hold_range"] == 280 else 1]
        elif style == "throw":
            params["throw_window"] = throw_windows[
                0 if params["throw_window"] == 150 else 1]
        out.append({"id": item["id"], "style": style, "params": params})
    return out


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def combination_hash(style: str, params: dict) -> str:
    return hashlib.sha256(
        f"{VERSION}:{style}:{canonical(params)}".encode()).hexdigest()


def _manifest(entries: list[dict], split: str) -> dict:
    payload = canonical(entries).encode()
    return {
        "version": VERSION,
        "split": split,
        "sha256": hashlib.sha256(payload).hexdigest(),
        "combinations": entries,
    }


def _combinations_v3(calibration: dict) -> list[dict]:
    """Forecast ids 90-153: v2 poke/jump params, new ids, same order."""
    out = []
    for style, base, count in (("poke", 90, 48), ("jump", 138, 16)):
        rows = [item for item in _combinations_v2(calibration) if item["style"] == style]
        for index, item in enumerate(rows):
            out.append({"id": base + index, "style": style,
                        "params": dict(item["params"])})
    return out


def write_manifests(version: int = 1, directory: Path | None = None) -> tuple[Path, Path]:
    directory = directory or (MANIFEST_DIR_V3 if version == 3
                              else MANIFEST_DIR_V2 if version == 2 else MANIFEST_DIR)
    entries = combinations(version)
    by_style = {style: [item for item in entries if item["style"] == style]
                for style in STYLE_ORDER}
    train, validation = [], []
    for style in STYLE_ORDER:
        ranked = sorted(by_style[style],
                        key=lambda item: combination_hash(style, item["params"]))
        count = len(ranked)
        reserved = (count * 25 + 99) // 100
        validation.extend(ranked[:reserved])
        train.extend(ranked[reserved:])
    directory.mkdir(parents=True, exist_ok=True)
    paths = []
    for split, rows in (("train", train), ("validation", validation)):
        manifest = _manifest(rows, split)
        manifest["version"] = (VERSION_V3 if version == 3
                               else VERSION_V2 if version == 2 else VERSION)
        manifest["prefix"] = (f"tal-pressure-v{version}:" if version > 1
                              else "tal-pressure-v1-expensive:")
        if version == 1:
            manifest["status"] = "superseded"
            manifest["superseded_by"] = VERSION_V2
        path = directory / f"{split}.json"
        path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
        paths.append(path)
    return tuple(paths)


def _known_params(style: str) -> set[str]:
    return {
        "poke": {"opener", "follow", "range", "p_wait", "p_guard"},
        "jump": {"jump_range", "air", "air_delay", "p_back"},
        "whiff": {"hold_range", "margin", "punish"},
        "throw": {"guard_decisions", "throw_window", "throw_prob"},
    }[style]


def _check_params(style: str, params: dict, version: int = 1) -> None:
    if style not in STYLE_ORDER:
        raise ValueError(f"unknown pressure style {style!r}")
    if set(params) != _known_params(style):
        raise ValueError(f"unknown/missing parameters for {style}: {sorted(params)}")
    if version in (2, 3):
        # The calibrated set is checked exactly against combinations(version)
        # by load_manifest; here only reject non-positive distances.
        if any(isinstance(value, (int, float)) and value < 0 for value in params.values()):
            raise ValueError(f"negative parameter for {style}: {params}")
        return
    valid = {
        "poke": (params.get("opener") in ("STAND_B", "CROUCH_A", "CROUCH_B")
                 and params.get("follow") in ("STAND_F_D_DFB", "STAND_D_DB_BB")
                 and params.get("range") in (170, 220)
                 and params.get("p_wait") in (0.0, 0.25)
                 and params.get("p_guard") in (0.0, 0.5)),
        "jump": (tuple(params.get("jump_range", ())) in ((260, 340), (320, 400))
                 and params.get("air") in ("AIR_B", "AIR_DB")
                 and params.get("air_delay") in (1, 2)
                 and params.get("p_back") in (0.0, 0.3)),
        "whiff": (params.get("hold_range") in (280, 330)
                  and params.get("margin") in (8, 14)
                  and params.get("punish") in ("STAND_FB", "STAND_F_D_DFB")),
        "throw": (params.get("guard_decisions") in (2, 4)
                  and params.get("throw_window") in (150, 200)
                  and params.get("throw_prob") in (0.3, 0.6)),
    }[style]
    if not valid:
        raise ValueError(f"out-of-range parameters for {style}: {params}")


def load_manifest(path: Path) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = raw.get("combinations")
    if not isinstance(entries, list):
        raise ValueError("manifest has no combinations list")
    version = (3 if raw.get("version") == VERSION_V3
               else 2 if raw.get("version") == VERSION_V2 else 1)
    if raw.get("version") not in (VERSION, VERSION_V2, VERSION_V3):
        raise ValueError("manifest version is not tal-pressure-v1/v2/v3")
    if hashlib.sha256(canonical(entries).encode()).hexdigest() != raw.get("sha256"):
        raise ValueError(f"manifest hash mismatch: {path}")
    expected = {item["id"]: item for item in combinations(version)}
    seen = set()
    for item in entries:
        style = item.get("style")
        bot_id = item.get("id")
        _check_params(style, item.get("params", {}), version)
        if bot_id not in expected or expected[bot_id]["style"] != style:
            raise ValueError(f"bot id {bot_id} does not match {style}")
        if item["params"] != expected[bot_id]["params"]:
            raise ValueError(f"bot id {bot_id} parameters are not the calibrated set")
        if bot_id in seen:
            raise ValueError(f"duplicate bot id {bot_id}")
        seen.add(bot_id)
    return raw

def load_family(directory: Path | None = None, version: int = 1) -> dict:
    directory = directory or (MANIFEST_DIR_V3 if version == 3
                              else MANIFEST_DIR_V2 if version == 2 else MANIFEST_DIR)
    train = load_manifest(directory / "train.json")
    validation = load_manifest(directory / "validation.json")
    train_ids = {item["id"] for item in train["combinations"]}
    validation_ids = {item["id"] for item in validation["combinations"]}
    overlap = train_ids & validation_ids
    if overlap:
        raise ValueError(f"train/validation overlap: {sorted(overlap)}")
    if train_ids | validation_ids != {item["id"] for item in combinations(version)}:
        raise ValueError("manifests do not cover every pressure id")
    return {"train": train, "validation": validation,
            "train_ids": train_ids, "validation_ids": validation_ids}


def load_calibration(path: Path = CALIBRATION) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def calibrate(chars_dir: Path | None = None) -> dict:
    """Compile and run the engine-direct calibration helper, then write JSON."""
    import subprocess
    import tempfile
    chars = chars_dir or (ROOT / "third_party/FightingICE7.1/data/characters")
    subprocess.run(["make", "-C", str(ROOT / "engine"), "lib"], check=True,
                   stdout=subprocess.DEVNULL)
    with tempfile.TemporaryDirectory(prefix="oice-pressure-cal-") as tmp:
        binary = Path(tmp) / "pressure_calibrate"
        command = [
            "cc", "-std=c11", "-O2", "-I", str(ROOT / "engine"),
            "-I", str(ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/include"),
            str(ROOT / "engine/tests/pressure_calibrate.c"),
            str(ROOT / "engine/build/libfice.a"),
            "-L", str(ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib"),
            "-lraylib", "-lm", "-ldl", "-lpthread", "-o", str(binary),
        ]
        subprocess.run(command, check=True)
        proc = subprocess.run([str(binary), str(chars)], check=True,
                              capture_output=True, text=True)
    import os
    data = json.loads(proc.stdout)
    data["engine_commit"] = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], check=True,
        capture_output=True, text=True).stdout.strip()
    data["dirty"] = bool(subprocess.run(
        ["git", "-C", str(ROOT), "status", "--porcelain", "--", "engine"],
        check=True, capture_output=True, text=True).stdout.strip())
    data["chars"] = str(chars)
    CALIBRATION.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    return data



def action_ids() -> dict[str, int]:
    import re
    text = (ROOT / "engine/fice.h").read_text(encoding="utf-8")
    body = re.search(r"typedef enum \{(.*?)\}\s*FiceAction;", text, re.S).group(1)
    names = re.findall(r"\bFICE_A_[A-Z0-9_]+\b", body)
    ids, value = {}, 0
    for name in names:
        if name in ids:
            raise ValueError(f"duplicate action {name}")
        ids[name.removeprefix("FICE_A_")] = value
        value += 1
    return ids


def _trace_counts(frames: list[dict], params: dict, ids: dict[str, int]) -> dict:
    def frame_action(frame, player="P1"):
        return int(frame[player]["action_id"])
    def hp(frame, player="P2"):
        return int(frame[player]["hp"])
    def damage(a, b):
        return hp(a) > hp(b)
    style = params["style"]
    out = {"openers": 0, "opener_contacts": 0, "follows": 0,
           "cancel_follows": 0, "blind_follows": 0, "follows_landed": 0,
           "jump_takeoffs": 0, "air_attacks": 0, "air_contacts": 0,
           "punishes": 0, "punishes_with_control": 0, "punishes_landed": 0,
           "throws": 0, "throws_landed": 0, "hp_dealt": 0, "hp_taken": 0}
    if not frames:
        return out
    out["hp_dealt"] = hp(frames[0]) - hp(frames[-1])
    out["hp_taken"] = int(frames[0]["P1"]["hp"]) - int(frames[-1]["P1"]["hp"])
    opener = ids.get(params.get("opener", ""), -1)
    follow = ids.get(params.get("follow", ""), -1)
    punish = ids.get(params.get("punish", ""), -1)
    jump_ids = {ids["FOR_JUMP"], ids["BACK_JUMP"]}
    air_ids = {ids[name] for name in ("AIR_B", "AIR_DB")}
    previous = frame_action(frames[0])
    for i, frame in enumerate(frames[1:], 1):
        action = frame_action(frame)
        prev = frame
        before = frames[i - 1]
        if style == "poke" and action == opener and previous != opener:
            out["openers"] += 1
            if any(damage(before, frames[j]) for j in range(i, min(i + 30, len(frames)))):
                out["opener_contacts"] += 1
        if style == "poke" and action == follow and previous != follow:
            out["follows"] += 1
            if previous == opener:
                out["cancel_follows"] += 1
            else:
                out["blind_follows"] += 1
        if style == "jump" and action in jump_ids and previous not in jump_ids:
            out["jump_takeoffs"] += 1
        if style == "jump" and action in air_ids and previous not in air_ids:
            out["air_attacks"] += 1
            if any(damage(before, frames[j]) for j in range(i, min(i + 30, len(frames)))):
                out["air_contacts"] += 1
        if style == "whiff" and action == punish and previous != punish:
            out["punishes"] += 1
            if frame["P2"].get("_extra", {}).get("control", True):
                out["punishes_with_control"] += 1
            if any(damage(before, frames[j]) for j in range(i, min(i + 30, len(frames)))):
                out["punishes_landed"] += 1
        if style == "throw" and action == ids["THROW_A"] and previous != ids["THROW_A"]:
            out["throws"] += 1
            if any(damage(before, frames[j]) for j in range(i, min(i + 30, len(frames)))):
                out["throws_landed"] += 1
        if style == "poke" and action == follow and previous != follow:
            if any(damage(before, frames[j]) for j in range(i, min(i + 30, len(frames)))):
                out["follows_landed"] += 1
        previous = action
    return out


def audit(out_path: Path, *, ids_filter: list[int] | None = None, version: int = 2) -> dict:
    """Run env_eval per id/opponent/seed and aggregate trace counts."""
    import concurrent.futures
    import os
    import subprocess
    import tempfile
    from tools import eval as eval_tool
    binary = eval_tool.build_env_eval()
    action = action_ids()
    combos = [item for item in combinations(version) if ids_filter is None or item["id"] in ids_filter]
    jobs = []
    tmp = Path(tempfile.mkdtemp(prefix="oice-pressure-audit-"))
    for item in combos:
        for opponent in (0, 3, 1):
            for seed in (1, 2, 3):
                jobs.append((item, opponent, seed, tmp / f"{item['id']}-{opponent}-{seed}.json"))
    def run(job):
        item, opponent, seed, trace = job
        command = [str(binary), "--policy", f"bot:{item['id']}", "--bot", str(opponent),
                   "--seat", "0", "--episodes", "1", "--seed", str(seed),
                   "--rounds", "1", "--round-frames", "1800", "--trace", str(trace)]
        environment = os.environ | {"LD_LIBRARY_PATH": str(eval_tool.RAYLIB)}
        proc = subprocess.run(command, cwd=ROOT, capture_output=True, text=True,
                              env=environment)
        if proc.returncode != 0:
            raise RuntimeError(f"audit env_eval failed: {command}\n{proc.stderr}")
        data = json.loads(trace.read_text(encoding="utf-8"))
        frames = [frame for round_frames in data["rounds"] for frame in round_frames]
        return item, opponent, seed, _trace_counts(frames, {"style": item["style"], **item["params"]}, action)
    results = []
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(16, (os.cpu_count() or 4))) as pool:
            for result in pool.map(run, jobs):
                results.append(result)
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    by_id = {}
    for item, opponent, seed, counts in results:
        entry = by_id.setdefault(str(item["id"]), {"style": item["style"],
                                                   "params": item["params"], "opponents": {}})
        entry["opponents"].setdefault(str(opponent), []).append({"seed": seed, **counts})
    checks = {}
    for bot_id, entry in by_id.items():
        style = entry["style"]
        rows = [item for opponent in entry["opponents"].values() for item in opponent]
        def subset(name):
            return entry["opponents"].get(name, [])
        idle = subset("0")
        block = subset("3")
        random = subset("1")
        if style == "poke":
            openers = sum(row["openers"] for row in idle)
            contacts = sum(row["opener_contacts"] for row in idle)
            r_openers = sum(row["openers"] for row in random)
            r_contacts = sum(row["opener_contacts"] for row in random)
            checks[bot_id] = {
                "idle_contact_rate": contacts / openers if openers else None,
                "random_contact_rate": r_contacts / r_openers if r_openers else None,
                "follows": sum(row["follows"] for row in rows),
                "cancel_follows": sum(row["cancel_follows"] for row in rows),
                "blind_follows": sum(row["blind_follows"] for row in rows),
                "block_blind_follows": sum(row["blind_follows"] for row in block),
                "pass": (openers > 0 and contacts / openers >= 0.5
                         and sum(row["blind_follows"] for row in rows) == 0
                         and sum(row["blind_follows"] for row in block) == 0),
            }
        elif style == "jump":
            takeoffs = sum(row["jump_takeoffs"] for row in idle)
            contacts = sum(row["air_contacts"] for row in idle)
            checks[bot_id] = {"idle_takeoffs": takeoffs, "idle_air_contacts": contacts,
                              "idle_contact_rate": contacts / takeoffs if takeoffs else None,
                              "pass": takeoffs > 0 and contacts / takeoffs >= 0.3}
        elif style == "whiff":
            checks[bot_id] = {
                "punishes": sum(row["punishes"] for row in rows),
                "punishes_with_control": sum(row["punishes_with_control"] for row in rows),
                "random_landed": sum(row["punishes_landed"] for row in random),
                "pass": (sum(row["punishes_with_control"] for row in rows) == 0
                         and sum(row["punishes_landed"] for row in random) >= 1),
            }
        else:
            checks[bot_id] = {"idle_throws": sum(row["throws"] for row in idle),
                              "idle_landed": sum(row["throws_landed"] for row in idle),
                              "pass": sum(row["throws_landed"] for row in idle) >= 1}
    report = {"version": f"tal-pressure-v{version}", "calibration_sha256":
              hashlib.sha256(CALIBRATION.read_bytes()).hexdigest(),
              "ids": by_id, "checks": checks}
    Path(out_path).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report

def _main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("calibrate", "manifests", "audit"))
    parser.add_argument("--version", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "calibrate":
        print(json.dumps({"calibration": str(CALIBRATION),
                          "attacks": len(calibrate()["attacks"])}))
    elif args.command == "manifests":
        for path in write_manifests(args.version):
            print(path)
    else:
        audit(args.out or (ROOT / "engine/pressure/audit.json"), version=args.version)


if __name__ == "__main__":
    _main()
