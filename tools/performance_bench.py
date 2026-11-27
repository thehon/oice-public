#!/usr/bin/env python3
"""14P.0c. Reproducible performance runs.

Three modes share one record: search on a captured corpus, a fixed-step
trainer launch, and a fixed-game pipeline launch. A record stores the
command, the environment, the exit, the timings, the completed work and a
correctness digest. The scorer refuses a speedup when the work is
incomplete, the binary or the config has changed, or the two arms are not
a pair of the same kind. This tool does not rent a machine.
"""
from __future__ import annotations

import argparse
import hashlib
import gzip
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "eval" / "research" / "14P.0c" / "manifest.json"
CORPUS = ROOT / "eval" / "research" / "14P.0c" / "corpus.json"
BENCH = ROOT / "eval" / "research" / "14P.0c" / "corpus.bench"
CAPTURE = ROOT / "eval" / "research" / "14P.0c" / "captures" / "seat0"
SHIP = "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
CHARS = "third_party/FightingICE7.1/data/characters"

# Names the corpus is not allowed to tune on. s39b2 is the reserved family.
# BlackMamba is the held-out boss.
FORBIDDEN = ("BlackMamba", "s39b2")
KINDS = ("kernel", "sampling", "training", "complete_arm")
MODES = ("search", "trainer", "pipeline")

# Production flags, read from the Makefile so a copied profile binary is
# not the reference. env_eval_profile is not used.
FLAG_NAMES = ("ENV_EVAL_CFLAGS", "SEARCH_CFLAGS")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def canonical(payload) -> bytes:
    return (json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n").encode()


def build_flags() -> dict:
    text = (ROOT / "engine" / "Makefile").read_text(encoding="utf-8")
    found = {}
    for line in text.splitlines():
        for name in FLAG_NAMES:
            prefix = name + " :="
            if line.startswith(prefix):
                found[name] = line.split(":=", 1)[1].strip()
    missing = [name for name in FLAG_NAMES if name not in found]
    if missing:
        raise RuntimeError(f"build flags missing from engine/Makefile: {missing}")
    return found


def gpu_present() -> bool:
    if Path("/dev/nvidia0").exists() or Path("/dev/nvidiactl").exists():
        return True
    nvidia = shutil.which("nvidia-smi")
    if nvidia is None:
        return False
    try:
        probe = subprocess.run([nvidia, "-L"], capture_output=True, text=True, timeout=5, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return False
    return probe.returncode == 0 and "GPU" in (probe.stdout or "")


def _forbid(text: str) -> None:
    for name in FORBIDDEN:
        if name in text:
            raise ValueError(f"corpus names {name}, which this bench does not tune on")


def load_corpus(path: Path = CORPUS) -> list[dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = payload.get("rows") if isinstance(payload, dict) else payload
    if not isinstance(rows, list) or not rows:
        raise ValueError("the search corpus is empty")
    _forbid(json.dumps(payload))
    phases, seats, budgets, leads, lengths = set(), set(), set(), set(), set()
    for row in rows:
        for key in ("seat", "phase", "lead", "budget", "length", "obs", "mask",
                    "own_ctrl", "policy_rng"):
            if key not in row:
                raise ValueError(f"a corpus row is missing {key}")
        if row["seat"] not in (0, 1):
            raise ValueError("a corpus seat is not 0 or 1")
        if row["phase"] not in ("warmup", "combat", "terminal"):
            raise ValueError(f"unknown phase {row['phase']}")
        if row["budget"] not in ("full", "half"):
            raise ValueError(f"unknown budget {row['budget']}")
        if int(row["lead"]) not in (0, 1):
            raise ValueError("lead must be 0 or 1")
        mask = row["mask"]
        if not isinstance(mask, list) or len(mask) < 40 or not any(int(bit) for bit in mask):
            raise ValueError("a corpus mask is not a full legal mask")
        if not isinstance(row["obs"], list) or len(row["obs"]) < 200:
            raise ValueError("a corpus observation prefix is not full width")
        if int(row["length"]) < 1:
            raise ValueError("a corpus length is below 1")
        phases.add(row["phase"])
        seats.add(row["seat"])
        budgets.add(row["budget"])
        leads.add(int(row["lead"]))
        lengths.add(int(row["length"]))
    if phases != {"warmup", "combat", "terminal"}:
        raise ValueError("the corpus is missing a phase")
    if seats != {0, 1}:
        raise ValueError("the corpus does not cover both seats")
    if budgets != {"full", "half"}:
        raise ValueError("the corpus does not cover full and half search")
    if 1 not in leads:
        raise ValueError("the corpus has no lead-1 row")
    if len(lengths) < 3:
        raise ValueError("the corpus lengths are not diverse")
    return rows


def output_digest(text: str) -> str:
    """Hash the actions and sums the program wrote. The corpus is not an input."""
    lines = [line for line in text.splitlines() if line.startswith("{")]
    if not lines:
        raise ValueError("the program wrote no output rows")
    return sha256_bytes(("\n".join(lines) + "\n").encode())


def source_hashes() -> dict:
    paths = [
        ROOT / "engine" / "fice_search_impl.h",
        ROOT / "engine" / "Makefile",
        ROOT / "tools" / "performance_bench.py",
    ]
    return {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}


def _record(mode: str, kind: str, command: list[str], *, exit_code, requested: int,
            completed: int, digest: str | None, seconds: float, raw: str,
            binary: Path | None, reason: str | None = None, instrumented: bool = False) -> dict:
    flags = build_flags()
    corpus_hash = sha256_file(CORPUS)
    config = {
        "mode": mode,
        "kind": kind,
        "build_flags": flags,
        "corpus_sha256": corpus_hash,
        "source": source_hashes(),
        "binary": str(binary) if binary else None,
        "binary_sha256": binary_hash(binary),
    }
    return {
        "mode": mode,
        "kind": kind,
        "command": command,
        "env": {"CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES", "")},
        "exit": exit_code,
        "requested": requested,
        "completed": completed,
        "seconds": seconds,
        "digest": digest,
        "raw": raw,
        "reason": reason,
        "config_sha256": sha256_bytes(canonical(config)),
        "config": config,
        "instrumented": bool(instrumented),
    }


def binary_hash(path: Path | None) -> str | None:
    if path is None or not Path(path).is_file():
        return None
    return sha256_file(path)


def _bench_timing(raw: str) -> dict:
    for line in raw.splitlines():
        if not line.startswith("bench_timing "):
            continue
        tokens = line.split()
        return {tokens[i]: tokens[i + 1] for i in range(1, len(tokens) - 1, 2)}
    return {}


def _median(values: list[float]) -> float:
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def search_command(binary: Path) -> list[str]:
    return [str(binary), "--search-bench", str(BENCH)]


def trainer_command() -> list[str]:
    """Fixed-step trainer with the 14P.0b profile on. Not launched without a GPU."""
    return ["./puffer", "train", "--vec.buffer_profile=1", "--train.total_timesteps=256"]


def pipeline_command() -> list[str]:
    """One fixed lockstep game. The search smoke does not launch it."""
    return [
        sys.executable, str(ROOT / "tools/eval_bridge.py"),
        "--games", "1", "--seed", "14", "--rounds", "1", "--round-frames", "400",
        "--port", "37111", "--c1", "ZEN", "--c2", "ZEN", "--per-game-seed",
        "--weights", SHIP,
        "--opponent-weights", "eval/bridge_checkpoints/s32-exp-ship-s94/0000000099614720.bin",
    ]


def run_mode(mode: str, out: Path, *, execute: bool = False, binary: Path | None = None,
             kind: str = "complete_arm", instrumented: bool = False) -> dict:
    """Write one record. Search mode's measurement is ``run_search_pair``."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode}")
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind}")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = load_corpus()
    if mode == "trainer":
        command = trainer_command()
        if not gpu_present():
            record = _record(mode, "training", command, exit_code=None, requested=0,
                             completed=0, digest=None, seconds=0.0, raw="",
                             binary=binary, reason="refused: no GPU", instrumented=instrumented)
            (out / "record.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
            return record
        kind = "training"
    elif mode == "search":
        if binary is None:
            from tools.eval import build_env_eval
            binary = build_env_eval()
        command = search_command(binary)
        kind = kind if kind != "complete_arm" else "kernel"
    else:
        command = pipeline_command()
        kind = kind if kind != "complete_arm" else "complete_arm"
    requested = len(rows) if mode == "search" else 1
    if not execute:
        record = _record(mode, kind, command, exit_code=0, requested=requested,
                         completed=0, digest=None, seconds=0.0,
                         raw="", binary=binary, reason="not launched", instrumented=instrumented)
        (out / "record.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        return record
    started = time.monotonic()
    proc = subprocess.run(command, capture_output=True, text=True, check=False, cwd=ROOT)
    seconds = time.monotonic() - started
    raw = (proc.stdout or "") + (proc.stderr or "")
    completed = requested if proc.returncode == 0 else 0
    digest = output_digest(proc.stdout or "") if proc.returncode == 0 else None
    record = _record(mode, kind, command, exit_code=proc.returncode, requested=requested,
                     completed=completed, digest=digest, seconds=seconds, raw=raw,
                     binary=binary, instrumented=instrumented)
    (out / "record.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    (out / "raw.txt").write_text(raw, encoding="utf-8")
    return record


def run_search_pair(out: Path, *, repeats: int = 2) -> tuple[dict, dict]:
    """Run the production binary against itself in ABAB order.

    Each raw stdout is kept. The record seconds are the median, and the
    digest is the program output. A changed line refuses the pair.
    """
    from tools.eval import build_env_eval
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    binary = build_env_eval()
    command = search_command(binary)
    rows = load_corpus()
    arms: dict[str, list[dict]] = {"A": [], "B": []}
    for repeat in range(repeats):
        for arm in ("A", "B"):
            started = time.monotonic()
            proc = subprocess.run(command, capture_output=True, text=True, check=False, cwd=ROOT)
            seconds = time.monotonic() - started
            raw = (proc.stdout or "") + (proc.stderr or "")
            path = out / f"raw-{arm}{repeat}.txt"
            path.write_text(raw, encoding="utf-8")
            digest = output_digest(proc.stdout or "") if proc.returncode == 0 else None
            arms[arm].append({
                "exit": proc.returncode, "seconds": seconds, "digest": digest,
                "raw_path": str(path), "stdout": proc.stdout or "",
            })
    def pack(arm: str) -> dict:
        runs = arms[arm]
        digests = {item["digest"] for item in runs}
        exits = {item["exit"] for item in runs}
        ok = exits == {0} and len(digests) == 1 and None not in digests
        raw = "".join(Path(item["raw_path"]).read_text(encoding="utf-8") for item in runs)
        seconds = [item["seconds"] for item in runs]
        timing = _bench_timing(raw)
        record = _record(
            "search", "kernel", command, exit_code=0 if ok else 1,
            requested=len(rows), completed=len(rows) if ok else 0,
            digest=next(iter(digests)) if ok else None,
            seconds=_median(seconds) if ok else 0.0, raw=raw, binary=binary,
            reason=None if ok else "search outputs disagreed")
        record["seconds_min"] = min(seconds)
        record["seconds_max"] = max(seconds)
        record["repeats"] = [item["raw_path"] for item in runs]
        record["timing"] = timing
        return record
    before = pack("A")
    after = pack("B")
    (out / "A.json").write_text(json.dumps(before, indent=2, sort_keys=True) + "\n")
    (out / "B.json").write_text(json.dumps(after, indent=2, sort_keys=True) + "\n")
    return before, after


def _stale(record: dict) -> str | None:
    config = record.get("config") or {}
    if config.get("build_flags") != build_flags():
        return "build flags changed"
    if config.get("corpus_sha256") != sha256_file(CORPUS):
        return "corpus changed"
    if config.get("source") != source_hashes():
        return "source changed"
    binary = config.get("binary_sha256")
    # A smoke record has no binary. A recorded hash must still match a file
    # the caller names in config["binary"].
    named = config.get("binary")
    if binary and named and Path(named).is_file() and sha256_file(named) != binary:
        return "binary changed"
    return None


def frozen_reference() -> str | None:
    if not MANIFEST.is_file():
        return None
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    digest = payload.get("reference_digest")
    return digest if isinstance(digest, str) and digest else None


def score_pair(before: dict, after: dict, *, reference: str | None = None) -> dict:
    """Speedup of `after` against `before`. Refusals carry no speedup.

    When `reference` is set, both arms must match that frozen digest. Two
    arms that only agree with each other still fail.
    """
    if bool(before.get("instrumented")) != bool(after.get("instrumented")):
        return {"ok": False, "reason": "instrumented and uninstrumented runs are separate",
                "kind": before.get("kind")}
    if before.get("kind") != after.get("kind") or before.get("kind") not in KINDS:
        return {"ok": False, "reason": "the pair is not one kind", "kind": None}
    if before.get("mode") != after.get("mode"):
        return {"ok": False, "reason": "the pair mixes modes", "kind": before.get("kind")}
    for label, record in (("before", before), ("after", after)):
        if record.get("raw") is None:
            return {"ok": False, "reason": f"{label} dropped its raw output", "kind": record.get("kind")}
        if record.get("exit") != 0 or record.get("reason") == "refused: no GPU":
            return {"ok": False, "reason": f"{label} did not finish", "kind": record.get("kind")}
        requested = record.get("requested")
        if not isinstance(requested, int) or record.get("completed") != requested or requested < 1:
            return {"ok": False, "reason": f"{label} is incomplete", "kind": record.get("kind")}
        if not record.get("digest"):
            return {"ok": False, "reason": f"{label} has no correctness digest", "kind": record.get("kind")}
        stale = _stale(record)
        if stale:
            return {"ok": False, "reason": f"{label}: {stale}", "kind": record.get("kind")}
    if before.get("digest") != after.get("digest"):
        return {"ok": False, "reason": "correctness digests differ", "kind": before.get("kind")}
    if reference is not None and (before.get("digest") != reference or after.get("digest") != reference):
        return {"ok": False, "reason": "digest differs from the frozen reference",
                "kind": before.get("kind")}
    if before.get("config_sha256") != after.get("config_sha256"):
        return {"ok": False, "reason": "config hashes differ", "kind": before.get("kind")}
    base = float(before.get("seconds") or 0.0)
    new = float(after.get("seconds") or 0.0)
    if base <= 0.0 or new <= 0.0:
        return {"ok": False, "reason": "a timing is missing", "kind": before.get("kind")}
    return {
        "ok": True,
        "kind": before["kind"],
        "speedup": base / new,
        "before_s": base,
        "after_s": new,
    }


def smoke() -> None:
    rows = load_corpus()
    if gpu_present():
        raise SystemExit("14P.0c: this smoke expected no GPU and found one")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        trainer = run_mode("trainer", root / "trainer")
        if trainer["reason"] != "refused: no GPU" or trainer["completed"] != 0:
            raise SystemExit(f"14P.0c: trainer mode did not refuse ({trainer})")
        before, after = run_search_pair(root / "search", repeats=2)
        reference = frozen_reference()
        if not reference:
            raise SystemExit("14P.0c: manifest.json has no reference_digest")
        scored = score_pair(before, after, reference=reference)
        if not scored["ok"]:
            raise SystemExit(f"14P.0c: the reference pair was refused ({scored})")
        if not 0.5 <= scored["speedup"] <= 2.0:
            raise SystemExit(f"14P.0c: reference speedup was {scored['speedup']}")
        flipped = dict(after)
        flipped["digest"] = output_digest(after["raw"].replace('"action":', '"action":9', 1)
                                           if '"action":' in after["raw"] else after["raw"] + "\n{")
        if flipped["digest"] == after["digest"] or score_pair(before, flipped)["ok"]:
            raise SystemExit("14P.0c: a changed output still scored")
    timing = before.get("timing") or {}
    print(f"14P.0c smoke ok: {len(rows)} states, speedup {scored['speedup']:.3f}, "
          f"range {before['seconds_min']:.3f}-{before['seconds_max']:.3f}s, "
          f"begin+decide median {timing.get('begin_decide_median_ms', '?')} ms "
          f"p99 {timing.get('begin_decide_p99_ms', '?')} ms, "
          f"replay {timing.get('replay_s', '?')} s, setup {timing.get('setup_s', '?')} s")


def build_captured_corpus() -> None:
    """Regenerate corpus.json and corpus.bench from the captured games.

    Frames are stored once per game. Full is 3,4,16 honest 4. Half is
    3,4,8 honest 4. The ship policy has no recurrent state; each row
    records policy_rng instead.
    """
    import base64
    from bridge.fice import Engine, FiceCtrl
    games = [
        (0, CAPTURE.parent / "ship" / "s32-seat0-p1.json.gz", 14),
        (1, CAPTURE.parent / "ship" / "s40a2-seat1-p2.json.gz", 15),
    ]
    engine = Engine()
    rows = []
    blocks = []
    row_id = 0
    for seat, path, seed in games:
        calls = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))["calls"]
        frames = [call for call in calls if "tick" in call and call.get("wire")]
        by_round = {}
        for call in frames:
            if call.get("decision"):
                by_round.setdefault(int(call.get("round_index") or 0), []).append(call)
        chosen = []
        for decisions in by_round.values():
            specials = [decisions[0], decisions[-1]]
            combat = decisions[1:-1]
            chosen.extend(specials)
            if combat:
                need = max(1, min(len(combat), 40))
                step = max(1, len(combat) // need)
                chosen.extend(combat[::step][:need])
        # About 100 decisions from this game, terminals and warmups kept.
        uniq = []
        seen = set()
        for call in chosen:
            key = (int(call.get("round_index") or 0), call["tick"])
            if key in seen:
                continue
            seen.add(key)
            uniq.append(call)
        if len(uniq) > 100:
            keep = []
            for call in uniq:
                decisions = by_round[int(call.get("round_index") or 0)]
                if call is decisions[0] or call is decisions[-1]:
                    keep.append(call)
            room = 100 - len(keep)
            rest = [call for call in uniq if call not in keep]
            stride = max(1, len(rest) // max(room, 1))
            keep.extend(rest[::stride][:room])
            uniq = keep
        assigned = {}
        for index, call in enumerate(uniq):
            budget = "full" if index % 2 == 0 else "half"
            decisions = by_round[int(call.get("round_index") or 0)]
            if call is decisions[0]:
                phase = "warmup"
            elif call is decisions[-1]:
                phase = "terminal"
            else:
                phase = "combat"
            wire = base64.b64decode(call["wire"])
            ctrl_row = call["ctrl"]
            ctrl = FiceCtrl()
            ctrl.action = int(ctrl_row["action"])
            ctrl.key = int(ctrl_row["key"])
            ctrl.phase = int(ctrl_row["phase"])
            ctrl.action_repeat = int(ctrl_row["action_repeat"])
            ctrl.valid = bool(ctrl_row["valid"])
            obs = [float(value) for value in engine.obs(wire, seat, ctrl)]
            mask = [1 if bit == "1" else 0 for bit in call["mask"]]
            rows.append({
                "id": row_id, "seat": seat, "phase": phase, "lead": 1 if call["tick"] else 0,
                "budget": budget, "length": int(call["tick"]) + 1, "obs": obs, "mask": mask,
                "own_ctrl": {
                    "action": int(ctrl_row["action"]), "key": int(ctrl_row["key"]),
                    "phase": int(ctrl_row["phase"]), "valid": bool(ctrl_row["valid"]),
                },
                "policy_rng": int(call["policy_rng"]),
                "source": str(path.relative_to(ROOT / "eval" / "research" / "14P.0c")),
            })
            assigned[(int(call.get("round_index") or 0), call["tick"], budget)] = row_id
            row_id += 1
        policy_rng = int(by_round[0][0]["policy_rng"])
        lines = [
            f"GAME {seat} 14 4 3 3600 {seed} {policy_rng} {len(frames)}\n",
            f"WEIGHTS {SHIP}\n",
            f"CHARS {CHARS}\n",
            "C1 ZEN\n",
            "C2 ZEN\n",
        ]
        for call in frames:
            key = (int(call.get("round_index") or 0), call["tick"])
            full_id = assigned.get((*key, "full"), -1)
            half_id = assigned.get((*key, "half"), -1)
            lead_full = 0
            lead_half = 0
            if call["tick"] % 4 == 3:
                nxt = (key[0], call["tick"] + 1)
                lead_full = 1 if (*nxt, "full") in assigned else 0
                lead_half = 1 if (*nxt, "half") in assigned else 0
            mask_text = call.get("mask") or ("0" * 42)
            if not call.get("decision"):
                mask_text = "0" * 42
            ctrl_row = call["ctrl"]
            wire_hex = base64.b64decode(call["wire"]).hex()
            lines.append(
                f"F {call['tick']} {int(call.get('own_key') or 0)} "
                f"{int(ctrl_row['action'])} {int(ctrl_row['key'])} {int(ctrl_row['phase'])} "
                f"{1 if ctrl_row['valid'] else 0} {lead_full} {lead_half} "
                f"{1 if full_id >= 0 else 0} {1 if half_id >= 0 else 0} "
                f"{full_id} {half_id} {mask_text} {wire_hex}\n")
        lines.append("END\n")
        blocks.extend(lines)
    if len(rows) < 150:
        raise RuntimeError(f"sampled only {len(rows)} decisions")
    payload = {
        "ticket": "14P.0c",
        "weights": SHIP,
        "note": "The ship policy has no recurrent state. policy_rng is the search RNG at the decision.",
        "rows": rows,
    }
    _forbid(json.dumps({"weights": SHIP, "sources": [row["source"] for row in rows]}))
    CORPUS.write_text(json.dumps(payload) + "\n", encoding="utf-8")
    BENCH.write_text("".join(blocks), encoding="utf-8")
    print(f"wrote {len(rows)} rows, bench {BENCH.stat().st_size} bytes")



def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="14P.0c performance bench.")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--mode", choices=MODES)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--kind", default="complete_arm", choices=KINDS)
    args = parser.parse_args(argv)
    if args.smoke:
        smoke()
        return 0
    if args.mode is None or args.out is None:
        parser.error("--mode and --out are required")
    record = run_mode(args.mode, args.out, execute=args.execute, kind=args.kind)
    print(json.dumps({"mode": record["mode"], "exit": record["exit"], "reason": record["reason"],
                      "completed": record["completed"]}))
    return 0 if record["exit"] in (0, None) else 1


if __name__ == "__main__":
    raise SystemExit(main())
