#!/usr/bin/env python3
"""14P.4e Part 3a. One simulator cell, scored like a bridge cell.

Plays checkpoint against checkpoint through the env_eval binary tools/eval.py
builds (the ship search object). Search, when asked for, is on --weights
only. --seat 1 puts those weights on seat 1. The opponent model is that
same checkpoint, which is the ship default.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from eval import ENV_EVAL_CFLAGS, FIELDS, compile_env_eval  # noqa: E402
from bridge_scoring import score_rounds  # noqa: E402

BINARY = ROOT / "engine/build/env_eval"
SEARCH_OBJECT = ROOT / "engine/build/pic_fice_search_eval.o"
RAYLIB = ROOT / "third_party/PufferLib/raylib-5.5_linux_amd64/lib"
SOURCES = (
    ROOT / "engine/tests/env_eval.c",
    ROOT / "engine/fice_policy.c",
    ROOT / "engine/fice_wire.c",
    ROOT / "engine/fice_search_impl.h",
    ROOT / "env/ocean/fice/fice.h",
    SEARCH_OBJECT,
)
ROUNDS = 3
NUM_ISSUABLE = 42  # macro ids at or above this are the four hold actions (FICE_NUM_ISSUABLE)
ROUND_FRAMES = 3600


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_binary() -> Path:
    """Reuse tools/eval.py's env_eval. Make keeps the search object; the
    binary is rebuilt when one of its sources is newer."""
    subprocess.run(["make", "-C", "engine", "build/pic_fice_search_eval.o"], cwd=ROOT, check=True)
    if BINARY.is_file():
        built = BINARY.stat().st_mtime_ns
        if all(path.is_file() and built >= path.stat().st_mtime_ns for path in SOURCES):
            return BINARY
    return compile_env_eval(BINARY)


def command(binary: Path, weights: Path, opponent: Path, episodes: int, seed: int, seat: int,
            search: str | None, honest: int | None, threads: int | None, lead: int | None,
            extend: str | None = None, guard: str | None = None, guard_margin: int = 0,
            guard_log: Path | None = None, trace: Path | None = None, trace_episodes: int = 0,
            search_guard: int = 0, search_crn: int = 0, search_deadline_ms: float = 0.0,
            search_timing: int = 0, dfb_table: Path | None = None, read_scope: str = "match",
            parallel_games: int | None = None) -> list[str]:
    argv = [str(binary), "--policy", "checkpoint",
            "--weights", str(weights), "--opponent-weights", str(opponent),
            "--episodes", str(episodes), "--seed", str(seed), "--seat", str(seat),
            "--c1", "ZEN", "--c2", "ZEN",
            "--rounds", str(ROUNDS), "--round-frames", str(ROUND_FRAMES),
            "--delay", "14", "--action-repeat", "4", "--policy-cadence", "frame",
            "--print-rounds"]
    if read_scope != "match":
        argv += ["--read-scope", read_scope]
    if parallel_games is not None:
        argv += ["--parallel-games", str(parallel_games)]
    if search is not None:
        argv += ["--search", search, "--honest", str(honest),
                 "--search-threads", str(threads), "--search-lead", str(lead)]
    if extend is not None:
        argv += ["--search-extend", extend]
    if search_guard or search_crn:
        argv += ["--search-guard", str(search_guard), "--search-crn", str(search_crn)]
    if search_deadline_ms:
        argv += ["--search-deadline-ms", str(search_deadline_ms)]
    if search_timing:
        argv += ["--search-timing", "1"]
    if dfb_table is not None:
        argv += ["--search-dfb", "1", "--dfb-table", str(dfb_table)]
    if guard is not None:
        argv += ["--guard-wrapper", guard, "--guard-range-margin", str(guard_margin),
                 "--guard-log", str(guard_log)]
    if trace is not None and trace_episodes > 0:
        argv += ["--trace", str(trace), "--trace-episodes", str(trace_episodes)]
    return argv


def parse_cadence(text: str) -> dict:
    """18.1c. env_eval prints one `cadence_mode seat0 X seat1 Y use_live_control Z` line when any seat is cc. Absent
    means every seat is repeat, and the header stays as it was."""
    for line in text.splitlines():
        if line.startswith("cadence_mode "):
            f = line.split()
            if len(f) != 7 or f[1] != "seat0" or f[3] != "seat1" or f[5] != "use_live_control":
                raise SystemExit(f"eval_cell: unreadable cadence line {line!r}")
            return {"cadence_mode": {"seat0": f[2], "seat1": f[4], "use_live_control": int(f[6])}}
    return {}


def parse_header(line: str) -> dict:
    fields = line.split()
    if not fields or fields[0] != "HEADER" or len(fields) < 12:
        raise SystemExit(f"eval_cell: no HEADER from env_eval: {line!r}")
    header = {
        "rounds": int(fields[1]),
        "round_frames": int(fields[2]),
        "delay": int(fields[3]),
        "action_repeat": int(fields[4]),
        "c1": fields[5],
        "c2": fields[6],
        "seed": int(fields[7]),
        "seat": int(fields[8]),
        "cadence": fields[9],
        "search": None,
    }
    if fields[10] != "search":
        raise SystemExit(f"eval_cell: HEADER has no search token: {line!r}")
    if fields[11] == "off":
        return header
    search = {
        "k": int(fields[11]),
        "n": int(fields[12]),
        "h": int(fields[13]),
        "threads": int(fields[15]),
        "honest": None,
        "lead": 0,
    }
    if fields[14] != "threads":
        raise SystemExit(f"eval_cell: HEADER has no threads token: {line!r}")
    rest = fields[16:]
    if rest[:1] == ["honest"]:
        search["honest"] = int(rest[1])
        rest = rest[2:]
    if rest[:1] == ["proto"]:
        rest = rest[1:]
    if rest[:1] == ["lead"]:
        search["lead"] = int(rest[1])
        rest = rest[2:]
    if rest[:1] == ["threat"]:
        search["threat"] = int(rest[1])
    header["search"] = search
    return header


def _episode(line: str) -> dict:
    values = line.split()
    if len(values) != len(FIELDS):
        raise SystemExit(f"eval_cell: unreadable episode line: {line!r}")
    record = dict(zip(FIELDS, values))
    record["hp_diff"] = int(record["hp_diff"])
    record["hp_diff_sum"] = int(record["hp_diff_sum"])
    record["episode_length"] = float(record["episode_length"])
    return record


def _rounds(line: str) -> list[dict]:
    values = line.split()
    if not values or values[0] != "ROUNDS" or (len(values) - 1) % 3 != 0:
        raise SystemExit(f"eval_cell: unreadable round line: {line!r}")
    records = []
    numbers = [int(token) for token in values[1:]]
    for index in range(0, len(numbers), 3):
        hp0, hp1, frames = numbers[index:index + 3]
        if frames < 0:
            raise SystemExit(f"eval_cell: round {index // 3} length {frames}")
        records.append({
            "round_index": index // 3,
            "remaining_hps": [hp0, hp1],
            "elapsed_frames": frames,
        })
    if len(records) != ROUNDS:
        raise SystemExit(f"eval_cell: {len(records)} rounds, expected {ROUNDS}")
    return records


def rows_from_stdout(text: str, seat: int) -> tuple[dict, list[dict]]:
    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        raise SystemExit("eval_cell: env_eval printed nothing")
    header = parse_header(lines[0])
    rows = []
    index = 1
    while index < len(lines):
        if (lines[index].startswith("LEAD ") or lines[index].startswith("WORK ")
                or lines[index].startswith("THREAT ")
                or lines[index].startswith("GUARD ") or lines[index].startswith("DEADLINE ")
                or lines[index].startswith("DFB ") or lines[index].startswith("cadence_mode ")):
            index += 1
            continue
        episode = _episode(lines[index])
        index += 1
        if index >= len(lines) or not lines[index].startswith("ROUNDS "):
            raise SystemExit("eval_cell: episode line without a ROUNDS line")
        round_results = _rounds(lines[index])
        index += 1
        scored = score_rounds(round_results, self_index=seat, expected_rounds=ROUNDS)
        if scored["hp_diff_sum"] != episode["hp_diff_sum"]:
            raise SystemExit(
                f"eval_cell: round margins {scored['hp_diff_sum']} "
                f"against episode {episode['hp_diff_sum']}")
        rows.append({
            "round_results": round_results,
            "self_index": seat,
            "hp_diff": episode["hp_diff"],
            "hp_diff_sum": episode["hp_diff_sum"],
            "episode_length": episode["episode_length"],
        })
    return header, rows


def parse_guard(text: str) -> dict | None:
    """16.5. The GUARD line env_eval prints when --search-guard or --search-crn is on."""
    for line in text.splitlines():
        if not line.startswith("GUARD "):
            continue
        fields = line.split()
        if len(fields) != 15:
            raise SystemExit(f"eval_cell: unreadable guard line: {line!r}")
        out = {"guard": int(fields[2]), "crn": int(fields[4]), "decisions": int(fields[6]),
               "candidates": int(fields[8]), "chosen": int(fields[10]), "gap_sum": int(fields[12]),
               "gap_n": int(fields[14])}
        out["guard_share"] = out["chosen"] / out["decisions"] if out["decisions"] else None
        return out
    return None


def parse_deadline(text: str) -> dict | None:
    """16.8. The DEADLINE line env_eval prints when --search-deadline-ms is on."""
    for line in text.splitlines():
        if line.startswith("DEADLINE "):
            f = line.split()
            if len(f) != 11:
                raise SystemExit(f"eval_cell: unreadable deadline line: {line!r}")
            out = {"ms": float(f[2]), "decisions": int(f[4]), "cut": int(f[6]), "none": int(f[8]),
                   "rounds": int(f[10])}
            out["cut_share"] = out["cut"] / out["decisions"] if out["decisions"] else None
            return out
    return None


def parse_dfb(text: str) -> dict | None:
    """16.9. The DFB line env_eval prints when --search-dfb is on."""
    for line in text.splitlines():
        if line.startswith("DFB "):
            f = line.split()
            if len(f) != 5:
                raise SystemExit(f"eval_cell: unreadable dfb line: {line!r}")
            return {"checked": int(f[2]), "fired": int(f[4])}
    return None


def parse_work(text: str) -> dict | None:
    for line in text.splitlines():
        if not line.startswith("WORK "):
            continue
        fields = line.split()
        if len(fields) != 13:
            raise SystemExit(f"eval_cell: unreadable work line: {line!r}")
        return {
            "frames": int(fields[2]),
            "forwards": int(fields[4]),
            "extended": int(fields[6]),
            "decisions": int(fields[8]),
            "endpoint_sum": int(fields[10]),
            "fallbacks": int(fields[12]),
        }
    return None


def detect(trace_dir: Path, seat: int, episodes: int) -> dict:
    """Task 16.2. The 16.0a detector over the first `episodes` traced games of the cell, for our seat, plus
    the share of our decisions that were a hold action (macro id >= FICE_NUM_ISSUABLE). The traces are 26 MB
    a game, so they are read here and removed; detector.json keeps the summed counts."""
    import shutil
    from tools import guard_metrics
    motions = guard_metrics.load_motions()
    total = guard_metrics.new_counts()
    decisions = holds = 0
    paths = sorted(trace_dir.glob("t*.json"))
    if len(paths) != episodes:
        raise SystemExit(f"eval_cell: {len(paths)} traces, expected {episodes}")
    for path in paths:
        log = guard_metrics.load_json_auto(path)
        counts, kind, detail = guard_metrics.analyse_log(log, seat, motions)
        if kind != "logged":
            raise SystemExit(f"eval_cell: trace {path.name} control is {kind}: {detail}")
        guard_metrics.merge(total, counts)
        key = "P1" if seat == 0 else "P2"
        for frames in log["rounds"]:
            for frame in frames:
                decision = frame.get("_decision")
                if decision is not None and decision.get(key) is not None:
                    decisions += 1
                    holds += decision[key] >= NUM_ISSUABLE
    shutil.rmtree(trace_dir)
    summary = {"episodes": episodes, "seat": seat, "decisions": decisions, "hold_decisions": holds,
               "guard_share": holds / decisions if decisions else None,
               "counts": json.loads(json.dumps(total, default=dict))}
    (trace_dir.parent / "detector.json").write_text(json.dumps(summary) + "\n")
    return {k: v for k, v in summary.items() if k != "counts"}


def play(binary: Path, weights: Path, opponent: Path, episodes: int, seed: int, seat: int,
         search: str | None, honest: int | None, threads: int | None, lead: int | None,
         out: Path, extend: str | None = None, guard: str | None = None,
         guard_margin: int = 0, detector: int = 0, search_guard: int = 0, search_crn: int = 0,
         search_deadline_ms: float = 0.0, search_timing: int = 0, dfb_table: Path | None = None,
         read_scope: str = "match", parallel_games: int | None = None) -> dict:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"eval_cell: refusing non-empty {out}")
    out.mkdir(parents=True, exist_ok=True)
    guard_log = out / "guard.jsonl" if guard is not None else None
    if detector > episodes:
        raise SystemExit("eval_cell: --detector is more than --episodes")
    trace_dir = out / "trace"
    argv = command(binary, weights, opponent, episodes, seed, seat, search, honest, threads, lead, extend,
                   guard, guard_margin, guard_log, trace_dir / "t.json" if detector else None, detector,
                   search_guard, search_crn, search_deadline_ms, search_timing, dfb_table, read_scope, parallel_games)
    if detector:
        trace_dir.mkdir()
    started = time.perf_counter()
    try:
        result = subprocess.run(
            argv, cwd=ROOT, check=True, text=True, capture_output=True,
            env=os.environ | {"LD_LIBRARY_PATH": str(RAYLIB)})
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or "").strip().splitlines()
        tail = detail[-1][:300] if detail else "no stderr"
        raise SystemExit(f"eval_cell: env_eval exited {exc.returncode}: {tail}") from None
    wall = time.perf_counter() - started
    binary_header, games = rows_from_stdout(result.stdout, seat)
    if len(games) != episodes:
        raise SystemExit(f"eval_cell: played {len(games)} of {episodes}")
    if binary_header["seat"] != seat or binary_header["seed"] != seed:
        raise SystemExit("eval_cell: HEADER seat or seed disagrees with the request")
    if search is None:
        if binary_header["search"] is not None:
            raise SystemExit("eval_cell: plain cell ran with search")
    else:
        got = binary_header["search"] or {}
        k, n, h = (int(part) for part in search.split(","))
        if (got.get("k"), got.get("n"), got.get("h"), got.get("honest"),
                got.get("threads"), got.get("lead")) != (k, n, h, honest, threads, lead):
            raise SystemExit(f"eval_cell: HEADER search {got} disagrees with the request")
    detector_summary = detect(trace_dir, seat, detector) if detector else None
    guard_header = None
    if guard is not None:
        # The mismatch log is part of every wrapped cell's output.
        if not guard_log.is_file() or guard_log.stat().st_size == 0:
            raise SystemExit("eval_cell: a wrapped cell produced no mismatch log")
        with guard_log.open(encoding="utf-8") as handle:
            decisions = sum(1 for _line in handle)
        guard_header = {"wrapper": guard, "margin": guard_margin, "log": guard_log.name,
                        "decisions": decisions}
    header = {
        "binary_sha256": sha256_file(binary),
        "cflags": ENV_EVAL_CFLAGS,
        "weights": {"path": str(weights), "sha256": sha256_file(weights)},
        "opponent_weights": {"path": str(opponent), "sha256": sha256_file(opponent)},
        "seat": seat,
        "seed": seed,
        "episodes": episodes,
        "search": binary_header["search"],
        "wall_s": wall,
        "extend": extend,
        **({"read_scope": read_scope} if read_scope != "match" else {}),
        **({"parallel_games": parallel_games} if parallel_games is not None else {}),
        **parse_cadence(result.stdout),
        **({"detector": detector_summary} if detector_summary else {}),
        **({"guard": guard_header} if guard_header else {}),
        "work": parse_work(result.stdout),
        **({"search_guard": parse_guard(result.stdout)} if search_guard or search_crn else {}),
        **({"search_deadline": parse_deadline(result.stdout)} if search_deadline_ms else {}),
        **({"search_dfb": {**parse_dfb(result.stdout), "table": str(dfb_table),
                           "table_sha256": sha256_file(dfb_table)}} if dfb_table is not None else {}),
        "argv": argv,
        "setup": {
            "rounds": binary_header["rounds"],
            "round_frames": binary_header["round_frames"],
            "delay": binary_header["delay"],
            "action_repeat": binary_header["action_repeat"],
            "c1": binary_header["c1"],
            "c2": binary_header["c2"],
            "cadence": binary_header["cadence"],
        },
    }
    (out / "checkpoint.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in games))
    (out / "header.json").write_text(json.dumps(header, indent=2) + "\n")
    return header


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--opponent-weights", type=Path, required=True)
    parser.add_argument("--search", default=None)
    parser.add_argument("--honest", type=int, default=None)
    parser.add_argument("--search-threads", type=int, default=None)
    parser.add_argument("--search-lead", type=int, default=None)
    parser.add_argument("--search-extend", default=None, help="STEP,CAP, for example 4,64")
    parser.add_argument("--search-guard", type=int, choices=(0, 1), default=0,
                        help="16.5: add the guard hold as one more search candidate")
    parser.add_argument("--search-crn", type=int, choices=(0, 1), default=0,
                        help="16.5: every candidate's rollout n shares one seed")
    parser.add_argument("--read-scope", choices=("match", "round"), default="match",
                        help="17.4b1: the v8 block starts again with each round (round) or runs on (match, default)")
    parser.add_argument("--search-deadline-ms", type=float, default=0.0,
                        help="16.8: anytime deadline per search in ms (0 is off)")
    parser.add_argument("--search-timing", type=int, choices=(0, 1), default=0,
                        help="16.8: switch the per-decision timing buckets on (cost report only)")
    parser.add_argument("--dfb-table", type=Path, default=None,
                        help="16.9: --search-dfb 1 with this 96-probability table (tools/dfb_context.py predicate)")
    parser.add_argument("--guard-wrapper", choices=("G0", "G1", "G2"), default=None,
                        help="16.0b: hold a guard key on every frame of a decision in range")
    parser.add_argument("--guard-range-margin", type=int, default=0)
    parser.add_argument("--detector", type=int, default=0, metavar="N",
                        help="16.2: trace the first N games, run the 16.0a detector, keep detector.json")
    parser.add_argument("--parallel-games", type=int, default=None, metavar="N",
                        help="18.4c: play the episodes as N lockstep games sharing one batched forward pass per network. Plain cells only. "
                             "Absent keeps the sequential path (one RNG stream through all the episodes); given, every game has "
                             "its own streams and the output is the same for every N")
    parser.add_argument("--seat", type=int, choices=(0, 1), required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--binary", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
    if args.search is None:
        if args.honest is not None or args.search_threads is not None or args.search_lead is not None:
            parser.error("--honest, --search-threads and --search-lead require --search")
    else:
        parts = args.search.split(",")
        if len(parts) != 3 or not all(part.isdigit() for part in parts):
            parser.error("--search needs K,N,H")
        if args.honest is None or args.search_threads is None or args.search_lead is None:
            parser.error("--search requires --honest, --search-threads and --search-lead")
        if args.honest < 1 or args.search_threads < 1 or args.search_lead < 0:
            parser.error("search counts must be honest >= 1, threads >= 1, lead >= 0")
    if args.dfb_table is not None and args.search is None:
        parser.error("--dfb-table requires --search")
    if args.search_deadline_ms and args.search is None:
        parser.error("--search-deadline-ms requires --search")
    if (args.search_guard or args.search_crn) and args.search is None:
        parser.error("--search-guard and --search-crn require --search")
    if args.search_extend is not None and args.search is None:
        parser.error("--search-extend requires --search")
    if args.search_extend is not None:
        parts = args.search_extend.split(",")
        if len(parts) != 2 or not all(part.isdigit() for part in parts):
            parser.error("--search-extend needs STEP,CAP")
    if args.guard_wrapper in (None, "G0") and args.guard_range_margin != 0:
        parser.error("--guard-range-margin requires G1 or G2")
    if not 0 <= args.guard_range_margin <= 400:
        parser.error("--guard-range-margin must be 0..400")
    for path in (args.weights, args.opponent_weights):
        if not path.is_file():
            parser.error(f"missing {path}")
    binary = args.binary if args.binary is not None else ensure_binary()
    if not binary.is_file():
        raise SystemExit(f"eval_cell: missing binary {binary}")
    header = play(binary, args.weights, args.opponent_weights, args.episodes, args.seed,
                  args.seat, args.search, args.honest, args.search_threads, args.search_lead,
                  args.out, args.search_extend, args.guard_wrapper, args.guard_range_margin, args.detector, args.search_guard, args.search_crn,
                  args.search_deadline_ms, args.search_timing, args.dfb_table, args.read_scope, args.parallel_games)
    print(f"eval_cell {args.out} games {args.episodes} wall {header['wall_s']:.1f}s "
          f"seat {args.seat} search {header['search']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
