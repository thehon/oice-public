#!/usr/bin/env python3
"""16.1b acceptance 2. All 23,248 three-action sequences with a hold, in Java.

Each sequence is a key stream (the four-frame spelling of each action: old actions through the engine's macro,
holds as one key on all four frames) run twice, as in 16.1a item 3: back to back, and with a 30-frame
neutral gap before the last action. Sequences whose last action is legal in the air are also run after a jump
(back to back). Cases are packed into long rounds, 30 neutral frames after each so the 30-frame history
window is clean for the next; P2 is idle with 100,000 HP so no round ends early.

The claim is equality, not the nominal resolution: the Java log is replayed through engine/build/fice_replay,
and an exact replay means the C engine put the fighter in Java's motion on every frame of every case. The C
table's own resolution for each sequence is engine/build/hold_resolve (pinned by tools/test_hold_resolve.py).

  java_all.py plan  OUT [PARTS]       write PARTS case files (default 2)
  java_all.py run   OUT PART PORT     play one part (needs the jar and java)
  java_all.py batch OUT PORT          every part in turn: play, score, delete the raw log
  java_all.py summary OUT             the total over the scored parts
"""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval/research/16.1a"))
import java_resolve as jr  # noqa: E402

N_OLD = 42
N_ALL = 46
ROUND_FRAMES = 3600
LEAD = 8
REST = 30


def legal_in_air(a):
    from tools import guard_mismatch as gm
    if a == 0:
        return False
    if a >= N_OLD:
        return a == N_OLD
    return gm.ISSUABLE[a].startswith("AIR_")


def case_stream(engine, seq, gap, air):
    """Key letters for one case, and the frame (from the case start) of the last action."""
    out = []
    if air:
        out += ["U"] + [""] * 15            # a jump, then the sequence in the air
    for i, a in enumerate(seq):
        if i == 2:
            out += [""] * gap
        last = len(out)
        out += jr.action_frames(engine, a)
    out += [""] * REST
    return out, last


def plan(out, parts):
    from bridge.fice import Engine
    engine = Engine()
    cases = []
    for a1 in range(N_ALL):
        for a2 in range(N_ALL):
            for a3 in range(N_ALL):
                if max(a1, a2, a3) < N_OLD:
                    continue
                seq = (a1, a2, a3)
                cases.append((seq, 0, False))
                cases.append((seq, 30, False))
                if legal_in_air(a3):
                    cases.append((seq, 0, True))
    # pack into rounds, then split the rounds over the parts
    rounds, cur, used = [], [], LEAD
    for seq, gap, air in cases:
        stream, last = case_stream(engine, seq, gap, air)
        if used + len(stream) > ROUND_FRAMES:
            rounds.append(cur)
            cur, used = [], LEAD
        cur.append({"seq": list(seq), "gap": gap, "air": air, "start": used, "last": used + last,
                    "stream": stream})
        used += len(stream)
    if cur:
        rounds.append(cur)
    out.mkdir(parents=True, exist_ok=True)
    per = (len(rounds) + parts - 1) // parts
    for p in range(parts):
        chunk = rounds[p * per:(p + 1) * per]
        if chunk:
            (out / f"part{p}.json").write_text(json.dumps({"rounds": chunk}) + "\n")
    sequences = {tuple(c["seq"]) for r in rounds for c in r}
    print(f"{len(cases)} cases, {len(sequences)} distinct sequences, {len(rounds)} rounds, {parts} parts")


def stream_for_round(round_cases):
    stream = [""] * ROUND_FRAMES
    for c in round_cases:
        for f, key in enumerate(c["stream"]):
            stream[c["start"] + f] = key
    return stream


def run(out, part, port):
    import asyncio
    import shutil
    import time
    sys.path.insert(0, str(ROOT / "tools"))
    import fixture_gen as fg
    spec = json.loads((out / f"part{part}.json").read_text())
    streams = [stream_for_round(r) for r in spec["rounds"]]

    class Keys(fg.ScriptAgent):
        base = 1

        def processing(self):
            t = self.nd.current_frame_number if self.nd is not None else -1
            rnd = self.nd.current_round if self.nd is not None else -1
            self.key_letters = ""
            if self.nd is not None and self.player == "P1":
                index = rnd - self.base
                if 0 <= index < len(streams) and 0 <= t + 1 < ROUND_FRAMES:
                    self.key_letters = streams[index][t + 1]
            self.records = []          # the agent log is not needed and grows with every frame
            self.call += 1

    agents = [Keys("ScriptP1", 1, "P1", "idle", "ZEN"), Keys("ScriptP2", 1, "P2", "idle", "ZEN")]
    args = type("A", (), {"port": port, "rounds": len(streams), "frames": ROUND_FRAMES,
                          "c1": "ZEN", "c2": "ZEN"})()
    cmd = [str(ROOT / "tools/run_java.sh"), "--port", str(port), "--rounds", str(len(streams)),
           "--frames", str(ROUND_FRAMES), "--hp1", "400", "--hp2", "100000"]
    replay_dir = ROOT / "third_party/FightingICE7.1/log/replay"
    before = set(replay_dir.glob("*.json")) if replay_dir.exists() else set()
    out.mkdir(parents=True, exist_ok=True)
    with (out / f"java{part}.log").open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        try:
            fg.wait_ready(out / f"java{part}.log", proc)
            started = time.monotonic()
            asyncio.run(fg.play(args, agents))
            wall = time.monotonic() - started
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        finally:
            if proc.poll() is None:      # only our own JVM, never another session's
                proc.kill()
                proc.wait()
    new = list(set(replay_dir.glob("*.json")) - before)
    if len(new) != 1:
        raise SystemExit(f"expected one replay JSON, found {len(new)}")
    shutil.move(str(new[0]), out / f"java_log{part}.json")
    new[0].with_suffix(".dat").unlink(missing_ok=True)
    print(f"part {part}: {len(streams)} rounds in {wall:.0f}s")


def replay_bin(out):
    """A private copy of fice_replay, made once: the engine is rebuilt while the batch runs and a
    rebuild leaves the binary missing for a moment. The physics does not change."""
    copy = out / "fice_replay"
    if not copy.is_file():
        import shutil
        shutil.copy2(ROOT / "engine/build/fice_replay", copy)
    return copy


def score_part(out, part):
    """One part: applied keys against the script, and the exact replay in C. The raw Java log
    is large (about 100 MB a part), so it is deleted after a clean read; the verdict stays."""
    import tempfile
    from tools import guard_metrics as gm
    from tools.position_archive import CHARS, replay_log
    spec = json.loads((out / f"part{part}.json").read_text())
    log_path = out / f"java_log{part}.json"
    log = json.loads(log_path.read_text())
    rounds = log["rounds"]
    bad = []
    for ri, (rc, frames) in enumerate(zip(spec["rounds"], rounds)):
        want = stream_for_round(rc)
        for f, frame in enumerate(frames[:ROUND_FRAMES]):
            got = "".join(c for c, n in zip("ABCUDLR", ("key_a", "key_b", "key_c", "key_up", "key_down",
                                                        "key_left", "key_right")) if frame["P1"].get(n))
            if got != want[f]:
                bad.append(ri)
                break
    with tempfile.TemporaryDirectory() as tmp:
        result = replay_log(replay_bin(out), CHARS, log, "ZEN", "ZEN",
                            len(rounds), max(len(r) for r in rounds), Path(tmp))
    exact, detail = result[0], result[1]
    replayed = result[2] if len(result) > 2 else None
    entry = {"part": part, "rounds": len(spec["rounds"]), "rounds_in_log": len(rounds),
             "cases": sum(len(r) for r in spec["rounds"]),
             "rounds_with_applied_keys_different_from_the_script": len(bad), "fice_replay_exact": bool(exact),
             "log_bytes": log_path.stat().st_size}
    if not exact:
        entry["first_difference"] = gm.first_difference(rounds, replayed["rounds"]) if replayed else detail
    (out / "scores").mkdir(exist_ok=True)
    (out / "scores" / f"part{part}.json").write_text(json.dumps(entry, indent=2) + "\n")
    if exact and not bad and len(rounds) == len(spec["rounds"]):
        log_path.unlink()
    return entry


def batch(out, first_port, only=None):
    """Every part in turn: play, score, delete the raw log. Stops at the first part that is not clean."""
    names = sorted(p.stem[4:] for p in out.glob("part*.json"))
    for k, part in enumerate(names):
        if only is not None and part not in only:
            continue
        if (out / "scores" / f"part{part}.json").is_file():
            continue
        entry = None
        for attempt in range(3):
            try:
                run(out, part, first_port + 2 * k + 100 * attempt)
                entry = score_part(out, part)
                break
            except (SystemExit, OSError, ValueError, MemoryError) as exc:   # a killed JVM, a full disk
                print(f"part {part} attempt {attempt}: {exc!r}", flush=True)
                import time
                time.sleep(20)
        if entry is None:
            raise SystemExit(f"part {part} failed three times")
        print(json.dumps(entry), flush=True)
        if not (entry["fice_replay_exact"] and not entry["rounds_with_applied_keys_different_from_the_script"]):
            raise SystemExit(f"part {part} is not clean; stopping with its log kept")


def summary(out):
    entries = [json.loads(p.read_text()) for p in sorted((out / "scores").glob("part*.json"))]
    report = {"parts": len(entries), "cases": sum(e["cases"] for e in entries),
              "rounds": sum(e["rounds"] for e in entries),
              "all_exact_and_aligned": all(e["fice_replay_exact"] and not
                                           e["rounds_with_applied_keys_different_from_the_script"]
                                           and e["rounds"] == e["rounds_in_log"] for e in entries),
              "frames": sum(e["rounds"] for e in entries) * ROUND_FRAMES}
    (out / "java_all_score.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    if cmd == "plan":
        plan(out, int(sys.argv[3]) if len(sys.argv) > 3 else 2)
    elif cmd == "run":
        run(out, sys.argv[3], int(sys.argv[4]))
    elif cmd == "batch":
        batch(out, int(sys.argv[3]), set(sys.argv[4:]) or None)
    elif cmd == "summary":
        summary(out)
    else:
        raise SystemExit(__doc__)
