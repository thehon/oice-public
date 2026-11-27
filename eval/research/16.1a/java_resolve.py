#!/usr/bin/env python3
"""16.1a. Java confirmation of the three-action resolution, on raw key streams.

Hold actions do not exist in the engine yet, so each case is a key stream: the
four-frame spelling of each of three actions (old actions through the engine's
macro, hold actions as one key on all four frames), laid into one round. The
jar plays P1's keys, one case per round, P2 idle with a large HP so no round
ends early. Then:
  1. Java's applied keys are compared with the script (alignment check).
  2. The Java log is replayed through engine/build/fice_replay. An exact match
     means the C engine put the fighter in the same motion as Java on every
     frame of every case, which includes the command-table resolution.
  3. The resolution the C command table gives (engine/build/hold_resolve) is
     compared with the motion Java entered.

  java_resolve.py plan   OUT         write the cases (cases.json), no game
  java_resolve.py run    OUT PORT    play them (needs the jar and java)
  java_resolve.py score  OUT         compare
Case choice: every ground sequence the table resolves elsewhere that contains a
hold, plus a seeded sample of the others, both variants; and air cases after a
jump. The sample is stated in design.md; the full 23,248-sequence comparison is
16.1b acceptance 2.
"""
import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
FRAMES = 64          # per round
LEAD = 6             # neutral frames before the first action
N_OLD = 42
HOLD = ["HOLD_BACK", "HOLD_DOWN_BACK", "HOLD_FORWARD", "HOLD_DOWN"]
HOLD_KEY = ["L", "DL", "R", "D"]      # P1 faces right: back is L
SEED = 161
GROUND_SAMPLE = 700
AIR_SAMPLE = 120


def letters(bits):
    return "".join(c for c, b in zip("ABCUDLR", (1, 2, 4, 8, 16, 32, 64)) if bits & b)


def old_frames(engine, idx):
    keys = engine.keys(idx, True)
    keys = list(keys) + [0] * (3 - len(keys))
    return [letters(k) for k in keys[:3]] + [""]


def action_frames(engine, a):
    if a >= N_OLD:
        return [HOLD_KEY[a - N_OLD]] * 4
    return old_frames(engine, a)


def build_stream(engine, seq, gap, air):
    stream = [""] * FRAMES
    t = LEAD
    if air:                       # a jump, then the sequence once the fighter is in the air
        stream[2] = "U"
        t = 22
    for i, a in enumerate(seq):
        if i == 2:
            t += gap
        for f, key in enumerate(action_frames(engine, a)):
            stream[t + f] = key
        t += 4
    return stream, t - 4          # the last action's first frame


def plan(out):
    from bridge.fice import Engine
    engine = Engine()
    exc = json.loads(subprocess.run(
        [str(ROOT / "engine/build/hold_resolve"), str(ROOT / "third_party/FightingICE7.1/data/characters"),
         "--list"], capture_output=True, text=True, check=True).stdout)
    names = {}
    for idx in range(N_OLD):
        names[idx] = None
    # map action names back to indices (the C side prints names)
    from tools import guard_mismatch as gm
    index_of = {n: i for i, n in enumerate(gm.ISSUABLE)}
    for i, h in enumerate(HOLD):
        index_of[h] = N_OLD + i
    cases = []
    seen = set()
    def add(seq, gap, air, why):
        key = (tuple(seq), gap, air)
        if key in seen:
            return
        seen.add(key)
        stream, last = build_stream(engine, seq, gap, air)
        cases.append({"seq": [(gm.ISSUABLE[a] if a < N_OLD else HOLD[a - N_OLD]) for a in seq],
                      "gap": gap, "air": air, "why": why, "last_frame": last, "stream": stream})
    for e in exc["exceptions"]:
        if e["state"] != "ground":
            continue
        add([index_of[n] for n in e["seq"]], 0 if e["variant"] == "back_to_back" else 30, False, "table_exception")
    rng = random.Random(SEED)
    count = 0
    while count < GROUND_SAMPLE:
        seq = [rng.randrange(0, N_OLD + 4) for _ in range(3)]
        if not any(a >= N_OLD for a in seq):
            continue
        n = len(cases)
        add(seq, rng.choice((0, 30)), False, "sample")
        count += len(cases) - n
    count = 0
    while count < AIR_SAMPLE:
        seq = [rng.randrange(0, N_OLD + 4) for _ in range(3)]
        if not any(a >= N_OLD for a in seq):
            continue
        n = len(cases)
        add(seq, rng.choice((0, 30)), True, "air_sample")
        count += len(cases) - n
    out.mkdir(parents=True, exist_ok=True)
    (out / "cases.json").write_text(json.dumps({"frames": FRAMES, "lead": LEAD, "cases": cases}) + "\n")
    print(f"{len(cases)} cases ({sum(c['why'] == 'table_exception' for c in cases)} table exceptions)")


class _KeysAgent:
    pass


def run(out, port, limit=None, base=1):
    sys.path.insert(0, str(ROOT / "tools"))
    import asyncio
    import fixture_gen as fg
    spec = json.loads((out / "cases.json").read_text())
    if limit:
        spec["cases"] = spec["cases"][:limit]
        (out / "cases.json").write_text(json.dumps(spec) + "\n")
    cases = spec["cases"]

    class Keys(fg.ScriptAgent):
        def processing(self):
            t = self.nd.current_frame_number if self.nd is not None else -1
            rnd = self.nd.current_round if self.nd is not None else -1
            self.key_letters = ""
            if self.nd is not None and self.player == "P1":
                index = rnd - self.base
                if 0 <= index < len(cases) and 0 <= t + 1 < FRAMES:
                    self.key_letters = cases[index]["stream"][t + 1]
            self._record(t, rnd)

    agents = [Keys("ScriptP1", 1, "P1", "idle", "ZEN"), Keys("ScriptP2", 1, "P2", "idle", "ZEN")]
    for agent in agents:
        agent.base = base          # nd.current_round counts from 1
    args = type("A", (), {"port": port, "rounds": len(cases), "frames": FRAMES, "c1": "ZEN", "c2": "ZEN"})()
    cmd = [str(ROOT / "tools/run_java.sh"), "--port", str(port), "--rounds", str(len(cases)),
           "--frames", str(FRAMES), "--hp1", "400", "--hp2", "100000"]
    import shutil
    import time
    replay_dir = ROOT / "third_party/FightingICE7.1/log/replay"
    before = set(replay_dir.glob("*.json")) if replay_dir.exists() else set()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "java.log").open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        fg.wait_ready(out / "java.log", proc)
        started = time.monotonic()
        asyncio.run(fg.play(args, agents))
        wall = time.monotonic() - started
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    new = list(set(replay_dir.glob("*.json")) - before)
    if len(new) != 1:
        raise SystemExit(f"expected one replay JSON, found {len(new)}")
    shutil.move(str(new[0]), out / "java_log.json")
    new[0].with_suffix(".dat").unlink(missing_ok=True)
    print(f"played {len(cases)} rounds in {wall:.0f}s")


def score(out):
    from tools import guard_metrics as gm
    from tools.position_archive import CHARS, replay_log
    import tempfile
    spec = json.loads((out / "cases.json").read_text())
    cases = spec["cases"]
    log = json.loads((out / "java_log.json").read_text())
    rounds = log["rounds"]
    report = {"cases": len(cases), "rounds_in_log": len(rounds)}
    # 1. alignment: Java's applied P1 keys against the script
    mis = 0
    bad_rounds = []
    for ci, (case, frames) in enumerate(zip(cases, rounds)):
        for f, frame in enumerate(frames[:FRAMES]):
            got = "".join(c for c, n in zip("ABCUDLR", ("key_a", "key_b", "key_c", "key_up", "key_down", "key_left", "key_right"))
                          if frame["P1"].get(n))
            if got != case["stream"][f]:
                mis += 1
                bad_rounds.append(ci)
                break
    report["rounds_with_applied_keys_different_from_the_script"] = mis
    # 2. exact replay in the C engine
    with tempfile.TemporaryDirectory() as tmp:
        exact, detail, replayed = replay_log(ROOT / "engine/build/fice_replay", CHARS, log, "ZEN", "ZEN",
                                             len(rounds), max(len(r) for r in rounds), Path(tmp))
    report["fice_replay_exact"] = bool(exact)
    if not exact:
        report["first_difference"] = gm.first_difference(rounds, replayed["rounds"]) if replayed else detail
    # 3. per case: what Java entered on the last action's frames
    summary = {}
    if replayed:
        for ci, (case, frames) in enumerate(zip(cases, replayed["rounds"])):
            last = case["last_frame"]
            window = [fr["P1"]["action"] for fr in frames[last:last + 7]]
            control = bool(frames[last]["P1"].get("_extra", {}).get("control")) if last < len(frames) else None
            key = (case["seq"][2], case["air"], case["why"])
            entry = summary.setdefault("|".join(map(str, key)), {"n": 0, "controlled": 0, "windows": {}})
            entry["n"] += 1
            entry["controlled"] += 1 if control else 0
            first = next((a for a in window if a not in ("STAND", "AIR", "NEUTRAL")), window[0] if window else None)
            entry["windows"][first] = entry["windows"].get(first, 0) + 1
    report["last_action_resolution"] = summary
    (out / "java_resolve_score.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "last_action_resolution"}, indent=2))


if __name__ == "__main__":
    cmd = sys.argv[1]
    out = Path(sys.argv[2])
    if cmd == "plan":
        plan(out)
    elif cmd == "run":
        run(out, int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else None)
    elif cmd == "score":
        score(out)
    else:
        raise SystemExit(__doc__)
