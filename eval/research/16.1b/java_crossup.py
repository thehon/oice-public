#!/usr/bin/env python3
"""16.1b. The cross-up hold check, C against Java.

engine/build/test_hold_scripted --crossup-keys FILE records, for two scenarios, the applied keys of both seats
while seat 1 jumps over seat 0 and seat 0 plays HOLD_BACK (scenario 0) or HOLD_FORWARD (scenario 1) throughout.
This plays the same keys for both seats in the jar, one scenario per round, and replays the Java log through
engine/build/fice_replay. Exact means the C engine's facing, lever and motion agree with Java on every frame
of both cross-ups. It also counts the facing flips the Java log shows for P1, so the check is known to have
crossed over in Java and not only in C.

  java_crossup.py run OUT PORT     play, replay, write OUT/java_crossup.json
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
FRAMES = 400
LETTERS = "ABCUDLR"


def letters(bits):
    return "".join(c for c, b in zip(LETTERS, (1, 2, 4, 8, 16, 32, 64)) if bits & b)


def main(out, port):
    import asyncio
    import shutil
    import time
    import fixture_gen as fg
    from tools.position_archive import CHARS, replay_log
    keys_file = out / "crossup.keys"
    subprocess.run([str(ROOT / "engine/build/test_hold_scripted"),
                    str(ROOT / "third_party/FightingICE7.1/data/characters"),
                    "--crossup-keys", str(keys_file)], check=True, capture_output=True)
    streams = {}
    for line in keys_file.read_text().splitlines():
        scenario, t, p1, p2 = (int(x) for x in line.split())
        streams.setdefault(scenario, ([""] * FRAMES, [""] * FRAMES))
        streams[scenario][0][t] = letters(p1)
        streams[scenario][1][t] = letters(p2)
    order = sorted(streams)

    class Keys(fg.ScriptAgent):
        def processing(self):
            t = self.nd.current_frame_number if self.nd is not None else -1
            rnd = self.nd.current_round if self.nd is not None else -1
            self.key_letters = ""
            index = rnd - 1
            if self.nd is not None and 0 <= index < len(order) and 0 <= t + 1 < FRAMES:
                self.key_letters = streams[order[index]][0 if self.player == "P1" else 1][t + 1]
            self.records = []
            self.call += 1

    agents = [Keys("ScriptP1", 1, "P1", "idle", "ZEN"), Keys("ScriptP2", 1, "P2", "idle", "ZEN")]
    args = type("A", (), {"port": port, "rounds": len(order), "frames": FRAMES, "c1": "ZEN", "c2": "ZEN"})()
    cmd = [str(ROOT / "tools/run_java.sh"), "--port", str(port), "--rounds", str(len(order)),
           "--frames", str(FRAMES), "--hp1", "400", "--hp2", "400"]
    replay_dir = ROOT / "third_party/FightingICE7.1/log/replay"
    before = set(replay_dir.glob("*.json")) if replay_dir.exists() else set()
    with (out / "java.log").open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        fg.wait_ready(out / "java.log", proc)
        asyncio.run(fg.play(args, agents))
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
    new = list(set(replay_dir.glob("*.json")) - before)
    if len(new) != 1:
        raise SystemExit(f"expected one replay JSON, found {len(new)}")
    log = json.loads(new[0].read_text())
    new[0].unlink()
    new[0].with_suffix(".dat").unlink(missing_ok=True)
    rounds = log["rounds"]
    with tempfile.TemporaryDirectory() as tmp:
        exact, detail, replayed = replay_log(ROOT / "engine/build/fice_replay", CHARS, log, "ZEN", "ZEN",
                                             len(rounds), max(len(r) for r in rounds), Path(tmp))
    report = {"scenarios": {}, "fice_replay_exact": bool(exact)}
    for name, frames in zip(order, rounds):
        fronts = [bool(f["P1"]["front"]) for f in frames]
        flips = sum(1 for a, b in zip(fronts, fronts[1:]) if a != b)
        crossed = any(f["P2"]["x"] < f["P1"]["x"] for f in frames)
        report["scenarios"][["HOLD_BACK", "HOLD_FORWARD"][name]] = {
            "frames": len(frames), "java_p1_facing_flips": flips, "java_p2_ended_left_of_p1": crossed}
    (out / "java_crossup.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[2]), int(sys.argv[3]))
