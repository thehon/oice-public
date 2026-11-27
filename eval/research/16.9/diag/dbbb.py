"""Our STAND_D_DB_BB starts: how many end with us in *_RECOV (hit out of it or right after), and HP lost in the 60 frames after."""
import sys
from collections import Counter
sys.path.insert(0, ".")
from tools import dfb_context as dc, guard_metrics as gm
MOVE = "STAND_D_DB_BB"
starts = stuffed = 0; hp_after = 0; dealt = 0; games = 0; total_taken = 0; dist = Counter()
for p in dc.expand(sys.argv[2:]):
    rounds, kind, _ = gm.confirm_rounds(gm.load_json_auto(p))
    if kind == "unavailable": continue
    games += 1
    for fl in [r for r in rounds if r]:
        for i in range(1, len(fl)):
            total_taken += max(fl[i-1]["P1"]["hp"] - fl[i]["P1"]["hp"], 0)
            if fl[i]["P1"]["action"] == MOVE and fl[i-1]["P1"]["action"] != MOVE:
                starts += 1
                d = abs(fl[i]["P1"]["x"] - fl[i]["P2"]["x"]); dist[min(d // 60 * 60, 240)] += 1
                hi = min(i + 60, len(fl) - 1)
                k = i
                while k < hi and fl[k]["P1"]["action"] == MOVE: k += 1
                if fl[k]["P1"]["action"].endswith("_RECOV") and not fl[k]["P1"]["action"].endswith("GUARD_RECOV"):
                    stuffed += 1
                hp_after += sum(max(fl[t-1]["P1"]["hp"] - fl[t]["P1"]["hp"], 0) for t in range(i + 1, hi + 1))
                dealt += sum(max(fl[t-1]["P2"]["hp"] - fl[t]["P2"]["hp"], 0) for t in range(i + 1, hi + 1))
print(sys.argv[1], games, "games; DB_BB starts/game %.1f; ended in hit-stun %.0f%%; HP taken in next 60f/game %.0f (of %.0f total taken/game); HP dealt in next 60f/game %.0f"
      % (starts / games, 100 * stuffed / starts, hp_after / games, total_taken / games, dealt / games))
print("  distance at start:", dict(sorted(dist.items())))
