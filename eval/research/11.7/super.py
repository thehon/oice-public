#!/usr/bin/env python3
"""11.7 review (11.4 super.py, driver log and arms from argv): ERHEA_PI's STAND_D_DF_FC (super projectile, 120 HP). Per start: did it hit us,
frames from start to the hit, the distance at the start, and the opponent's energy before it."""
import statistics as st, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "11.4"))
import diag
diag.DRIVER = Path(sys.argv[1]); ARMS = tuple(sys.argv[2:])
w = diag.windows()
for arm in ARMS:
    a, b = w[arm, "ERHEA_PI"]
    starts = hit = 0; gaps, dists = [], []; ours_at_start = Counter()
    for p in diag.files("ERHEA_PI", a, b):
        for r in (r for r in diag.load(p)["rounds"] if r):
            for i in range(1, len(r)):
                if r[i]["P2"]["action"] == "STAND_D_DF_FC" and r[i-1]["P2"]["action"] != "STAND_D_DF_FC":
                    starts += 1
                    A, B = r[i]["P1"], r[i]["P2"]
                    dists.append(abs((A["left"] + A["right"]) / 2 - (B["left"] + B["right"]) / 2))
                    ours_at_start[A["action"]] += 1
                    for j in range(i + 1, min(i + 120, len(r))):
                        if r[j-1]["P1"]["hp"] - r[j]["P1"]["hp"] >= 100:
                            hit += 1; gaps.append(j - i); break
    print(f"{arm}: DF_FC starts {starts}, hit us for 100+ {hit}; frames start->hit median {st.median(gaps) if gaps else 0}, "
          f"range {min(gaps) if gaps else 0}-{max(gaps) if gaps else 0}; distance at start median {st.median(dists):.0f}")
    print(f"  our action at its start {ours_at_start.most_common(6)}")

# When we leave RISE (our first free action), how long ago was the super fired? Under a
# 14-frame delay our observation shows it only if it started at least 14 frames earlier.
# Then: what do we do first, split by whether the super then hits us.
for arm in ARMS:
    a, b = w[arm, "ERHEA_PI"]
    since, first = Counter(), {True: Counter(), False: Counter()}
    for p in diag.files("ERHEA_PI", a, b):
        for r in (r for r in diag.load(p)["rounds"] if r):
            for i in range(1, len(r)):
                if not (r[i]["P2"]["action"] == "STAND_D_DF_FC" and r[i-1]["P2"]["action"] != "STAND_D_DF_FC"
                        and r[i]["P1"]["action"] == "RISE"):
                    continue
                k = i
                while k < len(r) - 1 and r[k]["P1"]["action"] == "RISE":
                    k += 1
                landed = any(r[j-1]["P1"]["hp"] - r[j]["P1"]["hp"] >= 100 for j in range(i + 1, min(i + 60, len(r))))
                since[min(k - i, 30)] += 1
                first[landed][r[k]["P1"]["action"]] += 1
    vis = sum(v for d, v in since.items() if d >= 14); tot = sum(since.values())
    print(f"{arm}: frames from super start to our first free frame {sorted(since.items())}; visible (>=14) {vis}/{tot}")
    print(f"  first action, super then hit us: {first[True].most_common(6)}")
    print(f"  first action, super missed:      {first[False].most_common(6)}")

# Our first committed move after rising (first action other than RISE/STAND/CROUCH), its start
# relative to the super's start, split by whether the super then hit us.
print()
for arm in ARMS:
    a, b = w[arm, "ERHEA_PI"]
    mv = {True: Counter(), False: Counter()}; at = {True: [], False: []}
    for p in diag.files("ERHEA_PI", a, b):
        for r in (r for r in diag.load(p)["rounds"] if r):
            for i in range(1, len(r)):
                if not (r[i]["P2"]["action"] == "STAND_D_DF_FC" and r[i-1]["P2"]["action"] != "STAND_D_DF_FC"
                        and r[i]["P1"]["action"] == "RISE"):
                    continue
                landed = any(r[j-1]["P1"]["hp"] - r[j]["P1"]["hp"] >= 100 for j in range(i + 1, min(i + 60, len(r))))
                for k in range(i, min(i + 40, len(r))):
                    if r[k]["P1"]["action"] not in ("RISE", "STAND", "CROUCH"):
                        mv[landed][r[k]["P1"]["action"]] += 1; at[landed].append(k - i); break
                else:
                    mv[landed]["(nothing in 40)"] += 1
    for landed in (True, False):
        print(f"{arm} super {'HIT' if landed else 'missed'}: first move {mv[landed].most_common(6)}; "
              f"frames after super start, median {st.median(at[landed]) if at[landed] else '-'}")

# On super hits after our rise: our action sequence from the super's start to impact (run-length).
print()
for arm in ARMS:
    a, b = w[arm, "ERHEA_PI"]
    pre, seqs = Counter(), Counter()
    for p in diag.files("ERHEA_PI", a, b):
        for r in (r for r in diag.load(p)["rounds"] if r):
            for i in range(1, len(r)):
                if not (r[i]["P2"]["action"] == "STAND_D_DF_FC" and r[i-1]["P2"]["action"] != "STAND_D_DF_FC"
                        and r[i]["P1"]["action"] == "RISE"):
                    continue
                for j in range(i + 1, min(i + 60, len(r))):
                    if r[j-1]["P1"]["hp"] - r[j]["P1"]["hp"] >= 100:
                        pre[r[j-1]["P1"]["action"]] += 1
                        runs = []
                        for k in range(i, j):
                            act = r[k]["P1"]["action"]
                            if runs and runs[-1][0] == act: runs[-1][1] += 1
                            else: runs.append([act, 1])
                        seqs[" > ".join(f"{x}x{n}" for x, n in runs)] += 1
                        break
    print(f"{arm}: our action on the frame before impact {pre.most_common(6)}")
    for s_, n in seqs.most_common(5):
        print(f"  {n}: {s_}")
