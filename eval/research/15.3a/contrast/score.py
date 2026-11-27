#!/usr/bin/env python3
"""15.3a.1b scorer (reviewer). Applies the frozen choice rule in ARCHITECTURE_IMPLEMENTATION.md 15.3a.1b.
Intervals: 95% percentile bootstrap over games (10,000 resamples, seed 0)."""
import json
import random
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
CANDS = ["bot8", "bot9", "s42a", "self"]
EXTRA = ["s42b", "s42c"]  # 15.3a.6 prep: fitting/calibration contrast candidates, reported, not choosable here
THUNDER = {"starts_per_game": 34.8, "hp_per_start": 796 / 34.8}


def boot(rows, f, n=10000):
    rng = random.Random(0)
    vals = sorted(f([rng.choice(rows) for _ in rows]) for _ in range(n))
    return [vals[int(0.025 * n)], vals[int(0.975 * n) - 1]]


def per_start(rs):
    s = sum(r["starts"] for r in rs)
    return sum(r["dealt60"] for r in rs) / s if s else 0.0


def share(rs):
    s = sum(r["starts"] for r in rs)
    return sum(r["interrupted"] for r in rs) / s if s else 0.0


def main():
    rows = [json.loads(p.read_text()) for p in sorted((HERE / "rows").glob("*.json"))]
    out = {"thunder2021_java_reference": THUNDER, "opponents": {}}
    for opp in CANDS + ["exp1"] + EXTRA:
        rs = [r for r in rows if r["opponent"] == opp]
        if not rs:
            continue
        spg = lambda x: statistics.fmean(r["starts"] for r in x)  # noqa: E731
        out["opponents"][opp] = {
            "games": len(rs), "games_per_seat": [sum(r["seat"] == s for r in rs) for s in (0, 1)],
            "hp_diff_per_game": statistics.fmean(r["hp_diff"] for r in rs),
            "starts_per_game": spg(rs), "starts_per_game_ci": boot(rs, spg),
            "interrupted_share": share(rs), "interrupted_share_ci": boot(rs, share),
            "hp_per_start": per_start(rs), "hp_per_start_ci": boot(rs, per_start),
            "dealt60_per_game": statistics.fmean(r["dealt60"] for r in rs)}
    complete = all(out["opponents"].get(o, {}).get("games") == 40 for o in CANDS + ["exp1"])
    eligible = [o for o in CANDS if o in out["opponents"]
                and out["opponents"][o]["starts_per_game"] >= 10 and out["opponents"][o]["interrupted_share"] <= 0.15]
    best = max(eligible, key=lambda o: out["opponents"][o]["hp_per_start"], default=None)
    if best and out["opponents"][best]["hp_per_start_ci"][0] >= 11:
        verdict = f"CONTRAST: {best}"
    else:
        verdict = "NO SIM CONTRAST"
    out.update({"eligible": eligible, "best_eligible": best, "complete": complete,
                "verdict": verdict if complete else f"PARTIAL ({verdict})"})
    (HERE / "score.json").write_text(json.dumps(out, indent=1) + "\n")
    print(out["verdict"])
    for o, v in out["opponents"].items():
        print(f"{o:5} n={v['games']:3} hp/game {v['hp_diff_per_game']:+7.1f} starts/game {v['starts_per_game']:5.1f} "
              f"interrupted {v['interrupted_share']:.3f} hp/start {v['hp_per_start']:5.1f} "
              f"[{v['hp_per_start_ci'][0]:.1f}, {v['hp_per_start_ci'][1]:.1f}]")


if __name__ == "__main__":
    main()
