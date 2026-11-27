#!/usr/bin/env python3
"""14.7b real-time bot check scorer (reviewer), frozen before any game.
M per game re-scored from round_results (self index 0, p1). Per bot, all must hold for PASS:
  strength: X - S >= -50 HP (point estimate; Welch 95% interval reported)
  timing:   X share of frames over 16.67 ms <= max(1%, S's share in the same bot cell)
Every cell must have 100 games. PASS -> X is eligible for adoption (Henry decides). FAIL -> the ship stays."""
import json, math, statistics as st, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.bridge_scoring import score_rounds  # noqa: E402

base = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent


def cell(name, bot):
    rows = [json.loads(l) for l in open(base / "ck" / name / f"{bot}.jsonl") if l.strip()]
    if len(rows) != 100:
        sys.exit(f"{name}: {len(rows)} games, the contract is 100")
    m = [score_rounds(r["round_results"], expected_rounds=3, self_index=0)["hp_diff_sum"] for r in rows]
    lat = json.load(open(base / "reports" / f"{name}.json"))["latency"]
    return {"M": st.mean(m), "var": st.variance(m), "n": len(m),
            "wins": sum(r.get("match_outcome") == "win" for r in rows),
            "late_share": lat["over_16_67_ms"] / lat["n"], "p99_ms": lat["p99_ms"], "max_ms": lat["max_ms"],
            "recovered": sum(bool(r.get("java_log_recovered")) for r in rows)}


out, ok = {}, True
for bot in ("Thunder2021", "ERHEA_PI"):
    s, x = cell(f"S-{bot}", bot), cell(f"X-{bot}", bot)
    d = x["M"] - s["M"]; se = math.sqrt(s["var"] / s["n"] + x["var"] / x["n"])
    bar = max(0.01, s["late_share"])
    r = {"S": s, "X": x, "X-S": [d, d - 1.96 * se, d + 1.96 * se], "timing_bar": bar,
         "strength_ok": d >= -50, "timing_ok": x["late_share"] <= bar}
    ok &= r["strength_ok"] and r["timing_ok"]
    out[bot] = r
    print(f"{bot}: S M {s['M']:+.0f} wins {s['wins']} late {100*s['late_share']:.2f}% | X M {x['M']:+.0f} wins {x['wins']} "
          f"late {100*x['late_share']:.2f}% | X-S {d:+.0f} [{d-1.96*se:+.0f}, {d+1.96*se:+.0f}] "
          f"strength {'ok' if r['strength_ok'] else 'FAIL'} timing {'ok' if r['timing_ok'] else 'FAIL'}")
out["verdict"] = "PASS" if ok else "FAIL"
print(out["verdict"])
json.dump(out, open(base / "score.json", "w"), indent=2)
