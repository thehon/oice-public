#!/usr/bin/env python3
"""18.0a Stage-2 scorer: the 8-bot held-in SOTA scorecard plus exploitability (decision D4, FROZEN).

Reads one `eval_bridge` report per bot from --cand-dir (any *.json; the bot comes from the report's opponent.jar_ai,
never from the file name). CONFIRMED needs all of: 8 bots with n >= 50 games; real-time late share (latency.over_16_67_ms
/ latency.n, n counts decisions) <= 0.5% on every bot; Tier A (Thunder2021, ERHEA_PI) match win rate >= 0.90 and M >= 200;
Tier B (6 bots) match win rate >= 0.95. A missing bot or short cell is PARTIAL. M is the per-game HP margin summed over
rounds (results.hp_differential.mean = the mean of 16.10/16.12's hp_diff_sum). Reported, never gating: candidate - base per
bot, --h2h-json, exploitability (--exploit-json vs --base-exploit-json), the --predict-json record (schema checked, sha256).
BlackMamba is refused everywhere: file names, CLI, report text.

usage: sota_score.py --cand-dir DIR --out PATH [--base-dir DIR] [--exploit-json P] [--base-exploit-json P]
                     [--predict-json P] [--h2h-json P]
"""
import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

TIER_A = ("Thunder2021", "ERHEA_PI")
TIER_B = ("TeraThunder", "RHEA_PI", "ReiwaThunder", "MctsAi23i", "MctsAiZoning", "JayBot_GM")
HELD_IN_BOTS = TIER_A + TIER_B
MIN_GAMES = 50
LATE_CAP = 0.005
A_WR, A_M, B_WR = 0.90, 200.0, 0.95
PREDICT_KEYS = ("candidate", "baseline", "predicted_winner", "basis")
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}


class Refusal(SystemExit):
    pass


def refuse_blackmamba(text, where):
    if "blackmamba" in str(text).lower():
        print(f"REFUSED: {where} names BlackMamba. BlackMamba is held out and is never scored here.", file=sys.stderr)
        raise Refusal(2)


def read_json(path):
    refuse_blackmamba(path, f"path {path}")
    text = Path(path).read_text()
    refuse_blackmamba(text, f"file {path}")
    return json.loads(text)


def cell(report):
    res = report["results"]
    wr = res["match_win_rate"]
    lat = report["latency"]
    return {"n": wr["n"], "match_win_rate": wr["value"], "M": res["hp_differential"]["mean"],
            "late_share": (lat["over_16_67_ms"] / lat["n"]) if lat["n"] else None}


def load_dir(directory, what):
    out, seen = {}, {}
    files = sorted(Path(directory).glob("*.json"))
    if not files:
        raise SystemExit(f"{what}: no *.json reports in {directory}")
    for f in files:
        rep = read_json(f)
        bot = (rep.get("opponent") or {}).get("jar_ai")
        if not bot:
            raise SystemExit(f"{what}: {f.name} has no opponent.jar_ai")
        if bot in out:
            raise SystemExit(f"{what}: two reports for {bot}: {seen[bot]} and {f.name}")
        out[bot], seen[bot] = cell(rep), f.name
    return out


def welch(a, b):
    diff = statistics.fmean(a) - statistics.fmean(b)
    se = math.sqrt(statistics.variance(a) / len(a) + statistics.variance(b) / len(b))
    return [diff, diff - 1.96 * se, diff + 1.96 * se]


def paired(deltas):
    n = len(deltas)
    mean = statistics.fmean(deltas)
    if n < 2:
        return [mean, None, None]
    half = T975.get(n - 1, 1.96) * statistics.stdev(deltas) / math.sqrt(n)
    return [mean, mean - half, mean + half]


def attacker_values(rows):
    return {r["seed"]: (r["attacker_M_seat0"] + r["attacker_M_seat1"]) / 2 for r in rows}


def exploitability(cand_rows, base_rows):
    cv = attacker_values(cand_rows)
    out = {"cand_mean": statistics.fmean(cv.values()), "cand_max": max(cv.values()), "n_cand": len(cv)}
    if base_rows is None:
        return out
    bv = attacker_values(base_rows)
    out.update({"base_mean": statistics.fmean(bv.values()), "base_max": max(bv.values()), "n_base": len(bv)})
    if set(cv) == set(bv) and len(cv) >= 2:
        out["cand_minus_base"] = {"method": "paired by seed", "mean_ci": paired([cv[s] - bv[s] for s in sorted(cv)])}
    elif len(cv) >= 2 and len(bv) >= 2:
        out["cand_minus_base"] = {"method": "Welch", "mean_ci": welch(list(cv.values()), list(bv.values()))}
    return out


def verdict(cells):
    fails, partial = [], []
    for bot in HELD_IN_BOTS:
        c = cells.get(bot)
        if c is None:
            partial.append(f"{bot}: no report")
        elif c["n"] < MIN_GAMES:
            partial.append(f"{bot}: n={c['n']} < {MIN_GAMES}")
    for bot, c in cells.items():
        if c["late_share"] is None or c["late_share"] > LATE_CAP:
            fails.append(f"latency {bot}: late share {c['late_share']} > {LATE_CAP}")
    for bot in TIER_A:
        c = cells.get(bot)
        if c and c["match_win_rate"] < A_WR:
            fails.append(f"Tier A floor {bot}: win rate {c['match_win_rate']:.3f} < {A_WR}")
        if c and c["M"] < A_M:
            fails.append(f"Tier A floor {bot}: M {c['M']:.1f} < {A_M}")
    for bot in TIER_B:
        c = cells.get(bot)
        if c and c["match_win_rate"] < B_WR:
            fails.append(f"Tier B floor {bot}: win rate {c['match_win_rate']:.3f} < {B_WR}")
    if partial:
        return "PARTIAL", partial + fails
    return ("NOT CONFIRMED", fails) if fails else ("CONFIRMED", [])


def summary(cells):
    held = [cells[b] for b in HELD_IN_BOTS if b in cells]
    if not held:
        return {}
    return {"mean_M": statistics.fmean(c["M"] for c in held), "worst_M": min(c["M"] for c in held),
            "mean_match_win_rate": statistics.fmean(c["match_win_rate"] for c in held),
            "worst_match_win_rate": min(c["match_win_rate"] for c in held),
            "max_late_share": max((c["late_share"] or 0.0) for c in held)}


def predict_record(path):
    raw = Path(path).read_bytes()
    rec = read_json(path)
    missing = [k for k in PREDICT_KEYS if not isinstance(rec.get(k), str) or not rec[k].strip()]
    if missing:
        raise SystemExit(f"--predict-json is missing or empty: {missing}")
    return {"sha256": hashlib.sha256(raw).hexdigest(), **{k: rec[k] for k in PREDICT_KEYS}}


def score(cand_dir, base_dir=None, exploit=None, base_exploit=None, predict=None, h2h=None):
    cells = load_dir(cand_dir, "cand-dir")
    unknown = sorted(set(cells) - set(HELD_IN_BOTS))
    if unknown:
        raise SystemExit(f"cand-dir holds reports for bots outside the roster: {unknown}")
    v, why = verdict(cells)
    out = {"verdict": v, "reasons": why, "bots": cells, "summary": summary(cells)}
    if base_dir:
        base = load_dir(base_dir, "base-dir")
        out["base"] = base
        out["cand_minus_base"] = {b: {"M": cells[b]["M"] - base[b]["M"],
                                      "match_win_rate": cells[b]["match_win_rate"] - base[b]["match_win_rate"]}
                                  for b in HELD_IN_BOTS if b in cells and b in base}
    if exploit:
        out["exploitability"] = exploitability(read_json(exploit), read_json(base_exploit) if base_exploit else None)
    if predict:
        out["prediction"] = predict_record(predict)
    if h2h:
        out["h2h_reported_not_gating"] = read_json(h2h)
    return out


def table(out):
    lines = [f"verdict: {out['verdict']}"] + [f"  - {r}" for r in out["reasons"]]
    lines += ["| bot | n | win rate | M | late share |", "|---|---|---|---|---|"]
    for b in HELD_IN_BOTS:
        c = out["bots"].get(b)
        lines.append(f"| {b} | {c['n']} | {c['match_win_rate']:.3f} | {c['M']:.1f} | {c['late_share']:.4f} |" if c
                     else f"| {b} | - | - | - | - |")
    s = out["summary"]
    if s:
        lines.append(f"mean M {s['mean_M']:.1f}, worst M {s['worst_M']:.1f}, mean win rate {s['mean_match_win_rate']:.3f}, "
                     f"worst win rate {s['worst_match_win_rate']:.3f}, max late share {s['max_late_share']:.4f}")
    for b, d in out.get("cand_minus_base", {}).items():
        lines.append(f"  cand - base {b}: M {d['M']:+.1f}, win rate {d['match_win_rate']:+.3f}")
    return "\n".join(lines)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    for a in argv:
        refuse_blackmamba(a, f"argument {a}")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand-dir", required=True)
    ap.add_argument("--base-dir")
    ap.add_argument("--exploit-json")
    ap.add_argument("--base-exploit-json")
    ap.add_argument("--predict-json")
    ap.add_argument("--h2h-json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = score(a.cand_dir, a.base_dir, a.exploit_json, a.base_exploit_json, a.predict_json, a.h2h_json)
    Path(a.out).write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(table(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
