"""14.2b scorer (reviewer). Applies the frozen plan in the 14.2b ticket.

M is hp_diff_sum re-scored from round_results, from s41c's side: self_index 0
in p1 cells, 1 in p2 cells. Bot cells use the row's own self_index.

Two cells never played (FightingICE gRPC start failure, exit 0 with 0 games):
f-robust_equal-s43e-p2 and b-robust_equal-ERHEA_PI. Their rerun was stopped on
Henry's call once the verdict was fixed. A family or bot with a missing cell
is reported as missing and left out of the primary (7 families, df 6).

usage: .venv/bin/python eval/research/14.2b/score.py
"""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.bridge_scoring import score_rounds  # noqa: E402
from tools.eval_bridge import mean_interval  # noqa: E402

RUN = ROOT / "eval/research/14.2b/run/ck"
PHASE2 = ROOT / "eval/research/14.0b/phase2/ck"
FAMS = ["s43a", "s43b", "s43c", "s43d", "s43e", "s43f", "s43g", "s43h"]
FULL_FAMS = ["s43a", "s43c", "s43e", "s43g"]
ARMS = ["plain", "searched", "robust_equal"]
BOTS = ["ERHEA_PI", "Thunder2021"]
T975 = {6: 2.4469, 7: 2.3646}
MISSING = {"f-robust_equal-s43e-p2", "b-robust_equal-ERHEA_PI"}


def rows(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def margins(rs, self_index):
    return [score_rounds(r["round_results"], expected_rounds=3,
                         self_index=r["self_index"] if self_index is None else self_index)["hp_diff_sum"]
            for r in rs]


def seat_cell(base, name):
    if f"{name}-p1" in MISSING or f"{name}-p2" in MISSING:
        return {"missing": True, "pooled": None}
    p1 = margins(rows(base / f"{name}-p1" / "checkpoint.jsonl"), 0)
    p2 = margins(rows(base / f"{name}-p2" / "checkpoint.jsonl"), 1)
    s0, s1 = mean_interval(p1), mean_interval(p2)
    return {"seat0": [round(v, 1) for v in s0] + [len(p1)],
            "seat1": [round(v, 1) for v in s1] + [len(p2)],
            "pooled": (s0[0] + s1[0]) / 2}


def robust_counts(paths_keys):
    tot = {}
    for path, key in paths_keys:
        for r in rows(path):
            for k, v in (r.get(key) or {}).items():
                tot[k] = tot.get(k, 0) + v
    if tot.get("decisions"):
        tot["override_rate"] = round(tot["overrides"] / tot["decisions"], 4)
        tot["a0_outside_rate"] = round(tot["a0_outside_top3"] / tot["decisions"], 4)
    return tot


def main():
    out = {"engine_check": {}, "families": {}, "bots": {}, "h2h": {}, "full": {}, "robust_counts": {}}
    # Engine check: searched reproduces phase 2 game for game.
    bad = []
    for fam in FAMS:
        for seat in ("p1", "p2"):
            a = rows(RUN / f"f-searched-{fam}-{seat}" / "checkpoint.jsonl")
            b = rows(PHASE2 / f"p2-s41c-{fam}-{seat}" / "checkpoint.jsonl")
            same = len(a) == len(b) and all(x["round_results"] == y["round_results"] for x, y in zip(a, b))
            if not same:
                bad.append(f"{fam}-{seat}")
    t_new = rows(RUN / "b-searched-Thunder2021" / "Thunder2021.jsonl")
    t_old = rows(PHASE2 / "re-bs41c-Thunder2021" / "Thunder2021.jsonl")
    thunder_same = len(t_new) == len(t_old) and all(
        x["round_results"] == y["round_results"] for x, y in zip(t_new, t_old))
    out["engine_check"] = {"lockstep_mismatch": bad, "thunder_same": thunder_same}

    for arm in ARMS:
        out["families"][arm] = {fam: seat_cell(RUN, f"f-{arm}-{fam}") for fam in FAMS}
        out["bots"][arm] = {}
        for bot in BOTS:
            if f"b-{arm}-{bot}" in MISSING:
                out["bots"][arm][bot] = None
                continue
            m = margins(rows(RUN / f"b-{arm}-{bot}" / f"{bot}.jsonl"), None)
            out["bots"][arm][bot] = [round(v, 1) for v in mean_interval(m)] + [len(m)]
    used = [f for f in FAMS if out["families"]["robust_equal"][f]["pooled"] is not None]
    deltas = [out["families"]["robust_equal"][f]["pooled"] - out["families"]["searched"][f]["pooled"]
              for f in used]
    mean_d = statistics.mean(deltas)
    half = T975[len(deltas) - 1] * statistics.stdev(deltas) / len(deltas) ** 0.5
    out["primary"] = {"delta_by_family": {f: round(d, 1) for f, d in zip(used, deltas)},
                      "families_used": len(used),
                      "mean": round(mean_d, 1), "low": round(mean_d - half, 1),
                      "high": round(mean_d + half, 1)}
    # Head-to-head from robust_equal's side: P1 in h2h-p1, P2 in h2h-p2.
    out["h2h"] = seat_cell(RUN, "h2h")
    # Full-budget diagnostic, 30 games.
    for fam in FULL_FAMS:
        full = seat_cell(RUN, f"x-full-{fam}")
        out["full"][fam] = {"full": full, "delta_vs_searched": round(
            full["pooled"] - out["families"]["searched"][fam]["pooled"], 1)}
    # The surviving seat-1 half of the s43e robust_equal cell, for the record.
    e1 = margins(rows(RUN / "f-robust_equal-s43e-p1" / "checkpoint.jsonl"), 0)
    s1 = margins(rows(RUN / "f-searched-s43e-p1" / "checkpoint.jsonl"), 0)
    out["s43e_seat0_only"] = {"robust_equal": round(statistics.mean(e1), 1),
                              "searched": round(statistics.mean(s1), 1)}
    out["robust_counts"]["robust_equal_families"] = robust_counts(
        [(RUN / f"f-robust_equal-{f}-p1" / "checkpoint.jsonl", "robust") for f in FAMS]
        + [(RUN / f"f-robust_equal-{f}-p2" / "checkpoint.jsonl", "opponent_robust") for f in FAMS
           if f"f-robust_equal-{f}-p2" not in MISSING])
    out["robust_counts"]["robust_equal_bots"] = robust_counts(
        [(RUN / f"b-robust_equal-{b}" / f"{b}.jsonl", "robust") for b in BOTS
         if f"b-robust_equal-{b}" not in MISSING])
    out["robust_counts"]["robust_full"] = robust_counts(
        [(RUN / f"x-full-{f}-p1" / "checkpoint.jsonl", "robust") for f in FULL_FAMS]
        + [(RUN / f"x-full-{f}-p2" / "checkpoint.jsonl", "opponent_robust") for f in FULL_FAMS])

    guards = {f"bot_{b}": (None if out["bots"]["robust_equal"][b] is None
                          else out["bots"]["robust_equal"][b][0] >= out["bots"]["searched"][b][0] - 50)
              for b in BOTS}
    guards["h2h"] = out["h2h"]["pooled"] >= -50
    out["guards"] = guards
    p = out["primary"]
    if p["mean"] >= 50 and p["low"] > 0 and all(g is True for g in guards.values()):
        verdict = "PASS"
    elif p["mean"] <= -50 or p["high"] < 0 or (p["mean"] >= 50 and p["low"] > 0):
        verdict = "FAIL"
    else:
        verdict = "INCONCLUSIVE"
    out["verdict"] = verdict

    for arm in ARMS:
        for f in FAMS:
            if out["families"][arm][f]["pooled"] is not None:
                out["families"][arm][f]["pooled"] = round(out["families"][arm][f]["pooled"], 1)
    out["h2h"]["pooled"] = round(out["h2h"]["pooled"], 1)
    for f in FULL_FAMS:
        out["full"][f]["full"]["pooled"] = round(out["full"][f]["full"]["pooled"], 1)

    print("engine check:", out["engine_check"])
    print(f"{'':14s}" + "".join(f"{f:>8s}" for f in FAMS) + "    mean")
    for arm in ARMS:
        v = [out["families"][arm][f]["pooled"] for f in FAMS]
        print(f"{arm:14s}" + "".join("    miss" if x is None else f"{x:8.1f}" for x in v)
              + f"  {statistics.mean([x for x in v if x is not None]):6.1f}")
    print("primary delta", p)
    print("bots", out["bots"])
    print("h2h", out["h2h"])
    print("full", {f: out["full"][f]["delta_vs_searched"] for f in FULL_FAMS})
    print("robust counts", out["robust_counts"])
    print("guards", guards, "VERDICT", verdict)
    (ROOT / "eval/research/14.2b/score.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
