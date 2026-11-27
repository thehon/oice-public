import math, statistics as st, sys
from pathlib import Path
OUT = Path(__file__).resolve().parent / "out"
F = ("episode outcome perf hp_diff hp_diff_sum episode_length entropy_in_range attacks_into_block "
     "mean_distance fireballs_per_round time_cornered attacks_landed_per_round decision_policy_entropy "
     "decision_top_prob damage_taken damage_dealt search_ms").split()

def load(paths):
    eps = []
    for p in paths:
        for line in p.read_text().splitlines()[1:]:
            d = dict(zip(F, line.split()))
            eps.append(d)
    return eps

def mean_ci(xs):
    m = st.fmean(xs); se = st.stdev(xs) / math.sqrt(len(xs)) if len(xs) > 1 else 0
    return m, 1.96 * se

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d

def summ(eps):
    n = len(eps); w = sum(e["outcome"] == "W" for e in eps)
    M = mean_ci([float(e["hp_diff_sum"]) for e in eps])
    T = st.fmean(float(e["damage_taken"]) for e in eps); D = st.fmean(float(e["damage_dealt"]) for e in eps)
    ms = st.fmean(float(e["search_ms"]) for e in eps)
    return dict(n=n, W=w / n, Wci=wilson(w, n), M=M[0], Mci=M[1], taken=T, dealt=D, ms=ms)

def fmt(s):
    return (f"n={s['n']:4d} W={s['W']:.3f} [{s['Wci'][0]:.3f},{s['Wci'][1]:.3f}] M={s['M']:7.1f}±{s['Mci']:5.1f} "
            f"taken={s['taken']:6.1f} dealt={s['dealt']:6.1f} ms={s['ms']:.1f}")

def a80():
    print("== 8.0r ==")
    res = {}
    for d in sorted((OUT / "80r").iterdir()):
        for bot in (8, 9):
            ps = sorted(d.glob(f"bot{bot}-seat*-seed*.txt"))
            if len(ps) < 6: continue
            s = summ(load(ps)); res[(d.name, bot)] = s
            print(f"{d.name:24s} bot{bot} {fmt(s)}")
    groups = {"ref": ["s3-obsv3-d8-s75", "s3-obsv3-d8-s76"], "s10": ["s10-botleague-d8-s73", "s10-botleague-d8-s75"],
              "s19": ["s19-pfsp300m-d8-s76", "s19-pfsp300m-d8-s73"]}
    g = {}
    for k, rs in groups.items():
        if all((r, 9) in res for r in rs):
            g[k] = {f: st.fmean(res[(r, 9)][f] for r in rs) for f in ("M", "taken", "dealt")}
            print(f"group {k} bot9 M={g[k]['M']:.1f} taken={g[k]['taken']:.1f} dealt={g[k]['dealt']:.1f}")
    for k in ("s10", "s19"):
        if k in g and "ref" in g:
            gap = g["ref"]["M"] - g[k]["M"]; dd = g["ref"]["dealt"] - g[k]["dealt"]; dt = g[k]["taken"] - g["ref"]["taken"]
            print(f"gap ref-{k} = {gap:.1f} = dealt part {dd:.1f} + taken part {dt:.1f}; dealt share {dd/gap if gap else float('nan'):.2f}")

def a81():
    print("== 8.1r ==")
    base = OUT / "81r"
    rows = {}
    for mode in ("plain", "greedy", "search"):
        for opp in ("bot8", "g999-s76", "exp-s93", "self"):
            for seat in (0, 1):
                ps = sorted((base / mode).glob(f"{opp}-seat{seat}-seed*.txt"))
                if len(ps) < 2: continue
                s = summ(load(ps)); rows[(mode, opp, seat)] = s
                print(f"{mode:6s} {opp:9s} seat{seat} {fmt(s)}")
            ps = sorted((base / mode).glob(f"{opp}-seat*-seed*.txt"))
            if len(ps) == 4:
                rows[(mode, opp, "both")] = s = summ(load(ps)); print(f"{mode:6s} {opp:9s} both  {fmt(s)}")
    for mode in ("greedy", "search"):
        gains = [rows[(mode, o, "both")]["M"] - rows[("plain", o, "both")]["M"]
                 for o in ("g999-s76", "exp-s93") if (mode, o, "both") in rows and ("plain", o, "both") in rows]
        if len(gains) == 2:
            print(f"{mode}: panel gain over plain {st.fmean(gains):+.1f} (g999 {gains[0]:+.1f}, exp {gains[1]:+.1f}); bar > 11")
        h = [rows.get((mode, "self", s)) for s in (0, 1)]
        if all(h):
            print(f"{mode}: h2h W lower bounds {h[0]['Wci'][0]:.3f} / {h[1]['Wci'][0]:.3f} (continue > 0.55 both); "
                  f"upper {h[0]['Wci'][1]:.3f} / {h[1]['Wci'][1]:.3f} (close < 0.55 both, stage B only)")

if __name__ == "__main__":
    a80(); a81()
