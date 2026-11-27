"""14P.4e Part 3b agreement (reviewer). Simulator vs jar on the s45 design, bar frozen in the ticket
before any simulator score: per mode, |mean gap of the five paired differences| <= 25,
every per-seed gap |.| <= 40, Spearman of the ten arm scores >= 0.9. Gap = simulator - jar."""
import json, statistics as st
from pathlib import Path
R = Path(__file__).resolve().parent
jar = json.loads((R.parent / "14.5b/eval/summary.json").read_text())
sim = json.loads((R / "sim/summary.json").read_text())

def ranks(v):
    order = sorted(range(len(v)), key=lambda i: v[i]); r = [0.0] * len(v)
    i = 0
    while i < len(v):
        j = i
        while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]: j += 1
        for k in range(i, j + 1): r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r

def spearman(a, b):
    ra, rb = ranks(a), ranks(b); ma, mb = st.mean(ra), st.mean(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return num / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5

out = {}
for mode in ("searched", "plain"):
    js, ss = jar["contrasts"][mode]["per_seed"], sim["contrasts"][mode]["per_seed"]
    gaps = [round(s - j, 1) for s, j in zip(ss, js)]
    arms = list(jar["arms"][mode])
    ja, sa = [jar["arms"][mode][a] for a in arms], [sim["arms"][mode][a] for a in arms]
    cj = [c["pooled"] for a in arms for c in jar["cells"][mode][a].values()]
    cs = [c["pooled"] for a in arms for c in sim["cells"][mode][a].values()]
    cg = [s - j for s, j in zip(cs, cj)]
    r = {"per_seed_gap": gaps, "mean_gap": round(st.mean(gaps), 1), "max_abs_seed_gap": max(map(abs, gaps)),
         "spearman_arms": round(spearman(ja, sa), 3), "arm_level_offset": round(st.mean(sa) - st.mean(ja), 1),
         "cell_pearson": round(st.correlation(cj, cs), 3), "cell_mean_gap": round(st.mean(cg), 1),
         "cell_max_abs_gap": round(max(map(abs, cg)), 1),
         "family_paired": {f: [jar["family_paired"][mode][f], sim["family_paired"][mode][f]] for f in jar["family_paired"][mode]}}
    r["pass"] = abs(r["mean_gap"]) <= 25 and r["max_abs_seed_gap"] <= 40 and r["spearman_arms"] >= 0.9
    out[mode] = r
    print(mode, {k: v for k, v in r.items() if k != "family_paired"})
(R / "agreement.json").write_text(json.dumps(out, indent=2) + "\n")
