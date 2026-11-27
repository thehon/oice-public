"""Cross-fitted 14.1b contrasts. Select the best with judge seeds 14108/14109 and evaluate with 14110/14111."""
import json, sys, collections, random, statistics
rows = json.load(open(sys.argv[1])); extra = json.load(open(sys.argv[2]))
def key(r): return (r["source_game"], r["round"], r["frame"], r["seat"])
J = collections.defaultdict(dict); meta = {}
for r in rows:
    if r.get("judge") and r["candidate"]:
        J[key(r)][r["judge_seed"]] = dict(zip(r["candidate"], r["q"])); meta[key(r)] = (r["split"], r["tag"])
for r in extra:
    if r["candidate"]: J[key(r)][r["judge_seed"]] = dict(zip(r["candidate"], r["q"]))
def mean2(a, b): return {x: (a[x] + b[x]) / 2 for x in a if x in b}
diffs = []
for k, v in J.items():
    if 14110 in v and 14111 in v:
        diffs += [abs(v[14110][x] - v[14111][x]) for x in v[14110] if x in v[14111]]
mp_ = 2 * statistics.median(diffs)
default = {}
plain = {}
for r in rows:
    if r.get("judge") or r.get("oracle"): continue
    if (r["candidates"], r["horizon"], r["model"]) == ("top3", 16, "self"):
        default[key(r) + (r["repeat"],)] = (r["action"], r["candidate"])
        plain[key(r)] = r["plain_action"]
def boot(per_game, n=2000, seed=14103):
    games = list(per_game); rng = random.Random(seed); vals = []
    for _ in range(n):
        pick = [rng.choice(games) for _ in games]
        xs = [x for g in pick for x in per_game[g]]
        vals.append(sum(xs) / len(xs))
    vals.sort(); xs = [x for g in games for x in per_game[g]]
    return round(sum(xs) / len(xs), 3), round(vals[int(0.025 * n)], 3), round(vals[int(0.975 * n) - 1], 3), len(xs)
out = {"m_prime": round(mp_, 2)}
for split in ("calibration", "reserved"):
    om, sh_n, sh_o, floor = (collections.defaultdict(list) for _ in range(4))
    for k, v in J.items():
        if meta.get(k, (None,))[0] != split or not all(s in v for s in (14108, 14109, 14110, 14111)): continue
        sel = mean2(v[14108], v[14109]); ev = mean2(v[14110], v[14111])
        best = max(sel, key=sel.get)
        if best not in ev: continue
        floor[k[0]].append(1.0 if max(ev.values()) - ev[best] >= mp_ else 0.0)
        tag = meta[k][1]
        for rep in (14105, 14106, 14107):
            d = default.get(k + (rep,))
            if d is None or d[0] not in ev: continue
            act, cand = d
            om[k[0]].append(1.0 if (best not in cand[:3] and ev[best] - ev[act] >= mp_) else 0.0)
            pa = plain.get(k)
            if pa in ev:
                fail = ev[best] - ev[pa] >= mp_ and ev[best] - ev[act] >= mp_
                (sh_n if tag != "ordinary" else sh_o)[k[0]].append(1.0 if fail else 0.0)
    out[split] = {"floor_selection_worse_by_m": boot(floor), "omission": boot(om),
                  "shared_neutral": boot(sh_n), "ordinary_failure": boot(sh_o)}
print(json.dumps(out, indent=1))
