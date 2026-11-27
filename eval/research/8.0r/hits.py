import json, sys, collections
from pathlib import Path
def hits(path, me="P1", opp="P2"):
    d = json.load(open(path)); out = []
    for rnd in d["rounds"]:
        prev = None
        for fr in rnd:
            if prev and fr[me]["hp"] < prev[me]["hp"]:
                proj = [p for p in prev[opp].get("projectiles", [])] if prev[opp].get("projectiles") else []
                out.append(dict(dmg=prev[me]["hp"] - fr[me]["hp"], by=fr[opp]["action"], by_prev=prev[opp]["action"],
                                me_act=prev[me]["action"], me_state=prev[me]["state"], dist=abs(fr[me]["x"]-fr[opp]["x"]),
                                proj=len(fr[opp].get("projectiles") or []), myx=fr[me]["x"]))
            prev = fr
    return out
for p in sys.argv[1:]:
    h = hits(p); tot = sum(x["dmg"] for x in h)
    print(f"\n{p.split('/')[-3]}: {len(h)} hits, {tot} dmg")
    by = collections.Counter(); me = collections.Counter()
    for x in h: by[x["by"]] += x["dmg"]; me[(x["me_act"])] += x["dmg"]
    print("  by opp action:", by.most_common(6))
    print("  my action when hit:", me.most_common(6))
