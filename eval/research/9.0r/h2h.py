#!/usr/bin/env python3
"""Reviewer h2h summary (8.10e ship test, 9.0r): W with Wilson 95% and M with a normal 95%,
from the searcher's side. A directory ending in p2 is the order where the searcher is seat 2."""
import json,sys,math,statistics as st
def wilson(k,n,z=1.96):
    p=k/n; d=1+z*z/n; c=p+z*z/(2*n); h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))
    return (c-h)/d,(c+h)/d
for d in sys.argv[1:]:
    rows=[json.loads(l) for l in open(d+'/checkpoint.jsonl')]
    flip = d.endswith('p2')
    w=[(1-r['perf']) if flip else r['perf'] for r in rows]
    m=[-r['hp_diff_sum'] if flip else r['hp_diff_sum'] for r in rows]
    n=len(rows); k=sum(w); lo,hi=wilson(k,n)
    mu=st.mean(m); se=st.stdev(m)/math.sqrt(n)
    print(f"{d}: n={n} W={k/n:.3f} [{lo:.3f},{hi:.3f}] M={mu:+.0f} [{mu-1.96*se:+.0f},{mu+1.96*se:+.0f}] sd={st.stdev(m):.0f} draws={sum(1 for r in rows if r['perf']==0.5)} distinct_hp={len(set(r['hp_diff_sum'] for r in rows))}")
