import json,sys,statistics as st,math
sys.path.insert(0,"eval/research/16.10"); import score as S
R="eval/research/16.10/stage1-readscope-round/ck"; O="eval/research/16.10/stage1/ck"
def rows(d,c): return [json.loads(x) for p in ("p1","p2") for x in open(f"{d}/{c}-{p}/checkpoint.jsonl") if x.strip()]
def M(rs): return st.mean(r["hp_diff_sum"] for r in rs)
def rnd(rs,k):
    v=[]
    for r in rs:
        rr=r["round_results"][k]; s=r["self_index"]; h=rr["remaining_hps"]; v.append(h[s]-h[1-s])
    return st.mean(v)
B=["s49f-B-d14-s181","s49g-B-d14-s182","s49h-B-d14-s183","s49i-B-d14-s184","s49j-B-d14-s185"]
C=["s49a-C-d14-s181","s49b-C-d14-s182","s49c-C-d14-s183","s49d-C-d14-s184","s49e-C-d14-s185"]
d_rm=[];d_rc=[];d_mc=[]
for b,c in zip(B,C):
    br=rows(R,"E1-"+b); bm=rows(O,"E1-"+b); cc=rows(O,"E1-"+c)
    print(b, "round %.1f match %.1f C %.1f | round-scope per round %s | match per round %s | C per round %s"%(M(br),M(bm),M(cc),[round(rnd(br,k)) for k in range(3)],[round(rnd(bm,k)) for k in range(3)],[round(rnd(cc,k)) for k in range(3)]))
    d_rm.append(M(br)-M(bm)); d_rc.append(M(br)-M(cc)); d_mc.append(M(bm)-M(cc))
print("B(round)-B(match)",[round(x) for x in d_rm],S.paired(d_rm))
print("B(round)-C",[round(x) for x in d_rc],S.paired(d_rc))
print("B(match)-C (check vs -132)",S.paired(d_mc))
