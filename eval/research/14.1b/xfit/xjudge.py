"""14.1b cross-fit: two more judge rollout seeds (14110, 14111) on the frozen 480 states."""
import json, sys, time, pickle, multiprocessing as mp
sys.path.insert(0, ".")
import tools.research14_probe as P
from pathlib import Path
W = P.ROOT / P.SOURCES["s41c"]
def work(t):
    _i, s, m, decisions, _p = t
    rnd = decisions[s["index"]]["round"]
    out = []
    for seed in (14110, 14111):
        rec = P.search_axis(Path(s["record"]), m, W, s["seat"], seed, P.REPEAT_SEEDS[0], rnd, s["frame"],
                            candidates="all", horizon=64, model="self", lead="target")
        out.append({"source_game": s["source_game"], "round": rnd, "frame": s["frame"], "seat": s["seat"],
                    "tag": s["tag"], "split": m["split"], "judge_seed": seed,
                    "candidate": rec["candidate"], "q": rec["q"]})
    return out
if __name__ == "__main__":
    tasks = pickle.load(open("/root/f14b_tasks.pkl", "rb"))
    t = time.time()
    with mp.get_context("spawn").Pool(120) as pool:
        res = [x for chunk in pool.map(work, tasks, chunksize=1) for x in chunk]
    json.dump(res, open("/root/xjudge_rows.json", "w"))
    print("rows", len(res), "seconds", round(time.time() - t), flush=True)
