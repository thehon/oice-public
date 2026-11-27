"""8.0r and 8.1r driver (reviewer). Raw env_eval output per job, resumable."""
import os, subprocess, sys
from multiprocessing import Pool
from pathlib import Path
W = Path(__file__).resolve().parent
B = str(W / "engine/build/env_eval")
ENV = os.environ | {"LD_LIBRARY_PATH": str(W / "third_party/PufferLib/raylib-5.5_linux_amd64/lib")}
CK = lambda r: str(next((W / "ckpt" / r).glob("*.bin")))
OUT = W / "out"
COMMON = ["--rounds", "3", "--round-frames", "3600", "--delay", "14", "--action-repeat", "4",
          "--policy-cadence", "frame", "--policy", "checkpoint"]

def run(job):
    path, argv = job
    path = OUT / path
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run([B, *COMMON, *argv], cwd=W, env=ENV, capture_output=True, text=True)
    if res.returncode != 0:
        sys.stderr.write(f"FAIL {path}: {res.stderr[-500:]}\n")
        return None
    tmp = path.with_suffix(".tmp")
    tmp.write_text(res.stdout)
    tmp.rename(path)
    return path

def jobs_80r():
    runs = ["s3-obsv3-d8-s75", "s3-obsv3-d8-s76", "s10-botleague-d8-s73", "s10-botleague-d8-s75",
            "s19-pfsp300m-d8-s76", "s19-pfsp300m-d8-s73"]
    jobs = []
    for r in runs:
        for bot in (8, 9):
            for seat in (0, 1):
                for seed in (1, 2, 3):
                    jobs.append((f"80r/{r}/bot{bot}-seat{seat}-seed{seed}.txt",
                                 ["--weights", CK(r), "--bot", str(bot), "--seat", str(seat),
                                  "--seed", str(seed), "--episodes", "166"]))
        tdir = OUT / "80r" / r / "trace"
        tdir.mkdir(parents=True, exist_ok=True)
        jobs.append((f"80r/{r}/trace-bot9.txt",
                     ["--weights", CK(r), "--bot", "9", "--seat", "0", "--seed", "1", "--episodes", "1",
                      "--trace", str(tdir / "bot9-seat0.json")]))
    return jobs

def jobs_81r(mode):
    me = CK("s19-pfsp300m-d8-s76")
    opps = {"bot8": ["--bot", "8"], "g999-s76": ["--opponent-weights", CK("s5-g999-d8-s76")],
            "exp-s93": ["--opponent-weights", CK("s6-exp-s75-s93")], "self": ["--opponent-weights", me]}
    flag = {"plain": [], "greedy": ["--search", "1,1,0"],
            "search": ["--search", "3,4,16", "--search-threads", "4"]}[mode]
    jobs = []
    for name, oarg in opps.items():
        if name == "self" and mode == "plain":
            continue
        per = "100" if name == "self" else "50"
        for seat in (0, 1):
            for seed in (1, 2):
                jobs.append((f"81r/{mode}/{name}-seat{seat}-seed{seed}.txt",
                             ["--weights", me, *oarg, "--seat", str(seat), "--seed", str(seed),
                              "--episodes", per, *flag]))
    return jobs

if __name__ == "__main__":
    with Pool(4) as pool:
        for p in pool.imap_unordered(run, jobs_80r() + jobs_81r("plain") + jobs_81r("greedy")):
            print("done", p, flush=True)
    for job in jobs_81r("search"):
        print("done", run(job), flush=True)
    print("ALL DONE", flush=True)
