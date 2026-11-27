"""8.9r driver (reviewer): honest search cells. Baselines are 8.1r stage A's."""
import sys
sys.path.insert(0, ".")
from run8r import run, CK
me = CK("s19-pfsp300m-d8-s76")
opps = {"g999-s76": (CK("s5-g999-d8-s76"), "50"), "exp-s93": (CK("s6-exp-s75-s93"), "50"),
        "self": (me, "100"), "greedy": (CK("s19-s76-argmax"), "100")}
flag = ["--search", "3,4,16", "--search-threads", "4", "--honest", "4"]
jobs = []
for name, (w, per) in opps.items():
    for seat in (0, 1):
        for seed in (1, 2):
            jobs.append((f"89r/honest/{name}-seat{seat}-seed{seed}.txt",
                         ["--weights", me, "--opponent-weights", w, "--seat", str(seat), "--seed", str(seed),
                          "--episodes", per, *flag]))
if __name__ == "__main__":
    for job in jobs:
        print("done", run(job), flush=True)
    print("ALL DONE", flush=True)
