"""8.10ar driver (reviewer): 8.9r's head-to-head cells at --honest 4 --honest-proto."""
import sys
sys.path.insert(0, ".")
from run8r import run, CK
me = CK("s19-pfsp300m-d8-s76")
opps = {"self": (me, "100"), "greedy": (CK("s19-s76-argmax"), "100")}
# --honest-proto first: env_eval rejects a bare flag in last position.
flag = ["--honest-proto", "--search", "3,4,16", "--search-threads", "4", "--honest", "4"]
jobs = []
for name, (w, per) in opps.items():
    for seat in (0, 1):
        for seed in (1, 2):
            jobs.append((f"810ar/{name}-seat{seat}-seed{seed}.txt",
                         ["--weights", me, "--opponent-weights", w, "--seat", str(seat), "--seed", str(seed),
                          "--episodes", per, *flag]))
if __name__ == "__main__":
    for job in jobs:
        print("done", run(job), flush=True)
    print("ALL DONE", flush=True)
