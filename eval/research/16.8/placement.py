#!/usr/bin/env python3
"""16.8. Core placement for box.sh: which physical cores each cell's process and JVM are pinned to.

usage: placement.py [--lscpu FILE] [--smt-split] NAME:KIND[:CORES] ...
  KIND  plain  CORES physical cores for ours and CORES for the JVM, any free cores (16.7's layout)
        same   ours and the JVM on cores of one L3 domain (one CCD)
        split  ours on one L3 domain, the JVM on another
prints one line per cell: NAME|ours cpus|jvm cpus
With --smt-split a core contributes only its first hardware thread to the list; the rest of the threads are
printed on a third field, `rest`, for cpu_load. Without it both threads of a core are in the cpu list.
A request that cannot be placed is an error, never a fallback to another layout.
"""
import argparse
import subprocess
import sys


def physical_cores(text):
    """[(l3 id, [cpus])] per physical core, from `lscpu -p=CPU,CORE,CACHE` text."""
    cores = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        cpu, core = int(parts[0]), int(parts[1])
        cache = parts[2].split(":") if len(parts) > 2 and parts[2] else []
        l3 = cache[3] if len(cache) > 3 else None
        cores.setdefault(core, {"l3": l3, "cpus": []})["cpus"].append(cpu)
    return [(v["l3"], sorted(v["cpus"])) for _, v in sorted(cores.items())]


def allocate(cores, requests, smt_split=False):
    """requests: [(name, kind, n)]. Returns {name: (ours, jvm, rest)} as cpu lists."""
    free = list(range(len(cores)))
    groups = {}
    for i in free:
        groups.setdefault(cores[i][0], []).append(i)
    taken = set()

    def take(candidates, n):
        got = [i for i in candidates if i not in taken][:n]
        if len(got) < n:
            return None
        taken.update(got)
        return got

    out = {}
    for name, kind, n in requests:
        if kind == "plain":
            ours = take(free, n)
            jvm = take(free, n) if ours is not None else None
        elif kind == "same":
            ours = jvm = None
            for members in groups.values():
                if len([i for i in members if i not in taken]) >= 2 * n:
                    ours = take(members, n)
                    jvm = take(members, n)
                    break
        elif kind == "split":
            ours = jvm = None
            keys = [k for k in groups if k is not None]
            for a in keys:
                if len([i for i in groups[a] if i not in taken]) < n:
                    continue
                for b in keys:
                    if b != a and len([i for i in groups[b] if i not in taken]) >= n:
                        ours, jvm = take(groups[a], n), take(groups[b], n)
                        break
                if ours is not None:
                    break
        else:
            raise SystemExit(f"placement: unknown kind {kind!r}")
        if ours is None or jvm is None:
            raise SystemExit(f"placement: cannot place {name} ({kind}, {n} + {n} cores) on this box")
        def cpus(idx):
            if smt_split:
                return [cores[i][1][0] for i in idx], [c for i in idx for c in cores[i][1][1:]]
            return [c for i in idx for c in cores[i][1]], []
        o, orest = cpus(ours)
        j, jrest = cpus(jvm)
        out[name] = (o, j, orest + jrest)
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--lscpu", help="a saved `lscpu -p=CPU,CORE,CACHE`; default runs lscpu")
    parser.add_argument("--smt-split", action="store_true")
    parser.add_argument("cells", nargs="+")
    args = parser.parse_args(argv)
    text = open(args.lscpu).read() if args.lscpu else subprocess.run(
        ["lscpu", "-p=CPU,CORE,CACHE"], capture_output=True, text=True, check=True).stdout
    import os
    ok = os.sched_getaffinity(0)
    cores = [(l3, cpus) for l3, cpus in physical_cores(text) if all(c in ok for c in cpus)]
    requests = []
    for item in args.cells:
        parts = item.split(":")
        requests.append((parts[0], parts[1], int(parts[2]) if len(parts) > 2 else 4))
    for name, (o, j, rest) in allocate(cores, requests, args.smt_split).items():
        print(f"{name}|{','.join(map(str, o))}|{','.join(map(str, j))}|{','.join(map(str, rest))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
