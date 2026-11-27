#!/usr/bin/env python3
"""Task 16.8. A load knob for the development check: busy-loop on given cores for a given time.

M2 makes the ship late against the bots by loading the SMT siblings of the cores a cell uses (the load is the
same for both arms). Nothing here touches a game; it only burns CPU.

  tools/cpu_load.py --cpus 8,9,10,11 --seconds 3600
  tools/cpu_load.py --siblings-of 0,1,2,3 --seconds 3600      (their hyperthread siblings, not the cores)

One process per core, each pinned with sched_setaffinity, stopping at the deadline or on SIGTERM/SIGINT.
`--dry` prints the cores and exits.
"""
import argparse
import os
import signal
import sys
import time
from multiprocessing import Process

SYS_CPU = "/sys/devices/system/cpu"


def parse_cpus(text):
    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def siblings_of(cpus, sys_cpu=SYS_CPU):
    """The hyperthread siblings of `cpus` that are not themselves in `cpus`, from sysfs. A cpu with no sibling
    list is refused rather than guessed."""
    own = set(cpus)
    found = set()
    for cpu in cpus:
        path = os.path.join(sys_cpu, f"cpu{cpu}", "topology", "thread_siblings_list")
        try:
            with open(path, encoding="utf-8") as handle:
                group = parse_cpus(handle.read().strip())
        except OSError as exc:
            raise SystemExit(f"cpu_load: no SMT sibling list for cpu {cpu}: {exc}")
        found.update(c for c in group if c not in own)
    return sorted(found)


def burn(cpu, seconds):
    try:
        os.sched_setaffinity(0, {cpu})
    except OSError as exc:
        print(f"cpu_load: cannot pin to {cpu}: {exc}", file=sys.stderr)
        return
    stop = [False]
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__(0, True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__(0, True))
    end = time.monotonic() + seconds
    x = 1
    while not stop[0] and time.monotonic() < end:
        for _ in range(20000):
            x = (x * 1103515245 + 12345) & 0x7FFFFFFF


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--cpus", help="cores to load, for example 8,9 or 8-11")
    group.add_argument("--siblings-of", help="load the SMT siblings of these cores")
    parser.add_argument("--seconds", type=float, required=True)
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args(argv)
    if args.seconds <= 0:
        parser.error("--seconds must be positive")
    cpus = parse_cpus(args.cpus) if args.cpus else siblings_of(parse_cpus(args.siblings_of))
    if not cpus:
        raise SystemExit("cpu_load: no cores to load (no SMT siblings?)")
    print("cpu_load: cores " + ",".join(map(str, cpus)) + f" for {args.seconds:g} s", flush=True)
    if args.dry:
        return 0
    procs = [Process(target=burn, args=(cpu, args.seconds)) for cpu in cpus]
    for proc in procs:
        proc.start()

    def stop(*_):
        for proc in procs:
            if proc.is_alive():
                proc.terminate()
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    for proc in procs:
        proc.join()
    return 0


if __name__ == "__main__":
    sys.exit(main())
