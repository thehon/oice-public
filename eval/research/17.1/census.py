#!/usr/bin/env python3
"""17.1a census. Which seat played each row of a training batch: the learner, a frozen checkpoint, a scripted bot or a
population member. No GPU, no training.

Two independent computations that must agree:

  layout(...)     the trainer's slot layout, restated from third_party/PufferLib/src/pufferl.cu (the per-buffer loop that
                  assigns every env's two agents a policy: frozen_agent_policy, population_assign in engine/population.h,
                  hist_agent_policy) and counted per class. Rows are agents: each env has two, one per seat.
  from_console()  the same classes counted from the trainer's own lines in a console log:
                    "selfplay frozen_path <path|bot:N> envs=E learner_seat0=a learner_seat1=b"  one per frozen slot
                    "population on N envs members id:n,... share s buffer0 a/b"                   when a population is on
                  A frozen slot's `envs` is the number of envs facing it in the run (all buffers); a bot:N slot is a bot.

Every row is one of: learner (policy 0), frozen checkpoint, bot, population member. With vec.hist_policy_percent 1.0
every env has exactly one learner seat, so learner rows are exactly 50%. The share of an env that is not a history env
(hist_policy_percent below 1) plays both seats as the learner (hist_agent_policy mirror), which this reports as
learner rows too. The rows train.learner_rows_only drops are every class but the learner.

    census.py CONSOLE.log [--buffers 4] [--envs-per-buffer 1024] [--hist-percent 1.0]
    census.py --layout --buffers 4 --envs-per-buffer 1024 --hist-percent 1.0 --frozen 6,2 --population-share 0.203125 --members 1
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

SLOT = re.compile(r"^selfplay frozen_path (\S+) envs=(\d+) learner_seat0=(\d+) learner_seat1=(\d+)\s*$", re.M)
POP = re.compile(r"population on (\d+) envs members (\S+) share ([0-9.]+) buffer0 (\d+)/(\d+)")
CLASSES = ("learner", "checkpoint", "bot", "population")


def population_envs(hist_count, share):
    """engine/population.h population_envs."""
    if not share > 0.0 or hist_count <= 0:
        return 0
    return int(share * hist_count + 0.5)


def layout(buffers, envs_per_buffer, hist_percent, checkpoint_slots, bot_slots, population_share=0.0, members=0):
    """Rows by class for one run, from the layout rules. Slots are listed checkpoints first, then bots; the trainer's
    slot order does not change a count. Raises ValueError for a layout the trainer would refuse."""
    frozen_n = checkpoint_slots + bot_slots
    if frozen_n < 1:
        raise ValueError("no frozen slot: the history envs use hist_agent_policy, not this layout")
    # pufferl.cu: frozen_start = env_count - (int)(frozen_pct * env_count); hist_count = env_count - frozen_start.
    hist = int(hist_percent * envs_per_buffer)
    non_hist = envs_per_buffer - hist
    pop = population_envs(hist, population_share) if members > 0 else 0
    if pop and (pop % (2 * members) != 0 or (hist - pop) % (2 * frozen_n) != 0):
        raise ValueError(f"{pop} population envs in {hist}: not a multiple of {2 * members} (or the recipe envs of "
                         f"{2 * frozen_n})")
    if not pop and hist % (2 * frozen_n) != 0:
        raise ValueError(f"{hist} history envs per buffer is not a multiple of {2 * frozen_n}")
    per_slot = (hist - pop) // frozen_n if frozen_n else 0  # recipe envs per slot and buffer: (index/2) % frozen_n
    rows = dict.fromkeys(CLASSES, 0)
    # One env is two agents (seats). A history env: the learner on one seat, the opponent on the other.
    rows["learner"] += 2 * non_hist + hist
    rows["population"] += pop
    rows["checkpoint"] += per_slot * checkpoint_slots
    rows["bot"] += per_slot * bot_slots
    total = 2 * envs_per_buffer
    assert sum(rows.values()) == total, (rows, total)
    return {k: v * buffers for k, v in rows.items()}, {"envs_per_buffer": envs_per_buffer, "hist_per_buffer": hist,
                                                      "population_per_buffer": pop, "recipe_envs_per_slot": per_slot}


def minibatches(buffers, agents_per_buffer, learner_per_buffer, minibatch_size=8192, horizon=64, replay_ratio=1.0):
    """Minibatches of one epoch that have a learner row, restating train_epoch_gpu / minibatch_has_learner_rows in the
    17.1a patch: minibatch mb takes segments [(mb * mb_segs) % total, +mb_segs) of the agent axis, agent a is a learner row
    when (a % agents_per_buffer) < learner_per_buffer (the learner's block comes first in every buffer). Returns
    (kept, total). A minibatch with no learner row has no loss and, under learner_rows_only, no optimizer step."""
    total_agents = buffers * agents_per_buffer
    mb_segs = minibatch_size // horizon
    total = int(replay_ratio * total_agents * horizon / minibatch_size)
    kept = 0
    for mb in range(total):
        first = (mb * mb_segs) % total_agents
        kept += any(a % agents_per_buffer < learner_per_buffer for a in range(first, first + mb_segs))
    return kept, total


def from_console(path):
    """Classes counted from the trainer's own lines. Returns None when the log has no frozen slot line."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    slots = SLOT.findall(text)
    pop = POP.search(text)
    if not slots and not pop:
        return None
    rows = dict.fromkeys(CLASSES, 0)
    seat_split = []
    for name, envs, seat0, seat1 in slots:
        envs, seat0, seat1 = int(envs), int(seat0), int(seat1)
        if seat0 + seat1 != envs:
            raise ValueError(f"slot {name}: learner_seat0 + learner_seat1 is {seat0 + seat1}, not envs={envs}")
        rows["bot" if name.startswith("bot:") else "checkpoint"] += envs
        seat_split.append((name, seat0, seat1))
    if pop:
        rows["population"] += int(pop[1])
    hist_envs = sum(rows.values())
    rows["learner"] = hist_envs  # one learner seat in each history env; non-history envs are not in the log
    return rows, {"slots": len(slots), "population_line": bool(pop), "seat_split": seat_split,
                  "history_envs": hist_envs}


def shares(rows):
    total = sum(rows.values())
    return {k: (v / total if total else 0.0) for k, v in rows.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("console", nargs="?")
    parser.add_argument("--layout", action="store_true", help="print only the layout computation")
    parser.add_argument("--buffers", type=int, default=4)
    parser.add_argument("--envs-per-buffer", type=int, default=1024)
    parser.add_argument("--hist-percent", type=float, default=1.0)
    parser.add_argument("--minibatch-size", type=int, default=8192)
    parser.add_argument("--horizon", type=int, default=64)
    parser.add_argument("--replay-ratio", type=float, default=1.0)
    parser.add_argument("--frozen", default=None, help="CHECKPOINTS,BOTS frozen slots (layout mode)")
    parser.add_argument("--population-share", type=float, default=0.0)
    parser.add_argument("--members", type=int, default=0)
    args = parser.parse_args(argv)
    out = {}
    if args.console:
        got = from_console(args.console)
        if got is None:
            print("refused: no selfplay frozen_path or population line in the log", file=sys.stderr)
            return 1
        rows, info = got
        out["console"] = {"rows": rows, "shares": shares(rows), **info}
        checkpoints = sum(1 for n, _, _ in info["seat_split"] if not n.startswith("bot:"))
        bots = info["slots"] - checkpoints
        pop_line = POP.search(Path(args.console).read_text(encoding="utf-8", errors="replace"))
        members = len(pop_line[2].split(",")) if pop_line else 0
        share = float(pop_line[3]) if pop_line else 0.0
        if pop_line:
            # the trainer prints share to three places; the arm's own share is n / buffer0_hist
            share = int(pop_line[4]) / int(pop_line[5])
        lay, meta = layout(args.buffers, args.envs_per_buffer, args.hist_percent, checkpoints, bots, share, members)
        out["layout"] = {"rows": lay, "shares": shares(lay), **meta}
        out["agree"] = lay == {k: out["console"]["rows"][k] for k in CLASSES} or (
            args.hist_percent < 1.0 and lay["population"] == out["console"]["rows"]["population"]
            and lay["checkpoint"] == out["console"]["rows"]["checkpoint"] and lay["bot"] == out["console"]["rows"]["bot"])
    else:
        if not args.layout or not args.frozen:
            parser.error("give a console log, or --layout with --frozen CHECKPOINTS,BOTS")
        c, b = (int(x) for x in args.frozen.split(","))
        lay, meta = layout(args.buffers, args.envs_per_buffer, args.hist_percent, c, b, args.population_share,
                           args.members)
        out["layout"] = {"rows": lay, "shares": shares(lay), **meta}
    lay_rows = out["layout"]["rows"]
    kept, total = minibatches(args.buffers, 2 * args.envs_per_buffer, lay_rows["learner"] // args.buffers,
                              args.minibatch_size, args.horizon, args.replay_ratio)
    out["minibatches"] = {"per_epoch": total, "with_a_learner_row": kept,
                          "optimizer_steps_per_epoch_with_learner_rows_only": kept,
                          "minibatch_size": args.minibatch_size, "horizon": args.horizon,
                          "replay_ratio": args.replay_ratio}
    dropped = {k: v for k, v in out["layout"]["rows"].items() if k != "learner"}
    out["learner_rows_only"] = {"kept_share": out["layout"]["shares"]["learner"],
                                "dropped_share": sum(dropped.values()) / sum(out["layout"]["rows"].values())}
    print(json.dumps(out, indent=1, sort_keys=True))
    return 0 if out.get("agree", True) else 2


if __name__ == "__main__":
    sys.exit(main())
