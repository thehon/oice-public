#!/usr/bin/env python3
"""14.3b amendment 5. Choose the burn-in W for tactical resets, before any canary trains.

    reset_fidelity.py select  --archive eval/research/14.3a/archive2 --out positions.json
    reset_fidelity.py measure --archive eval/research/14.3a/archive2 --positions positions.json \
        --checkpoint s41c@99614720=PATH --checkpoint s42a@final=PATH \
        --opponent-map opponents.json --out measurements.json
    reset_fidelity.py score   --measurements m.json --out verdict.json

`select` draws 200 validation positions per tag, stratified by opponent, with
selection seed 14302. It never draws a train entry.

`score` reads one record per (position, checkpoint) and applies the frozen gates:

  (a) first free decision: mean KL(pi_ref || pi_W) <= 0.02 nats and its 95th
      percentile <= 0.10, per tag and per checkpoint;
  (b) next 8 free decisions: mean KL <= 0.02 nats, same grouping;
  (c) closed loop, 20 paired rollouts per position per arm: with d the
      per-position mean HP differential (W) - (reference), |mean d| <= 0.25 x the
      across-position SD of the reference's per-position means, and the one-sided
      95% upper bound on the win-rate loss (reference - W) <= 0.05, per tag.

Hidden-state relative L2 is reported per layer and never gated. W is the smallest
of 32, 64 that passes every gate on every tag and both checkpoints; if neither does,
the verdict is `full_prefix` (or infeasible, which the reviewer decides).
These numbers are fixed for all of 14.3. Nothing here reads a result to change them.

Measurement file (JSON):
  {"checkpoints": ["s41c@99614720", "s42a@final"],
   "records": [{"checkpoint": ..., "tag": ..., "position": "source_id",
                "arms": {"32": ARM, "64": ARM, "ref": ARM}}, ...]}
  ARM = {"first_probs": [42 floats], "next_probs": [[42 floats] x 8],   # W arms: probs on the
         "hp_diffs": [20 floats], "wins": [20 floats],                  # reference's states
         "hidden_rel_l2": [per layer floats]}                           # W arms only
  "ref" carries first_probs, next_probs, hp_diffs, wins (paired seeds with the W arms).
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

SELECTION_SEED = 14302
PER_TAG = 200
CANDIDATES = ("32", "64")
MEAN_KL_MAX = 0.02
P95_KL_MAX = 0.10
HP_SD_FRACTION = 0.25
WIN_LOSS_MAX = 0.05
Z95 = 1.6448536269514722  # one-sided 95%
NEXT_DECISIONS = 8


def kl(p, q):
    """KL(p || q) over the legal actions. Zero-probability entries of p contribute nothing."""
    total = 0.0
    for a, b in zip(p, q):
        if a <= 0.0:
            continue
        total += a * math.log(a / max(b, 1e-12))
    return max(total, 0.0)


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return float("nan")
    k = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[k]


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def sd(values):
    if len(values) < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def select(entries, seed=SELECTION_SEED, per_tag=PER_TAG):
    """200 validation positions per tag, round-robin over opponents."""
    pool = {}
    for entry in entries:
        if entry.get("split") != "validation":
            continue
        pool.setdefault(entry["tag"], {}).setdefault(entry.get("opponent"), []).append(entry)
    chosen = []
    for tag in sorted(pool):
        rng = random.Random(f"{seed}:{tag}")
        queues = []
        for opponent in sorted(pool[tag], key=lambda o: str(o)):
            items = sorted(pool[tag][opponent], key=lambda e: e["source_id"] + str(e.get("frame")))
            rng.shuffle(items)
            queues.append(items)
        picked = []
        while len(picked) < per_tag and any(queues):
            for queue in queues:
                if queue and len(picked) < per_tag:
                    picked.append(queue.pop())
        chosen.extend(picked)
    return chosen


def gate_tag(records, arm):
    """The three gates for one (tag, checkpoint, W). Returns the numbers and pass flags."""
    first = [kl(r["arms"]["ref"]["first_probs"], r["arms"][arm]["first_probs"]) for r in records]
    nxt = []
    for r in records:
        ref_next = r["arms"]["ref"]["next_probs"][:NEXT_DECISIONS]
        w_next = r["arms"][arm]["next_probs"][:NEXT_DECISIONS]
        nxt.append(mean([kl(a, b) for a, b in zip(ref_next, w_next)]))
    ref_means = [mean(r["arms"]["ref"]["hp_diffs"]) for r in records]
    d = [mean(r["arms"][arm]["hp_diffs"]) - mean(r["arms"]["ref"]["hp_diffs"]) for r in records]
    loss = [mean(r["arms"]["ref"]["wins"]) - mean(r["arms"][arm]["wins"]) for r in records]
    n = len(records)
    loss_mean = mean(loss)
    upper = loss_mean + Z95 * sd(loss) / math.sqrt(n) if n else float("nan")
    out = {
        "n": n,
        "first_mean_kl": mean(first), "first_p95_kl": percentile(first, 0.95),
        "next_mean_kl": mean(nxt),
        "hp_mean_d": mean(d), "hp_ref_sd": sd(ref_means),
        "win_loss_mean": loss_mean, "win_loss_upper95": upper,
    }
    out["pass_a"] = out["first_mean_kl"] <= MEAN_KL_MAX and out["first_p95_kl"] <= P95_KL_MAX
    out["pass_b"] = out["next_mean_kl"] <= MEAN_KL_MAX
    out["pass_c_hp"] = abs(out["hp_mean_d"]) <= HP_SD_FRACTION * out["hp_ref_sd"]
    out["pass_c_win"] = out["win_loss_upper95"] <= WIN_LOSS_MAX
    out["pass"] = all(out[k] for k in ("pass_a", "pass_b", "pass_c_hp", "pass_c_win"))
    layers = [r["arms"][arm].get("hidden_rel_l2") for r in records if r["arms"][arm].get("hidden_rel_l2")]
    if layers:
        width = min(len(x) for x in layers)
        out["hidden_rel_l2_by_layer"] = [mean([x[i] for x in layers]) for i in range(width)]
    return out


def score(document):
    checkpoints = list(document["checkpoints"])
    groups = {}
    for record in document["records"]:
        groups.setdefault((record["checkpoint"], record["tag"]), []).append(record)
    tags = sorted({tag for _, tag in groups})
    for checkpoint in checkpoints:
        for tag in tags:
            if (checkpoint, tag) not in groups:
                raise ValueError(f"no records for {checkpoint} / {tag}")
    cells = {}
    for arm in CANDIDATES:
        for checkpoint in checkpoints:
            for tag in tags:
                cells[f"{arm}|{checkpoint}|{tag}"] = gate_tag(groups[(checkpoint, tag)], arm)
    passing = [arm for arm in CANDIDATES
               if all(cells[f"{arm}|{c}|{t}"]["pass"] for c in checkpoints for t in tags)]
    return {
        "frozen": {"selection_seed": SELECTION_SEED, "per_tag": PER_TAG, "mean_kl": MEAN_KL_MAX,
                   "p95_kl": P95_KL_MAX, "hp_sd_fraction": HP_SD_FRACTION, "win_loss_upper95": WIN_LOSS_MAX},
        "checkpoints": checkpoints, "tags": tags, "cells": cells,
        "selected_w": int(passing[0]) if passing else None,
        "verdict": f"W{passing[0]}" if passing else "full_prefix",
    }


def lookup_positions(entries, positions):
    """Join a select() file back onto the archive rows that carry the prefix."""
    index = {}
    for entry in entries:
        key = (entry["source_id"], entry["tag"], entry.get("frame"), entry.get("opponent"))
        index.setdefault(key, []).append(entry)
    found = []
    for pos in positions:
        key = (pos["source_id"], pos["tag"], pos.get("frame"), pos.get("opponent"))
        hits = index.get(key, [])
        if len(hits) != 1:
            raise ValueError(f"{len(hits)} archive rows for {key}")
        found.append(hits[0])
    return found


def opponent_kind(name):
    text = str(name)
    if len(text) > 3 and text.startswith("bot") and text[3:].isdigit() and int(text[3:]) in (8, 9):
        return "bot", int(text[3:])
    return "weights", None


def measure_record(binary, entry, checkpoint, weights, opponent_map, rollouts, rollout_seed):
    """One fice_archive fidelity record. opponent_map is name -> weights path."""
    import subprocess
    kind, level = opponent_kind(entry["opponent"])
    cmd = [str(binary), "fidelity",
           "--chars", "third_party/FightingICE7.1/data/characters",
           "--c1", entry["c1"], "--c2", entry["c2"],
           "--policy-weights", str(weights),
           "--seat", str(entry["seat"]), "--seed", str(entry["seed"]),
           "--rounds", str(entry["rounds"]), "--round-frames", str(entry["round_frames"]),
           "--delay", str(entry["delay"]), "--action-repeat", str(entry["action_repeat"]),
           "--java-round-start", str(entry["java_round_start"]),
           "--mirror-spawn", str(entry["mirror_spawn"]),
           "--checkpoint", checkpoint, "--tag", entry["tag"],
           "--position", entry["source_id"],
           "--rollouts", str(rollouts), "--rollout-seed", str(rollout_seed)]
    if kind == "bot":
        cmd.extend(["--opponent-bot", str(level)])
    else:
        path = (opponent_map or {}).get(entry["opponent"])
        if not path:
            raise ValueError(f"no weights for opponent {entry['opponent']}")
        cmd.extend(["--opponent-weights", str(path)])
    actions = "".join(f"{int(pair[0])} {int(pair[1])}\n" for pair in entry["actions"])
    proc = subprocess.run(cmd, input=actions, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or f"fidelity exited {proc.returncode}")
    return json.loads(proc.stdout)


def measure(entries, positions, checkpoints, opponent_map, binary, rollouts=20, rollout_seed=14303,
            limit=None):
    """checkpoints is a list of (name, weights path)."""
    chosen = lookup_positions(entries, positions)
    if limit is not None:
        chosen = chosen[:limit]
    records = []
    for name, weights in checkpoints:
        for entry in chosen:
            records.append(measure_record(binary, entry, name, weights, opponent_map, rollouts,
                                          rollout_seed))
    return {"checkpoints": [name for name, _ in checkpoints], "records": records}


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--archive", required=True)
    s.add_argument("--out", required=True)
    c = sub.add_parser("score")
    c.add_argument("--measurements", required=True)
    c.add_argument("--out", required=True)
    m = sub.add_parser("measure")
    m.add_argument("--archive", required=True)
    m.add_argument("--positions", required=True)
    m.add_argument("--checkpoint", action="append", required=True,
                   help="NAME=path, repeated. NAME is the measurement checkpoint field.")
    m.add_argument("--opponent-map", default=None,
                   help="JSON object of opponent id to weights path. bot8 and bot9 need no entry.")
    m.add_argument("--out", required=True)
    m.add_argument("--binary", default="engine/build/fice_archive")
    m.add_argument("--rollouts", type=int, default=20)
    m.add_argument("--limit", type=int, default=None)
    args = parser.parse_args(argv)
    if args.cmd == "select":
        import reset_archive
        entries = reset_archive.read_entries(Path(args.archive) / "entries.jsonl.gz")
        chosen = select(entries)
        Path(args.out).write_text(json.dumps(
            {"seed": SELECTION_SEED, "positions": [
                {"source_id": e["source_id"], "tag": e["tag"], "opponent": e.get("opponent"),
                 "frame": e.get("frame"), "split": e["split"]} for e in chosen]}, indent=1) + "\n")
        print(f"selected {len(chosen)} validation positions")
        return 0
    if args.cmd == "measure":
        import reset_archive
        checkpoints = []
        for item in args.checkpoint:
            name, sep, path = item.partition("=")
            if not sep or not name or not path:
                print(f"reset_fidelity: --checkpoint {item!r} is not NAME=path", file=sys.stderr)
                return 2
            checkpoints.append((name, path))
        opponent_map = {}
        if args.opponent_map:
            opponent_map = json.loads(Path(args.opponent_map).read_text(encoding="utf-8"))
        positions = json.loads(Path(args.positions).read_text(encoding="utf-8"))["positions"]
        entries = reset_archive.read_entries(Path(args.archive) / "entries.jsonl.gz")
        document = measure(entries, positions, checkpoints, opponent_map, args.binary,
                           rollouts=args.rollouts, limit=args.limit)
        Path(args.out).write_text(json.dumps(document) + "\n", encoding="utf-8")
        print(f"wrote {len(document['records'])} records")
        return 0
    verdict = score(json.loads(Path(args.measurements).read_text()))
    Path(args.out).write_text(json.dumps(verdict, indent=1, sort_keys=True) + "\n")
    print(verdict["verdict"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
