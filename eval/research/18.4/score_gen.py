#!/usr/bin/env python3
"""18.4a. The PSRO generation scorer and cell lister. Applies the FROZEN rules in ARCHITECTURE_IMPLEMENTATION.md (18.4a reviewer
note 6) and nothing else. Everything is sim `eval_cell`, played PLAIN: search is never used (env_eval refuses it against a cc seat).
Both seats, 200 games a seat; base seeds are 1000 apart: exploiters 5801, probes 5802, main-vs-league 5803, references 5804.

  cells   --step exp|main --gen G ...   the cell queue run_gen.sh executes (name|kind|keep|args lines)
  exp     --sim DIR --gen G [--main RUN@STEP] [--prev-score FILE]   (the main is read from the sweeps' selfplay.frozen_runs)
            Each exploiter and probe plays main G-1. An exploiter QUALIFIES when its pooled margin is >= +50 HP and each seat's margin
            is above 0; `qualified` lists exploiter ids with RUN@STEP (the final checkpoint). Exploitability of main G-1 is the
            probes' mean and max pooled margin with the three per-probe numbers. A probe never qualifies.
  main    --sweep P --sim DIR --bots DIR --gen G
            Each main seed plays every member of its own league (policy members in sim, C bots through tools/eval.py --cadence-mode
            cc, 100 games a bot a seat), s41c plain, and EXP1 (reported only). The PICK is the seed with the higher mean margin over
            its league's non-bot members; a tie goes to the lower seed. The pick's macro-class entropy and guard-macro share come from
            `env_eval --step-log` (4 games a seat against s41c, validate_clones.py's reader); the guard macro ids are read from the
            engine's action table. A missing or short cell is PARTIAL: no pick.
  diversity  one step-log cell (run by run_gen.sh)

Reported every generation and never gating: the probe exploitability of this generation minus the previous one (the convergence
line 18.4b reads).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import statistics
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


base = _load("score1610_184", "eval/research/16.10/score.py")
import bc_export  # noqa: E402
import sweep  # noqa: E402

SEEDS = {"exp": 5801, "probe": 5802, "main": 5803, "ref": 5804}
GAMES, BOT_GAMES, TRACE_GAMES = 200, 100, 4
QUALIFY_POOLED = 50.0
NUM_CLASSES = 42
S41C = "s41c-ctl-d14-s101/0000000099614720.bin"
EXP1 = "s34a2-exp-shipsearch-s95/0000000099614720.bin"
BOT_REPORT = re.compile(r"-psro-(?P<arm>.+)-p(?P<k>[12])-bot(?P<bot>\d+)\.json$")


class Refusal(SystemExit):
    pass


def refuse_blackmamba(text, where):
    if "blackmamba" in str(text).lower():
        print(f"REFUSED: {where} names BlackMamba. It is held out.", file=sys.stderr)
        raise Refusal(2)


# ---------------------------------------------------------------- the frozen rules (pure)

def qualifies(seat_margins, pooled):
    """Pooled margin >= +50 HP and each seat's margin above 0. Exactly +50 qualifies; a seat at 0 does not."""
    return pooled >= QUALIFY_POOLED and all(m > 0 for m in seat_margins)


def exploitability(per_probe):
    """per_probe: {id: pooled margin}. The mean and the max over the probes."""
    if not per_probe:
        return None
    values = list(per_probe.values())
    return {"mean": statistics.fmean(values), "max": max(values), "per_probe": dict(per_probe)}


def pick(means):
    """means: {seed: mean margin over the league's non-bot members}. The higher mean; a tie goes to the lower seed."""
    return sorted(means, key=lambda s: (-means[s], s))[0] if means else None


ACTION_TABLE = ROOT / "engine/fice_action.c"


def engine_issuable():
    """The issuable macro names in the engine's own order: the FICE_A_* entries of fice_issuable[] in engine/fice_action.c. (libfice
    does not export the name table, and an export would change fice.exports.) bc_export.ISSUABLE is only checked against this."""
    text = ACTION_TABLE.read_text()
    body = re.search(r"fice_issuable\[[^\]]*\]\s*=\s*\{(.*?)\};", text, re.S)
    if not body:
        raise SystemExit(f"no fice_issuable[] table in {ACTION_TABLE}")
    names = re.findall(r"FICE_A_([A-Z0-9_]+)", body.group(1))
    if len(names) != NUM_CLASSES:
        raise SystemExit(f"fice_issuable[] has {len(names)} entries, the scorer expects {NUM_CLASSES}")
    return names


def guard_macro_ids():
    """The issuable macro ids whose action is a guard, read from the engine's action table, not from a list here."""
    return [i for i, name in enumerate(engine_issuable()) if name.endswith("_GUARD")]


def diversity(counts):
    """Macro-class entropy (nats over the 42 classes) and the guard macros' share of the issued decisions."""
    total = sum(counts)
    if total <= 0:
        return None
    entropy = -sum((c / total) * math.log(c / total) for c in counts if c > 0)
    guard = sum(counts[i] for i in guard_macro_ids()) / total
    return {"entropy": entropy, "guard_share": guard, "decisions": total}


def convergence(current, previous):
    """This generation's probe exploitability minus the previous one's (negative: the main got harder to exploit)."""
    if not current or not previous:
        return None
    return {"mean": current["mean"] - previous["mean"], "max": current["max"] - previous["max"]}


# ---------------------------------------------------------------- cells

def sweep_main(docs, main=None):
    """The main G-1 the exploiter generation attacks: the one selfplay.frozen_runs every arm of the given sweeps carries. Refuses
    arms that disagree. An explicit `main` must equal it."""
    found = {arm["overrides"].get("selfplay.frozen_runs") for doc in docs for arm in doc["arms"]}
    if len(found) != 1 or None in found:
        raise SystemExit(f"the exploiter and probe arms do not share one selfplay.frozen_runs main ({sorted(map(str, found))})")
    value = next(iter(found))
    if main is not None and main != value:
        raise SystemExit(f"--main {main} is not the sweep's main {value}")
    return value


def ck_path(ck, member):
    run, step = member.rsplit("@", 1)
    return f"{ck}/{run}/{int(step):016d}.bin"


def final_member(arm, base_commit):
    return f"{arm['id']}@{sweep.scheduled_checkpoint_step(arm['overrides'], base_commit)}"


def exp_cells(gen, sweep_exp, sweep_probe, main, ck, episodes=GAMES):
    queue = []
    main = sweep_main((sweep_exp, sweep_probe), main)
    main_path = ck_path(ck, main)
    for doc, kind in ((sweep_exp, "exp"), (sweep_probe, "probe")):
        for arm in doc["arms"]:
            weights = ck_path(ck, final_member(arm, doc["base_commit"]))
            for seat in (0, 1):
                queue.append(f"X-{arm['id']}-p{seat + 1}|sim|0|--weights {weights} --opponent-weights {main_path} --seat {seat} "
                             f"--episodes {episodes} --seed {SEEDS[kind]}")
    return queue


def league_members(arm):
    """(policy members RUN@STEP, bot ids) of a main arm, in its population_runs order."""
    policies, bots = [], []
    for part in str(arm["overrides"]["selfplay.population_runs"]).split(","):
        entry = sweep.parse_frozen_entry(part)
        if entry["kind"] == "bot":
            bots.append(entry["id"])
        else:
            policies.append(f"{entry['run']}@{entry['step']}")
    return policies, bots


def main_cells(gen, doc, ck, episodes=GAMES, bot_episodes=BOT_GAMES, trace_games=TRACE_GAMES):
    queue = []
    for arm in doc["arms"]:
        mid = arm["id"]
        weights = ck_path(ck, final_member(arm, doc["base_commit"]))
        policies, bots = league_members(arm)
        for seat in (0, 1):
            k = seat + 1
            for member in policies:
                queue.append(f"L-{mid}-{member.split('@')[0]}-p{k}|sim|0|--weights {weights} --opponent-weights {ck_path(ck, member)} "
                             f"--seat {seat} --episodes {episodes} --seed {SEEDS['main']}")
            queue.append(f"B-{mid}-p{k}|bots|0|--bots {','.join(map(str, bots))} --policy checkpoint --weights {weights} "
                         f"--episodes {bot_episodes} --seeds {SEEDS['main']} --seat {seat} --label psro-{mid}-p{k} "
                         f"--cadence-mode cc --no-build")
            for tag, opp in (("s41c", S41C), ("exp1", EXP1)):
                queue.append(f"R-{mid}-{tag}-p{k}|sim|0|--weights {weights} --opponent-weights {ck}/{opp} --seat {seat} "
                             f"--episodes {episodes} --seed {SEEDS['ref']}")
            queue.append(f"D-{mid}-p{k}|diversity|0|--weights {weights} --opponent-weights {ck}/{S41C} --seat {seat} "
                         f"--episodes {trace_games} --seed {SEEDS['ref']}")
    return queue


# ---------------------------------------------------------------- scoring

def sim_games(sim, name, expect, partial):
    got = base.games(Path(sim) / "ck" / name / "checkpoint.jsonl")
    if got is None:
        partial.append(f"{name}: no games")
        return None
    if len(got) != expect:
        partial.append(f"{name}: {len(got)} of {expect} games")
        return None
    return got


def two_seats(sim, prefix, partial, expect=GAMES):
    """(pooled mean, [seat 1 mean, seat 2 mean]) of the cell pair <prefix>-p1, -p2; None unless both are complete."""
    seats = []
    for k in (1, 2):
        got = sim_games(sim, f"{prefix}-p{k}", expect, partial)
        if got is None:
            return None
        seats.append(got)
    return statistics.fmean(seats[0] + seats[1]), [statistics.fmean(s) for s in seats]


def score_exp(gen, doc_exp, doc_probe, main, sim, prev_score=None):
    main = sweep_main((doc_exp, doc_probe), main)
    partial = []
    exploiters, qualified, probes = {}, [], {}
    for doc, kind in ((doc_exp, "exp"), (doc_probe, "probe")):
        for arm in doc["arms"]:
            got = two_seats(sim, f"X-{arm['id']}", partial)
            if got is None:
                continue
            pooled, seats = got
            if kind == "probe":
                probes[arm["id"]] = pooled
                continue
            ok = qualifies(seats, pooled)
            exploiters[arm["id"]] = {"pooled": pooled, "seats": seats, "qualified": ok}
            if ok:
                qualified.append({"id": arm["id"], "run_step": final_member(arm, doc["base_commit"]), "margin": pooled,
                                  "seats": seats})
    out = {"gen": gen, "main": main, "exploiters": exploiters, "partial": partial}
    if partial:
        out["qualified"] = None
        out["verdict"] = "PARTIAL: no qualification (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
        return out
    out["qualified"] = qualified
    out["exploitability"] = exploitability(probes)
    previous = None
    if prev_score:
        previous = json.loads(Path(prev_score).read_text()).get("exploitability")
    out["exploitability_vs_previous_gen"] = convergence(out["exploitability"], previous)
    out["verdict"] = f"{len(qualified)} of {len(exploiters)} exploiters qualify"
    return out


def bot_means(bots_dir, arm_id, expect_bots, partial):
    found = {}
    for path in sorted((Path(bots_dir) / "reports").glob("*.json")):
        m = BOT_REPORT.search(path.name)
        if m and m.group("arm") == arm_id:
            found[(int(m.group("bot")), int(m.group("k")))] = json.loads(path.read_text())["results"]["hp_differential"]
    out = {}
    for bot in expect_bots:
        rows = [found.get((bot, k)) for k in (1, 2)]
        if any(r is None for r in rows):
            partial.append(f"{arm_id}: no report against bot {bot}")
            return None
        if any(int(r.get("n", BOT_GAMES)) != BOT_GAMES for r in rows):
            partial.append(f"{arm_id}: bot {bot} has a short report")
            return None
        out[bot] = statistics.fmean(r["mean"] for r in rows)
    return out


def diversity_cells(sim, arm_id, partial):
    counts, ok = [0] * NUM_CLASSES, True
    for k in (1, 2):
        path = Path(sim) / "ck" / f"D-{arm_id}-p{k}" / "diversity.json"
        if not path.is_file():
            partial.append(f"D-{arm_id}-p{k}: no step log")
            ok = False
            continue
        doc = json.loads(path.read_text())
        if doc.get("games") != TRACE_GAMES or doc.get("decisions", 0) <= 0:
            partial.append(f"D-{arm_id}-p{k}: short step log")
            ok = False
            continue
        counts = [a + b for a, b in zip(counts, doc["counts"])]
    return diversity(counts) if ok else None


def sweep_incumbent(doc):
    """The incumbent (best main so far) the main sweep was built around: the first policy member of every arm's league
    (make_psro_gen puts prev_mains[0] first), and the sweep's note must say `INCUMBENT <it>`. Refuses a sweep that does not name
    one, or whose arms disagree."""
    firsts = set()
    for arm in doc["arms"]:
        policies, _bots = league_members(arm)
        firsts.add(policies[0] if policies else None)
    if len(firsts) != 1 or None in firsts:
        raise SystemExit(f"the main sweep's arms do not share one first league member ({sorted(map(str, firsts))})")
    value = next(iter(firsts))
    if f"INCUMBENT {value}" not in str(doc.get("note", "")):
        raise SystemExit(f"the main sweep's note does not name INCUMBENT {value}; it was not built by make_psro_gen.py main")
    return value


def eligible(pooled, seats):
    """Beats the incumbent head to head: pooled margin above 0 and each seat's margin above 0."""
    return pooled > 0 and all(m > 0 for m in seats)


def score_main(gen, doc, sim, bots):
    partial = []
    mains = {}
    incumbent = sweep_incumbent(doc)
    for arm in doc["arms"]:
        mid = arm["id"]
        policies, bot_ids = league_members(arm)
        members = {}
        vs_incumbent = None
        for member in policies:
            got = two_seats(sim, f"L-{mid}-{member.split('@')[0]}", partial)
            if got is not None:
                members[member] = got[0]
                if member == incumbent:
                    vs_incumbent = {"pooled": got[0], "seats": got[1], "eligible": eligible(got[0], got[1])}
        brow = bot_means(bots, mid, bot_ids, partial)
        refs = {}
        for tag in ("s41c", "exp1"):
            got = two_seats(sim, f"R-{mid}-{tag}", partial)
            refs[tag] = None if got is None else got[0]
        div = diversity_cells(sim, mid, partial)
        complete = (len(members) == len(policies) and brow is not None and refs["s41c"] is not None
                    and refs["exp1"] is not None and div is not None)
        mains[mid] = {"seed": base.seed_of(mid), "members": members, "bots": brow, "s41c_plain": refs["s41c"],
                      "exp1_reported_only": refs["exp1"], "diversity": div,
                      "nonbot_mean": statistics.fmean(members.values()) if policies and len(members) == len(policies) else None,
                      "vs_incumbent": vs_incumbent, "complete": complete}
    out = {"gen": gen, "incumbent": incumbent, "mains": mains, "partial": partial}
    if partial or not all(m["complete"] for m in mains.values()):
        out["pick"] = None
        out["new_best"] = None
        out["verdict"] = "PARTIAL: no pick (" + "; ".join(partial[:5]) + (" ..." if len(partial) > 5 else ")")
        return out
    means = {m["seed"]: m["nonbot_mean"] for m in mains.values()}
    leader = pick(means)    # the old rule: reported only
    out["league_mean_leader"] = next(a for a, m in mains.items() if m["seed"] == leader)
    ok = {m["seed"]: m["nonbot_mean"] for m in mains.values() if m["vs_incumbent"]["eligible"]}
    seed = pick(ok)
    if seed is None:
        out["pick"] = None
        out["new_best"] = False
        out["pick_final"] = incumbent
        out["verdict"] = f"KEPT {incumbent}: no seed beats it head to head"
        return out
    chosen = next(a for a, m in mains.items() if m["seed"] == seed)
    out["pick"] = chosen
    out["new_best"] = True
    out["pick_final"] = final_member(next(a for a in doc["arms"] if a["id"] == chosen), doc["base_commit"])
    out["verdict"] = (f"PICK: {chosen} ({out['pick_final']}), mean non-bot league margin {means[seed]:+.1f}, "
                      f"beats {incumbent} {mains[chosen]['vs_incumbent']['pooled']:+.1f}")
    return out


# ---------------------------------------------------------------- CLI

def run_diversity(args):
    """One step-log cell: the macro ids the weights seat issued in `episodes` games against the opponent, as counts."""
    vc = _load("validate_clones_184", "eval/research/18.3/validate_clones.py")
    binary = Path(args.binary) if args.binary else vc.eval_cell.ensure_binary()
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "steps.jsonl"
        games, _hdr, ok, why = vc.play_cell(binary, Path(args.weights), Path(args.opponent_weights), args.seat, args.episodes,
                                            args.seed, step_log=log)
        if why or not ok or not log.is_file():
            raise SystemExit(f"diversity cell failed: {why or 'no log'}")
        counts, decisions, in_range = vc.hist_from_step_log(log, args.seat)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "diversity.json").write_text(json.dumps({"games": len(games), "counts": counts, "decisions": decisions,
                                                    "in_range": in_range, "seat": args.seat}) + "\n")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="mode", required=True)
    c = sub.add_parser("cells")
    c.add_argument("--step", choices=("exp", "main"), required=True)
    c.add_argument("--gen", type=int, required=True)
    c.add_argument("--sweeps-dir", type=Path, default=ROOT / "sweeps")
    c.add_argument("--ck", default="eval/bridge_checkpoints")
    c.add_argument("--main", help="exp: main G-1 as RUN@STEP; optional, the sweeps carry it, and a different value is refused")
    e = sub.add_parser("exp")
    e.add_argument("--gen", type=int, required=True)
    e.add_argument("--sweeps-dir", type=Path, default=ROOT / "sweeps")
    e.add_argument("--sim", required=True)
    e.add_argument("--main", help="optional: the sweeps carry the main; a different value is refused")
    e.add_argument("--prev-score", type=Path)
    e.add_argument("--out", type=Path)
    m = sub.add_parser("main")
    m.add_argument("--gen", type=int, required=True)
    m.add_argument("--sweeps-dir", type=Path, default=ROOT / "sweeps")
    m.add_argument("--sim", required=True)
    m.add_argument("--bots", required=True)
    m.add_argument("--out", type=Path)
    d = sub.add_parser("diversity")
    d.add_argument("--weights", required=True)
    d.add_argument("--opponent-weights", required=True)
    d.add_argument("--seat", type=int, choices=(0, 1), required=True)
    d.add_argument("--episodes", type=int, required=True)
    d.add_argument("--seed", type=int, required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--binary")
    args = parser.parse_args(argv)
    refuse_blackmamba(" ".join(sys.argv if argv is None else argv), "arguments")
    if args.mode == "diversity":
        return run_diversity(args)
    sdir = args.sweeps_dir
    if args.mode == "cells":
        if args.step == "exp":
            lines = exp_cells(args.gen, json.loads((sdir / f"s58-g{args.gen}-exp.json").read_text()),
                              json.loads((sdir / f"s58-g{args.gen}-probe.json").read_text()), args.main, args.ck)
        else:
            lines = main_cells(args.gen, json.loads((sdir / f"s58-g{args.gen}-main.json").read_text()), args.ck)
        refuse_blackmamba("\n".join(lines), "a cell")
        print("\n".join(lines))
        return 0
    if args.mode == "exp":
        result = score_exp(args.gen, json.loads((sdir / f"s58-g{args.gen}-exp.json").read_text()),
                           json.loads((sdir / f"s58-g{args.gen}-probe.json").read_text()), args.main, args.sim, args.prev_score)
        out = args.out or HERE / f"g{args.gen}-exp-score.json"
    else:
        result = score_main(args.gen, json.loads((sdir / f"s58-g{args.gen}-main.json").read_text()), args.sim, args.bots)
        out = args.out or HERE / f"g{args.gen}-main-score.json"
    text = json.dumps(result, indent=1, sort_keys=True) + "\n"
    refuse_blackmamba(text, "the score")
    Path(out).write_text(text)
    print(result["verdict"])
    print(f"wrote {out}")
    return 0 if not result.get("partial") else 1


if __name__ == "__main__":
    sys.exit(main())
