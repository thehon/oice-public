#!/usr/bin/env python3
"""18.4a. The PSRO generation generator. Nothing launches: every sweep has launch_allowed false and the placeholder base_commit.

Gen 0 is the Phase-1 GO arm, given as --main RUN@STEP. Generation G (1 to 6) runs in two steps because the main sweep needs the
scored exploiters:

  Step A  make_psro_gen.py exp  --gen G --main <main G-1 RUN@STEP> --live-control {0,1}
            writes sweeps/s58-g<G>-exp.json   four from-scratch exploiters (std, def, agg, zone) against main G-1
                   sweeps/s58-g<G>-probe.json three from-scratch standard probes (seeds 3901..3903) against main G-1
          then   score_gen.py exp ...  writes eval/research/18.4/g<G>-exp-score.json (the qualified exploiters)
  Step B  make_psro_gen.py main --gen G --exp-scores g1..gG score files --prev-mains RUN@STEP,... --clones-manifest PATH
                                --live-control {0,1} [--warm-from-prev]
            writes sweeps/s58-g<G>-main.json  two main seeds on the league mix
          then   score_gen.py main ...  picks main G, which is the next generation's --main.

Ids: s58g<G>x-<style>-s<seed>, s58g<G>p-probe-s<seed>, s58g<G>m-main-s<seed>. The recipe is eval/research/18.2/make_s57.py's V2 / COMMON
/ POOL keys, imported and not copied; every run is from scratch (no train.init_run) except a main under --warm-from-prev. Probes
(seeds 3901..3903) never enter a league: `main` refuses a probe id in any score file. BlackMamba is refused everywhere.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
import publish_clone_run  # noqa: E402
import sweep  # noqa: E402

BASE_COMMIT = "313dc8771f37be551ce6d578fcb0c0243e34cda0"   # the placeholder every prep sweep carries
PROBE_SEEDS = (3901, 3902, 3903)
STYLES = {
    "std": {},
    "def": {"env.style_taken": "1.0"},
    "agg": {"env.style_dealt": "1.0", "env.style_time": "0.25"},
    "zone": {"env.style_dist": "0.25", "env.style_dist_pref": "220"},
}
BOTS = tuple(f"bot:{i}" for i in range(154, 160))
MAX_MEMBERS = 16
MIN_BOTS = 2
MAX_PREV_MAINS, MAX_EXPLOITERS, MAX_CLONES = 2, 8, 6
RUN_AT_STEP = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*@[0-9]+$")


class Refusal(SystemExit):
    pass


def refuse(message):
    print(f"REFUSED: {message}", file=sys.stderr)
    raise Refusal(2)


def refuse_blackmamba(text, where):
    if "blackmamba" in str(text).lower():
        refuse(f"{where} names BlackMamba. It is held out and is never trained against or cloned.")


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s57 = _load("make_s57_184", "eval/research/18.2/make_s57.py")


def run_at_step(text):
    text = str(text).strip()
    refuse_blackmamba(text, "a RUN@STEP")
    if not RUN_AT_STEP.fullmatch(text):
        refuse(f"{text!r} is not RUN@STEP")
    return text


# ---------------------------------------------------------------- the league (pure)

# 180 league envs a buffer split evenly among m members (both seats each): 180 % (2m) == 0.
LEAGUE_ENVS = 180
ALLOWED_COUNTS = tuple(m for m in range(1, MAX_MEMBERS + 1) if LEAGUE_ENVS % (2 * m) == 0)   # 1 2 3 5 6 9 10 15


def build_league(prev_mains, exploiters, clones, bots=BOTS):
    """Members in fill order, then trimmed. prev_mains newest first, exploiters newest first, clones in manifest order. Each entry is
    (member, why). Returns the list; raises Refusal when no count fits. Trim order: C bots first (highest id first, keep MIN_BOTS),
    then the oldest exploiters (the tail of the newest-first list), then the last clones. Previous mains are never trimmed."""
    prev = [(m, "previous main") for m in prev_mains[:MAX_PREV_MAINS]]
    exps = [(m, "qualified exploiter") for m in exploiters[:MAX_EXPLOITERS]]
    cl = [(m, "qualified BC clone") for m in clones[:MAX_CLONES]]
    bt = [(b, "C bot") for b in bots]

    def count():
        return len(prev) + len(exps) + len(cl) + len(bt)

    def fits():
        return count() <= MAX_MEMBERS and count() in ALLOWED_COUNTS

    while not fits():
        if len(bt) > MIN_BOTS:
            bt.pop()
        elif exps:
            exps.pop()        # the list is newest first, so the last is the oldest
        elif cl:
            cl.pop()
        else:
            refuse(f"no league size fits: {count()} members of previous mains, bots and nothing trimmable "
                   f"(allowed sizes {ALLOWED_COUNTS})")
    return prev + exps + cl + bt


# ---------------------------------------------------------------- member sidecars

WANT_SIDECAR = {"cadence_mode": "cc", "arch": "resmlp", "hidden_size": 512, "num_layers": 4, "obs_spec": 9}


def member_sidecar_problem(member, side, live_control):
    """Why the trainer would refuse `member` (its sidecar dict `side`) as a frozen or league member of a run whose env.use_live_control
    is `live_control`: cadence_mode cc, arch resmlp, 512 x 4, obs_spec 9, and use_live_control equal to the run's. None when it is fine."""
    for key, want in WANT_SIDECAR.items():
        if side.get(key) != want:
            return f"{member}: sidecar {key} is {side.get(key)!r}, the run needs {want!r}"
    got = int(bool(side.get("use_live_control", False)))
    if got != int(live_control):
        return (f"{member}: sidecar use_live_control is {side.get('use_live_control', False)!r}, the run's env.use_live_control is "
                f"{live_control}; the trainer refuses a member whose cadence or live-control entry differs")
    return None


def check_members(members, live_control, read_sidecar):
    """Refuse, naming the member and the key, any non-bot member whose sidecar the trainer would refuse. read_sidecar(member) -> dict."""
    for member in members:
        if str(member).startswith("bot:"):
            continue
        problem = member_sidecar_problem(member, read_sidecar(member), live_control)
        if problem:
            refuse(problem)


def _local_run(cmd):
    res = subprocess.run(cmd, shell=True, capture_output=True, text=True, cwd=ROOT)
    return res.returncode, res.stdout, res.stderr


def sidecar_reader(clone_paths=None, stage_root="/tmp/oice-frozen-184"):
    """The sidecar of a RUN@STEP member: a BC clone's .json from the manifest path, otherwise the sidecar that
    sweep.resolve_frozen_run stages from origin/run/<id> (the same fetch, SHA256SUMS check and layout the trainer's host uses)."""
    clone_paths = dict(clone_paths or {})

    def read(member):
        if member in clone_paths:
            path = Path(clone_paths[member]).with_suffix(".json")
            if not path.is_file():
                refuse(f"{member}: clone sidecar {path} is missing")
            return json.loads(path.read_text())
        staged = sweep.resolve_frozen_run(member, _local_run, stage_root=stage_root)
        return json.loads(Path(staged["path"]).with_suffix(".json").read_text())
    return read


# ---------------------------------------------------------------- sweeps

def _arm(arm_id, overrides, hypothesis, rationale, steps):
    return {
        "id": arm_id,
        "wall_clock_s": 7200 * max(1, -(-int(steps) // 500_000_000)),
        "panel": "v4",
        "ladder": "fast",
        "overrides": overrides,
        "proposal": {
            "hypothesis": hypothesis,
            "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": "s41c-ctl-d14-s101"},
            "parent": "s41c-ctl-d14-s101",
            "proposer": "18.4a, ARCHITECTURE_IMPLEMENTATION.md",
            "rationale": rationale,
            "overrides": dict(overrides),
        },
    }


def recipe(live_control):
    """The one v2 recipe (make_s57), cc cadence, plus the arm's use_live_control. No train.init_run."""
    if str(live_control) not in ("0", "1"):
        refuse(f"--live-control {live_control!r} is not 0 or 1")
    return {**s57.COMMON, **s57.V2, "env.use_live_control": str(live_control)}


def checkpoint_interval(steps):
    return "250" if int(steps) <= 500_000_000 else "1000"


def exploiter_overrides(gen, main, live_control, steps, seed, style):
    """Fresh exploiter against the frozen main G-1 (80%) plus the six C bots (20%): hist 1.0, one frozen member, bots as the
    population (96 of 480 envs a buffer, a multiple of 12). pool_mode frozen is what tools/sweep.py accepts for one frozen member."""
    o = {**recipe(live_control), **STYLES[style]}
    o.update({
        "vec.total_agents": s57.POOL["vec.total_agents"],
        "vec.num_buffers": s57.POOL["vec.num_buffers"],
        "vec.hist_policy_percent": "1.0",
        "selfplay.pool_mode": "frozen",
        "selfplay.frozen_runs": run_at_step(main),
        "selfplay.population_runs": ",".join(BOTS),
        "selfplay.population_share": "0.2",
        "selfplay.opp_timeout_steps": s57.POOL["selfplay.opp_timeout_steps"],
        "train.total_timesteps": str(int(steps)),
        "base.checkpoint_interval": checkpoint_interval(steps),
        "base.seed": str(seed),
    })
    return o


def _sweep(note, arms):
    return {"note": note, "base_commit": BASE_COMMIT, "launch_allowed": False, "arms": arms}


def exp_sweeps(gen, main, live_control, steps=300_000_000, *, read_sidecar):
    """(exp sweep, probe sweep) for generation G against main G-1. The frozen main's sidecar is checked (check_members)."""
    main = run_at_step(main)
    check_members([main], live_control, read_sidecar)
    arms = []
    for k, style in enumerate(STYLES):
        seed = 58000 + 100 * gen + k
        arm_id = f"s58g{gen}x-{style}-s{seed}"
        o = exploiter_overrides(gen, main, live_control, steps, seed, style)
        arms.append(_arm(arm_id, o, f"18.4a gen {gen} exploiter '{style}' (seed {seed}): from scratch against main {main}.",
                         "From-scratch exploiter of the frozen previous main (80%) with the six C bots (20%). Scored by "
                         "eval/research/18.4/score_gen.py exp: it qualifies at a pooled margin >= +50 HP with both seats above 0.",
                         steps))
    probes = []
    for seed in PROBE_SEEDS:
        arm_id = f"s58g{gen}p-probe-s{seed}"
        o = exploiter_overrides(gen, main, live_control, steps, seed, "std")
        probes.append(_arm(arm_id, o, f"18.4a gen {gen} exploitability probe (fixed seed {seed}): a fresh standard exploiter of {main}.",
                           "Unbiased exploitability measurement of the previous main. A probe never enters a league.", steps))
    note = (f"18.4a gen {gen} exploiters: four from-scratch exploiters (std, def, agg, zone, {int(steps):,} steps) of main {main}, "
            f"use_live_control {live_control}. No launch until Henry's go; the reviewer sets base_commit and launch_allowed.")
    pnote = (f"18.4a gen {gen} probes: three fixed-seed ({', '.join(map(str, PROBE_SEEDS))}) fresh standard exploiters of main {main}, "
             f"{int(steps):,} steps each. They measure main {main}'s exploitability and never enter a league. No launch until Henry's go.")
    return _sweep(note, arms), _sweep(pnote, probes)


def load_scores(paths, gen, main):
    """Qualified exploiters from the score files for building generation `gen` against main G-1 `main`, newest generation first.
    Refuses: a probe id; a file that is not a complete verdict (PARTIAL, no verdict, or `qualified` null/missing; an empty list is
    allowed only on a complete verdict); a file from a generation after `gen`, two files of one generation, no file of generation
    `gen`; and a generation-`gen` file whose `main` is not `main` (--prev-mains[0])."""
    by_gen = {}
    for path in paths:
        doc = json.loads(Path(path).read_text())
        refuse_blackmamba(json.dumps(doc), f"score file {path}")
        for item in list(doc.get("qualified") or []) + list(doc.get("exploiters") or []):
            ident = item["id"] if isinstance(item, dict) else str(item)
            if "-probe-" in ident or re.search(r"p-probe", ident):
                refuse(f"{path} lists probe {ident!r}; a probe never enters a league")
        verdict = doc.get("verdict")
        if not isinstance(verdict, str) or verdict.upper().startswith("PARTIAL") or doc.get("partial"):
            refuse(f"{path} is not a complete score (verdict {verdict!r}); finish its cells and score again")
        if not isinstance(doc.get("qualified"), list):
            refuse(f"{path} has no `qualified` list ({doc.get('qualified')!r})")
        g = int(doc["gen"])
        if g > gen:
            refuse(f"{path} is generation {g}, after the generation being built ({gen})")
        if g in by_gen:
            refuse(f"{path} and {by_gen[g][0]} are both generation {g}")
        by_gen[g] = (path, doc)
    if gen not in by_gen:
        refuse(f"no score file for generation {gen}, the generation being built (got generations {sorted(by_gen)})")
    path, doc = by_gen[gen]
    if doc.get("main") != main:
        refuse(f"{path} scored exploiters of main {doc.get('main')!r}, not --prev-mains[0] {main!r}")
    out = []
    for g in sorted(by_gen, reverse=True):
        out += [q["run_step"] for q in by_gen[g][1]["qualified"]]
    return out


def main_sweep(gen, prev_mains, exploiters, clones, live_control, steps=1_500_000_000, warm=False, *, read_sidecar):
    prev_mains = [run_at_step(m) for m in prev_mains]
    if not prev_mains:
        refuse("--prev-mains needs at least the Gen G-1 main")
    league = build_league(prev_mains, [run_at_step(m) for m in exploiters], [run_at_step(m) for m in clones])
    members = [m for m, _why in league]
    check_members(members, live_control, read_sidecar)
    arms = []
    for k in (0, 1):
        seed = 58000 + 100 * gen + 50 + k
        o = {**recipe(live_control), **s57.POOL}
        o.update({
            "vec.hist_policy_percent": "0.75",
            "selfplay.pool_mode": "grow",
            "selfplay.pool_slots": "3",
            "selfplay.population_runs": ",".join(members),
            "selfplay.population_share": "0.5",
            "train.total_timesteps": str(int(steps)),
            "base.checkpoint_interval": checkpoint_interval(steps),
            "base.seed": str(seed),
        })
        if warm:
            o["train.init_run"] = prev_mains[0]
        arm_id = f"s58g{gen}m-main-s{seed}"
        arms.append(_arm(arm_id, o,
                         f"18.4a main gen {gen} (seed {seed}), {'annealed continuation from ' + prev_mains[0] if warm else 'from scratch'}: "
                         f"{len(members)} league members.",
                         "25% live self-play, 37.5% own-snapshot PFSP (three slots), 37.5% league members "
                         f"(population_share 0.5 of the 75% non-live envs, {LEAGUE_ENVS // len(members)} envs a member). "
                         "Scored by eval/research/18.4/score_gen.py main; the pick is the next generation's --main.", steps))
    why = "; ".join(f"{m} ({w})" for m, w in league)
    start = f"WARM FROM {prev_mains[0]}, ANNEALED CONTINUATION (--warm-from-prev)" if warm else "FROM SCRATCH"
    note = (f"18.4a main gen {gen}: {start}, {int(steps):,} steps, use_live_control {live_control}, two seeds. "
            f"INCUMBENT {prev_mains[0]}. League ({len(members)}): {why}. "
            "No launch until Henry's go; the reviewer sets base_commit and launch_allowed.")
    return _sweep(note, arms), league


def write_sweep(path, sweep):
    text = json.dumps(sweep, indent=1) + "\n"
    refuse_blackmamba(text, f"the sweep {path}")
    Path(path).write_text(text)


def clones_from_manifest(path):
    manifest = json.loads(Path(path).read_text())
    refuse_blackmamba(json.dumps(manifest), f"clones manifest {path}")
    return [publish_clone_run.clone_member(e) for e in manifest.get("qualified") or []]


def clone_paths_from_manifest(path):
    """{clone member RUN@0: its .bin path}; the sidecar is the .json beside it."""
    manifest = json.loads(Path(path).read_text())
    return {publish_clone_run.clone_member(e): e["bin"] for e in manifest.get("qualified") or []}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="step", required=True)
    for name in ("exp", "main"):
        p = sub.add_parser(name)
        p.add_argument("--gen", type=int, required=True, choices=range(1, 7))
        p.add_argument("--live-control", required=True, choices=("0", "1"))
        p.add_argument("--sweeps-dir", type=Path, default=ROOT / "sweeps")
    sub.choices["exp"].add_argument("--main", required=True, help="main G-1 as RUN@STEP (Gen 0: the Phase-1 GO arm)")
    sub.choices["exp"].add_argument("--exp-steps", type=int, default=300_000_000)
    m = sub.choices["main"]
    m.add_argument("--exp-scores", nargs="+", type=Path, required=True, help="g1..gG score files, any order")
    m.add_argument("--prev-mains", required=True, help="RUN@STEP,... newest first")
    m.add_argument("--clones-manifest", type=Path, required=True)
    m.add_argument("--main-steps", type=int, default=1_500_000_000)
    m.add_argument("--warm-from-prev", action="store_true")
    args = parser.parse_args(argv)
    refuse_blackmamba(" ".join(sys.argv if argv is None else argv), "arguments")
    out = args.sweeps_dir
    if args.step == "exp":
        exp, probe = exp_sweeps(args.gen, args.main, args.live_control, args.exp_steps, read_sidecar=sidecar_reader())
        write_sweep(out / f"s58-g{args.gen}-exp.json", exp)
        write_sweep(out / f"s58-g{args.gen}-probe.json", probe)
        print(f"wrote s58-g{args.gen}-exp.json ({len(exp['arms'])} arms) and s58-g{args.gen}-probe.json ({len(probe['arms'])} arms)")
        return 0
    prev = [run_at_step(m) for m in args.prev_mains.split(",")]
    reader = sidecar_reader(clone_paths_from_manifest(args.clones_manifest))
    sweep_doc, league = main_sweep(args.gen, prev, load_scores(args.exp_scores, args.gen, prev[0]),
                                   clones_from_manifest(args.clones_manifest), args.live_control, args.main_steps,
                                   args.warm_from_prev, read_sidecar=reader)
    write_sweep(out / f"s58-g{args.gen}-main.json", sweep_doc)
    print(f"wrote s58-g{args.gen}-main.json (2 arms, {len(league)} league members)")
    for member, why in league:
        print(f"  {member}  {why}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
