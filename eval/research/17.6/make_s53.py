#!/usr/bin/env python3
"""17.6a prep. Writes sweeps/s53.json: four style-shaped opponents, 100M each, from one common parent. launch_allowed is false.

Each arm continues s39d-gen2-d14-s77@299892736, the parent of s42a/b/c (reviewer, 2026-11-21), so a style is directly comparable
with those siblings, with the s49 recipe's pool, plain, with the ship (s41c-ctl-d14-s101@99614720) in the frozen pool in place of the
oldest member (s3-obsv3-d8-s75; s39d-gen2 itself is already in that pool): the trainer takes at most 8 frozen opponents, and
"against the ship and the pool" needs the ship in. Seeds 1201-1204 are at least 1000 from every seed used before. obs spec 3, no population, no read block. The only difference between the
arms is the style reward. The learner of the 17.6b comparison keeps the ordinary reward: these runs only make opponents.

The style reward keys DO NOT EXIST YET. env/ocean/fice/fice.h pays hp_shaping * (HP dealt - HP taken) / max_hp and the match
score, and nothing else; no time or distance term, no separate weights. The change is the small ticket 17.6a-env in
eval/research/17.6/README.md. Until it lands the keys below are refused by the trainer, so this sweep cannot start: that is the
intended order.

  style_dealt, style_taken   extra weight on HP dealt / taken, in units of the base term (taken 1.0 = taken counts double; -0.5 =
                             taken counts half)
  style_time                 cost of a full round_frames round spent, paid per frame (0.5 = a 3600-frame round costs 0.5)
  style_dist, style_dist_pref  per frame, style_dist / round_frames * max(0, pref - |dx|) / pref, dx the body-centre distance: a
                             whole round spent on top of the opponent costs style_dist; pref in pixels
No term is read from any BlackMamba game.
"""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PARENT = "s39d-gen2-d14-s77@299892736"   # the parent of s42a/b/c: the siblings are the distance yardstick
SHIP = "s41c-ctl-d14-s101@99614720"
OLDEST = "s3-obsv3-d8-s75@99614720"
STYLES = [
    ("a", "defender", 1201, {"env.style_taken": "1.0"},
     "defender: HP taken counts double. Predicts a cautious opponent that trades less and punishes whiffs."),
    ("b", "rusher", 1202, {"env.style_time": "0.5"},
     "rusher: every frame costs, a full 3600-frame round costs 0.5 (half a full-HP KO). Predicts pressure and early trades."),
    ("c", "zoner", 1203, {"env.style_dist": "0.5", "env.style_dist_pref": "200"},
     "zoner: standing on the opponent for a whole round costs 0.5, the cost falls to zero at 200 px. Predicts range keeping."),
    ("d", "trader", 1204, {"env.style_dealt": "1.0", "env.style_taken": "-0.5"},
     "trader: HP dealt counts double, HP taken counts half. Predicts a glass cannon that accepts exchanges."),
]


def arm(letter, name, seed, style, why, base):
    a = copy.deepcopy(base)
    a["id"] = f"s53{letter}-style-d14-s{seed}"
    o = a["overrides"]
    for k in ("env.obs_spec", "env.read_block_off", "selfplay.population_runs", "selfplay.population_share"):
        o.pop(k, None)
    assert OLDEST in o["selfplay.frozen_runs"]
    o["selfplay.frozen_runs"] = o["selfplay.frozen_runs"].replace(OLDEST, SHIP)
    o["base.seed"] = str(seed)
    o["train.init_run"] = PARENT
    o.update(style)
    a.pop("population_allow", None)
    a["wall_clock_s"] = 7200
    a["proposal"] = {
        "hypothesis": f"17.6a {name} (seed {seed}): a 100M continuation of s39d-gen2 (the siblings' parent) against the ship and the s49 pool, plain, "
                      f"with one shaped reward. {why}",
        "predicts": {"metric": "M", "rung": 8, "direction": "decrease", "vs": "s41c-ctl-d14-s101"},
        "parent": "s39d-gen2-d14-s77", "proposer": "17.6a prep, ARCHITECTURE_IMPLEMENTATION.md",
        "rationale": "Pre-registered before launch. An opponent-making run: the checkpoint is judged by eval/research/17.6/qualify.py "
                     "(distinct and not weak against the plain ship), never by its own panel. Needs the 17.6a-env style keys. "
                     "No launch until Henry's go.",
        "overrides": dict(o)}
    return a


def main():
    s49 = json.loads((ROOT / "sweeps/s49.json").read_text())
    base = [a for a in s49["arms"] if "-C-" in a["id"]][0]
    arms = [arm(l, n, s, st, w, base) for l, n, s, st, w in STYLES]
    sweep = {"note": "17.6a: four style-shaped opponents (defender, rusher, zoner, trader), 100M each from the ship. Needs the "
                     "17.6a-env style reward keys (not yet in the env). No launch until Henry's go; the reviewer sets base_commit and "
                     "launch_allowed after 17.6a-env lands.",
             "base_commit": s49["base_commit"], "launch_allowed": False, "arms": arms}
    (ROOT / "sweeps/s53.json").write_text(json.dumps(sweep, indent=1) + "\n")
    print(f"wrote sweeps/s53.json ({len(arms)} arms)")


if __name__ == "__main__":
    main()
