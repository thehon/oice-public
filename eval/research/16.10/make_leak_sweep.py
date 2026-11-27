#!/usr/bin/env python3
"""16.10a acceptance 5 (leak check). Writes sweeps/s50.json: six attackers, the s47 recipe against s41c playing plain,
three at obs v3 and three at obs v8 (seeds 191-193, paired by seed), 100M steps, warm-started from s41c@99614720
(padded v3 to v8 for the v8 arms by the sweep's init chain). No holds (v8 has none). launch_allowed is false.

An attacker's margin against s41c plain, v8 minus v3 on the mean of the three pairs, must not exceed +100 HP:
the block is built only from frames the delayed observation has shown, so it must not give a window into the future.
Score both sets with the 16.1c diagnostic's recipe (searched, final checkpoint 99614720).
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BASE = json.loads((ROOT / "sweeps/s47.json").read_text())
SHIP = "s41c-ctl-d14-s101@99614720"


def arm(label, spec, seed):
    overrides = {
        "env.delay": "14", "vec.hist_policy_percent": "1.0", "train.ent_coef": "0.0003",
        "base.checkpoint_interval": "10", "train.total_timesteps": "100000000", "base.seed": str(seed),
        "train.init_run": SHIP, "vec.num_threads": "auto", "selfplay.frozen_run": SHIP,
        "env.obs_spec": str(spec),
    }
    return {
        "id": f"s50{label}-atk-v{spec}-s{seed}", "wall_clock_s": 3600, "panel": "v4", "ladder": "fast",
        "overrides": overrides,
        "proposal": {
            "hypothesis": f"16.10a leak check, seed {seed}: an obs v{spec} attacker warm-started from {SHIP} and "
                          "trained 100M steps only against s41c playing plain; the v8 margin must not exceed the v3 "
                          "margin by more than 100 HP.",
            "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": "s41c-ctl-d14-s101"},
            "parent": "s41c-ctl-d14-s101", "proposer": "16.10a, ARCHITECTURE_IMPLEMENTATION.md",
            "rationale": "Pre-registered before launch (ticket acceptance 5). Paired seeds 191-193. Scored at the "
                         "final checkpoint 99614720. No launch until Henry's go.",
            "overrides": overrides,
        },
    }


def main():
    arms = [arm(label, spec, seed) for seed in (191, 192, 193) for label, spec in (("a", 3), ("b", 8))]
    sweep = {"note": "16.10a leak check: v3 vs v8 attackers against s41c plain, the s47 recipe without holds. "
                     "No launch until Henry's go. base_commit is s47's: set it to the 16.10a commit before launch.",
             "base_commit": BASE["base_commit"], "launch_allowed": False, "arms": arms}
    path = ROOT / "sweeps/s50.json"
    path.write_text(json.dumps(sweep, indent=1) + "\n")
    print(f"wrote {path} ({len(arms)} arms)")


if __name__ == "__main__":
    main()
