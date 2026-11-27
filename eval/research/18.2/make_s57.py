#!/usr/bin/env python3
"""18.2d prep. Writes sweeps/s57.json: Phase 1, the core proof and the isControl ablation.

Nine arms, three paired seeds 2001-2003, 500M steps from scratch each, on the 18.3c starter pool: 25% live self-play, 50% PFSP over
four slots that draw from the run's OWN snapshots (selfplay.pool_slots 4, pool_mode grow, no frozen_runs: no ancient checkpoint),
25% the six C bots 154 to 159 as population members (selfplay.population_runs). 3840 agents in 4 buffers is 480 envs a buffer:
120 live, 240 over the four slots (60 a slot, 30 a seat), 120 over the six bots (20 a member); learner_row_frac 0.625.
  V2Ctrl  s57{a,b,c}  cc, use_live_control 1, obs spec 9, resmlp 512 x 4, learner_rows_only, norm_adv, mask_draining_frames,
                      priv_critic, aux_pred_coef 0.1, reward_clip 2, replay_ratio 1 (18.2d), ent_coef 0.02 (18.2d)
  V2Blind s57{d,e,f}  identical to V2Ctrl except env.use_live_control 0 (the paired ablation of the legal isControl, decision D2)
  V1Clean s57{g,h,i}  legacy repeat cadence, obs spec 3, the MinGRU net, learner_rows_only 1, the same pool and budget, the legacy replay
                      ratio 1.0 (no override): the matched control
Seat k of the Ctrl and Blind triples share a seed, so V2Ctrl minus V2Blind is paired by seed. launch_allowed is false; the reviewer
sets it and base_commit on Henry's go (the base_commit here is the placeholder every prep sweep carries).
"""
import copy
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tools"))
SEEDS = (2001, 2002, 2003)
BOTS = "bot:154,bot:155,bot:156,bot:157,bot:158,bot:159"
BASE_COMMIT = "313dc8771f37be551ce6d578fcb0c0243e34cda0"

POOL = {
    # 3840 agents in 4 buffers: 480 envs a buffer. hist 0.75 leaves 120 envs live; population 0.3333 of the 360 hist envs is 120
    # (six bots, 20 each); the other 240 are the four own-snapshot slots, 60 each.
    "vec.total_agents": "3840",
    "vec.num_buffers": "4",
    "vec.hist_policy_percent": "0.75",
    "selfplay.pool_mode": "grow",
    "selfplay.pool_slots": "4",
    "selfplay.pool_capacity": "64",
    "selfplay.population_runs": BOTS,
    "selfplay.population_share": "0.3333",
    "selfplay.pfsp_p": "2",
    "selfplay.opp_timeout_steps": "10000000",
}
COMMON = {
    "env.delay": "14",
    "train.ent_coef": "0.0003",
    "train.total_timesteps": "500000000",
    "train.learner_rows_only": "1",
    # 250 epochs of 245,760 steps: eight saves, not two hundred 11 MB files.
    "base.checkpoint_interval": "250",
    # 18.2r (reviewer): the trainer refuses train.priv_critic and train.aux_pred_coef under base.async 1, and default.ini sets
    # async = 1. Every arm (V1Clean too) runs synchronous so the three families differ only in their recipe, not in rollout lag.
    "base.async": "0",
}
V2 = {
    "env.cadence_mode": "cc",
    "env.obs_spec": "9",
    "policy.arch": "resmlp",
    "policy.hidden_size": "512",
    "policy.num_layers": "4",
    "train.norm_adv": "1",
    "train.mask_draining_frames": "1",
    "train.priv_critic": "1",
    "train.aux_pred_coef": "0.1",
    "train.reward_clip": "2.0",
    # 18.2d (Henry, 2026-11-24): replay_ratio 1.0, not the pre-registered 2.0. The reviewer's stability screen (two seeds x 100M)
    # found 2.0 keeps PPO clipping ~34% of rows (KL ~0.05-0.09) and the policy collapsed in two s57a launches; 1.0 gave clip ~0.12,
    # KL ~0.009, entropy floor ~0.56, bot 8 perf 1.000 on both seeds. V1Clean has the same 1.0 (the default).
    "train.replay_ratio": "1.0",
    # 18.2d (Henry, 2026-11-24): the pre-registered 0.0003 collapsed the v2 policy (entropy 2.95 -> 0.003 by 65M; norm_adv off
    # collapsed faster). 0.004 restores the legacy bonus-to-gradient ratio (0.0003 / adv_std_raw 0.07) and held entropy ~1.0 with
    # bot 8 perf 0.998 at 100M in the reviewer's diagnostic. V1Clean keeps 0.0003.
    # 18.2d third change (Henry, 2026-11-24): 0.004 at RR 1 still collapsed by 74M of 500M. Isolation screen (500M schedule, stopped
    # at 100M): cc cadence drives the collapse (MinGRU at cc collapsed too; critic off and lr 0.005 collapsed); 0.02 held entropy >= 2.34.
    "train.ent_coef": "0.02",
}
KINDS = (("V2Ctrl", "abc", {**V2, "env.use_live_control": "1"}),
         ("V2Blind", "def", {**V2, "env.use_live_control": "0"}),
         ("V1Clean", "ghi", {"env.cadence_mode": "repeat", "env.obs_spec": "3", "policy.arch": "mingru"}))


def arm(letter, kind, seed, extra):
    overrides = {**COMMON, **POOL, **extra, "base.seed": str(seed)}
    what = {"V2Ctrl": "the v2 learner with the legal isControl entry",
            "V2Blind": "the v2 learner with the isControl entry forced to 0 (the ablation)",
            "V1Clean": "the legacy repeat-cadence MinGRU learner (the matched starter-pool control)"}[kind]
    return {
        "id": f"s57{letter}-{kind}-s{seed}",
        "wall_clock_s": 7200,
        "panel": "v4",
        "ladder": "fast",
        "overrides": overrides,
        "proposal": {
            "hypothesis": f"18.2d Phase 1 ({kind}, seed {seed}): {what}, 500M steps from scratch on the 18.3c starter pool.",
            "predicts": {"metric": "M", "rung": 8, "direction": "increase", "vs": "s41c-ctl-d14-s101"},
            "parent": "s41c-ctl-d14-s101",
            "proposer": "18.2d-prep, ARCHITECTURE_IMPLEMENTATION.md",
            "rationale": "Pre-registered before launch. Scored plain (no search) by eval/research/18.2/score_phase1.py: the best v2 arm "
                         "against s41c plain by at least +200 hp, and M >= +150 against Thunder2021 and ERHEA_PI in real time with "
                         "no search and a late share of at most 0.5%. use_live_control for Phase 2 is chosen by the paired "
                         "V2Ctrl - V2Blind margin over the three seeds. No launch until Henry's go.",
            "overrides": dict(overrides),
        },
    }


def main():
    arms = []
    for kind, letters, extra in KINDS:
        for letter, seed in zip(letters, SEEDS):
            arms.append(arm(letter, kind, seed, extra))
    sweep = {"note": "18.2d Phase 1: V2Ctrl, V2Blind and V1Clean, three paired seeds 2001-2003, 500M steps from scratch on the 18.3c "
                     "starter pool (25% live self-play, 50% own-snapshot PFSP, 25% C bots 154-159, no ancient checkpoint). No "
                     "launch until Henry's go; the reviewer sets base_commit and launch_allowed.",
             "base_commit": BASE_COMMIT, "launch_allowed": False, "arms": copy.deepcopy(arms)}
    (ROOT / "sweeps/s57.json").write_text(json.dumps(sweep, indent=1) + "\n")
    print(f"wrote sweeps/s57.json ({len(arms)} arms)")


if __name__ == "__main__":
    main()
