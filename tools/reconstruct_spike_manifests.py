#!/usr/bin/env python3
"""F6 Task 4's "Check": a manifest for the F5 trainer spike's three runs,
reconstructed from FINDINGS.md and PHASE5.md D3, validating against
tools/run_manifest.py's schema. Proves the manifest format can hold a real
run before a real run depends on it.

This is a one-time historical reconstruction, run once to produce the
committed eval/runs/fice-20260923-spike-0[123].json, not a tool anyone
needs to run again -- the spike predates this schema (and predates
engine/BOTS.md and fice_policy.c's sidecar convention entirely), so several
fields below are filled from a specific git revision or marked unknown
rather than computed from the current tree. Every number has a citation in
its own comment; none of this is invented.
"""
from __future__ import annotations

import subprocess

from run_manifest import build_manifest, write_manifest

ROOT_COMMIT = "91f031ef02fa7df05a2d1eccd0ee154b5111d8e4"  # parent of 3bce484,
# "Record the trainer spike and correct the CPU-bound premise" -- the
# revision actually checked out while the spike ran, before its results
# were committed.


def historical_versions() -> dict:
    """engine/OBS_SPEC.md's version and engine/fice.h's FICE_ABI_VERSION AT
    ROOT_COMMIT, not the current tree: FICE_ABI_VERSION was bumped 1 -> 2
    later, during F5 Task 1 (adding the bot ladder). engine/BOTS.md did not
    exist yet at all (git show ROOT_COMMIT:engine/BOTS.md fails) -- there
    was no bot ladder, so bots_md is genuinely null here, not "current
    version, historical value unknown"."""
    obs_spec_text = subprocess.run(["git", "show", f"{ROOT_COMMIT}:engine/OBS_SPEC.md"],
                                    capture_output=True, text=True, check=True).stdout
    assert "version: 2" in obs_spec_text
    abi_text = subprocess.run(["git", "show", f"{ROOT_COMMIT}:engine/fice.h"],
                               capture_output=True, text=True, check=True).stdout
    assert "#define FICE_ABI_VERSION 1" in abi_text
    return {"obs_spec": 2, "abi": 1, "bots_md": None}


# env/config/fice.ini AT ROOT_COMMIT ([vec].total_agents=2048,
# num_threads=2, [policy].hidden_size=256; num_layers absent -> the trainer
# fell back to config/default.ini's 4, per FINDINGS.md's Task 0 note on the
# F5 spike). Not the trainer's own <run_id>.ini dump -- that file was never
# produced for this exploratory spike -- so this is the committed ini plus
# the one CLI override FINDINGS.md documents (--vec.total_agents=8192 for
# the second throughput point), not a captured resolved-config artifact.
BASE_CONFIG = {
    "vec": {"total_agents": "2048", "num_buffers": "4", "num_threads": "2",
            "num_policies": "2", "hist_policy_percent": "0.2"},
    "selfplay": {"enabled": "0", "eval_bots": "0"},
    "env": {"num_agents": "2", "num_bots": "0", "bot_policy": "0", "rounds": "3",
            "round_frames": "3600", "max_hp": "400", "delay": "14", "action_repeat": "4",
            "hp_shaping": "0", "char_p1": "ZEN", "char_p2": "ZEN"},
    "policy": {"hidden_size": "256", "num_layers": "4 (default.ini; not overridden)"},
    "train": {"horizon": "64"},
}

HARDWARE = {"gpu": "RTX 3060 (8 GB usable)", "cpu": "Xeon E5-2697A v4", "vcpu": 16}
PUFFERLIB_PIN = "6ffa5b10dbbbe4d1e8288367c7d9d3acd3bad4a2"  # PLAN.md's pin; not
# separately confirmed for the spike itself, which predates the pin being
# written down in PLAN.md -- recorded as the best available answer.

# perf 0.494 / 0.503 / 0.499, and policy_1_score for each, are PHASE5.md
# D3's own table -- the three numbers PHASE5.md exists to explain why
# nobody should trust. FINDINGS.md's "Trainer spike" section pairs the
# first two configurations (2048 -> 308.6K SPS, entropy 3.162, ep_len 9003;
# 8192 -> 630.6K SPS, entropy 3.156, ep_len 9011) with the "two
# configurations" D3 mentions; it does not say which of the three perf
# values belongs to which, so the assignment below (in listed order) is
# this script's own choice, flagged in each run's notes, not a claim that
# FINDINGS.md specifies it. The third run's SPS/entropy/episode_length were
# not separately recorded and are left null rather than guessed.
RUNS = [
    {
        "run_id": "fice-20260923-spike-01",
        "total_agents": "2048",
        "sps": 308_600.0,
        "final": {"perf": 0.494, "policy_0_score": 0.494, "policy_1_score": 0.506,
                   "entropy_in_range": 3.162, "episode_length": 9003.0, "params": 851_200},
        "notes": ("Trainer spike, run 1 of 3 (PHASE5.md D3's first perf row). "
                   "total_agents=2048 (committed env/config/fice.ini at the time). "
                   "2M steps / 15 epochs per FINDINGS.md's \"environment survives the real "
                   "loop\" note. Self-play, ZEN mirror -- perf is not evidence (D3); recorded "
                   "so a future reader can confirm it was ~0.5, per eval/README.md."),
    },
    {
        "run_id": "fice-20260923-spike-02",
        "total_agents": "8192",
        "sps": 630_600.0,
        "final": {"perf": 0.503, "policy_0_score": 0.503, "policy_1_score": 0.497,
                   "entropy_in_range": 3.156, "episode_length": 9011.0, "params": 851_200},
        "notes": ("Trainer spike, run 2 of 3 (PHASE5.md D3's second perf row). "
                   "total_agents=8192 via --vec.total_agents=8192 (FINDINGS.md's throughput "
                   "table); this is the run that showed 2048 was GPU-latency-bound, not "
                   "CPU-bound. Self-play, ZEN mirror -- perf is not evidence (D3)."),
    },
    {
        "run_id": "fice-20260923-spike-03",
        "total_agents": None,
        "sps": None,
        "final": {"perf": 0.499, "policy_0_score": 0.499, "policy_1_score": 0.501,
                   "entropy_in_range": None, "episode_length": None, "params": 851_200},
        "notes": ("Trainer spike, run 3 of 3 (PHASE5.md D3's third perf row). Its own "
                   "total_agents/SPS/entropy/episode_length were not separately recorded in "
                   "FINDINGS.md or PHASE5.md and are left null here rather than guessed; only "
                   "the perf/policy_0/policy_1 triple and params (architecture-determined, "
                   "same for every run) are known. Self-play, ZEN mirror -- perf is not "
                   "evidence (D3)."),
    },
]


def main() -> None:
    versions = historical_versions()
    for run in RUNS:
        config = {k: dict(v) for k, v in BASE_CONFIG.items()}
        config["vec"]["total_agents"] = run["total_agents"]
        manifest = build_manifest(
            run_id=run["run_id"],
            hardware=HARDWARE,
            budget={"total_timesteps": 2_000_000, "wall_clock_s": None, "sps": run["sps"]},
            final=run["final"],
            config=config,
            checkpoints=[],  # exploratory spike; nothing was saved
            pufferlib_pin=PUFFERLIB_PIN,
            notes=run["notes"],
        )
        manifest["commit"] = ROOT_COMMIT  # override build_manifest's "current HEAD" default
        manifest["obs_spec"] = versions["obs_spec"]
        manifest["abi"] = versions["abi"]
        manifest["bots_md"] = versions["bots_md"]
        # prfeedback.md S6: these three are the one legitimate exception to
        # "config must be non-empty" -- reconstructed from FINDINGS.md prose
        # and the historical commit, not parsed from a live trainer run.
        manifest["reconstructed"] = True
        path = write_manifest(manifest)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
