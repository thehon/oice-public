"""Bridge policy interface and the deterministic F4 random baseline."""
from __future__ import annotations

import ctypes
import random
from pathlib import Path
from typing import Sequence

from .fice import Engine

ROOT = Path(__file__).resolve().parents[1]


def resolve_checkpoint(weights: str) -> str:
    """F6 Task 1 point 3 / PLAN.md's "watch.py latest": the literal string
    "latest" resolves to the highest-numbered .bin (PHASE4.md Appendix D's
    <016d global_step>.bin naming, so a lexicographic sort is a numeric
    sort) under the most recently modified checkpoints/fice/<run_id>/
    directory. Anything else is returned unchanged, as a path."""
    if weights != "latest":
        return weights
    root = ROOT / "checkpoints/fice"
    run_dirs = [d for d in root.iterdir() if d.is_dir()] if root.is_dir() else []
    if not run_dirs:
        raise FileNotFoundError(f"--weights latest: no run directories under {root}")
    latest_run = max(run_dirs, key=lambda d: d.stat().st_mtime)
    checkpoints = sorted(latest_run.glob("*.bin"))
    if not checkpoints:
        raise FileNotFoundError(f"--weights latest: no .bin checkpoints under {latest_run}")
    return str(checkpoints[-1])


class Policy:
    def reset(self) -> None:
        raise NotImplementedError

    def act(self, obs: Sequence[float], mask: Sequence[int]) -> int:
        raise NotImplementedError

    def observe(self, obs: Sequence[float], mask: Sequence[int]) -> None:
        """Advance recurrent state without sampling. Memoryless policies
        inherit this no-op, so a frame-cadence agent still acts once per
        decision."""
        del obs, mask


class RandomPolicy(Policy):
    """Uniform, reproducible selection from the legal action indices."""

    def __init__(self, seed: int):
        self._seed = int(seed)
        self._rng = random.Random(self._seed)

    def reset(self) -> None:
        self._rng = random.Random(self._seed)

    def reseed(self, seed: int) -> None:
        self._seed = int(seed)
        self._rng = random.Random(self._seed)

    def act(self, obs: Sequence[float], mask: Sequence[int]) -> int:
        del obs
        legal = [index for index, allowed in enumerate(mask) if allowed]
        if not legal:
            raise ValueError("policy received an all-zero action mask")
        return self._rng.choice(legal)


class CheckpointPolicy(Policy):
    """F6 Task 1: PufferLib's own CPU forward pass (engine/fice_policy.c),
    reached through libfice.so -- never reimplemented here (D2). reset()
    zeroes recurrent state at each round boundary (bridge/agent.py calls it
    from initialize and round_end). Training episodes are one round, so
    that matches fice_env_end_episode.

    seed feeds a C-side LCG (fice_policy_act's rng), owned here and advanced
    in place across every act() call -- never reseeded by reset(), unlike
    RandomPolicy's, because reset() is specifically about recurrent state
    (prfeedback.md M1): re-seeding every match would make repeated matches
    against a "sample"-mode checkpoint replay the same draws. The loaded
    checkpoint's own sidecar decides whether the rng is even read --
    "argmax" ignores it -- so this is harmless against an argmax checkpoint
    too."""

    def __init__(self, weights_path: str, engine: Engine | None = None, seed: int = 1):
        self._engine = engine or Engine()
        self.weights_path = str(weights_path)
        self._handle = self._engine.policy_load(weights_path)
        self._rng = ctypes.c_uint(seed)
        self.obs_spec = self._engine.policy_obs_spec(self._handle)
        # Task 16.1b. True when this net may pick the four hold actions. The C net masks them
        # itself otherwise; this decides whether the agent shows their legality at all.
        self.hold_actions = self._engine.policy_hold_actions(self._handle)
        # Task 18.1c. The sidecar's cadence_mode ("repeat" by default, "cc" for the native CommandCenter queue)
        # and use_live_control. The agent reads both to pick its controller.
        self.cadence_mode = "cc" if self._engine.policy_cadence_cc(self._handle) else "repeat"
        self.use_live_control = self._engine.policy_use_live_control(self._handle)

    def reset(self) -> None:
        self._engine.policy_reset(self._handle)

    def reseed(self, seed: int) -> None:
        """Replace the sampling stream. reset() still leaves it alone."""
        self._rng = ctypes.c_uint(int(seed) & 0xFFFFFFFF)

    def force_argmax(self) -> None:
        self._engine.policy_force_argmax(self._handle)

    def last_logits(self) -> list[float]:
        return self._engine.policy_last_logits(self._handle)

    def store_probs(self, mask: Sequence[int]) -> None:
        """Write the masked softmax of the last forward. Does not sample."""
        self._engine.policy_store_probs(self._handle, mask)

    def last_probs(self) -> list[float]:
        return self._engine.policy_last_probs(self._handle)

    def state_bytes(self) -> bytes:
        """Recurrent state plus last_probs. The caller hashes this; it is not stored."""
        return self._engine.policy_state_save(self._handle)

    def act(self, obs: Sequence[float], mask: Sequence[int]) -> int:
        if not any(mask):
            raise ValueError("policy received an all-zero action mask")
        return self._engine.policy_act(self._handle, obs, mask, self._rng)

    def observe(self, obs: Sequence[float], mask: Sequence[int]) -> None:
        self._engine.policy_observe(self._handle, obs, mask, self._rng)

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._engine.policy_free(self._handle)
            self._handle = None

    def __del__(self):
        self.close()
