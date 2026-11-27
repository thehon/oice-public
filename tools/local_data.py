"""Gitignored and untracked artifacts that some gate tests replay.

A fresh clone (a rental box running `make gate`) has neither, so those test
classes skip there instead of failing the box gate. The VM's gate, which
`vast.py --dry-run` runs before every rental, has both and runs them all.
Same rule as `needs_local_checkpoints` in test_teacher_probe.py (s32 launch).
"""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCAL_DATA = (
    ROOT / "eval" / "bridge_checkpoints",
    ROOT / "eval" / "research" / "12.6a" / "manifest.json",
)


def local_data_present() -> bool:
    return all(path.exists() for path in LOCAL_DATA)


needs_local_data = unittest.skipUnless(
    local_data_present(),
    "needs eval/bridge_checkpoints/ and eval/research/12.6a/ (absent on a fresh clone)")
