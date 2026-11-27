#!/usr/bin/env python3
"""14.2b driver list. Does not launch games.

The primary arm is robust_override at the equal budget. The full budget is
a separately labelled diagnostic. tau is 0 and is not tuned.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

PLAN = {
    "ticket": "14.2b",
    "launched": False,
    "tau": 0,
    "search": "3,4,16",
    "honest": 4,
    "lead": 1,
    "threads": 2,
    "candidates": "top3 plus the plain action when it is outside that set",
    "models": [
        "self",
        "s32-exp-ship-s94@99614720",
        "s40a2-exp-picksearch-frompick-s99@99614720",
        "s39d-gen2-d14-s77@299892736",
    ],
    "excluded_models": ["s43", "EXP1", "EXP2", "BlackMamba", "s39b2"],
    "arms": [
        {"name": "ship_plain", "search": None, "role": "baseline"},
        {"name": "ship_searched", "robust_override": False, "role": "baseline"},
        {"name": "robust_equal", "robust_override": True, "robust_budget": "equal",
         "role": "primary"},
        {"name": "robust_full", "robust_override": True, "robust_budget": "full",
         "role": "extra_budget_diagnostic"},
    ],
    "equal_budget": {
        "shipped_rollouts": 12,
        "sound_when_plain_action_is_inside_top3": (
            "4 models x 3 candidates x 1 particle = 12. Honest particles fall from 4 to 1."
        ),
        "unsound_when_plain_action_is_outside_top3": (
            "4 models x 4 candidates needs 16 rollouts for one particle each, "
            "which is more than the shipped 12. The arm still uses one particle and "
            "records robust_last_sound 0. That is fewer particles than a diverse "
            "honest set, and it is not a matched budget."
        ),
    },
    "override_rate": "diagnostic only; no practical threshold",
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Print the 14.2b cell list. Does not launch.")
    parser.add_argument("--dry", action="store_true")
    args = parser.parse_args(argv)
    if not args.dry:
        print("refused: 14.2b is not launched from this driver", file=sys.stderr)
        return 1
    print(json.dumps(PLAN, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
