"""Task 16.0b. The wrapper's mismatch log, read.

A wrapped cell writes one record per decision: the action the policy (or the
search) wanted, whether the wrapper overrode it, the key it held, and the
engine action of our fighter on the frames that followed. The wrapper's holds
change what the policy's next action comes out as (for example CROUCH_A,
held down-back, then THROW_A gives STAND_D_DB_BA), so the share of
passed-through actions that resolved to something else is reported per arm.

Definitions:
  nominal   : the engine motion the intended action names (fice_issuable).
  passed    : a decision the wrapper did not override.
  mismatch  : a passed decision whose nominal motion is not among the engine
              actions logged on the next frames (6 frames in the simulator and
              the bridge; the window is wide enough to cover Java's one-frame
              lag). Intended NEUTRAL has no nominal motion and is left out.
              A simulator decision taken without control is left out too, the
              engine drops an action without control and that is not the
              wrapper's doing. The bridge record carries control read from the
              delayed frame that shows that frame, so it is filtered the same
              way; a decision whose frame was never seen keeps control None
              and stays in. Rates are read against G0's.
  after_hold: a passed decision whose previous decision was overridden. This
              is the channel the ticket names.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WINDOW = 6


def _action_ids():
    text = (ROOT / "engine/fice.h").read_text(encoding="utf-8")
    body = text[text.index("typedef enum {\n    FICE_A_NEUTRAL"):]
    body = body[:body.index("} FiceAction;")]
    names = re.findall(r"FICE_A_([A-Z0-9_]+)", body)
    return {name: index for index, name in enumerate(names)}


def _issuable():
    text = (ROOT / "engine/fice_action.c").read_text(encoding="utf-8")
    body = text[text.index("fice_issuable[FICE_NUM_ISSUABLE] = {"):]
    body = body[:body.index("};")]
    return re.findall(r"FICE_A_([A-Z0-9_]+)", body)


ACTION_ID = _action_ids()
ISSUABLE = _issuable()
NOMINAL = [ACTION_ID[name] for name in ISSUABLE]


def read_log(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def _key(row):
    # a simulator row has episode and game_tick, a bridge row has game, round and tick
    if "episode" in row:
        return (row["episode"], row["game_tick"])
    return (row["game"], row["round"], row["tick"])


def _round_of(row):
    return row["episode"] if "episode" in row else (row["game"], row["round"])


def mismatch(rows):
    """Counts over one cell's records."""
    out = {"decisions": 0, "overridden": 0, "passed": 0, "passed_considered": 0, "mismatch": 0,
           "after_hold_considered": 0, "after_hold_mismatch": 0, "incomplete": 0, "by_intended": {}}
    ordered = sorted(rows, key=_key)
    previous = None
    for row in ordered:
        out["decisions"] += 1
        same_run = previous is not None and _round_of(previous) == _round_of(row)
        after_hold = same_run and bool(previous["override"])
        previous = row
        if row["override"]:
            out["overridden"] += 1
            continue
        out["passed"] += 1
        intended = row["intended"]
        if intended == 0:
            continue
        if row.get("control") == 0:
            continue
        window = [a for a in row["resolved"] if a is not None]
        if len(window) < WINDOW - 2:
            out["incomplete"] += 1
            continue
        out["passed_considered"] += 1
        wrong = NOMINAL[intended] not in window
        out["mismatch"] += wrong
        if after_hold:
            out["after_hold_considered"] += 1
            out["after_hold_mismatch"] += wrong
        name = ISSUABLE[intended]
        bucket = out["by_intended"].setdefault(name, [0, 0])
        bucket[0] += 1
        bucket[1] += wrong
    return out


def merge(items):
    total = None
    for item in items:
        if total is None:
            total = json.loads(json.dumps(item))
            continue
        for key, value in item.items():
            if key == "by_intended":
                for name, (n, w) in value.items():
                    mine = total[key].setdefault(name, [0, 0])
                    mine[0] += n
                    mine[1] += w
            else:
                total[key] += value
    return total


def rates(counts):
    def ratio(a, b):
        return None if not b else a / b
    return {
        "decisions": counts["decisions"],
        "override_rate": ratio(counts["overridden"], counts["decisions"]),
        "passed_considered": counts["passed_considered"],
        "mismatch_rate": ratio(counts["mismatch"], counts["passed_considered"]),
        "after_hold_considered": counts["after_hold_considered"],
        "after_hold_mismatch_rate": ratio(counts["after_hold_mismatch"], counts["after_hold_considered"]),
        "incomplete": counts["incomplete"],
    }
