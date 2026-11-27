"""Task 16.9, step 1. Where STAND_F_D_DFB lands on the ship, and whether EXP1 lands it in the same places.

The bins are fixed here, before any data is read (16.9 ticket, FROZEN 2026-11-17):

    bin = (ship state x ship action phase x airborne-toward x distance bin)
      state    STAND, CROUCH, AIR, DOWN (the engine's FiceState, the same indices the search uses)
      phase    none, startup, active, recovery: where the ship's own action is in its attack motion at the frame
               the DFB starts (none for a non-attacking motion)
      toward   the ship is AIR and its horizontal speed points at the opponent (otherwise 0)
      distance |ship x - opponent x| in 0-60, 60-120, 120+
    index = ((state * 4 + phase) * 2 + toward) * 3 + dist, 96 bins. tools/dfb_context.py and the search
    (--search-dfb) compute the same index from the same fields.

Recorded for every opponent STAND_F_D_DFB that hits seat 0: the bin, the ship's move class, whether it was on
wake-up (RISE), and HP lost. The denominators: the frames the ship spent in each bin, and the opponent's
decision opportunities in it (frames with control, on the ground, energy for the move, over the action repeat
4), so a usage rate is starts over opportunities.

    dfb_context.py tables --out T.json LOG [LOG ...]   Java replay logs (.json or .json.gz), seat 0 is the ship
    dfb_context.py proxy A.json B.json                 total-variation distance of the DFB-HP distributions
    dfb_context.py predicate A.json B.json --out P.json  the bins holding >= 80% of the DFB HP for both
"""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tools import guard_metrics as gm  # noqa: E402
from tools import guard_outcomes as go  # noqa: E402

DFB = "STAND_F_D_DFB"
STATES = ("STAND", "CROUCH", "AIR", "DOWN")
PHASES = ("none", "startup", "active", "recovery")
DIST_EDGES = (60, 120)
NBINS = 4 * 4 * 2 * 3
ACTION_REPEAT = 4
COVER = 0.80
TV_BAR = 0.25


def dist_bin(distance):
    return 0 if distance < DIST_EDGES[0] else 1 if distance < DIST_EDGES[1] else 2


def phase_of(fighter, motions):
    """none, startup, active or recovery, from the fighter's own attack motion."""
    motion = motions.get(fighter["action"])
    if not gm.is_attacking_motion(motion):
        return 0
    at = gm.elapsed(fighter, motions)
    if at is None or at < motion["start_up"]:
        return 1
    if at <= motion["start_up"] + motion["active"]:
        return 2
    return 3


def toward_of(me, opp):
    if me["state"] != "AIR":
        return 0
    speed = me.get("speed_x", 0)
    gap = opp["x"] - me["x"]
    return 1 if speed != 0 and gap != 0 and (speed > 0) == (gap > 0) else 0


def bin_index(me, opp, motions):
    """The 96-bin index of the ship's context (the search computes the same from the env's fighters)."""
    state = STATES.index(me["state"]) if me["state"] in STATES else 0
    return ((state * 4 + phase_of(me, motions)) * 2 + toward_of(me, opp)) * 3 + dist_bin(abs(me["x"] - opp["x"]))


def describe(index):
    dist = index % 3
    toward = (index // 3) % 2
    phase = (index // 6) % 4
    state = index // 24
    return {"state": STATES[state], "phase": PHASES[phase], "toward": toward,
            "distance": ("0-60", "60-120", "120+")[dist]}


def analyse_rounds(rounds, motions, energy_needed):
    """Tables for one game's rounds (confirmed, with control)."""
    frames = Counter()
    opportunities = Counter()
    starts = Counter()
    hits = []
    for frames_list in rounds:
        events, _ledger = go.round_events(frames_list, 0, motions)
        by_start = {}
        for i in range(1, len(frames_list)):
            me, opp = frames_list[i]["P1"], frames_list[i]["P2"]
            prev = frames_list[i - 1]["P2"]
            b = bin_index(me, opp, motions)
            frames[b] += 1
            # Eligibility is the opponent's state on the frame before: on the start frame it is already in the move.
            before = frames_list[i - 1]["P2"]
            grounded = before["state"] == "STAND"
            has_control = before.get("_extra", {}).get("control") is True
            # A DFB is also a cancel out of a landed attack (BlackMamba's poke into DFB), when the opponent has no
            # control; the log has no hit_confirm, so an attack motion on the frame before counts as eligible.
            cancel = gm.is_attacking_motion(motions.get(before["action"]))
            if grounded and (has_control or cancel) and before["energy"] >= energy_needed:
                opportunities[b] += 1
            if opp["action"] == DFB and prev["action"] != DFB:
                starts[b] += 1
                by_start[i] = (b, me["action"], me["action"] == "RISE")
        for event in events:
            if event["attacker"] != DFB or not event["kind"].startswith("hit"):
                continue
            j = event["i"]
            if frames_list[j]["P2"]["action"] != DFB:
                j -= 1
            while j > 0 and j not in by_start and frames_list[j]["P2"]["action"] == DFB:
                j -= 1
            if j not in by_start:
                continue
            b, action, wake = by_start[j]
            hits.append({"bin": b, "move_class": go.move_class(action), "wake_up": wake, "hp": event["lost"],
                         "start": j})
    return frames, opportunities, starts, hits


def tables(paths, motions, energy_needed):
    frames, opportunities, starts = Counter(), Counter(), Counter()
    hp, landed = Counter(), Counter()
    move_class, wake = Counter(), 0
    games = 0
    confirmed = Counter()
    for path in paths:
        log = gm.load_json_auto(path)
        rounds, kind, _detail = gm.confirm_rounds(log)
        confirmed[kind] += 1
        if kind == "unavailable":
            continue
        rounds = [r for r in rounds if r]
        games += 1
        f, o, st, hits = analyse_rounds(rounds, motions, energy_needed)
        frames.update(f)
        opportunities.update(o)
        starts.update(st)
        for hit in hits:
            hp[hit["bin"]] += hit["hp"]
            landed[hit["bin"]] += 1
            move_class[hit["move_class"]] += 1
            wake += 1 if hit["wake_up"] else 0
    total = sum(hp.values())
    return {
        "games": games, "confirmed": dict(confirmed), "dfb_hp_total": total, "dfb_hits": sum(landed.values()),
        "dfb_starts": sum(starts.values()), "wake_up_hits": wake, "ship_move_class_at_hit": dict(move_class),
        "bins": {str(b): {**describe(b), "frames": frames[b], "opportunities": opportunities[b] / ACTION_REPEAT,
                          "starts": starts[b], "landed": landed[b], "hp": hp[b],
                          "usage": (starts[b] / (opportunities[b] / ACTION_REPEAT)) if opportunities[b] else None,
                          "hp_share": hp[b] / total if total else 0.0}
                 for b in sorted(set(frames) | set(hp) | set(starts))},
    }


def shares(table):
    return {int(b): v["hp_share"] for b, v in table["bins"].items() if v["hp"]}


def tv_distance(a, b):
    pa, pb = shares(a), shares(b)
    return 0.5 * sum(abs(pa.get(k, 0.0) - pb.get(k, 0.0)) for k in set(pa) | set(pb))


def predicate(a, b, cover=COVER):
    """The smallest set of bins, greedy by the lower of the two shares, that holds >= cover of the DFB HP for
    both opponents. P_bin is the second table's usage (EXP1's, by the ticket's argument order)."""
    pa, pb = shares(a), shares(b)
    order = sorted(set(pa) | set(pb), key=lambda k: min(pa.get(k, 0.0), pb.get(k, 0.0)), reverse=True)
    chosen, ca, cb = [], 0.0, 0.0
    for k in order:
        if ca >= cover and cb >= cover:
            break
        chosen.append(k)
        ca += pa.get(k, 0.0)
        cb += pb.get(k, 0.0)
    rows = []
    for k in chosen:
        info = b["bins"].get(str(k), {})
        rows.append({"bin": k, **describe(k), "share_a": pa.get(k, 0.0), "share_b": pb.get(k, 0.0),
                     "usage_b": info.get("usage"), "opportunities_b": info.get("opportunities", 0)})
    return {"cover": cover, "covered": {"a": ca, "b": cb}, "met": ca >= cover and cb >= cover, "bins": rows}


def search_table(pred):
    """The 96 probabilities --search-dfb reads: usage in the predicate's bins, zero elsewhere."""
    out = [0.0] * NBINS
    for row in pred["bins"]:
        if row["usage_b"] is not None:
            out[row["bin"]] = min(1.0, max(0.0, row["usage_b"]))
    return out


def dfb_energy(chars_dir=gm.CHARS):
    """Energy the move needs: -attack.StartAddEnergy when positive."""
    path = Path(chars_dir) / "ZEN" / "Motion.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    col, name = header.index("attack.StartAddEnergy"), header.index("motionName")
    for line in lines[1:]:
        parts = line.split(",")
        if parts[name] == DFB:
            return max(0, -int(parts[col]))
    raise SystemExit(f"dfb_context: {DFB} not in {path}")


def expand(patterns):
    out = []
    for pattern in patterns:
        p = Path(pattern)
        out.extend(sorted(p.rglob("*.json*")) if p.is_dir() else [p])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tables")
    t.add_argument("--out", required=True)
    t.add_argument("logs", nargs="+")
    px = sub.add_parser("proxy")
    px.add_argument("a")
    px.add_argument("b")
    pr = sub.add_parser("predicate")
    pr.add_argument("a")
    pr.add_argument("b")
    pr.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    if args.cmd == "tables":
        result = tables(expand(args.logs), gm.load_motions(), dfb_energy())
        Path(args.out).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
        print(f"{args.out}: {result['games']} games, {result['dfb_hits']} DFB hits, {result['dfb_hp_total']} HP")
    elif args.cmd == "proxy":
        a, b = (json.loads(Path(x).read_text()) for x in (args.a, args.b))
        tv = tv_distance(a, b)
        print(json.dumps({"tv": tv, "bar": TV_BAR, "valid_proxy": tv <= TV_BAR}, indent=1))
    else:
        a, b = (json.loads(Path(x).read_text()) for x in (args.a, args.b))
        pred = predicate(a, b)
        pred["search_table"] = search_table(pred)
        Path(args.out).write_text(json.dumps(pred, indent=1) + "\n", encoding="utf-8")
        Path(str(args.out) + ".p96.txt").write_text(" ".join(f"{x:.6f}" for x in pred["search_table"]) + "\n",
                                                   encoding="utf-8")
        print(json.dumps({k: pred[k] for k in ("cover", "covered", "met")}, indent=1))
        for row in pred["bins"]:
            print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
