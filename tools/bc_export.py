#!/usr/bin/env python3
"""18.0b behaviour-cloning exporter: Java per-frame replay logs -> per-game key streams and CommandCenter action labels.

Input layout (written by eval/research/18.0/capture_bots.sh): <root>/<Bot>/g<NNNN>/{meta.json, game/java_log.json[.gz]}.
meta.json carries bot, game, seed, target_seat (0/1). The replay is the Java log eval_bridge copies out
(`rounds -> frames -> {P1, P2}` with key_up/down/left/right/a/b/c, state, front, ...).

Output, per game, one JSON record (sharded .jsonl.gz under <out>/<Bot>/{train,val}/): bot, game, seed, chars,
target_seat, round_lengths, keys_p1, keys_p2 (one int per frame, engine bits A1 B2 C4 U8 D16 L32 R64), cc_action_id
(0..41 index into fice_issuable; -1 = the keys match no macro; draining frames carry their macro's id), is_decision.
NO observations: 18.3b materialises them by re-simulating both key streams through the C engine (reviewer note 1).

Labelling (forward match on the target seat's keys, per round, never across a round boundary):
  * at frame t, if keys[t..t+2] equal a 3-key macro's keys (fice_macro, facing taken at t): label t with it and
    is_decision = 1; t+1 and t+2 carry the same id with is_decision = 0 (they are the two draining frames; the
    macro executes on frame t+2, so this is the spec's "start = executing frame - 2"). The replay always carries keys.
  * otherwise a 1-key macro matching keys[t]: label t, is_decision = 1. Neutral (no keys) is index 0.
  * otherwise -1 (unmapped), is_decision = 1, excluded from training.
  * a key pattern shared by a ground and an air macro takes the air one when the fighter's state is AIR.
Fidelity per bot (summary.json): mapped share of decision frames, unmapped share, exact key-match rate over all frames when
the labels are re-expanded, and exact action-start match: a pure-Python port of fice_command_table, fed the key history
from the round start, must return the labelled action on the macro's last key frame (NEUTRAL expects STAND, or AIR in the air). A bot with a
mapped share under 90% is listed under not_cloneable. That is a finding, not a failure.
Game-level split: sha1("<bot>:<game>") % 100 < 85 -> train, else val; a game is never in both.
BlackMamba is refused in any path, meta or replay header (exit 2).
"""
import argparse
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

A, B, C, U, D, L, R = 1, 2, 4, 8, 16, 32, 64
KEY_FIELDS = (("key_a", A), ("key_b", B), ("key_c", C), ("key_up", U), ("key_down", D), ("key_left", L), ("key_right", R))
HELD_IN = ("Thunder2021", "ERHEA_PI", "TeraThunder", "RHEA_PI", "ReiwaThunder", "MctsAi23i", "MctsAiZoning", "JayBot_GM")
CLONED = tuple(b for b in HELD_IN if b != "MctsAi23i")
MAPPED_MIN = 0.90
TRAIN_PERCENT = 85
SHARD_GAMES = 200
INPUT_LIMIT = 30

# engine/fice_action.c fice_issuable, in index order.
ISSUABLE = (
    "NEUTRAL", "FORWARD_WALK", "DASH", "BACK_STEP", "CROUCH", "JUMP", "FOR_JUMP", "BACK_JUMP",
    "STAND_GUARD", "CROUCH_GUARD", "AIR_GUARD", "THROW_A", "THROW_B", "STAND_A", "STAND_B", "CROUCH_A", "CROUCH_B",
    "AIR_A", "AIR_B", "AIR_DA", "AIR_DB", "STAND_FA", "STAND_FB", "CROUCH_FA", "CROUCH_FB", "AIR_FA", "AIR_FB",
    "AIR_UA", "AIR_UB", "STAND_D_DF_FA", "STAND_D_DF_FB", "STAND_F_D_DFA", "STAND_F_D_DFB", "STAND_D_DB_BA",
    "STAND_D_DB_BB", "AIR_D_DF_FA", "AIR_D_DF_FB", "AIR_F_D_DFA", "AIR_F_D_DFB", "AIR_D_DB_BA", "AIR_D_DB_BB",
    "STAND_D_DF_FC")
AIR_ACTIONS = frozenset(n for n in ISSUABLE if n.startswith("AIR_"))


class Refusal(SystemExit):
    pass


def refuse_blackmamba(text, where):
    if "blackmamba" in str(text).lower():
        print(f"REFUSED: {where} names BlackMamba. It is held out and is never exported.", file=sys.stderr)
        raise Refusal(2)


def num_key(n, front):
    if not front:
        n = {1: 3, 3: 1, 4: 6, 6: 4, 7: 9, 9: 7}.get(n, n)
    return {1: D | L, 2: D, 3: D | R, 4: L, 6: R, 7: U | L, 8: U, 9: U | R}.get(n, 0)


# fice_macro: name -> (directions, button). Directions are numpad digits; 5 is no direction.
_MACROS = {
    "FORWARD_WALK": ((6,), 0), "DASH": ((6, 5, 6), 0), "BACK_STEP": ((4, 5, 4), 0), "CROUCH": ((2,), 0), "JUMP": ((8,), 0),
    "FOR_JUMP": ((9,), 0), "BACK_JUMP": ((7,), 0), "STAND_GUARD": ((4,), 0), "CROUCH_GUARD": ((1,), 0),
    "AIR_GUARD": ((7,), 0), "THROW_A": ((4,), A), "THROW_B": ((4,), B), "STAND_A": ((5,), A), "STAND_B": ((5,), B),
    "CROUCH_A": ((2,), A), "AIR_DA": ((2,), A), "CROUCH_B": ((2,), B), "AIR_DB": ((2,), B), "AIR_A": ((5,), A),
    "AIR_B": ((5,), B), "STAND_FA": ((6,), A), "STAND_FB": ((6,), B), "CROUCH_FA": ((3,), A), "CROUCH_FB": ((3,), B),
    "AIR_FA": ((9,), A), "AIR_FB": ((9,), B), "AIR_UA": ((8,), A), "AIR_UB": ((8,), B),
    "STAND_D_DF_FA": ((2, 3, 6), A), "AIR_D_DF_FA": ((2, 3, 6), A), "STAND_D_DF_FB": ((2, 3, 6), B),
    "AIR_D_DF_FB": ((2, 3, 6), B), "STAND_F_D_DFA": ((6, 2, 3), A), "AIR_F_D_DFA": ((6, 2, 3), A),
    "STAND_F_D_DFB": ((6, 2, 3), B), "AIR_F_D_DFB": ((6, 2, 3), B), "STAND_D_DB_BA": ((2, 1, 4), A),
    "AIR_D_DB_BA": ((2, 1, 4), A), "STAND_D_DB_BB": ((2, 1, 4), B), "AIR_D_DB_BB": ((2, 1, 4), B),
    "STAND_D_DF_FC": ((2, 3, 6), C)}


def macro_keys(name, front):
    """Port of fice_macro: the key per frame (1 or 3 frames); NEUTRAL is one frame of no keys."""
    if name == "NEUTRAL":
        return (0,)
    dirs, button = _MACROS[name]
    keys = [num_key(d, front) for d in dirs]
    if button:
        keys[-1] |= button
    return tuple(keys)


def _tables(front):
    """(1-key, 3-key) maps: key tuple -> [(index, is_air)]."""
    one, three = defaultdict(list), defaultdict(list)
    for i, name in enumerate(ISSUABLE):
        keys = macro_keys(name, front)
        (one if len(keys) == 1 else three)[keys if len(keys) == 3 else keys[0]].append((i, name in AIR_ACTIONS))
    return one, three


TABLES = {True: _tables(True), False: _tables(False)}


def pick(cands, air):
    for i, is_air in cands:
        if is_air == air:
            return i
    return cands[0][0]


def frame_keys(fighter):
    return sum(bit for field, bit in KEY_FIELDS if fighter.get(field))


def label_round(frames):
    """frames: [{key, front, air}] of the target seat for one round -> (cc_action_id, is_decision) lists."""
    n = len(frames)
    ids, dec = [-1] * n, [1] * n
    t = 0
    while t < n:
        one, three = TABLES[bool(frames[t]["front"])]
        air = bool(frames[t]["air"])
        if t + 2 < n:
            hit = three.get(tuple(frames[t + k]["key"] for k in range(3)))
            if hit:
                i = pick(hit, air)
                ids[t] = ids[t + 1] = ids[t + 2] = i
                dec[t + 1] = dec[t + 2] = 0
                t += 3
                continue
        hit = one.get(frames[t]["key"])
        if hit:
            ids[t] = pick(hit, air)
        t += 1
    return ids, dec


def re_expand(frames, ids, dec):
    """Keys the labels would play, per frame; None where unmapped."""
    out, t, n = [None] * len(frames), 0, len(frames)
    while t < n:
        if ids[t] < 0:
            t += 1
            continue
        keys = macro_keys(ISSUABLE[ids[t]], bool(frames[t]["front"]))
        for k, key in enumerate(keys):
            if t + k < n:
                out[t + k] = key
        t += len(keys)
    return out


def lever(key, front):
    v = 5
    if key & U: v += 3
    if key & D: v -= 3
    if key & L: v += -1 if front else 1
    if key & R: v += 1 if front else -1
    return v


def command_table(history, front, air):
    """Port of fice_command_table for one seat: history is the keys up to and including this frame."""
    history = history[-INPUT_LIMIT:]  # FICE_INPUT_LIMIT: the engine keeps the last 30 frames of keys
    c, length = [5, 5, 5, 5], 0
    now = history[-1]
    prev = history[-2] if len(history) > 1 else 0
    pa, pb, pc = (bool(now & x) and (len(history) <= 1 or not prev & x) for x in (A, B, C))
    for key in reversed(history):
        if length >= 3:
            break
        lv = lever(key, front)
        if lv != c[length]:
            if c[length] != 5:
                length += 1
            c[length] = lv
    lv = lever(now, front)
    dfa = c[0] == 6 and c[1] == 3 and c[2] == 2
    fdf = (c[0] == 3 and c[1] == 2 and c[2] == 6) or (c[0] == 3 and c[1] == 2 and c[2] == 3 and c[3] == 6)
    dbb = c[0] == 4 and c[1] == 1 and c[2] == 2
    if air:
        for press, tag in ((pb, "B"), (pa, "A")):
            if press:
                if dfa: return f"AIR_D_DF_F{tag}"
                if fdf: return f"AIR_F_D_DF{tag}"
                if dbb: return f"AIR_D_DB_B{tag}"
                return "AIR_" + {2: "D", 8: "U", 6: "F"}.get(lv, "") + tag
        return "AIR_GUARD" if lv == 4 else "AIR"
    if pc:
        return "STAND_D_DF_FC" if dfa else "STAND"
    for press, tag in ((pb, "B"), (pa, "A")):
        if press:
            if dfa: return f"STAND_D_DF_F{tag}"
            if fdf: return f"STAND_F_D_DF{tag}"
            if dbb: return f"STAND_D_DB_B{tag}"
            return {3: "CROUCH_F", 2: "CROUCH_", 4: "THROW_", 6: "STAND_F"}.get(lv, "STAND_") + tag
    if lv == 6: return "DASH" if c[1] == 6 else "FORWARD_WALK"
    if lv == 4: return "BACK_STEP" if c[1] == 4 else "STAND_GUARD"
    return {1: "CROUCH_GUARD", 2: "CROUCH", 7: "BACK_JUMP", 9: "FOR_JUMP", 8: "JUMP"}.get(lv, "STAND")


def load_replay(path):
    path = Path(path)
    refuse_blackmamba(path, f"path {path}")
    raw = gzip.open(path, "rt").read() if path.suffix == ".gz" else path.read_text()
    data = json.loads(raw)
    refuse_blackmamba(json.dumps({k: v for k, v in data.items() if k != "rounds"}), f"replay header {path}")
    return data


def seat_rounds(replay, seat):
    name = f"P{seat + 1}"
    return [[{"key": frame_keys(f[name]), "front": f[name].get("front", True), "air": f[name].get("state") == "AIR"}
             for f in rnd] for rnd in replay["rounds"]]


def game_record(replay, meta):
    seat = int(meta["target_seat"])
    rounds = {0: seat_rounds(replay, 0), 1: seat_rounds(replay, 1)}
    target = rounds[seat]
    ids, dec, stats = [], [], {"frames": 0, "key_match": 0, "decisions": 0, "mapped": 0, "starts": 0, "start_match": 0}
    for rnd in target:
        i, d = label_round(rnd)
        expanded = re_expand(rnd, i, d)
        history = []
        for t, frame in enumerate(rnd):
            history.append(frame["key"])
            stats["frames"] += 1
            stats["key_match"] += expanded[t] == frame["key"]
            stats["decisions"] += d[t]
            stats["mapped"] += d[t] and i[t] >= 0
            if d[t] and i[t] >= 0:
                n = len(macro_keys(ISSUABLE[i[t]], bool(frame["front"])))
                last = t + n - 1
                if last < len(rnd):
                    stats["starts"] += 1
                    want = ISSUABLE[i[t]]
                    got = command_table(history + [rnd[t + k]["key"] for k in range(1, n)], bool(rnd[last]["front"]),
                                        bool(rnd[last]["air"]))
                    if want == "NEUTRAL":
                        want = "AIR" if rnd[last]["air"] else "STAND"
                    stats["start_match"] += got == want
        ids += i
        dec += d
    flat = lambda s: [f["key"] for rnd in rounds[s] for f in rnd]
    chars = replay.get("character_names", {})
    rec = {"bot": meta["bot"], "game": meta["game"], "seed": meta.get("seed"), "chars": [chars.get("P1"), chars.get("P2")],
           "target_seat": seat, "round_lengths": [len(r) for r in target], "keys_p1": flat(0), "keys_p2": flat(1),
           "cc_action_id": ids, "is_decision": dec}
    return rec, stats


def split_of(bot, game):
    h = int(hashlib.sha1(f"{bot}:{game}".encode()).hexdigest(), 16) % 100
    return "train" if h < TRAIN_PERCENT else "val"


def discover(root):
    refuse_blackmamba(root, f"root {root}")
    games = []
    for meta_path in sorted(Path(root).glob("*/g*/meta.json")):
        refuse_blackmamba(meta_path, f"path {meta_path}")
        text = meta_path.read_text()
        refuse_blackmamba(text, f"meta {meta_path}")
        meta = json.loads(text)
        if meta["bot"] not in HELD_IN:
            raise SystemExit(f"{meta_path}: {meta['bot']} is not a held-in bot")
        logs = sorted((meta_path.parent / "game").glob("java_log.json*"))
        if not logs:
            raise SystemExit(f"{meta_path.parent}: no java_log.json")
        games.append((meta, logs[0]))
    return games


def export(root, out):
    out = Path(out)
    per_bot = defaultdict(lambda: defaultdict(int))
    shards = defaultdict(list)
    splits = defaultdict(lambda: {"train": [], "val": []})
    for meta, log in discover(root):
        rec, stats = game_record(load_replay(log), meta)
        for k, v in stats.items():
            per_bot[meta["bot"]][k] += v
        per_bot[meta["bot"]]["games"] += 1
        split = split_of(meta["bot"], meta["game"])
        splits[meta["bot"]][split].append(rec["game"])
        shards[(meta["bot"], split)].append(rec)
    summary = {"mapped_min": MAPPED_MIN, "bots": {}, "not_cloneable": [], "record": [
        "keys_p1", "keys_p2", "target_seat", "cc_action_id", "is_decision"]}
    for (bot, split), recs in sorted(shards.items()):
        for n in range(0, len(recs), SHARD_GAMES):
            path = out / bot / split / f"shard-{n // SHARD_GAMES:04d}.jsonl.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            with gzip.open(path, "wt") as fh:
                for rec in recs[n:n + SHARD_GAMES]:
                    fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
    for bot, s in sorted(per_bot.items()):
        dec = s["decisions"] or 1
        row = {"games": s["games"], "decision_frames": s["decisions"], "mapped_share": s["mapped"] / dec,
               "unmapped_share": 1 - s["mapped"] / dec, "exact_key_match": s["key_match"] / (s["frames"] or 1),
               "exact_action_start_match": (s["start_match"] / s["starts"]) if s["starts"] else None,
               "train_games": len(splits[bot]["train"]), "val_games": len(splits[bot]["val"]),
               "cloneable": s["mapped"] / dec >= MAPPED_MIN}
        summary["bots"][bot] = row
        if not row["cloneable"]:
            summary["not_cloneable"].append(bot)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    return summary


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    for a in argv:
        refuse_blackmamba(a, f"argument {a}")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="capture_bots.sh output directory")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    s = export(a.root, a.out)
    for bot, r in s["bots"].items():
        print(f"{bot}: {r['games']} games, mapped {r['mapped_share']:.3f}, key match {r['exact_key_match']:.3f}, "
              f"start match {r['exact_action_start_match']}, cloneable {r['cloneable']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
