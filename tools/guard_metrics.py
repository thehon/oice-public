"""Task 16.0a. Guard and range metrics from per-frame logs.

One detector for three input kinds, with the same definitions:
  (a) eval_bridge capture logs (Java replay JSON, no `control`), replayed
      through engine/build/fice_replay, which writes `_extra.control`;
  (b) fice_log / env_eval traces, which carry `_extra.control` already;
  (c) local Java `HPMode_*.json` replays, replayed the same way as (a).
`control` never comes from a default. A frame with no logged and no replayed
control is refused for the primary count (GuardRefused). Where fice_replay
cannot confirm a log, only the counts that need no control are reported and
the output says `control: unavailable`.

Definitions (16.0a reviewer note, binding):
  * hit    : our HP drops on a frame where we are not in *_GUARD_RECOV and not
             in THROW_SUFFER, and no opponent projectile explains it.
  * block  : we enter *_GUARD_RECOV, or remaining_frames jumps up while we are
             already in it (consecutive blocks count separately). Combo-bonus
             damage on the same frame rides with the block or hit.
  * hit_free        : a hit, and we had control on frame t-1 (replayed control).
  * hit_in_reaction : a hit with no control on t-1 while our action on t-1 was
                      a hit or knockdown reaction (REACTION_ACTIONS below): the
                      follow-up hits after an opener landed, BlackMamba's DFB
                      channel.
  * hit_committed   : every other hit with no control on t-1: our own attacks,
                      specials, jumps, dashes and back-steps (slow commitment).
  * throw  : we enter THROW_SUFFER. Own row; throws cannot be blocked. HP lost on
             every THROW_SUFFER frame counts to the throw.
  * HP lost is summed per class (hp_*): chip on blocks, hit_free,
    hit_in_reaction, hit_committed, throw, projectile_hit.
  * projectile : the event coincides with an overlap of an opponent projectile
             and our box (frame t-1 or t, because a projectile is removed when
             it connects), and the opponent's own action is not an attack in
             its visible active window. Own row, split blocked / hit.
  * secondary count: every frame on which an opponent attack reaches its first
             active frame (elapsed == attack.StartUp) while we have control,
             and whether our action there is *_GUARD (not _RECOV). It includes
             attacks that whiff at range, so it is not a block rate.
The visible window for an opponent attack is elapsed in [StartUp + 1,
StartUp + Active + LAST_VISIBLE_EXTRA]. LAST_VISIBLE_EXTRA is 1, measured:
contact_range.c walks a target into range at every start distance and the
latest HP drop it logs is at elapsed == StartUp + Active + 1 on all six normals
(tests pin it against the committed contact_range.json).
elapsed = Motion frameNumber - remaining_frames, read on the logged frame.
engine/tests/contact_range.c pins the convention: on an idle target in range
the HP drop is logged on the frame with elapsed == StartUp + 1, one frame
after the first active frame (elapsed == StartUp).
"""

import argparse
import glob
import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CHARS = ROOT / "third_party/FightingICE7.1/data/characters"
CONTACT_JSON = ROOT / "eval/research/16.0a/contact_range.json"
CONTACT_BIN = ROOT / "engine/build/contact_range"
REPLAY_BIN = ROOT / "engine/build/fice_replay"
GUARDS = ("STAND_GUARD", "CROUCH_GUARD", "AIR_GUARD")
# Hit and knockdown reactions: the actions our fighter is in while it is being
# hit or is down. A hit taken in one of these is a follow-up, not a commitment.
REACTION_ACTIONS = ("STAND_RECOV", "CROUCH_RECOV", "AIR_RECOV", "CHANGE_DOWN", "DOWN",
                    "RISE", "THROW_SUFFER")
LAST_VISIBLE_EXTRA = 1
ATTACK_TYPES = (1, 2, 3)  # high, middle, low; 4 is a throw
SIDES = ("P1", "P2")


class GuardRefused(ValueError):
    pass


def load_motions(chars_dir=CHARS, name="ZEN"):
    """action -> frame count and attack timing, read from Motion.csv by header."""
    path = Path(chars_dir) / name / "Motion.csv"
    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    col = {key: header.index(key) for key in (
        "motionName", "frameNumber", "attack.StartUp", "attack.Active", "attack.AttackType")}
    motions = {}
    for line in lines[1:]:
        if not line.strip():
            continue
        parts = line.split(",")
        motions[parts[col["motionName"]]] = {
            "frames": int(parts[col["frameNumber"]]),
            "start_up": int(parts[col["attack.StartUp"]]),
            "active": int(parts[col["attack.Active"]]),
            "attack_type": int(parts[col["attack.AttackType"]]),
        }
    return motions


def elapsed(fighter, motions):
    motion = motions.get(fighter["action"])
    if motion is None:
        return None
    return motion["frames"] - fighter["remaining_frames"]


def is_attacking_motion(motion):
    return motion is not None and motion["attack_type"] in ATTACK_TYPES and motion["active"] > 0 \
        and motion["start_up"] > 0


def first_active_frame(fighter, motions):
    """True on the logged frame whose elapsed equals attack.StartUp."""
    motion = motions.get(fighter["action"])
    return is_attacking_motion(motion) and elapsed(fighter, motions) == motion["start_up"]


def in_visible_window(fighter, motions):
    """Frames on which an HP drop from this attack can be logged: the frame
    after the first active frame through the last active frame plus one."""
    motion = motions.get(fighter["action"])
    if not is_attacking_motion(motion):
        return False
    at = elapsed(fighter, motions)
    return motion["start_up"] + 1 <= at <= motion["start_up"] + motion["active"] + LAST_VISIBLE_EXTRA


def in_active_window(fighter, motions):
    """First active frame through the last active frame (elapsed in
    [StartUp, StartUp + Active]); the state the step that logs a hit started from."""
    motion = motions.get(fighter["action"])
    if not is_attacking_motion(motion):
        return False
    return motion["start_up"] <= elapsed(fighter, motions) <= motion["start_up"] + motion["active"]


def _logged_control(fighter):
    extra = fighter.get("_extra")
    if isinstance(extra, dict) and isinstance(extra.get("control"), bool):
        return 1 if extra["control"] else 0
    return None


def _control(frame, side, round_index, controls):
    logged = _logged_control(frame[side])
    if logged is not None:
        return logged
    if controls is not None:
        pair = controls.get((round_index, frame["current_frame"]))
        if pair is not None:
            return pair[SIDES.index(side)]
    return None


def _overlap(box, projectile):
    area = projectile.get("hit_area") or {}
    try:
        return (area["left"] < box["right"] and area["right"] > box["left"]
                and area["top"] < box["bottom"] and area["bottom"] > box["top"])
    except KeyError:
        return False


def _projectile_on(opp, me):
    return any(_overlap(me, projectile) for projectile in opp.get("projectiles") or [])


def new_counts():
    return {
        "frames": 0, "guard_frames": 0, "guard_runs": {},
        "blocked": 0, "hit_free": 0, "hit_committed": 0, "hit_unclassified": 0,
        "throws": 0, "projectile_blocked": 0, "projectile_hit": 0,
        "hit_committed_by_action": {}, "blocked_by_attacker": {}, "hit_free_by_attacker": {},
        "hit_committed_by_attacker": {}, "throw_by_attacker": {},
        "hit_in_reaction": 0, "hit_in_reaction_by_action": {}, "hit_in_reaction_by_attacker": {},
        "hp_blocked_chip": 0, "hp_hit_free": 0, "hp_hit_in_reaction": 0, "hp_hit_committed": 0,
        "hp_throw": 0, "hp_projectile_hit": 0, "hp_projectile_blocked": 0,
        "secondary_opportunities": 0, "secondary_guarding": 0, "secondary_by_attacker": {},
        "hp_lost": 0, "events_hp": 0,
    }


def merge(into, other):
    for key, value in other.items():
        if isinstance(value, dict):
            bucket = into.setdefault(key, {})
            for inner, count in value.items():
                bucket[inner] = bucket.get(inner, 0) + count
        else:
            into[key] = into.get(key, 0) + value
    return into


def _bump(counts, key, label, n=1):
    bucket = counts[key]
    bucket[label] = bucket.get(label, 0) + n


def analyse_rounds(rounds, seat, motions, controls=None, control_available=True):
    """Counts for one fighter (seat 0 is P1) over a game's rounds.

    With control_available False, hits are only counted as hit_unclassified
    and the secondary count is left at zero.
    """
    me_side, opp_side = SIDES[seat], SIDES[1 - seat]
    counts = new_counts()
    for round_index, frames in enumerate(rounds):
        run = 0
        for index, frame in enumerate(frames):
            me, opp = frame[me_side], frame[opp_side]
            counts["frames"] += 1
            if me["action"] in GUARDS:
                counts["guard_frames"] += 1
                run += 1
            elif run:
                _bump(counts, "guard_runs", str(run))
                run = 0
            if control_available:
                for side in SIDES:
                    if _control(frame, side, round_index, controls) is None:
                        raise GuardRefused(
                            f"round {round_index} frame {frame['current_frame']} has no logged "
                            f"or replayed control for {side}")
            if control_available and first_active_frame(opp, motions) \
                    and _control(frame, me_side, round_index, controls) == 1:
                counts["secondary_opportunities"] += 1
                _bump(counts, "secondary_by_attacker", opp["action"])
                if me["action"] in GUARDS:
                    counts["secondary_guarding"] += 1
            if index == 0:
                continue
            prev = frames[index - 1]
            pme, popp = prev[me_side], prev[opp_side]
            lost = pme["hp"] - me["hp"]
            if me["action"] == "THROW_SUFFER" and pme["action"] != "THROW_SUFFER":
                counts["throws"] += 1
                attacker = popp["action"] if popp["action"] in ("THROW_A", "THROW_B") else opp["action"]
                _bump(counts, "throw_by_attacker", attacker)
                counts["hp_lost"] += max(lost, 0)
                counts["hp_throw"] += max(lost, 0)
                continue
            if me["action"] == "THROW_SUFFER" and lost > 0:
                counts["hp_lost"] += lost
                counts["hp_throw"] += lost
                continue
            in_recov = me["action"].endswith("GUARD_RECOV")
            block = in_recov and (pme["action"] != me["action"]
                                  or me["remaining_frames"] > pme["remaining_frames"])
            hit = lost > 0 and not in_recov and me["action"] != "THROW_SUFFER"
            if not (block or hit):
                continue
            if lost > 0:
                counts["hp_lost"] += lost
            counts["events_hp"] += 1 if hit else 0
            own_attack = in_visible_window(opp, motions) or in_active_window(popp, motions)
            projectile = (not own_attack) and (_projectile_on(opp, me) or _projectile_on(popp, pme))
            if projectile:
                counts["projectile_blocked" if block else "projectile_hit"] += 1
                counts["hp_projectile_blocked" if block else "hp_projectile_hit"] += max(lost, 0)
                continue
            # The attack that connected was processed on the step before this
            # logged frame, so prefer the opponent's motion on frame t-1 when it
            # was attacking; the opponent may already be in recovery on frame t.
            attacker = popp["action"] if is_attacking_motion(motions.get(popp["action"])) \
                else opp["action"]
            if block:
                counts["blocked"] += 1
                counts["hp_blocked_chip"] += max(lost, 0)
                _bump(counts, "blocked_by_attacker", attacker)
                continue
            if not control_available:
                counts["hit_unclassified"] += 1
                continue
            had = _control(prev, me_side, round_index, controls)
            if had == 1:
                counts["hit_free"] += 1
                counts["hp_hit_free"] += lost
                _bump(counts, "hit_free_by_attacker", attacker)
            elif pme["action"] in REACTION_ACTIONS:
                counts["hit_in_reaction"] += 1
                counts["hp_hit_in_reaction"] += lost
                _bump(counts, "hit_in_reaction_by_attacker", attacker)
                _bump(counts, "hit_in_reaction_by_action", pme["action"])
            else:
                counts["hit_committed"] += 1
                counts["hp_hit_committed"] += lost
                _bump(counts, "hit_committed_by_attacker", attacker)
                _bump(counts, "hit_committed_by_action", pme["action"])
        if run:
            _bump(counts, "guard_runs", str(run))
    return counts


def derive(counts, control_available=True):
    """Rates from summed counts."""
    def ratio(num, den):
        return None if not den else num / den
    primary = counts["blocked"] + counts["hit_free"]
    hits = counts["hit_free"] + counts["hit_in_reaction"] + counts["hit_committed"]
    out = {
        "control": "available" if control_available else "unavailable",
        "frames": counts["frames"],
        "guard_frame_share": ratio(counts["guard_frames"], counts["frames"]),
        "blocked": counts["blocked"],
        "block_rate": ratio(counts["blocked"], primary) if control_available else None,
        "hit_free": counts["hit_free"] if control_available else None,
        "hit_committed": counts["hit_committed"] if control_available else None,
        "hit_in_reaction": counts["hit_in_reaction"] if control_available else None,
        "hit_committed_share": ratio(counts["hit_committed"], hits) if control_available else None,
        "hit_in_reaction_share": ratio(counts["hit_in_reaction"], hits) if control_available else None,
        "hp": {key[3:]: counts[key] for key in (
            "hp_blocked_chip", "hp_hit_free", "hp_hit_in_reaction", "hp_hit_committed",
            "hp_throw", "hp_projectile_hit", "hp_projectile_blocked")},
        "hit_committed_by_action": counts["hit_committed_by_action"],
        "hit_committed_by_attacker": counts["hit_committed_by_attacker"],
        "hit_in_reaction_by_action": counts["hit_in_reaction_by_action"],
        "hit_in_reaction_by_attacker": counts["hit_in_reaction_by_attacker"],
        "hit_free_by_attacker": counts["hit_free_by_attacker"],
        "blocked_by_attacker": counts["blocked_by_attacker"],
        "hit_unclassified": counts["hit_unclassified"],
        "throws": counts["throws"],
        "projectile_blocked": counts["projectile_blocked"],
        "projectile_hit": counts["projectile_hit"],
        "secondary_opportunities": counts["secondary_opportunities"] if control_available else None,
        "secondary_guarding": counts["secondary_guarding"] if control_available else None,
        "secondary_guard_share": (ratio(counts["secondary_guarding"], counts["secondary_opportunities"])
                                  if control_available else None),
        "guard_runs": counts["guard_runs"],
    }
    return out


# -- loading -----------------------------------------------------------------

def _all_logged(rounds):
    return all(_logged_control(frame[side]) is not None
               for frames in rounds for frame in frames for side in SIDES)


FINGERPRINT_FIELDS = ("hp", "x", "y", "state_id", "action_id", "remaining_frames")


def first_difference(logged_rounds, replayed_rounds):
    """The first logged-vs-replayed mismatch: round, frame, side, field, both values.

    Uses the same fields as position_archive.fingerprint, in its order.
    """
    # Fields first, over the frames both logs have, so a length difference
    # does not hide an earlier physics difference.
    for round_index, (left, right) in enumerate(zip(logged_rounds, replayed_rounds)):
        for a, b in zip(left, right):
            for side in SIDES:
                for field in FINGERPRINT_FIELDS:
                    if a[side][field] != b[side][field]:
                        return {"round": round_index, "frame": a["current_frame"], "side": side,
                                "field": field, "logged": a[side][field], "replayed": b[side][field]}
        if len(left) != len(right):
            return {"round": round_index, "field": "frame_count",
                    "logged": len(left), "replayed": len(right)}
    if len(logged_rounds) != len(replayed_rounds):
        return {"field": "round_count", "logged": len(logged_rounds), "replayed": len(replayed_rounds)}
    return {"field": "none"}


def confirm_rounds(log, chars=CHARS, replay_bin=REPLAY_BIN, characters=None):
    """(rounds, kind, detail). kind is 'logged', 'replayed' or 'unavailable'.

    A log whose frames all carry `_extra.control` is used as is. Otherwise it
    is replayed through fice_replay; only an exact replay supplies control.
    """
    rounds = log["rounds"]
    if _all_logged(rounds):
        return rounds, "logged", ""
    from tools.position_archive import replay_log
    names = log.get("character_names") or {}
    c1 = (characters or [names.get("P1", "ZEN"), names.get("P2", "ZEN")])[0]
    c2 = (characters or [names.get("P1", "ZEN"), names.get("P2", "ZEN")])[1]
    with tempfile.TemporaryDirectory() as tmp:
        budget = max(len(frames) for frames in rounds)  # rounds that end on a KO are shorter
        result = replay_log(replay_bin, chars, log, c1, c2, len(rounds), budget, Path(tmp))
    exact, detail = result[0], result[1]
    replayed = result[2] if len(result) > 2 else None
    if exact and replayed is not None:
        return replayed["rounds"], "replayed", ""
    if replayed is not None:
        return rounds, "unavailable", first_difference(rounds, replayed["rounds"])
    return rounds, "unavailable", {"field": "replay_failed", "message": str(detail)}


def analyse_log(log, seat, motions, chars=CHARS, replay_bin=REPLAY_BIN, characters=None):
    rounds, kind, detail = confirm_rounds(log, chars, replay_bin, characters)
    available = kind != "unavailable"
    counts = analyse_rounds(rounds, seat, motions, control_available=available)
    return counts, kind, detail


def load_json_auto(path):
    import gzip
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


# -- Appendix B replay summary ------------------------------------------------

def summarise_replays(pattern, seat=0, confirm=True, limit=None, chars=CHARS):
    """Guard runs by length, blocked hits and frames, by opponent.

    Reproduces RECOMMENDATIONS.md Appendix B and adds the confirmation counts
    for input kind (c). Opponent is the third filename component, as there.
    """
    motions = load_motions(chars)
    files = sorted(glob.glob(pattern))
    if limit:
        files = files[:limit]
    total = new_counts()
    by_opponent = {}
    kinds = Counter()
    refused = []
    for path in files:
        log = load_json_auto(path)
        opponent = os.path.basename(path).split("_")[2]
        if confirm:
            counts, kind, detail = analyse_log(log, seat, motions, chars)
        else:
            counts = analyse_rounds(log["rounds"], seat, motions, control_available=False)
            kind, detail = "unavailable", "not confirmed"
        kinds[kind] += 1
        if kind == "unavailable" and confirm:
            refused.append({"file": os.path.basename(path), "first_difference": detail})
        merge(total, counts)
        merge(by_opponent.setdefault(opponent, new_counts()), counts)
    return {
        "files": len(files), "seat": seat, "confirmed": dict(kinds), "unconfirmed": refused,
        "total": derive(total, control_available=kinds.get("unavailable", 0) == 0),
        "by_opponent": {name: derive(c, control_available=kinds.get("unavailable", 0) == 0)
                        for name, c in sorted(by_opponent.items())},
    }


def input_kinds(patterns, chars=CHARS):
    """Which logs fice_replay confirms, per input kind. `patterns` maps a kind
    label to a glob. Counts only; a log that does not replay is listed."""
    report = {}
    for label, pattern in patterns.items():
        kinds = Counter()
        failed = []
        for path in sorted(glob.glob(pattern, recursive=True)):
            log = load_json_auto(path)
            _rounds, kind, detail = confirm_rounds(log, chars)
            kinds[kind] += 1
            if kind == "unavailable":
                failed.append({"file": path, "first_difference": detail})
        report[label] = {"glob": pattern, "files": sum(kinds.values()), "confirmed": dict(kinds),
                         "unconfirmed": failed}
    return report


# -- contact range ------------------------------------------------------------

def measure_contact(chars=CHARS, binary=CONTACT_BIN):
    if not Path(binary).is_file():
        raise GuardRefused(f"{binary} is missing; run make -C engine build/contact_range")
    result = subprocess.run([str(binary), "--check", str(chars)], capture_output=True, text=True,
                            check=False)
    if result.returncode != 0:
        raise GuardRefused(f"contact_range failed: {result.stderr.strip()}")
    return json.loads(result.stdout)


def load_contact(path=CONTACT_JSON):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("task") != "16.0a":
        raise GuardRefused(f"{path} is not a 16.0a contact table")
    return data


# -- --score: old and new definitions side by side ---------------------------

def score_capture(root, chars=CHARS):
    """Per (source, stratum, seat) old and new slow-commitment and guard.

    `root` is a 14.1-style capture directory with sealed games. Old:
    research14_probe.behaviour_report with poke 350 and the decision-snapshot
    guard. New: the same slow-commitment count with poke_contact, and the
    per-frame guard detector of this module. Control comes from fice_replay,
    through research14_probe._load_confirmed.
    """
    from tools.position_archive import matchup_tables
    from tools.research14_probe import ProbeRefused, _load_confirmed, behaviour_report
    root = Path(root)
    cells = sorted(p for p in root.iterdir() if p.is_dir() and (p / "captures").is_dir())
    if not cells:
        raise GuardRefused(f"{root} has no sealed cells")
    contact = load_contact()
    motions = load_motions(chars)
    left, right, poke = matchup_tables(chars, "ZEN", "ZEN")
    tables = (left, right)
    jump_in = max(left["jump_in"], right["jump_in"])
    groups = {}
    for cell in cells:
        try:
            loaded = _load_confirmed(cell)
        except ProbeRefused as exc:
            raise GuardRefused(str(exc)) from exc
        for manifest, folder, decisions in loaded:
            source = manifest.get("source") or cell.name
            stratum = manifest.get("stratum", "")
            seat = int(manifest.get("seat", 0))
            from tools.position_archive import load_json_auto as load_log
            log = load_log(folder / manifest["files"]["java_log"])
            counts, kind, detail = analyse_log(log, seat, motions, chars)
            if kind == "unavailable":
                raise GuardRefused(f"{manifest['game_id']} did not replay: {json.dumps(detail)}")
            bucket = groups.setdefault((source, stratum, seat), {"games": [], "counts": new_counts()})
            bucket["games"].append((manifest["game_id"], decisions))
            merge(bucket["counts"], counts)
    rows = []
    for (source, stratum, seat), bucket in sorted(groups.items()):
        old = behaviour_report(bucket["games"], seat, poke, jump_in, tables)
        new = behaviour_report(bucket["games"], seat, contact["poke_contact"], jump_in, tables)
        rows.append({
            "source": source, "stratum": stratum, "seat": seat, "games": len(bucket["games"]),
            "slow_commitment": {
                "old_poke": poke, "old": old["slow_commitment"]["mean"],
                "new_poke_contact": contact["poke_contact"], "new": new["slow_commitment"]["mean"],
            },
            "guard": {
                "guard_at_next_decision": old["guard"]["mean"],
                "per_frame": derive(bucket["counts"]),
            },
        })
    return {"task": "16.0a", "capture": str(root), "poke_contact": contact["poke_contact"],
            "poke_old": poke, "rows": rows}


def main(argv=None):
    parser = argparse.ArgumentParser(description="16.0a guard and range metrics.")
    sub = parser.add_subparsers(dest="cmd", required=True)
    meas = sub.add_parser("measure", help="run engine/build/contact_range and write contact_range.json")
    meas.add_argument("--out", default=str(CONTACT_JSON))
    rep = sub.add_parser("replays", help="Appendix B summary of Java HPMode replays")
    rep.add_argument("pattern")
    rep.add_argument("--seat", type=int, default=0)
    rep.add_argument("--no-confirm", action="store_true")
    rep.add_argument("--limit", type=int)
    ana = sub.add_parser("analyse", help="per-file counts for fice_log / bridge logs")
    ana.add_argument("files", nargs="+")
    ana.add_argument("--seat", type=int, required=True)
    kin = sub.add_parser("kinds", help="which input kinds fice_replay confirms, with counts")
    kin.add_argument("--glob", action="append", required=True, metavar="LABEL=PATTERN")
    sco = sub.add_parser("score", help="old and new definitions side by side on a 14.1 capture")
    sco.add_argument("capture")
    args = parser.parse_args(argv)
    try:
        if args.cmd == "measure":
            data = measure_contact()
            out = Path(args.out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
            print(out)
        elif args.cmd == "replays":
            print(json.dumps(summarise_replays(
                args.pattern, args.seat, not args.no_confirm, args.limit), indent=2))
        elif args.cmd == "analyse":
            motions = load_motions()
            result = {}
            for path in args.files:
                counts, kind, detail = analyse_log(load_json_auto(path), args.seat, motions)
                result[path] = {"input": kind, "detail": detail,
                                "metrics": derive(counts, kind != "unavailable"), "counts": counts}
            print(json.dumps(result, indent=2))
        elif args.cmd == "kinds":
            patterns = dict(item.split("=", 1) for item in args.glob)
            print(json.dumps(input_kinds(patterns), indent=2))
        elif args.cmd == "score":
            print(json.dumps(score_capture(args.capture), indent=2))
    except GuardRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
