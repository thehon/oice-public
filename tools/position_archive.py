"""Task 12.6a. Position archive from learned-policy games that replay in this env.

An entry is one decision. t is the true state before that decision is
applied. The action prefix is every earlier decision in the round; the
training env holds each one for action_repeat frames. Tags are a pure
function of that state and are not actor inputs. Both seats are learned
policies, except that pool bot 8 or 9 may be one side. Sampling is the
sidecar's, and the net steps on every frame.

Distance is the absolute difference of the integer hitbox centres
(left + right) / 2. The stage centre is STAGE_WIDTH / 2. A fighter's
edge distance is the smaller of its centre and STAGE_WIDTH minus that
centre. The poke range is the larger attack.hitAreaRight among the
standing normals, read from each character's Motion.csv. Jump-in range
is the same measure on the air normals of the airborne fighter.
Recovery and wake-up time left are the motion's remaining frames plus
the measured lengths of the motions that still follow in that chain.
"""

import gzip
import hashlib
import json
import shutil
import subprocess
import zlib
from pathlib import Path

TAGS = ("neutral_close", "approach", "anti_air", "pre_punish", "wakeup")
APPROACH_SCALE = 1.5
RECOVERY_WINDOW = 12
WAKEUP_WINDOW = 20
STAGE_WIDTH = 960
PER_GAME_CAP = 4
MIN_SPACING = 48
TAG_TARGET = 5000
SELECTION_SEED = 12601
STANDING_NORMALS = ("STAND_A", "STAND_B", "STAND_FA", "STAND_FB")
AIR_NORMALS = ("AIR_A", "AIR_B", "AIR_DA", "AIR_DB")
DOWN_CHAIN = ("CHANGE_DOWN", "DOWN", "RISE")
POOL_BOTS = (8, 9)
LEARNED_SHARE = 0.75
BOT_SHARE = 0.25
# The ship, s32, and the s30c frozen pool's learned members. Held-out
# runs (s6-exp-s75-s93, s7-league-d8-s78, s8-mix50-d8-s77) are not here.
LEARNED = (
    ("s23-gen2-d8-s77", "0000000299892736.bin"),
    ("s32-exp-ship-s94", "0000000099614720.bin"),
    ("s3-obsv3-d8-s75", "0000000099614720.bin"),
    ("s3-obsv3-d8-s76", "0000000099614720.bin"),
    ("s6-exp-s75-s91", "0000000099614720.bin"),
    ("s6-exp-s75-s92", "0000000099614720.bin"),
    ("s7-league-d8-s73", "0000000099614720.bin"),
    ("s7-league-d8-s75", "0000000099614720.bin"),
)
POOL = Path("eval/bridge_checkpoints")
CHARS = Path("third_party/FightingICE7.1/data/characters")
PANEL = Path("eval/panel/v4.json")
PROVENANCE = (
    "java_round_start", "mirror_spawn", "policy_cadence", "engine_sha256",
    "policy_sha256", "opponent_sha256", "policy_sampling", "opponent_sampling",
    "pairing", "seat0", "seat1",
)
KEY_BITS = (
    ("key_a", 1), ("key_b", 2), ("key_c", 4), ("key_up", 8),
    ("key_down", 16), ("key_left", 32), ("key_right", 64),
)


class ArchiveRefused(ValueError):
    pass


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_held_out(panel_path=PANEL):
    """Panel ids plus the run id of each held-out member."""
    panel = json.loads(Path(panel_path).read_text(encoding="utf-8"))
    ids = set(panel["sets"]["held_out"])
    for member in panel["members"]:
        if member.get("id") in ids and member.get("run"):
            ids.add(member["run"])
    return tuple(sorted(ids))


def bot_level(name):
    text = str(name)
    if len(text) > 3 and text.startswith("bot") and text[3:].isdigit():
        return int(text[3:])
    return None


def refuse_player(name, held_out):
    """BlackMamba by name, held-out members by id or run, and bots below 8."""
    if "blackmamba" in str(name).lower():
        raise ArchiveRefused(f"BlackMamba source refused: {name}")
    if name in held_out:
        raise ArchiveRefused(f"held-out opponent refused: {name}")
    level = bot_level(name)
    if level is not None and level not in POOL_BOTS:
        raise ArchiveRefused(f"bot {level} is below 8")


def refuse_source(source_id, opponent, held_out):
    """BlackMamba is refused by name. Held-out panel members are refused by id."""
    blob = f"{source_id} {opponent}".lower()
    if "blackmamba" in blob:
        raise ArchiveRefused(f"BlackMamba source refused: {source_id}")
    refuse_player(opponent, held_out)


def load_character(chars_dir, name):
    path = Path(chars_dir) / name / "Motion.csv"
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        parts = line.split(",")
        rows[parts[0]] = {
            "frames": int(parts[1]),
            "attack_right": int(parts[10]),
        }
    standing = [rows[name]["attack_right"] for name in STANDING_NORMALS if name in rows]
    air = [rows[name]["attack_right"] for name in AIR_NORMALS if name in rows]
    if not standing or not air:
        raise ArchiveRefused(f"{name} is missing a standing or air normal")
    recovery = {motion: spec["frames"] for motion, spec in rows.items() if motion.endswith("RECOV")}
    down = {motion: rows[motion]["frames"] for motion in DOWN_CHAIN}
    return {
        "name": name,
        "poke": max(standing),
        "jump_in": max(air),
        "standing": {motion: rows[motion]["attack_right"] for motion in STANDING_NORMALS},
        "air": {motion: rows[motion]["attack_right"] for motion in AIR_NORMALS},
        "recovery_frames": recovery,
        "down_frames": down,
        "motion_sha256": sha256_file(path),
    }


def matchup_tables(chars_dir, c1, c2):
    left = load_character(chars_dir, c1)
    right = load_character(chars_dir, c2)
    poke = max(left["poke"], right["poke"])
    return left, right, poke


def _free(fighter):
    return fighter["control"] == 1 and fighter["state"] != "DOWN"


def _closing(p):
    dx = p[1]["cx"] - p[0]["cx"]
    dv = p[1]["sx"] - p[0]["sx"]
    return dx * dv < 0


def _down_left(fighter, table):
    action = fighter["action"]
    if action not in DOWN_CHAIN:
        return None
    total = fighter["rem"]
    index = DOWN_CHAIN.index(action)
    for name in DOWN_CHAIN[index + 1:]:
        total += table["down_frames"][name]
    return total


def tags_for_seat(p, seat, tables, poke):
    """Tags that apply to one seat at this true state. Empty when none do."""
    me = p[seat]
    opp = p[1 - seat]
    mine = tables[seat]
    theirs = tables[1 - seat]
    distance = abs(p[1]["cx"] - p[0]["cx"])
    found = []
    if _free(me) and _free(opp) and distance < poke:
        found.append("neutral_close")
    if distance <= APPROACH_SCALE * poke and _closing(p):
        found.append("approach")
    if opp["state"] == "AIR" and opp["sy"] > 0 and distance <= theirs["jump_in"]:
        found.append("anti_air")
    if (me["action"] in mine["recovery_frames"] and 0 < me["rem"] <= RECOVERY_WINDOW
            and _free(opp)):
        found.append("pre_punish")
    left = _down_left(me, mine) if me["state"] == "DOWN" else None
    if left is not None and 0 < left <= WAKEUP_WINDOW:
        found.append("wakeup")
    return found


CONTACT_JSON = Path("eval/research/16.0a/contact_range.json")


def load_contact(path=CONTACT_JSON):
    """Task 16.0a. Contact range measured on the engine (engine/tests/contact_range.c).

    `poke_contact` is the largest centre distance at which any of STAND_A,
    STAND_B, CROUCH_A or CROUCH_B hits an idle ZEN, and `moves[name]["contact"]`
    is the per-move value. It sits beside `poke`, which stays the Motion.csv
    hit-area reach: `load_character`, `tags_for_seat` and every existing tag are
    unchanged, so the frozen 14.3a archives and the 14.3b/c resets re-derive
    byte for byte.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("task") != "16.0a" or "poke_contact" not in data:
        raise ArchiveRefused(f"{path} is not a 16.0a contact table")
    return {"poke_contact": data["poke_contact"],
            "contact": {name: row["contact"] for name, row in data["moves"].items()}}


def contact_tags(p, seat, poke_contact):
    """New-name tags that use contact range. They never replace the old ones.

    neutral_contact: both fighters free and inside contact range.
    slow_commitment_contact: the opportunity in which a slow opener would be a
    commitment, both free and at most contact range apart (the old
    `_actionable` test with poke_contact).
    """
    distance = abs(p[1]["cx"] - p[0]["cx"])
    both_free = _free(p[seat]) and _free(p[1 - seat])
    found = []
    if both_free and distance < poke_contact:
        found.append("neutral_contact")
    if both_free and distance <= poke_contact:
        found.append("slow_commitment_contact")
    return found


def geometry(p, seat):
    centre = p[seat]["cx"]
    return {
        "distance_x": abs(p[1]["cx"] - p[0]["cx"]),
        "centre_x": abs(centre - STAGE_WIDTH // 2),
        "edge_x": min(centre, STAGE_WIDTH - centre),
    }


def _mix(seed, *parts):
    text = ":".join(str(part) for part in (seed, *parts))
    return zlib.crc32(text.encode("utf-8"))


def reserved_config(opponents, seed):
    """One opponent/seat pair is validation-only, chosen before any entry."""
    ordered = sorted(opponents)
    if not ordered:
        return None
    return ordered[seed % len(ordered)], seed % 2


def game_split(source_id, opponent, seat, reserved, seed):
    if reserved is not None and (opponent, seat) == reserved:
        return "validation"
    if _mix(seed, source_id) % 5 == 0:
        return "validation"
    return "train"


def select_game(candidates, seed, source_id, tag):
    """Earliest spaced frames, after a seeded offset, up to the per-game cap."""
    if not candidates:
        return []
    start = _mix(seed, source_id, tag) % MIN_SPACING
    by_frame = {}
    for item in candidates:
        by_frame.setdefault(item["frame"], []).append(item)
    taken = []
    last = None
    seat_n = [0, 0]
    for frame in sorted(by_frame):
        if frame < start:
            continue
        if last is not None and frame - last < MIN_SPACING:
            continue
        options = sorted(by_frame[frame], key=lambda item: (seat_n[item["seat"]], item["seat"]))
        chosen = options[0]
        taken.append(chosen)
        seat_n[chosen["seat"]] += 1
        last = frame
        if len(taken) >= PER_GAME_CAP:
            break
    return taken


def cap_global(entries, target, seed):
    """Round-robin across opponents, then games, until the tag cap."""
    if len(entries) <= target:
        return list(entries)
    buckets = {}
    for entry in entries:
        buckets.setdefault(entry["opponent"], {}).setdefault(entry["source_id"], []).append(entry)
    for games in buckets.values():
        for rows in games.values():
            rows.sort(key=lambda item: (item["frame"], item["seat"]))
    opponents = sorted(buckets)
    cursors = {opponent: 0 for opponent in opponents}
    taken = []
    while len(taken) < target and opponents:
        progressed = False
        order = opponents[seed % len(opponents):] + opponents[:seed % len(opponents)]
        for opponent in order:
            games = buckets[opponent]
            ids = sorted(games)
            if not ids:
                continue
            cursor = cursors[opponent] % len(ids)
            source_id = ids[cursor]
            if games[source_id]:
                taken.append(games[source_id].pop(0))
                progressed = True
                cursors[opponent] = cursor + 1
                if len(taken) >= target:
                    break
            if not games[source_id]:
                del games[source_id]
        if not progressed:
            break
    return taken


def cap_tag(entries, target, seed):
    """Learned-vs-learned stays at least 75%. Bots 8 and 9 stay at most 25%."""
    learned = [entry for entry in entries if entry.get("pairing") != "bot"]
    bot = [entry for entry in entries if entry.get("pairing") == "bot"]
    if target <= 0 or not learned:
        return []
    quarter = target // 4
    take_bot = min(len(bot), quarter)
    take_learned = min(len(learned), target - take_bot)
    if take_bot > take_learned // 3:
        take_bot = take_learned // 3
    room = target - take_learned - take_bot
    if room > 0:
        take_learned += min(room, len(learned) - take_learned)
    kept = []
    if take_learned:
        kept.extend(cap_global(learned, take_learned, seed))
    if take_bot:
        kept.extend(cap_global(bot, take_bot, seed))
    return kept


def candidates_from_decisions(header, decisions, tables, poke, held_out):
    refuse_source(header["source_id"], header["opponent"], held_out)
    refuse_player(header.get("policy", ""), held_out)
    found = {tag: [] for tag in TAGS}
    actions = []
    keys = []
    for decision in decisions:
        per_seat = [tags_for_seat(decision["p"], seat, tables, poke) for seat in (0, 1)]
        for seat in (0, 1):
            where = geometry(decision["p"], seat)
            for tag in per_seat[seat]:
                found[tag].append({
                    "source_id": header["source_id"],
                    "producer": header["producer"],
                    "opponent": header["opponent"],
                    "policy": header.get("policy", ""),
                    "seat": seat,
                    "round": decision["round"],
                    "frame": decision["frame"],
                    "tag": tag,
                    "seed": header["seed"],
                    "delay": header["delay"],
                    "action_repeat": header["action_repeat"],
                    "rounds": header["rounds"],
                    "round_frames": header["round_frames"],
                    "c1": header["c1"],
                    "c2": header["c2"],
                    "actions": [pair[:] for pair in actions],
                    "keys": [pair[:] for pair in keys],
                    "state_hash": decision["hash"],
                    "rng": list(decision.get("rng") or []),
                    "p": decision["p"],
                    **{key: header[key] for key in PROVENANCE},
                    **where,
                })
        actions.append(list(decision["actions"]))
        keys.extend(decision.get("keys") or [])
    return found


def choose_reserved_families(family_ids, seed, count=1):
    """Fix reserved opponent families before any entry is selected."""
    ordered = sorted({family for family in family_ids if family})
    if not ordered or count <= 0:
        return []
    start = seed % len(ordered)
    width = min(count, len(ordered))
    return [ordered[(start + index) % len(ordered)] for index in range(width)]


def select_sources(games, tables, poke, held_out, opponents, seed=SELECTION_SEED,
                   reserved_families=None):
    """games is an iterable of (header, decisions). Reserved families are already fixed."""
    pending = {tag: [] for tag in TAGS}
    sources = []
    reserved = reserved_config(sorted(set(opponents)), seed)
    held_families = set(reserved_families or [])
    for header, decisions in games:
        refuse_source(header["source_id"], header["opponent"], held_out)
        refuse_player(header.get("policy", ""), held_out)
        if header["opponent"] in held_families or header.get("policy", "") in held_families:
            split = "validation"
        else:
            split = game_split(header["source_id"], header["opponent"], header["seat"], reserved, seed)
        found = candidates_from_decisions(header, decisions, tables, poke, held_out)
        counts = {}
        for tag in TAGS:
            chosen = select_game(found[tag], seed, header["source_id"], tag)
            for entry in chosen:
                entry["split"] = split
            pending[tag].extend(chosen)
            counts[tag] = len(chosen)
        sources.append({
            "source_id": header["source_id"],
            "producer": header["producer"],
            "opponent": header["opponent"],
            "policy": header.get("policy", ""),
            "pairing": header.get("pairing", ""),
            "seat0": header.get("seat0", ""),
            "seat1": header.get("seat1", ""),
            "seat": header["seat"],
            "seed": header["seed"],
            "split": split,
            "decisions": len(decisions),
            "kept": counts,
        })
    entries = []
    coverage = {}
    for tag in TAGS:
        kept = cap_tag(pending[tag], TAG_TARGET, seed)
        entries.extend(kept)
        coverage[tag] = len(kept)
    return {
        "reserved": None if reserved is None else {"opponent": reserved[0], "seat": reserved[1]},
        "reserved_families": sorted(held_families),
        "sources": sources,
        "entries": entries,
        "coverage": coverage,
    }


def archive_binary():
    return Path("engine/build/fice_archive")


def learned_player(name, blob):
    path = POOL / name / blob
    if not path.is_file():
        raise ArchiveRefused(f"missing weights {path}")
    return {"id": name, "weights": str(path), "bot": -1}


def learned_roster():
    return [learned_player(name, blob) for name, blob in LEARNED]


def bot_player(level):
    if level not in POOL_BOTS:
        raise ArchiveRefused(f"bot {level} is below 8")
    return {"id": f"bot{level}", "weights": "", "bot": level}


def play_game(binary, chars, source_id, seed, policy, opponent, policy_seat, out_path,
              engine_sha, round_frames=3600, rounds=1, delay=14, action_repeat=4,
              c1="ZEN", c2="ZEN", java_round_start=1, mirror_spawn=0, policy_cadence="frame",
              branch_at=None, rollout_seed=None, repeat_seed=None):
    cmd = [
        str(binary), "play",
        "--chars", str(chars), "--c1", c1, "--c2", c2,
        "--source", source_id, "--seed", str(seed), "--seat", str(policy_seat),
        "--java-round-start", str(java_round_start), "--mirror-spawn", str(mirror_spawn),
        "--policy-cadence", policy_cadence, "--engine-sha", engine_sha,
        "--rounds", str(rounds), "--round-frames", str(round_frames),
        "--delay", str(delay), "--action-repeat", str(action_repeat),
        "--out", str(out_path),
    ]
    if branch_at is not None:
        cmd.extend([
            "--branch-at", str(branch_at),
            "--rollout-seed", str(rollout_seed),
            "--repeat-seed", str(repeat_seed),
        ])

    def add(role, player):
        if player["bot"] >= 0:
            cmd.extend([f"--{role}-bot", str(player["bot"])])
        else:
            cmd.extend([f"--{role}-weights", player["weights"], f"--{role}-id", player["id"]])

    add("policy", policy)
    add("opponent", opponent)
    subprocess.run(cmd, check=True)


def _sidecar_sampling(weights):
    path = Path(weights).with_suffix(".json")
    sampling = json.loads(path.read_text(encoding="utf-8"))["sampling"]
    if sampling not in ("sample", "argmax"):
        raise ArchiveRefused(f"sampling {sampling} is not sample or argmax")
    return sampling


def annotate_header(header):
    """Weight hashes and sampling come from the files the game named."""
    def one(weights, bot):
        bot = int(bot)
        if bot >= 0:
            if bot not in POOL_BOTS:
                raise ArchiveRefused(f"bot {bot} is below 8")
            return "", "bot"
        if not weights:
            raise ArchiveRefused("a seat has neither weights nor a pool bot")
        return sha256_file(weights), _sidecar_sampling(weights)

    if int(header["policy_bot"]) >= 0 and int(header["opponent_bot"]) >= 0:
        raise ArchiveRefused("both seats are bots")
    header["policy_sha256"], header["policy_sampling"] = one(
        header.get("policy_weights", ""), header["policy_bot"])
    header["opponent_sha256"], header["opponent_sampling"] = one(
        header.get("opponent_weights", ""), header["opponent_bot"])
    header["policy"] = header["policy_id"]
    header["opponent"] = header["opponent_id"]
    header["pairing"] = "bot" if int(header["policy_bot"]) >= 0 or int(header["opponent_bot"]) >= 0 else "learned"
    if int(header["seat"]) == 0:
        header["seat0"], header["seat1"] = header["policy"], header["opponent"]
    else:
        header["seat0"], header["seat1"] = header["opponent"], header["policy"]
    return header


def load_game(path):
    header = None
    decisions = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            if row["type"] == "header":
                header = row
            else:
                decisions.append(row)
    if header is None:
        raise ArchiveRefused(f"{path} has no header")
    return annotate_header(header), decisions


def config_block(entry):
    fields = (
        "java_round_start", "mirror_spawn", "policy_cadence", "delay", "action_repeat",
        "rounds", "round_frames", "c1", "c2", "seed", "engine_sha256",
    )
    lines = ["config"]
    lines.extend(f"{key} {entry[key]}" for key in fields)
    lines.append("end")
    return "\n".join(lines) + "\n"


def restore_state(binary, entry, chars, config=None):
    """Replay the action prefix. `config` is the entry; the CLI is the env."""
    claimed = entry if config is None else config
    prefix = config_block(claimed)
    prefix += "".join(f"{pair[0]} {pair[1]}\n" for pair in entry["actions"])
    cmd = [
        str(binary), "show",
        "--chars", str(chars), "--c1", entry["c1"], "--c2", entry["c2"],
        "--seed", str(entry["seed"]), "--seat", "0",
        "--rounds", str(entry["rounds"]), "--round-frames", str(entry["round_frames"]),
        "--delay", str(entry["delay"]), "--action-repeat", str(entry["action_repeat"]),
        "--java-round-start", str(entry["java_round_start"]),
        "--mirror-spawn", str(entry["mirror_spawn"]),
        "--policy-cadence", str(entry["policy_cadence"]),
        "--engine-sha", str(entry["engine_sha256"]),
    ]
    if entry.get("state_hash"):
        cmd.extend(["--hash", entry["state_hash"]])
    result = subprocess.run(cmd, input=prefix, text=True, capture_output=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "restore failed")
    return json.loads(result.stdout)


def fingerprint(frame):
    out = []
    for name in ("P1", "P2"):
        fighter = frame[name]
        out.append((
            frame["current_frame"], name, fighter["hp"], fighter["x"], fighter["y"],
            fighter["state_id"], fighter["action_id"], fighter["remaining_frames"],
        ))
    return tuple(out)


def frames_exact(left, right):
    if len(left) != len(right):
        return False
    return all(fingerprint(a) == fingerprint(b) for a, b in zip(left, right))


def key_bits(fighter):
    value = 0
    for name, bit in KEY_BITS:
        if fighter.get(name):
            value |= bit
    return value


def _control_bit(value):
    if value is True or value == 1:
        return 1
    if value is False or value == 0:
        return 0
    raise ArchiveRefused(f"control {value!r} is not a bit")


def _logged_control(fighter):
    extra = fighter.get("_extra")
    if not isinstance(extra, dict) or "control" not in extra:
        return None
    return _control_bit(extra["control"])


def snap_from_log(fighter, control=None):
    """True control. A missing `_extra.control` is a refusal, not a zero.

    `control` is the bit from the replayed engine state. When the log also
    records `_extra.control`, the two must agree.
    """
    logged = _logged_control(fighter)
    replayed = None if control is None else _control_bit(control)
    if logged is None and replayed is None:
        raise ArchiveRefused("fighter has no _extra.control and no replayed control")
    if logged is not None and replayed is not None and logged != replayed:
        raise ArchiveRefused("replayed control differs from _extra.control")
    bit = replayed if replayed is not None else logged
    return {
        "state": fighter["state"],
        "action": fighter["action"],
        "control": bit,
        "front": 1 if fighter.get("front") else 0,
        "x": fighter["x"],
        "y": fighter["y"],
        "sx": fighter["speed_x"],
        "sy": fighter["speed_y"],
        "rem": fighter["remaining_frames"],
        "cx": (fighter["left"] + fighter["right"]) // 2,
        "hp": fighter["hp"],
    }


def controls_from_rounds(rounds):
    """Per-frame control from a log that recorded `_extra.control`.

    fice_replay writes that field through fice_log_frame. The bridge capture
    does not, so its decisions take these bits instead.
    """
    found = {}
    for round_index, frames in enumerate(rounds):
        for frame in frames:
            found[(round_index, frame["current_frame"])] = (
                _logged_control(frame["P1"]),
                _logged_control(frame["P2"]),
            )
            if None in found[(round_index, frame["current_frame"])]:
                raise ArchiveRefused(
                    f"round {round_index} frame {frame['current_frame']} has no _extra.control")
    return found


def decisions_from_rounds(rounds, controls=None):
    """Round-local decisions. Keys on a decision frame belong to the previous one.

    `controls` maps (round, frame) to (P1, P2) bits from the replay. A frame
    with no logged control and no replayed bit is refused.
    """
    extracted = []
    for round_index, frames in enumerate(rounds):
        pending = None
        for frame in frames:
            decision = frame.get("_decision") or {}
            left, right = decision.get("P1"), decision.get("P2")
            is_decision = isinstance(left, int) and not isinstance(left, bool) \
                and isinstance(right, int) and not isinstance(right, bool)
            bits = [key_bits(frame["P1"]), key_bits(frame["P2"])]
            if is_decision:
                if pending is not None:
                    pending["keys"].append(bits)
                    extracted.append(pending)
                pending = {
                    "round": round_index,
                    "frame": frame["current_frame"],
                    "actions": [left, right],
                    "keys": [],
                    "hash": None,
                    "rng": [],
                    "p": [
                        snap_from_log(
                            frame["P1"],
                            None if controls is None else controls.get(
                                (round_index, frame["current_frame"]), (None, None))[0]),
                        snap_from_log(
                            frame["P2"],
                            None if controls is None else controls.get(
                                (round_index, frame["current_frame"]), (None, None))[1]),
                    ],
                }
            elif pending is not None:
                pending["keys"].append(bits)
        if pending is not None:
            extracted.append(pending)
    return extracted


def _letters(bits):
    text = ""
    for letter, bit in (("A", 1), ("B", 2), ("C", 4), ("U", 8), ("D", 16), ("L", 32), ("R", 64)):
        if bits & bit:
            text += letter
    return text or "-"


def write_keys(rounds, path):
    with open(path, "w", encoding="utf-8") as handle:
        for round_index, frames in enumerate(rounds):
            for frame in frames:
                handle.write(
                    f"{round_index} {frame['current_frame']} "
                    f"{_letters(key_bits(frame['P1']))} {_letters(key_bits(frame['P2']))}\n")


def replay_log(replay_bin, chars, log, c1, c2, rounds, round_frames, work):
    """True when fice_replay of the issued keys reproduces the log's physics."""
    keys = Path(work) / "keys.txt"
    out = Path(work) / "replay.json"
    write_keys(log["rounds"], keys)
    hp = log.get("max_hp") or {"P1": 400, "P2": 400}
    cmd = [
        str(replay_bin), "--chars", str(chars), "--c1", c1, "--c2", c2,
        "--frames", str(round_frames), "--rounds", str(rounds),
        "--hp1", str(hp["P1"] if isinstance(hp, dict) else hp[0]),
        "--hp2", str(hp["P2"] if isinstance(hp, dict) else hp[1]),
        "--keys", str(keys), "--out", str(out),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0 or not out.is_file():
        return False, result.stderr.strip() or "replay failed"
    replayed = json.loads(out.read_text(encoding="utf-8"))
    if frames_exact(
            [frame for rnd in log["rounds"] for frame in rnd],
            [frame for rnd in replayed["rounds"] for frame in rnd]):
        return True, "", replayed
    return False, "physics fields differ", replayed


def load_json_auto(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def _opponent_name(opponent):
    if not isinstance(opponent, dict):
        return str(opponent or "")
    if opponent.get("kind") == "bot":
        return f"bot{opponent.get('level')}"
    path = str(opponent.get("path") or opponent.get("id") or "")
    return Path(path).parent.name or path


def shortfall(coverage, target=TAG_TARGET):
    return {tag: target - coverage.get(tag, 0) for tag in TAGS if coverage.get(tag, 0) < target}


def pairing_report(entries):
    """Per tag, the share of each seat0-vs-seat1 pairing and of learned versus bot."""
    report = {}
    for tag in TAGS:
        rows = [entry for entry in entries if entry["tag"] == tag]
        pairs = {}
        learned = 0
        bot = 0
        for entry in rows:
            key = f"{entry['seat0']} vs {entry['seat1']}"
            pairs[key] = pairs.get(key, 0) + 1
            if entry.get("pairing") == "bot":
                bot += 1
            else:
                learned += 1
        total = len(rows)
        report[tag] = {
            "entries": total,
            "learned": learned,
            "bot": bot,
            "learned_share": None if total == 0 else round(learned / total, 6),
            "bot_share": None if total == 0 else round(bot / total, 6),
            "pairs": pairs,
        }
    return report


def learned_opponent_ids(sources):
    found = set()
    for row in sources:
        if row.get("pairing") != "learned":
            continue
        for name in (row.get("policy"), row.get("opponent")):
            if name and bot_level(name) is None:
                found.add(name)
    return sorted(found)


def manifest_document(selection, tables, poke, engine_hash, bridge, chars,
                      selection_seed=SELECTION_SEED, task="12.6a"):
    left, right = tables
    coverage = selection["coverage"]
    return {
        "task": task,
        "tags_are_actor_inputs": False,
        "t": "true state at a decision tick, before that decision is applied",
        "distance": "abs(centre_x of P2 - centre_x of P1), integer hitbox centres",
        "centre": "abs(tagged seat centre_x - STAGE_WIDTH/2)",
        "edge": "min(tagged seat centre_x, STAGE_WIDTH - centre_x)",
        "constants": {
            "approach_scale": APPROACH_SCALE,
            "recovery_window": RECOVERY_WINDOW,
            "wakeup_window": WAKEUP_WINDOW,
            "stage_width": STAGE_WIDTH,
            "per_game_cap": PER_GAME_CAP,
            "min_spacing": MIN_SPACING,
            "tag_target": TAG_TARGET,
            "selection_seed": selection_seed,
            "standing_normals": list(STANDING_NORMALS),
            "air_normals": list(AIR_NORMALS),
            "down_chain": list(DOWN_CHAIN),
            "poke": poke,
            "characters": {
                left["name"]: {
                    "poke": left["poke"],
                    "jump_in": left["jump_in"],
                    "standing": left["standing"],
                    "air": left["air"],
                    "recovery_frames": left["recovery_frames"],
                    "down_frames": left["down_frames"],
                    "motion_sha256": left["motion_sha256"],
                },
                right["name"]: {
                    "poke": right["poke"],
                    "jump_in": right["jump_in"],
                    "standing": right["standing"],
                    "air": right["air"],
                    "recovery_frames": right["recovery_frames"],
                    "down_frames": right["down_frames"],
                    "motion_sha256": right["motion_sha256"],
                },
            },
        },
        "engine_sha256": engine_hash,
        "chars": str(chars),
        "reserved": selection["reserved"],
        "coverage": coverage,
        "shortfall": shortfall(coverage),
        "learned_share_floor": LEARNED_SHARE,
        "bot_share_cap": BOT_SHARE,
        "pairing": pairing_report(selection["entries"]),
        "learned_opponents": learned_opponent_ids(selection["sources"]),
        "opponents": sorted({row["opponent"] for row in selection["sources"]}),
        "source_games": len(selection["sources"]),
        "sources": selection["sources"],
        "captures": bridge,
        "entries": len(selection["entries"]),
    }


def confirm_entries(binary, entries, chars):
    """Fill a missing hash from a second replay and drop a state that does not match.

    The counts are the replay record the qualifier reads. A dropped entry is
    not in the archive.
    """
    kept = []
    dropped = 0
    for entry in entries:
        if entry.get("state_hash"):
            kept.append(entry)
            continue
        restored = restore_state(binary, entry, chars)
        if restored["p"] != entry["p"] or restored["frame"] != entry["frame"]:
            dropped += 1
            continue
        entry["state_hash"] = restored["hash"]
        kept.append(entry)
    return kept, {"confirmed": len(kept), "dropped": dropped}


def corpus_sources(root, chars, replay_bin, work, held_out):
    """10.1 captures. Checkpoint sims with both actions can be archived.
    Bot sims and bridge games are reported; a missing action is not invented."""
    reports = []
    games = []
    root = Path(root)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    paths = sorted({path for path in root.glob("captures/*/*/manifest.json")})
    for manifest_path in paths:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        game_id = manifest.get("game_id", manifest_path.parent.name)
        opponent = _opponent_name(manifest.get("opponent"))
        producer = manifest.get("producer")
        record = {
            "source_id": game_id,
            "producer": producer,
            "opponent": opponent,
            "exact": False,
            "archived": False,
            "reason": "",
        }
        try:
            refuse_source(game_id, opponent, held_out)
        except ArchiveRefused as exc:
            record["reason"] = str(exc)
            reports.append(record)
            continue
        log_name = (manifest.get("files") or {}).get("sim_trace") or (manifest.get("files") or {}).get("java_log")
        log_path = manifest_path.parent / log_name if log_name else None
        if log_path is None or not log_path.is_file():
            record["reason"] = "no key log"
            reports.append(record)
            continue
        log = load_json_auto(log_path)
        exact, detail, _replayed = replay_log(
            replay_bin, chars, log, manifest["characters"][0], manifest["characters"][1],
            int(manifest["rounds"]), int(manifest["round_frames"]), work)
        record["exact"] = exact
        if not exact:
            record["reason"] = detail or "does not replay exactly"
            reports.append(record)
            continue
        if producer != "env_eval" or (manifest.get("opponent") or {}).get("kind") != "checkpoint":
            record["reason"] = "exact, but one seat has no recorded action"
            reports.append(record)
            continue
        decisions = [row for row in decisions_from_rounds(log["rounds"]) if row["round"] == 0]
        if any(not isinstance(pair[0], int) or not isinstance(pair[1], int) for pair in
               (row["actions"] for row in decisions)):
            record["reason"] = "a decision is missing an action"
            reports.append(record)
            continue
        checkpoint = manifest.get("checkpoint") or {}
        opponent_row = manifest.get("opponent") or {}
        policy_path = checkpoint.get("path") or ""
        opponent_path = opponent_row.get("path") or ""
        if not Path(policy_path).is_file() or not Path(opponent_path).is_file():
            record["reason"] = "weights are not on disk"
            reports.append(record)
            continue
        try:
            policy_sha = sha256_file(policy_path)
            opponent_sha = sha256_file(opponent_path)
            if checkpoint.get("sha256") and policy_sha != checkpoint["sha256"]:
                raise ArchiveRefused(f"checkpoint sha256 does not match {policy_path}")
            if opponent_row.get("sha256") and opponent_sha != opponent_row["sha256"]:
                raise ArchiveRefused(f"opponent sha256 does not match {opponent_path}")
            policy_sampling = _sidecar_sampling(policy_path)
            opponent_sampling = _sidecar_sampling(opponent_path)
            if checkpoint.get("decoding") and policy_sampling != checkpoint["decoding"]:
                raise ArchiveRefused("checkpoint sampling does not match the sidecar")
            if opponent_row.get("decoding") and opponent_sampling != opponent_row["decoding"]:
                raise ArchiveRefused("opponent sampling does not match the sidecar")
        except (ArchiveRefused, OSError, json.JSONDecodeError, KeyError) as exc:
            record["reason"] = str(exc)
            reports.append(record)
            continue
        policy_id = Path(policy_path).parent.name
        opponent_id = Path(opponent_path).parent.name
        try:
            refuse_player(policy_id, held_out)
            refuse_player(opponent_id, held_out)
        except ArchiveRefused as exc:
            record["reason"] = str(exc)
            reports.append(record)
            continue
        seat = int(manifest["seat"])
        # env_eval_command always passes --policy-cadence frame and does not
        # pass java-round-start or mirror-spawn. Those stay at env_eval's
        # initializers: java_round_start 1, mirror_spawn 0.
        header = {
            "source_id": game_id,
            "producer": "env_eval",
            "opponent": opponent_id,
            "policy": policy_id,
            "seat": seat,
            "seed": int(manifest["seed"]),
            "delay": int(manifest["delay"]),
            "action_repeat": int(manifest["action_repeat"]),
            "rounds": 1,
            "round_frames": int(manifest["round_frames"]),
            "c1": manifest["characters"][0],
            "c2": manifest["characters"][1],
            "java_round_start": 1,
            "mirror_spawn": 0,
            "policy_cadence": "frame",
            "policy_sha256": policy_sha,
            "opponent_sha256": opponent_sha,
            "policy_sampling": policy_sampling,
            "opponent_sampling": opponent_sampling,
            "pairing": "learned",
            "seat0": policy_id if seat == 0 else opponent_id,
            "seat1": opponent_id if seat == 0 else policy_id,
        }
        record["archived"] = True
        record["reason"] = "round 0, both actions recorded"
        reports.append(record)
        games.append((header, decisions))
    return reports, games


def generated_games(binary, chars, seeds, work, round_frames=3600, roster=None,
                    bot_seeds=None, engine_sha=None):
    """Learned pairs in both orders, then each learned policy versus bot 8 and 9 on both seats."""
    roster = list(roster) if roster is not None else learned_roster()
    bot_seeds = list(seeds if bot_seeds is None else bot_seeds)
    engine_sha = engine_sha or sha256_file(binary)
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    played = 0

    def emit(policy, opponent, seat, seed):
        nonlocal played
        source_id = f"sim-{policy['id']}-vs-{opponent['id']}-seat{seat}-seed{seed}"
        path = work / f"{source_id}.jsonl"
        play_game(binary, chars, source_id, seed, policy, opponent, seat, path, engine_sha,
                  round_frames=round_frames)
        header, decisions = load_game(path)
        path.unlink()
        played += 1
        if played % 50 == 0:
            print(f"played {played}", flush=True)
        return header, decisions

    for policy in roster:
        for opponent in roster:
            if policy["id"] == opponent["id"]:
                continue
            for seed in seeds:
                yield emit(policy, opponent, 0, seed)
    for policy in roster:
        for level in POOL_BOTS:
            opponent = bot_player(level)
            for seat in (0, 1):
                for seed in bot_seeds:
                    yield emit(policy, opponent, seat, seed)


def write_archive(out_dir, selection, document):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(json.dumps(document, indent=2, sort_keys=True) + "\n",
                                       encoding="utf-8")
    with gzip.open(out / "entries.jsonl.gz", "wt", encoding="utf-8") as handle:
        for entry in selection["entries"]:
            handle.write(json.dumps(entry, separators=(",", ":")) + "\n")


def build(out_dir, learned_seeds, bot_seeds=None, binary=None, chars=CHARS, round_frames=3600,
          bridge_root=None, replay_bin=None, roster=None, selection_seed=SELECTION_SEED,
          reserved_families=None, task="12.6a"):
    binary = Path(binary) if binary else archive_binary()
    chars = Path(chars)
    held_out = load_held_out()
    tables = matchup_tables(chars, "ZEN", "ZEN")
    left, right, poke = tables
    engine_hash = sha256_file(binary)
    players = list(roster) if roster is not None else learned_roster()
    names = [player["id"] for player in players] + [f"bot{level}" for level in POOL_BOTS]
    reports = []
    extra = []
    if bridge_root and replay_bin:
        reports, extra = corpus_sources(
            bridge_root, chars, replay_bin, Path(out_dir) / "_captures", held_out)
        for header, _decisions in extra:
            header["engine_sha256"] = engine_hash
        names = sorted(set(names) | {header["opponent"] for header, _decisions in extra}
                       | {header["policy"] for header, _decisions in extra})

    def games():
        yield from generated_games(
            binary, chars, learned_seeds, Path(out_dir) / "_games", round_frames,
            roster=players, bot_seeds=bot_seeds, engine_sha=engine_hash)
        yield from extra

    selection = select_sources(
        games(), (left, right), poke, held_out, names,
        seed=selection_seed, reserved_families=reserved_families)
    entries, replay = confirm_entries(binary, selection["entries"], chars)
    selection["entries"] = entries
    selection["coverage"] = {
        tag: sum(1 for entry in selection["entries"] if entry["tag"] == tag) for tag in TAGS
    }
    document = manifest_document(
        selection, (left, right), poke, engine_hash, reports, chars,
        selection_seed=selection_seed, task=task)
    document["reserved_families"] = sorted(reserved_families or [])
    document["replay"] = replay
    document["replay_confirmed"] = bool(entries) and all(entry.get("state_hash") for entry in entries)
    if task == "14.3a":
        document["source_records"] = qualification_sources()["sources"]
    write_archive(out_dir, selection, document)
    shutil.rmtree(Path(out_dir) / "_games", ignore_errors=True)
    shutil.rmtree(Path(out_dir) / "_captures", ignore_errors=True)
    return document


# Line 14.3a. Frozen delay-14 roster. s39b2 is reserved, not a training source.
# s30c75 is the historical 12.6c control and is not in this list.
# The parent is not stored here. qualification_sources reads init_run.
DELAY14 = (
    ("s41c-ctl-d14-s101", "0000000099614720.bin"),
    ("s42a-cont-d14-s102", "0000000099614720.bin"),
    ("s42b-cont-d14-s103", "0000000099614720.bin"),
    ("s42c-cont-d14-s104", "0000000099614720.bin"),
    ("s39a-gen2-d14-s73", "0000000299892736.bin"),
    ("s39c-gen2-d14-s76", "0000000299892736.bin"),
    ("s39d-gen2-d14-s77", "0000000299892736.bin"),
    ("s39e-gen2-d14-s78", "0000000299892736.bin"),
    ("s34a2-exp-shipsearch-s95", "0000000099614720.bin"),
    ("s40b2-exp-picksearch-fromexp1-s99", "0000000099614720.bin"),
    ("s40a2-exp-picksearch-frompick-s99", "0000000099614720.bin"),
)
RESERVED_FAMILY = ("s39b2-gen2-d14-s75",)
COLLECTION_SEED = 14301
COLLECTION_OUT = Path("eval/research/14.3a/archive")
SHIP_ID = "s41c-ctl-d14-s101"
HISTORICAL_CONTROLS = ("s30c-warm100m-d8-s75", "s30c75")
HISTORICAL_ARCHIVE = Path("eval/research/12.6a/manifest.json")
PROVENANCE_REQUIRED = PROVENANCE + ("policy_sha256", "opponent_sha256", "delay")


def collection_command():
    """The build the reviewer runs. It confirms every entry and is not launched here."""
    return [
        "python3", "tools/position_archive.py", "build",
        "--out", str(COLLECTION_OUT),
        "--roster", "delay14",
        "--selection-seed", str(COLLECTION_SEED),
        "--reserved-family", RESERVED_FAMILY[0],
        "--learned-seeds", "24",
        "--bot-seeds", "10",
    ]


def refuse_launch(run_id):
    text = str(run_id)
    if text in HISTORICAL_CONTROLS or text.startswith("s30c"):
        raise ArchiveRefused(
            f"{text} is the historical 12.6c control and must not launch on this line"
        )


def _sweep_arm(run_id):
    for path in sorted(Path("sweeps").glob("*.json")):
        document = json.loads(path.read_text(encoding="utf-8"))
        for arm in document.get("arms") or []:
            if arm.get("id") == run_id:
                return arm, str(path)
    return None, None


def parent_from_metadata(run_id, sidecar):
    """The parent named by init_run, then the file that step points at.

    A sidecar init_run wins. Otherwise the sweep arm of this run is the
    metadata that records train.init_run. The blob name is the step in that
    spec, zero-padded, and the parent sidecar must name the same run.
    """
    spec = sidecar.get("init_run")
    source = "sidecar"
    experiment_parent = None
    if not spec:
        arm, path = _sweep_arm(run_id)
        if arm is None:
            raise ArchiveRefused(f"{run_id} has no sidecar init_run and no sweep arm")
        spec = (arm.get("overrides") or {}).get("train.init_run")
        experiment_parent = (arm.get("proposal") or {}).get("parent")
        source = path
    if not spec:
        return {
            "parent_run": None,
            "parent_weights": None,
            "parent_weights_sha256": None,
            "experiment_parent": experiment_parent,
            "parent_source": source,
        }
    if "@" not in str(spec):
        raise ArchiveRefused(f"{run_id} init_run {spec} does not name a step")
    parent_run, step_text = str(spec).rsplit("@", 1)
    blob = f"{int(step_text):016d}.bin"
    parent = learned_player(parent_run, blob)
    parent_side = json.loads(Path(parent["weights"]).with_suffix(".json").read_text(encoding="utf-8"))
    if parent_side["run_id"] != parent_run:
        raise ArchiveRefused(f"parent {parent_run} sidecar run is {parent_side['run_id']}")
    if int(parent_side["global_step"]) != int(step_text):
        raise ArchiveRefused(f"parent {parent_run} step is {parent_side['global_step']}, not {step_text}")
    return {
        "parent_run": parent_run,
        "parent_step": int(step_text),
        "parent_weights": parent["weights"],
        "parent_weights_sha256": sha256_file(parent["weights"]),
        "experiment_parent": experiment_parent,
        "parent_source": source,
    }


def _source_record(run_id, blob):
    player = learned_player(run_id, blob)
    side = json.loads(Path(player["weights"]).with_suffix(".json").read_text(encoding="utf-8"))
    if side["run_id"] != run_id:
        raise ArchiveRefused(f"{run_id} sidecar run is {side['run_id']}")
    record = {
        "id": run_id,
        "weights": player["weights"],
        "weights_sha256": sha256_file(player["weights"]),
        "sidecar_sha256": sha256_file(Path(player["weights"]).with_suffix(".json")),
        "run_id": side["run_id"],
        "sampling": side["sampling"],
        "step": side["global_step"],
        "delay": 14,
    }
    record.update(parent_from_metadata(run_id, side))
    return record


def qualification_sources(reserved_families=RESERVED_FAMILY):
    """Approved delay-14 sources. The reserved family is not drawn by a seed."""
    if tuple(reserved_families) != RESERVED_FAMILY:
        raise ArchiveRefused(
            "the reserved family is s39b2-gen2-d14-s75; this path does not draw one"
        )
    rows = [_source_record(*spec) for spec in DELAY14]
    if rows[0]["id"] != SHIP_ID:
        raise ArchiveRefused("the ship is the first approved source")
    if any(row["id"] in RESERVED_FAMILY for row in rows):
        raise ArchiveRefused("the reserved family is not a training source")
    families = list(RESERVED_FAMILY)
    return {
        "task": "14.3a",
        "ship": SHIP_ID,
        "delay": 14,
        "training_allowed": False,
        "replay_confirmed": False,
        "collection_launched": False,
        "historical_controls_refused": list(HISTORICAL_CONTROLS),
        "reserved_families": families,
        "pool_bots": list(POOL_BOTS),
        "learned_share_floor": LEARNED_SHARE,
        "bot_share_cap": BOT_SHARE,
        "sources": rows,
        "note": (
            "Tag counts do not qualify an archive. "
            "Provenance and exact replay are required before training."
        ),
    }


def _sha64(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def entry_provenance_ok(entry):
    """Learned seats need a weights hash. A bot is its level plus the engine hash."""
    for key in PROVENANCE_REQUIRED:
        if key in ("policy_sha256", "opponent_sha256"):
            continue
        if entry.get(key) in (None, ""):
            return False
    if entry.get("delay") != 14:
        return False
    opponent_bot = bot_level(entry.get("opponent"))
    policy_bot = bot_level(entry.get("policy"))
    if opponent_bot is not None or policy_bot is not None:
        level = opponent_bot if opponent_bot is not None else policy_bot
        if level not in POOL_BOTS:
            return False
        learned_hash = entry.get("opponent_sha256") if policy_bot is not None else entry.get("policy_sha256")
        return _sha64(entry.get("engine_sha256")) and _sha64(learned_hash)
    return _sha64(entry.get("policy_sha256")) and _sha64(entry.get("opponent_sha256"))


def audit_archive(document):
    """Whether this archive may train a line-14 run. Tag counts are not enough."""
    reasons = []
    learned = list(document.get("learned_opponents") or [])
    opponents = list(document.get("opponents") or [])
    names = learned + opponents
    if SHIP_ID not in names:
        reasons.append("the current ship s41c-ctl-d14-s101 is not a source")
    if any(name.startswith("s23-") for name in names):
        reasons.append("sources include the delay-8 ship s23")
    for name in names:
        if name in HISTORICAL_CONTROLS or str(name).startswith("s30c"):
            reasons.append(f"{name} is the historical 12.6c control")
        level = bot_level(name)
        if level is not None and level not in POOL_BOTS:
            reasons.append(f"bot {level} is below 8")
    pairing = document.get("pairing") or {}
    if not pairing:
        reasons.append("no per-tag pairing report")
    for tag, row in pairing.items():
        share = row.get("learned_share")
        bots = row.get("bot_share")
        if share is not None and share < LEARNED_SHARE:
            reasons.append(f"{tag} learned share {share} is below {LEARNED_SHARE}")
        if bots is not None and bots > BOT_SHARE:
            reasons.append(f"{tag} bot share {bots} is above {BOT_SHARE}")
    if document.get("replay_confirmed") is not True:
        reasons.append("exact replay is not confirmed")
    replay = document.get("replay")
    if document.get("task") == "14.3a" and not isinstance(replay, dict):
        reasons.append("exact replay is not confirmed")
    records = list(document.get("source_records") or [])
    if not records:
        records = list(document.get("sources") or [])
    if document.get("task") == "14.3a" and (
            not records or not any(row.get("policy_sha256") or row.get("weights_sha256") for row in records)):
        reasons.append("source records have no weights hash or lineage")
    gap = document.get("shortfall") or {}
    for tag, missing in gap.items():
        if missing:
            reasons.append(f"{tag} is short by {missing}; the tag is not loosened")
    # Keep the first occurrence of each reason.
    unique = []
    for reason in reasons:
        if reason not in unique:
            unique.append(reason)
    return {
        "training_allowed": not unique,
        "reasons": unique,
        "entries": document.get("entries"),
        "task": document.get("task"),
    }


def audit_historical(path=HISTORICAL_ARCHIVE):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    report = audit_archive(document)
    report["path"] = str(path)
    report["training_allowed"] = False
    if "the current ship s41c-ctl-d14-s101 is not a source" not in report["reasons"]:
        report["reasons"].insert(0, "the current ship s41c-ctl-d14-s101 is not a source")
    report["note"] = (
        "This file is the delay-8 learned rebuild. "
        "The earlier random-bot archive is not a separate training input. "
        "Neither may train a line-14 run."
    )
    return report


def main(argv):
    import argparse
    parser = argparse.ArgumentParser(description="Task 12.6a position archive")
    parser.add_argument("command", choices=("build",))
    parser.add_argument("--out", required=True)
    parser.add_argument("--learned-seeds", type=int, default=24)
    parser.add_argument("--bot-seeds", type=int, default=10)
    parser.add_argument("--round-frames", type=int, default=3600)
    parser.add_argument("--chars", default=str(CHARS))
    parser.add_argument("--binary", default=str(archive_binary()))
    parser.add_argument("--corpus", default="")
    parser.add_argument("--replay", default="engine/build/fice_replay")
    parser.add_argument("--selection-seed", type=int, default=SELECTION_SEED)
    parser.add_argument("--reserved-family", action="append", default=None)
    parser.add_argument("--roster", choices=("legacy", "delay14"), default="legacy")
    args = parser.parse_args(argv[1:])
    learned_seeds = list(range(1, args.learned_seeds + 1))
    bot_seeds = list(range(1, args.bot_seeds + 1))
    corpus = args.corpus or None
    replay = args.replay if corpus else None
    if args.roster == "delay14":
        roster = [learned_player(run, blob) for run, blob in DELAY14]
        reserved = tuple(args.reserved_family or RESERVED_FAMILY)
        if reserved != RESERVED_FAMILY:
            raise ArchiveRefused(
                "the reserved family is s39b2-gen2-d14-s75; this path does not draw one"
            )
        task = "14.3a"
        if args.selection_seed == SELECTION_SEED:
            args.selection_seed = COLLECTION_SEED
    else:
        roster = None
        reserved = tuple(args.reserved_family) if args.reserved_family else None
        task = "12.6a"
    document = build(
        args.out, learned_seeds, bot_seeds, binary=args.binary, chars=args.chars,
        round_frames=args.round_frames, bridge_root=corpus, replay_bin=replay,
        roster=roster, selection_seed=args.selection_seed, reserved_families=reserved,
        task=task)
    gap = document["shortfall"]
    print(f"entries {document['entries']} games {document['source_games']} "
          f"opponents {len(document['opponents'])} "
          f"learned_opponents {len(document['learned_opponents'])}")
    for tag in TAGS:
        share = document["pairing"][tag]
        print(f"{tag} {document['coverage'][tag]} learned {share['learned_share']} "
              f"bot {share['bot_share']}")
    if gap:
        print("shortfall " + " ".join(f"{tag}={gap[tag]}" for tag in TAGS if tag in gap))
    else:
        print("shortfall none")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main(sys.argv))
