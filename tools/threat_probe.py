#!/usr/bin/env python3
"""Task 15.3a.1. Manifest validator and dry run for the offline decision probe.

This stops at manifest validation. It opens no engine, plays no game and
writes nothing but the dry-run text. The key set is closed: 15.3a.2 to
15.3a.5 add their own fields here before they use them.

A decision is identified by (game_id, seat, round_index, decision_tick). Three
records are joined by that identity and share no other field:

    legal_input    what the actor and a legal-history predictor may see at the cutoff
    branch_label   what the explicit probe branches returned (selection and judge domains)
    outcome        what happened in the real game after the decision

A manifest with `fabricated` true is the example: hashes are checked for shape
only, and it can never be launched. A manifest with an open choice (the
contrasting simulator opponent is the reviewer's) is NOT READY: it validates
and dry-runs, and refuses to launch.

    threat_probe.py validate MANIFEST [--launch]
    threat_probe.py dry-run MANIFEST
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

if __package__:
    from .eval_bridge import abi_version, git_head, sha256_file
    from .research14_manifest import (
        ManifestRefused, _check_code_pin, _hash, _identity_matches, _int, _object, _refuse_blackmamba, _text,
        blackmamba_hashes, prove_weights, safe_path,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from tools.eval_bridge import abi_version, git_head, sha256_file
    from tools.research14_manifest import (
        ManifestRefused, _check_code_pin, _hash, _identity_matches, _int, _object, _refuse_blackmamba, _text,
        blackmamba_hashes, prove_weights, safe_path,
    )

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = 1
KIND = "threat_probe"
SPLITS = ("fitting", "calibration", "evaluation")
ROLES = ("pressure", "contrast")
IDENTITY = ("game_id", "seat", "round_index", "decision_tick")
DELAY = 14
ACTION_REPEAT = 4
TOP_KEYS = (
    "schema_version", "kind", "fabricated", "games_played", "code_pin", "backend", "actor", "families", "games",
    "candidates", "strata", "quota", "horizons", "seeds", "decision_identity", "records", "thresholds", "scoring",
    "outputs",
)
OPTIONAL_TOP = ("decisions",)
BACKEND_KEYS = ("kind", "delay", "action_repeat", "rounds", "round_frames", "input_sync", "search", "honest",
                "search_threads", "search_lead")
ACTOR_KEYS = ("weights", "weights_sha256", "sidecar", "sidecar_sha256", "sampling", "obs_spec", "obs_size", "abi")
FAMILY_KEYS = ("id", "role", "split", "line14_reserved", "opponent")
GAME_KEYS = ("game_id", "family", "seat", "seed")
DECISION_KEYS = ("game_id", "seat", "round_index", "decision_tick", "cutoff_frame", "stratum")
CANDIDATE_KEYS = ("id", "macro")
STRATUM_KEYS = ("id", "rule", "earliest")
QUOTA_KEYS = ("per_stratum_per_game",)
HORIZON_KEYS = ("branch", "damage")
SEED_KEYS = ("selection", "judge")
IDENTITY_KEYS = ("fields", "proposal_cutoff", "consumed_at")
RECORD_NAMES = ("legal_input", "branch_label", "outcome")
THRESHOLD_KEYS = ("min_gain_hp", "false_switch_tolerance", "min_decisions_per_family")
# A legal-input field may not carry anything the game or a branch decided afterwards.
FORBIDDEN_LEGAL = ("first_loss", "net_hp", "animation", "hit_stun", "judge", "executed", "future", "label",
                   "outcome")
MACRO_SOURCE = "engine/fice_action.c"


def issuable_names(root=ROOT):
    """Macro index -> action name, parsed from the frozen fice_issuable table (indices 0..41)."""
    text = (root / MACRO_SOURCE).read_text(encoding="utf-8")
    body = text.split("fice_issuable[FICE_NUM_ISSUABLE] = {", 1)[1].split("};", 1)[0]
    names = re.findall(r"FICE_A_([A-Z0-9_]+)", body)
    if len(names) != 42:
        raise ManifestRefused(f"{MACRO_SOURCE}: expected 42 issuable actions, found {len(names)}")
    return names


def current_pin():
    return {"git": git_head(), "engine": "engine/fice.h", "engine_sha256": sha256_file(ROOT / "engine/fice.h"),
            "abi": abi_version()}


def decision_key(game_id, seat, round_index, decision_tick):
    return f"{game_id}|{seat}|{round_index}|{decision_tick}"


def _list(value, where, minimum=1):
    if not isinstance(value, list) or len(value) < minimum:
        raise ManifestRefused(f"missing required provenance: {where}")
    return value


def _bool(value, where):
    if not isinstance(value, bool):
        raise ManifestRefused(f"missing required provenance: {where}")
    return value


def _number(value, where):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ManifestRefused(f"missing required provenance: {where}")
    return value


def _check_backend(backend):
    _object(backend, BACKEND_KEYS, "backend")
    if backend["kind"] != "simulator":
        raise ManifestRefused("backend.kind must be simulator")
    if backend["delay"] != DELAY or backend["action_repeat"] != ACTION_REPEAT:
        raise ManifestRefused("backend is outside the delay-14, repeat-4 contract")
    for key in ("rounds", "round_frames"):
        if _int(backend[key], f"backend.{key}") < 1:
            raise ManifestRefused(f"backend.{key} must be positive")
    _bool(backend["input_sync"], "backend.input_sync")
    _text(backend["search"], "backend.search")
    for key in ("honest", "search_threads"):
        if _int(backend[key], f"backend.{key}") < 1:
            raise ManifestRefused(f"backend.{key} must be positive")
    if backend["search_lead"] != 1:
        raise ManifestRefused("backend.search_lead must be 1 (the deployed lead)")


def _check_actor(actor, fabricated):
    _object(actor, ACTOR_KEYS, "actor")
    _hash(actor["weights_sha256"], "actor.weights_sha256")
    _hash(actor["sidecar_sha256"], "actor.sidecar_sha256")
    if actor["obs_spec"] != 3 or actor["obs_size"] != 264:
        raise ManifestRefused("actor is outside the obs v3 contract")
    if fabricated:
        safe_path(actor["weights"])
        return
    loaded, sidecar, _ = prove_weights(actor["weights"])
    _identity_matches(loaded, sidecar, actor, "actor")


def _check_families(families, fabricated):
    seen, open_choices = {}, []
    for index, family in enumerate(_list(families, "families")):
        _object(family, FAMILY_KEYS, f"families[{index}]")
        fid = _text(family["id"], f"families[{index}].id")
        if fid in seen:
            raise ManifestRefused(f"duplicate family {fid}")
        if family["role"] not in ROLES:
            raise ManifestRefused(f"families[{index}].role must be one of {ROLES}")
        if family["split"] not in SPLITS:
            raise ManifestRefused(f"families[{index}].split must be one of {SPLITS}")
        _bool(family["line14_reserved"], f"families[{index}].line14_reserved")
        if "s43" in fid.lower() and not family["line14_reserved"]:
            raise ManifestRefused(f"family {fid} is a reserved s43 family and must say so")
        if family["line14_reserved"] and family["split"] != "evaluation":
            raise ManifestRefused(f"reserved family {fid} is for evaluation only")
        opponent = family["opponent"]
        if not isinstance(opponent, dict) or opponent.get("kind") not in ("checkpoint", "bot", "open"):
            raise ManifestRefused(f"missing required provenance: families[{index}].opponent.kind")
        if opponent["kind"] == "open":
            _object(opponent, ("kind", "candidates"), f"families[{index}].opponent")
            _list(opponent["candidates"], f"families[{index}].opponent.candidates")
            open_choices.append(fid)
        elif opponent["kind"] == "bot":
            _object(opponent, ("kind", "level"), f"families[{index}].opponent")
            _int(opponent["level"], f"families[{index}].opponent.level")
        else:
            keys = ("kind", "weights", "weights_sha256", "sidecar", "sidecar_sha256", "sampling", "obs_spec",
                    "obs_size", "abi")
            _object(opponent, keys, f"families[{index}].opponent")
            _hash(opponent["weights_sha256"], f"families[{index}].opponent.weights_sha256")
            _hash(opponent["sidecar_sha256"], f"families[{index}].opponent.sidecar_sha256")
            if fabricated:
                safe_path(opponent["weights"])
            else:
                loaded, sidecar, _ = prove_weights(opponent["weights"])
                _identity_matches(loaded, sidecar, opponent, f"families[{index}].opponent")
        seen[fid] = family
    if not any(f["role"] == "pressure" for f in seen.values()):
        raise ManifestRefused("a pressure family is required")
    if not any(f["role"] == "contrast" for f in seen.values()):
        raise ManifestRefused("a contrasting-style family is required")
    for split in SPLITS:
        if not any(f["split"] == split for f in seen.values()):
            raise ManifestRefused(f"split {split} has no family")
    return seen, open_choices


def _check_games(games, families, backend):
    ids, by_split, family_split = set(), {s: [] for s in SPLITS}, {}
    for index, game in enumerate(_list(games, "games")):
        _object(game, GAME_KEYS, f"games[{index}]")
        gid = _text(game["game_id"], f"games[{index}].game_id")
        if gid in ids:
            raise ManifestRefused(f"duplicate game id {gid}")
        ids.add(gid)
        if game["family"] not in families:
            raise ManifestRefused(f"game {gid} names unknown family {game['family']}")
        if game["seat"] not in (0, 1) or isinstance(game["seat"], bool):
            raise ManifestRefused(f"game {gid} seat must be 0 or 1")
        _int(game["seed"], f"games[{index}].seed")
        split = families[game["family"]]["split"]
        # A family sits in exactly one split, so a game cannot cross one.
        if family_split.setdefault(game["family"], split) != split:
            raise ManifestRefused(f"family {game['family']} crosses splits")
        by_split[split].append(gid)
    for fid, family in families.items():
        if fid not in family_split:
            raise ManifestRefused(f"family {fid} has no games")
    for split in SPLITS:
        if not by_split[split]:
            raise ManifestRefused(f"split {split} has no games")
    return {gid for gid in ids}, by_split


def _check_candidates(candidates):
    names = issuable_names()
    ids, macros = set(), set()
    for index, cand in enumerate(_list(candidates, "candidates", 2)):
        _object(cand, CANDIDATE_KEYS, f"candidates[{index}]")
        cid, macro = _text(cand["id"], f"candidates[{index}].id"), _int(cand["macro"], f"candidates[{index}].macro")
        if not 0 <= macro < len(names):
            raise ManifestRefused(f"candidate {cid} macro {macro} is not an issuable action")
        if cid != names[macro]:
            raise ManifestRefused(f"candidate id {cid} does not name macro {macro} ({names[macro]})")
        if cid in ids or macro in macros:
            raise ManifestRefused(f"duplicate candidate {cid}")
        ids.add(cid)
        macros.add(macro)
    if "STAND_D_DB_BB" not in ids:
        raise ManifestRefused("the candidate list must include STAND_D_DB_BB")


def _check_strata(strata):
    ids, earliest = set(), 0
    for index, stratum in enumerate(_list(strata, "strata")):
        _object(stratum, STRATUM_KEYS, f"strata[{index}]")
        sid = _text(stratum["id"], f"strata[{index}].id")
        _text(stratum["rule"], f"strata[{index}].rule")
        earliest += 1 if _bool(stratum["earliest"], f"strata[{index}].earliest") else 0
        if sid in ids:
            raise ManifestRefused(f"duplicate stratum {sid}")
        ids.add(sid)
    if not earliest:
        raise ManifestRefused("one stratum must be the earlier eligible decision")
    return ids


def _check_seeds(seeds):
    _object(seeds, SEED_KEYS, "seeds")
    domains = {}
    for key in SEED_KEYS:
        values = _list(seeds[key], f"seeds.{key}")
        for value in values:
            _int(value, f"seeds.{key}")
        if len(set(values)) != len(values):
            raise ManifestRefused(f"seeds.{key} repeats a seed")
        domains[key] = set(values)
    if domains["selection"] & domains["judge"]:
        raise ManifestRefused("selection and judge seed domains overlap")


def _check_records(identity, records):
    _object(identity, IDENTITY_KEYS, "decision_identity")
    if tuple(identity["fields"]) != IDENTITY:
        raise ManifestRefused(f"decision_identity.fields must be {list(IDENTITY)}")
    if identity["proposal_cutoff"] != "delayed_frame_number" or identity["consumed_at"] != "decision_tick":
        raise ManifestRefused("decision_identity must record the proposal cutoff and the consuming tick")
    _object(records, RECORD_NAMES, "records")
    seen = {}
    for name in RECORD_NAMES:
        record = _object(records[name], ("fields",), f"records.{name}")
        fields = _list(record["fields"], f"records.{name}.fields")
        for field in IDENTITY:
            if field not in fields:
                raise ManifestRefused(f"records.{name} lacks the join key {field}")
        own = [f for f in fields if f not in IDENTITY]
        for field in own:
            _text(field, f"records.{name}.fields")
            if field in seen:
                raise ManifestRefused(f"field {field} is in both records.{seen[field]} and records.{name}")
            seen[field] = name
        if name == "legal_input":
            for field in own:
                if any(bad in field for bad in FORBIDDEN_LEGAL):
                    raise ManifestRefused(f"records.legal_input field {field} is not available at the cutoff")
        elif not own:
            raise ManifestRefused(f"records.{name} has no field of its own")


def _check_decisions(decisions, games, strata):
    seen = set()
    for index, row in enumerate(_list(decisions, "decisions")):
        _object(row, DECISION_KEYS, f"decisions[{index}]")
        game = games.get(row["game_id"])
        if game is None:
            raise ManifestRefused(f"decision names unknown game {row['game_id']}")
        if row["seat"] != game["seat"]:
            raise ManifestRefused(f"decision seat does not match game {row['game_id']}")
        for key in ("round_index", "decision_tick", "cutoff_frame"):
            if _int(row[key], f"decisions[{index}].{key}") < 0:
                raise ManifestRefused(f"decisions[{index}].{key} must be nonnegative")
        if row["decision_tick"] % ACTION_REPEAT != 0:
            raise ManifestRefused("decision_tick is not a decision frame")
        if row["cutoff_frame"] > row["decision_tick"]:
            raise ManifestRefused("the proposal's cutoff is after the tick that consumes it")
        if row["stratum"] not in strata:
            raise ManifestRefused(f"decision names unknown stratum {row['stratum']}")
        key = decision_key(row["game_id"], row["seat"], row["round_index"], row["decision_tick"])
        if key in seen:
            raise ManifestRefused(f"duplicate decision {key}")
        seen.add(key)


# ---------------------------------------------------------------------------
# Task 15.3a.2. Extract the legal input and the actual decision from a simulator capture.
#
# A capture is a directory with `capture.json` (identity, search spec) and the `env_eval --trace` file.
# Nothing here changes the engine: the plain policy is replayed with the teacher_probe machinery, and the
# deployed search is replayed from the same delayed wire frames the way bridge/agent.py drives it
# (observe every frame, begin one frame before a decision, decide on the decision frame). The decision
# is verified against the trace's own recorded action; a row whose search does not reproduce it keeps its
# legal input and says so in `search_status`.
# ---------------------------------------------------------------------------

STRATA_IDS = ("early_spacing", "approach", "wakeup", "contact")
SPECIAL = "STAND_D_DB_BB"
CAPTURE_KEYS = ("format", "game_id", "seed", "seat", "characters", "rounds", "round_frames", "delay",
                "action_repeat", "checkpoint", "opponent", "search", "files")
SEARCH_KEYS = ("k", "n", "h", "honest", "threads", "lead", "seed")
SEARCH_STATUS = ("ok", "absent", "no_candidates", "substituted")


def _centre(fighter):
    return (fighter["left"] + fighter["right"]) / 2.0


def stratum_of(me, opp, opp_action_name):
    """The observable stratum at the cutoff, from the delayed view only (the rules in the example manifest)."""
    if opp_action_name == "RISE":
        return "wakeup"
    distance = abs(_centre(me) - _centre(opp))
    if distance >= 120:
        return "early_spacing"
    if distance >= 60:
        return "approach"
    return "contact"


def _features(delayed, owner, other, action_names):
    me, opp = delayed["characters"][owner], delayed["characters"][other]
    return {
        "distance": abs(_centre(me) - _centre(opp)),
        "me": {"action": action_names[me["action"]], "state": me["state"], "hp": me["hp"], "energy": me["energy"],
               "speed_x": me["speed_x"], "speed_y": me["speed_y"], "front": bool(me["front"]),
               "control": bool(me["control"]), "remaining_frame": me["remaining_frame"]},
        "opp": {"action": action_names[opp["action"]], "state": opp["state"], "hp": opp["hp"],
                "energy": opp["energy"], "speed_x": opp["speed_x"], "speed_y": opp["speed_y"],
                "control": bool(opp["control"]), "remaining_frame": opp["remaining_frame"]},
    }


def load_capture(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "capture.json").read_text(encoding="utf-8"))
    _object(manifest, CAPTURE_KEYS, "capture")
    _object(manifest["search"], SEARCH_KEYS, "capture.search")
    return directory, manifest


def extract_game(directory, *, engine=None, until=None):
    """One game's decision rows. `until` is (round_index, tick): the trace is cut after that frame, which is how a
    test rebuilds a prefix. The search diagnostic is read from the trace's own `_decision._search` (env_eval
    --trace-search 1, Task 15.3a.2b); it is never replayed, so a capture without it reports `absent`. Returns
    {"rows": [...], "coverage": {...}}. Needs the engine library."""
    from bridge.fice import Engine
    from bridge.policy import CheckpointPolicy
    from tools import teacher_probe as tpr
    from tools.read_block_logs import action_ids

    directory, manifest = load_capture(directory)
    engine = engine or Engine()
    seat = int(manifest["seat"])
    delay, repeat = int(manifest["delay"]), int(manifest["action_repeat"])
    if delay != DELAY or repeat != ACTION_REPEAT:
        raise ManifestRefused("capture is outside the delay-14, repeat-4 contract")
    names = {value: name for name, value in action_ids().items()}
    macros = issuable_names()
    special = macros.index(SPECIAL)
    trace = tpr._read_json(directory / manifest["files"]["sim_trace"])
    weights = ROOT / manifest["checkpoint"]["path"]
    if sha256_file(weights) != manifest["checkpoint"]["sha256"]:
        raise ManifestRefused("capture checkpoint hash does not match the file")
    policy = CheckpointPolicy(str(weights), engine, seed=int(manifest["seed"]))
    if policy.obs_spec != 3:
        raise ManifestRefused("capture checkpoint is outside the obs v3 contract")
    chars = tpr.CHARS_DIR
    super_cost = engine.super_cost(str(chars), manifest["characters"][seat])
    owner, other = ("P1", "P2") if seat == 0 else ("P2", "P1")
    rows = []
    counts = {"decisions": 0, "eligible": 0, "ok": 0, "absent": 0, "no_candidates": 0, "substituted": 0,
              "searched_nonempty": 0,
              "proposal_differs": 0, "plain_differs": 0, "capture_lead": int(manifest["search"]["lead"])}
    for round_index, frames in enumerate(trace["rounds"]):
        policy.reset()
        hist_keys, hist_macros, proj = [], [], []
        ctrl_state = {"valid": False, "action": 0, "key": 0, "phase": 0}
        for tick, frame in enumerate(frames):
            delayed = frame.get("_delayed") or {"empty": True, "frame": -1}
            empty = bool(delayed.get("empty", True))
            wire = engine.pack(tpr._frame_from_delayed(delayed), int(manifest["round_frames"]))
            ctrl = engine.ctrl(ctrl_state["action"], ctrl_state["key"], ctrl_state["phase"], repeat,
                               ctrl_state["valid"])
            pending = engine.pending(hist_keys, hist_macros)
            mask = tpr._observe(policy, engine, wire, seat, ctrl, pending, super_cost, 3, proj, delay)
            decision = tick % repeat == 0
            key = tpr._key_byte(frames[tick + 1][owner]) if tick + 1 < len(frames) else 0
            if decision:
                executed = tpr._recorded_action(frame, owner, round_index, tick)
                counts["decisions"] += 1
                searched = _trace_search(frame, round_index, tick, executed)
                if not empty:
                    probs = policy.last_probs()
                    counts["searched_nonempty"] += 1
                    top = max(range(len(probs)), key=probs.__getitem__)
                    counts["proposal_differs"] += 1 if top != executed else 0
                    if searched is not None and searched["plain_action"] >= 0:
                        counts["plain_differs"] += 1 if searched["plain_action"] != executed else 0
                if not empty and mask[special]:
                    counts["eligible"] += 1
                    rows.append(_row(manifest, round_index, tick, delayed, owner, other, names, macros, policy,
                                     mask, hist_keys, hist_macros, ctrl_state, executed, searched, frames,
                                     special, counts))
                hist_macros.append(executed)
                if len(hist_macros) > 3:
                    del hist_macros[0]
                ctrl_state["action"] = executed
            ctrl_state["valid"] = True
            ctrl_state["key"] = key
            ctrl_state["phase"] = tick % repeat
            hist_keys.append(key)
            if len(hist_keys) > 12:
                del hist_keys[0]
            proj.append(key)
            if len(proj) > 30 + 14:
                del proj[0]
            if until is not None and (round_index, tick) == tuple(until):
                return {"rows": rows, "coverage": counts}
    return {"rows": rows, "coverage": counts}


def prefix_matches(directory, row, **kwargs):
    """Rebuild the game from the trace cut at this row's tick and compare the legal input, whole. The recurrent
    state, the history and the search candidates all come from the prefix alone."""
    legal = row["legal_input"]
    cut = extract_game(directory, until=(legal["round_index"], legal["decision_tick"]), **kwargs)
    again = [r for r in cut["rows"] if r["legal_input"]["round_index"] == legal["round_index"]
             and r["legal_input"]["decision_tick"] == legal["decision_tick"]]
    return len(again) == 1 and again[0]["legal_input"] == legal


def write_records(result, out_dir):
    """The two records the game produces, one JSON line per decision, plus the coverage. Branch labels are 15.3a.4's."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("legal_input", "outcome"):
        text = "".join(json.dumps(r[name], sort_keys=True) + "\n" for r in result["rows"])
        (out / f"{name}.jsonl").write_text(text, encoding="utf-8")
    (out / "coverage.json").write_text(json.dumps(result["coverage"], indent=1, sort_keys=True) + "\n",
                                       encoding="utf-8")


def _trace_search(frame, round_index, tick, executed):
    """The decision frame's `_decision._search`, checked against the recorded action, or None when the capture has
    none. A diagnostic that disagrees with the executed action is a bad capture, not a stale row."""
    found = frame["_decision"].get("_search")
    if found is None:
        return None
    where = f"round {round_index} tick {tick}"
    keys = ("chosen_action", "chosen_index", "k", "n", "seed", "lead", "plain_action", "candidate", "prior", "q")
    if not isinstance(found, dict) or set(found) != set(keys):
        raise ManifestRefused(f"{where}: the _search record has the wrong keys")
    k = found["k"]
    if not (len(found["candidate"]) == len(found["prior"]) == len(found["q"]) == k):
        raise ManifestRefused(f"{where}: the _search arrays do not match k")
    if found["chosen_action"] != executed:
        # env_eval plays neutral (0) when the chosen macro is illegal in the env's own mask at the consuming tick
        # (a lead-1 projection that no longer holds). Anything else is a bad capture.
        if executed != 0:
            raise ManifestRefused(f"{where}: _search chose {found['chosen_action']} but the trace executed {executed}")
        found = dict(found, substituted=True)
    if k and found["candidate"][found["chosen_index"]] != found["chosen_action"]:
        raise ManifestRefused(f"{where}: _search chosen_index does not name the chosen action")
    return found


def _row(manifest, round_index, tick, delayed, owner, other, names, macros, policy, mask, hist_keys, hist_macros,
         ctrl_state, executed, searched, frames, special, counts):
    from tools import teacher_probe as tpr
    features = _features(delayed, owner, other, names)
    stratum = stratum_of(delayed["characters"][owner], delayed["characters"][other], features["opp"]["action"])
    identity = {"game_id": manifest["game_id"], "seat": int(manifest["seat"]), "round_index": round_index,
                "decision_tick": tick}
    status, candidates, priors, qs, chosen, plain = "absent", [], [], [], None, None
    if searched is not None:
        # A k = 0 record is the search's warm-up: no candidates, nothing was searched, nothing to label.
        status = "substituted" if searched.get("substituted") else ("ok" if searched["k"] else "no_candidates")
        candidates, priors, qs = searched["candidate"], searched["prior"], searched["q"]
        chosen, plain = searched["chosen_action"], searched["plain_action"]
    counts[status] += 1
    legal = dict(identity, cutoff_frame=int(delayed["frame"]), delayed_features=features,
                 controller_history={"keys": list(hist_keys), "macros": list(hist_macros), "ctrl": dict(ctrl_state)},
                 mask="".join("1" if bit else "0" for bit in mask),
                 proposal_probs=[round(float(p), 6) for p in policy.last_probs()],
                 candidate_ids=candidates, candidate_priors=priors, candidate_q=qs, plain_action=plain,
                 search_status=status, stratum=stratum,
                 history_id=tpr._history_id(round_index, tick, list(hist_keys)), state_id=tpr._state_id(policy),
                 special_legal=bool(mask[special]))
    outcome = dict(identity, executed_action=int(executed), executed_name=macros[executed],
                   search_chosen=chosen, animation_start_tick=_animation_start(frames, tick, owner))
    return {"legal_input": legal, "outcome": outcome}


def _animation_start(frames, tick, owner, window=8):
    """The first tick, after the decision tick, where the seat's own animation enters the special. An outcome label,
    never an input. None when it does not start within the window or the trace ends."""
    for i in range(tick + 1, min(len(frames), tick + 1 + window)):
        if frames[i][owner]["action"] == SPECIAL and frames[i - 1][owner]["action"] != SPECIAL:
            return i
    return None


# ---------------------------------------------------------------------------
# Task 15.3a.4. Paired branch labels.
#
# For each eligible decision the executed action and the frozen candidate actions are run from the same restored
# prefix: the true simulator state at the decision tick (replayed from the trace's issued keys and checked against
# the observation the bridge path builds), the ship continuing as the plain ship from its replayed recurrent state
# with no search inside a branch (a known approximation: the deployed agent searches), and the opponent continuing as
# the capture's own opponent (its checkpoint with its replayed recurrent state, or its bot), never as the ship's
# opponent model. Every action shares one rollout stream per rollout index (CRN), so branches are paired. Selection
# and judge are separate seed domains: the best tested action is chosen on selection returns only, and its gain is
# read on judge returns only.
# ---------------------------------------------------------------------------

BRANCH_HORIZONS = (16, 32, 64)
FIRST_LOSS_SEATS = ("none", "ship", "opponent", "both")
REFUSAL_REASONS = ("masked_candidate", "prefix_mismatch", "rollout_unavailable", "no_candidates",
                   "search_substituted")
INTERVAL_ENDS = ("horizon", "round_end", "game_end")


def _first_loss_seat(loser):
    return FIRST_LOSS_SEATS[int(loser)]


def _adapter_manifest(capture, directory):
    """The tal-probe-v1 manifest teacher_probe's replay reads, built from the capture's own record."""
    def model(path, sha):
        sidecar = ROOT / Path(path).with_suffix(".json")
        info = json.loads(sidecar.read_text(encoding="utf-8"))
        out = {"path": path, "sha256": sha, "sidecar_sha256": sha256_file(sidecar),
               "obs_spec": int(info["obs_spec"]), "decoding": info.get("sampling", "sample"),
               "abi": int(info["abi"])}
        return out
    checkpoint = model(capture["checkpoint"]["path"], capture["checkpoint"]["sha256"])
    opponent = capture["opponent"]
    if opponent["kind"] == "checkpoint":
        opp = model(opponent["path"], opponent["sha256"])
        opp["kind"] = "checkpoint"
    elif opponent["kind"] == "bot":
        opp = {"kind": "bot", "level": int(opponent["level"])}
    else:
        raise ManifestRefused(f"capture opponent kind {opponent['kind']!r} has no continuation policy")
    return {"format": "tal-probe-v1", "format_version": 1, "rebuild": "pinned_init_and_issued_keys",
            "captures": ["simulator_keys"], "producer": "env_eval", "game_id": capture["game_id"],
            "commit": "threat-probe", "seed": int(capture["seed"]), "seat": int(capture["seat"]),
            "rounds": int(capture["rounds"]), "round_frames": int(capture["round_frames"]),
            "delay": int(capture["delay"]), "action_repeat": int(capture["action_repeat"]), "input_sync": None,
            "characters": list(capture["characters"]), "max_hp": [400, 400], "checkpoint": checkpoint,
            "opponent": opp, "search": None, "files": {"sim_trace": capture["files"]["sim_trace"]},
            "behavior_decoding": checkpoint["decoding"]}


def _branch_actions(executed, candidates):
    actions = [int(executed)]
    for action in candidates:
        if int(action) not in actions:
            actions.append(int(action))
    return actions


def _refusal(identity, reason, action=None, detail=""):
    if reason not in REFUSAL_REASONS:
        raise ValueError(reason)
    return dict(identity, action=action, reason=reason, detail=detail)


def generate_branches(directory, result, *, family, candidates, seeds, rollouts=4, horizon=64, engine=None):
    """Branch labels for every eligible row of `result` (extract_game's output) from one capture.

    candidates: macro ids tried besides the executed action. seeds: {"selection": [...], "judge": [...]}, one probe
    call per seed with `rollouts` rollouts; rollout_index counts across a domain's seeds. Returns {"labels",
    "refusals", "summaries", "coverage"}. A masked candidate, a prefix that does not rebuild or a rollout the probe
    cannot run is a refusal row, never a silent absence."""
    import shutil
    import tempfile
    from bridge import fice
    from tools import teacher_probe as tpr
    directory, capture = load_capture(directory)
    if horizon not in BRANCH_HORIZONS or horizon < 32:
        raise ManifestRefused(f"branch horizon {horizon} is not a frozen probe budget of at least 32")
    if rollouts not in (4, 32):
        raise ManifestRefused(f"{rollouts} rollouts is not a frozen probe budget (4 or 32)")
    if set(seeds) != {"selection", "judge"} or set(seeds["selection"]) & set(seeds["judge"]):
        raise ManifestRefused("selection and judge need disjoint seed domains")
    if any(len(set(v)) != len(v) or not v for v in seeds.values()):
        raise ManifestRefused("a seed domain is empty or repeats a seed")
    engine = engine or fice.Engine()
    seat = int(capture["seat"])
    labels, refusals, summaries = [], [], []
    cov = {}

    def cell(row):
        key = (family, row["legal_input"]["stratum"])
        return cov.setdefault(key, {"decisions": 0, "labeled": 0, "no_candidates": 0, "branches": 0,
                                    "refused_decisions": 0, "refused_actions": 0,
                                    **{f"refused_{r}": 0 for r in REFUSAL_REASONS}})

    with tempfile.TemporaryDirectory() as tmp:
        adapter = _adapter_manifest(capture, directory)
        (Path(tmp) / "manifest.json").write_text(json.dumps(adapter), encoding="utf-8")
        shutil.copy(directory / capture["files"]["sim_trace"], Path(tmp) / capture["files"]["sim_trace"])
        trace = tpr._read_json(Path(tmp) / capture["files"]["sim_trace"])
        opp = adapter["opponent"]
        bot = int(opp["level"]) if opp["kind"] == "bot" else 0
        self_weights = ROOT / adapter["checkpoint"]["path"]
        opp_weights = ROOT / opp["path"] if opp["kind"] == "checkpoint" else None
        for row in result["rows"]:
            legal, outcome = row["legal_input"], row["outcome"]
            identity = {k: legal[k] for k in IDENTITY}
            counters = cell(row)
            counters["decisions"] += 1
            if legal["search_status"] in ("no_candidates", "substituted"):
                reason = "no_candidates" if legal["search_status"] == "no_candidates" else "search_substituted"
                counters["no_candidates"] += legal["search_status"] == "no_candidates"
                counters["refused_decisions"] += legal["search_status"] == "substituted"
                counters[f"refused_{reason}"] += 1
                refusals.append(_refusal(identity, reason, None, "the search's warm-up decision"
                                         if reason == "no_candidates" else
                                         "the searched action was illegal at the consuming tick; neutral was played"))
                continue
            frame_id = f"{legal['round_index']}:{legal['decision_tick']}"
            actions = _branch_actions(outcome["executed_action"], candidates)
            try:
                self_state = tpr.replay_state(Path(tmp), frame_id, engine=engine, seat=seat)
                if self_state["state_id"] != legal["state_id"]:
                    raise tpr.ProbeUnavailable("the replayed recurrent state is not the extracted row's")
                opp_state = None
                if opp_weights is not None:
                    opp_state = tpr.replay_state(Path(tmp), frame_id, engine=engine, seat=1 - seat,
                                                 weights=opp_weights, obs_spec=opp["obs_spec"])
                handle = engine.probe_create(str(self_weights), None if opp_weights is None else str(opp_weights),
                                             str(tpr.CHARS_DIR), capture["characters"][0], capture["characters"][1],
                                             seat, int(capture["seed"]), 1, 1, bot)
            except (tpr.ProbeUnavailable, ValueError) as exc:
                counters["refused_decisions"] += 1
                counters["refused_prefix_mismatch"] += 1
                refusals.append(_refusal(identity, "prefix_mismatch", None, str(exc)))
                continue
            try:
                engine.probe_set_match(handle, int(capture["rounds"]), int(capture["round_frames"]))
                try:
                    tpr._probe_replay_sim(engine, handle, adapter, trace,
                                          {"game_id": capture["game_id"], "frame_id": frame_id, "seat": seat})
                except (tpr.ProbeTruthMismatch, tpr.ProbeUnavailable) as exc:
                    counters["refused_decisions"] += 1
                    counters["refused_prefix_mismatch"] += 1
                    refusals.append(_refusal(identity, "prefix_mismatch", None, str(exc)))
                    continue
                run = {"state_mode": fice.PROBE_STATE_TRUE,
                       "opponent_mode": fice.PROBE_OPP_FROZEN if opp_weights is not None else fice.PROBE_OPP_SCRIPTED}

                def probe(action_list, seed):
                    return engine.probe_run_branches(
                        handle, 8, rollouts, horizon, 2, run["state_mode"], run["opponent_mode"], action_list,
                        self_state["state"], None if opp_state is None else opp_state["state"], seed, crn=1)
                legal_actions = list(actions)
                try:
                    probe(actions, seeds["selection"][0])
                except ValueError:
                    legal_actions = []
                    for action in actions:
                        try:
                            probe([action], seeds["selection"][0])
                            legal_actions.append(action)
                        except ValueError:
                            counters["refused_actions"] += 1
                            counters["refused_masked_candidate"] += 1
                            refusals.append(_refusal(identity, "masked_candidate", action,
                                                     "not legal in the restored true state"))
                    if outcome["executed_action"] not in legal_actions or not legal_actions:
                        counters["refused_decisions"] += 1
                        counters["refused_rollout_unavailable"] += 1
                        refusals.append(_refusal(identity, "rollout_unavailable", None,
                                                 "the executed action cannot be run from the restored state"))
                        continue
                rows_out = []
                for domain in ("selection", "judge"):
                    for seed_index, seed in enumerate(seeds[domain]):
                        record = probe(legal_actions, seed)
                        for a_index, action in enumerate(legal_actions):
                            for j in range(rollouts):
                                rows_out.append(dict(
                                    identity, action=action, seed_domain=domain,
                                    rollout_index=seed_index * rollouts + j,
                                    first_loss_seat=_first_loss_seat(record.loser[a_index][j]),
                                    first_loss_frame=int(record.first_loss_frame[a_index][j]),
                                    net_hp=float(record.net[a_index][j]),
                                    interval_end=INTERVAL_ENDS[record.end_kind[a_index][j]],
                                    prefix_history_id=legal["history_id"], prefix_state_id=legal["state_id"]))
                labels.extend(rows_out)
                counters["labeled"] += 1
                counters["branches"] += len(rows_out)
                summaries.append(decision_summary(rows_out, outcome["executed_action"]))
            finally:
                engine.probe_free(handle)
    coverage = {"horizon": horizon, "rollouts": rollouts, "candidates": list(candidates),
                "by_family_stratum": {f"{f}/{st}": c for (f, st), c in sorted(cov.items())}}
    return {"labels": labels, "refusals": refusals, "summaries": summaries, "coverage": coverage}


def _domain_means(labels, domain):
    sums, counts = {}, {}
    for label in labels:
        if label["seed_domain"] != domain:
            continue
        sums[label["action"]] = sums.get(label["action"], 0.0) + label["net_hp"]
        counts[label["action"]] = counts.get(label["action"], 0) + 1
    return {a: sums[a] / counts[a] for a in sums}


def decision_summary(labels, executed):
    """The best tested action is the one with the highest mean net HP on the selection domain (ties go to the
    executed action, then the smaller macro id). Its gain over the executed action is the mean paired difference on
    the judge domain, whatever its sign. Judge returns never choose the action; selection returns never score it."""
    selection = _domain_means(labels, "selection")
    judge = _domain_means(labels, "judge")
    if executed not in selection or executed not in judge:
        raise ManifestRefused("the executed action has no branch in both seed domains")
    best = sorted(selection, key=lambda a: (-selection[a], a != executed, a))[0]
    by_rollout = {}
    for label in labels:
        if label["seed_domain"] == "judge":
            by_rollout.setdefault(label["rollout_index"], {})[label["action"]] = label["net_hp"]
    diffs = [r[best] - r[executed] for r in by_rollout.values() if best in r and executed in r]
    if not diffs:
        raise ManifestRefused("no judge rollout holds both the best action and the executed action")
    first = labels[0]
    return {**{k: first[k] for k in IDENTITY}, "executed_action": executed, "best_action": best,
            "selection_means": {str(a): round(v, 6) for a, v in sorted(selection.items())},
            "judge_means": {str(a): round(v, 6) for a, v in sorted(judge.items())},
            "gain_judge": round(sum(diffs) / len(diffs), 6), "gain_rollouts": len(diffs)}


def check_branches(labels, rows, *, candidates, seeds, rollouts, refusals=()):
    """Refuse a label set that is missing a branch, repeats one or joins one to the wrong decision. Every label
    must carry its decision's own prefix ids and an action from that decision's tested set; every (decision,
    action, domain, rollout) appears exactly once; a decision with labels has all of its actions in both domains
    (a refused action is a refusal row, not a gap)."""
    by_key = {}
    for row in rows:
        by_key[decision_key(*(row["legal_input"][k] for k in IDENTITY))] = row
    refused = {(decision_key(*(r[k] for k in IDENTITY)), r["action"]) for r in refusals}
    refused_decisions = {k for k, a in refused if a is None}
    seen = {}
    for label in labels:
        key = decision_key(*(label[k] for k in IDENTITY))
        row = by_key.get(key)
        if row is None:
            raise ManifestRefused(f"label for an unknown decision {key}")
        if (label["prefix_history_id"], label["prefix_state_id"]) != (row["legal_input"]["history_id"],
                                                                      row["legal_input"]["state_id"]):
            raise ManifestRefused(f"label misjoined: prefix ids differ from decision {key}")
        tested = _branch_actions(row["outcome"]["executed_action"], candidates)
        if label["action"] not in tested:
            raise ManifestRefused(f"label misjoined: action {label['action']} was not tested at {key}")
        domain_seeds = seeds.get(label["seed_domain"])
        if domain_seeds is None or not 0 <= label["rollout_index"] < rollouts * len(domain_seeds):
            raise ManifestRefused(f"label outside the declared seed domains at {key}")
        cell = (key, label["action"], label["seed_domain"], label["rollout_index"])
        if cell in seen:
            raise ManifestRefused(f"duplicate branch {cell}")
        seen[cell] = True
    for key in {k for k, *_ in seen}:
        row = by_key[key]
        for action in _branch_actions(row["outcome"]["executed_action"], candidates):
            if (key, action) in refused:
                continue
            for domain, values in seeds.items():
                for index in range(rollouts * len(values)):
                    if (key, action, domain, index) not in seen:
                        raise ManifestRefused(f"missing branch {(key, action, domain, index)}")
    for key in by_key:
        if not any(k == key for k, *_ in seen) and key not in refused_decisions \
                and by_key[key]["legal_input"]["search_status"] != "no_candidates":
            raise ManifestRefused(f"decision {key} has neither labels nor a refusal")
    return True


def sample_quota(rows, quota):
    """At most `quota` searched decisions per stratum from one game's extracted rows, chosen by the lowest sha256 of
    the decision key: deterministic, independent of the outcome and of the labels. A `k = 0` warm-up row is never
    sampled (it has nothing to label); the caller counts them."""
    by_stratum = {}
    for row in rows:
        if row["legal_input"]["search_status"] == "ok":
            by_stratum.setdefault(row["legal_input"]["stratum"], []).append(row)
    kept = []
    for stratum in sorted(by_stratum):
        ordered = sorted(by_stratum[stratum], key=lambda r: hashlib.sha256(
            decision_key(*(r["legal_input"][k] for k in IDENTITY)).encode()).hexdigest())
        kept.extend(ordered[:quota])
    return sorted(kept, key=lambda r: (r["legal_input"]["round_index"], r["legal_input"]["decision_tick"]))


def paired_gains(labels, executed, domain):
    """Mean paired net-HP difference of every tested non-executed action over the executed one, on one seed domain
    (rollouts are paired by index: the actions share a rollout stream)."""
    by_rollout = {}
    for label in labels:
        if label["seed_domain"] == domain:
            by_rollout.setdefault(label["rollout_index"], {})[label["action"]] = label["net_hp"]
    gains = {}
    actions = {a for r in by_rollout.values() for a in r} - {executed}
    for action in sorted(actions):
        diffs = [r[action] - r[executed] for r in by_rollout.values() if action in r and executed in r]
        if diffs:
            gains[str(action)] = sum(diffs) / len(diffs)
    return gains


def _realized_net(frames, tick, horizon, seat):
    """Net HP the recorded game realised from the decision frame over the same interval a branch covers: to the
    horizon or the round's last frame. Dealt minus taken, the sign of `net_hp`."""
    me, opp = ("P1", "P2") if seat == 0 else ("P2", "P1")
    end = min(tick + horizon, len(frames) - 1)
    return float((frames[tick][opp]["hp"] - frames[end][opp]["hp"]) - (frames[tick][me]["hp"] - frames[end][me]["hp"]))


def build_table(directory, *, family, split, candidates, seeds, rollouts=4, horizon=64, keep=None, engine=None,
                quota=None):
    """The decision table tools/threat_score.py reads, for one capture: legal features (with the v8 read block at
    the same delayed index), the ship's candidates, the paired selection and judge gains of every tested action,
    and the continuation-fidelity pair. `keep(row)` limits the decisions. Returns {"rows", "refusals", "coverage",
    "eligible", "refused"}; refusals are rows, never gaps."""
    from bridge import fice
    from tools import teacher_probe as tpr
    from tools.read_block_logs import c_block
    from tools.threat_score import legal_features
    engine = engine or fice.Engine()
    directory, capture = load_capture(directory)
    result = extract_game(directory, engine=engine)
    wanted = [r for r in result["rows"] if keep is None or keep(r)]
    warmup = sum(1 for r in wanted if r["legal_input"]["search_status"] in ("no_candidates", "substituted"))
    if quota is not None:
        wanted = sample_quota(wanted, quota)
    branches = generate_branches(directory, {"rows": wanted, "coverage": result["coverage"]}, family=family,
                                 candidates=candidates, seeds=seeds, rollouts=rollouts, horizon=horizon,
                                 engine=engine)
    check_branches(branches["labels"], wanted, candidates=candidates, seeds=seeds, rollouts=rollouts,
                   refusals=branches["refusals"])
    trace = tpr._read_json(directory / capture["files"]["sim_trace"])
    blocks = {(r, t): block for r, t, block in c_block(engine, trace["rounds"], int(capture["delay"]),
                                                       int(capture["seat"]))}
    by_decision = {}
    for label in branches["labels"]:
        by_decision.setdefault(decision_key(*(label[k] for k in IDENTITY)), []).append(label)
    rows = []
    for row in wanted:
        legal, outcome = row["legal_input"], row["outcome"]
        key = decision_key(*(legal[k] for k in IDENTITY))
        labels = by_decision.get(key)
        if not labels:
            continue
        executed = outcome["executed_action"]
        summary = decision_summary(labels, executed)
        own = [l["net_hp"] for l in labels if l["action"] == executed]
        rows.append({
            "game_id": legal["game_id"], "family": family, "split": split, "seat": legal["seat"],
            "round_index": legal["round_index"], "decision_tick": legal["decision_tick"], "stratum": legal["stratum"],
            "features": legal_features(legal, blocks[(legal["round_index"], legal["decision_tick"])]),
            "mask": legal["mask"], "executed_action": executed, "ship_candidates": legal["candidate_ids"],
            "tested": sorted({l["action"] for l in labels}),
            "sel_gain": paired_gains(labels, executed, "selection"),
            "judge_gain": paired_gains(labels, executed, "judge"),
            "best_action": summary["best_action"], "branch_net": sum(own) / len(own),
            "realized_net": _realized_net(trace["rounds"][legal["round_index"]], legal["decision_tick"], horizon,
                                          int(capture["seat"]))})
    refused = len({decision_key(*(r[k] for k in IDENTITY)) for r in branches["refusals"] if r["action"] is None})
    return {"rows": rows, "refusals": branches["refusals"], "coverage": branches["coverage"],
            "eligible": len(wanted), "refused": refused, "warmup_not_sampled": warmup}


# ---------------------------------------------------------------------------
# Task 15.3a.6a. Driver helpers: the job list, each capture's capture.json, tables from the manifest, the merge.
# ---------------------------------------------------------------------------

def game_jobs(document, smoke=False):
    """One row per game: id, family, split, seat, seed and the opponent weights (None for a bot). In smoke mode,
    the first game of every family (seat 0, the first seed)."""
    families = {f["id"]: f for f in document["families"]}
    seen, jobs = set(), []
    for game in document["games"]:
        family = families[game["family"]]
        if smoke:
            if game["family"] in seen:
                continue
            seen.add(game["family"])
        opp = family["opponent"]
        jobs.append({"game_id": game["game_id"], "family": game["family"], "split": family["split"],
                     "seat": game["seat"], "seed": game["seed"],
                     "opponent": opp.get("weights") if opp["kind"] == "checkpoint" else None})
    return jobs


def capture_record(document, game_id):
    """The capture.json for one planned game."""
    game = next(g for g in document["games"] if g["game_id"] == game_id)
    family = next(f for f in document["families"] if f["id"] == game["family"])
    backend, actor = document["backend"], document["actor"]
    opp = family["opponent"]
    if opp["kind"] != "checkpoint":
        raise ManifestRefused("the measured run has checkpoint opponents only")
    k, n, h = (int(x) for x in backend["search"].split(","))
    return {"format": "threat-capture-v1", "game_id": game_id, "seed": game["seed"], "seat": game["seat"],
            "characters": ["ZEN", "ZEN"], "rounds": backend["rounds"], "round_frames": backend["round_frames"],
            "delay": backend["delay"], "action_repeat": backend["action_repeat"],
            "checkpoint": {"path": actor["weights"], "sha256": actor["weights_sha256"]},
            "opponent": {"kind": "checkpoint", "path": opp["weights"], "sha256": opp["weights_sha256"]},
            "search": {"k": k, "n": n, "h": h, "honest": backend["honest"], "threads": backend["search_threads"],
                       "lead": backend["search_lead"], "seed": game["seed"]},
            "files": {"sim_trace": "sim_trace.json.gz"}}


def merge_tables(directory, out):
    """Concatenate the per-capture tables in `directory` (name.jsonl with name.meta.json beside it) into `out`."""
    directory, out = Path(directory), Path(out)
    if out.exists():
        raise ManifestRefused(f"{out} already exists")
    eligible = refused = warmup = rows = 0
    lines = []
    for table in sorted(directory.glob("*.jsonl")):
        meta = json.loads(table.with_suffix(".meta.json").read_text(encoding="utf-8"))
        eligible += meta["eligible"]
        refused += meta["refused"]
        warmup += meta.get("warmup_not_sampled", 0)
        for line in table.read_text(encoding="utf-8").splitlines():
            if line:
                lines.append(line)
                rows += 1
    out.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return {"rows": rows, "eligible": eligible, "refused": refused, "warmup_not_sampled": warmup,
            "refused_fraction": (refused / eligible) if eligible else None}


def write_branches(result, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name in ("labels", "refusals", "summaries"):
        text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in result[name])
        (out / f"branch_{name}.jsonl").write_text(text, encoding="utf-8")
    (out / "branch_coverage.json").write_text(json.dumps(result["coverage"], indent=1, sort_keys=True) + "\n",
                                              encoding="utf-8")


def validate(document, root=ROOT, launch=False):
    """Returns the NOT READY reasons ([] when ready). Raises ManifestRefused on any refusal."""
    if not isinstance(document, dict):
        raise ManifestRefused("manifest is not an object")
    _refuse_blackmamba(document, blackmamba_hashes(root))
    _object(document, TOP_KEYS, "manifest", optional=OPTIONAL_TOP)
    if document["schema_version"] != SCHEMA_VERSION or document["kind"] != KIND:
        raise ManifestRefused("schema_version/kind do not name threat_probe schema 1")
    fabricated = _bool(document["fabricated"], "fabricated")
    if document["games_played"] is not False:
        raise ManifestRefused("a manifest is a plan: games_played must be false")
    _check_code_pin(document["code_pin"], launch=launch)
    _check_backend(document["backend"])
    _check_actor(document["actor"], fabricated)
    families, open_choices = _check_families(document["families"], fabricated)
    games_ids, _ = _check_games(document["games"], families, document["backend"])
    _check_candidates(document["candidates"])
    strata = _check_strata(document["strata"])
    _object(document["quota"], QUOTA_KEYS, "quota")
    if _int(document["quota"]["per_stratum_per_game"], "quota.per_stratum_per_game") < 1:
        raise ManifestRefused("quota.per_stratum_per_game must be positive")
    horizons = _object(document["horizons"], HORIZON_KEYS, "horizons")
    if _int(horizons["branch"], "horizons.branch") not in BRANCH_HORIZONS or horizons["branch"] < 32:
        raise ManifestRefused("horizons.branch must be a frozen probe budget (16, 32 or 64) of at least 32")
    if sorted(_list(horizons["damage"], "horizons.damage")) != [8, 16, 32]:
        raise ManifestRefused("horizons.damage must be 8, 16 and 32")
    _check_seeds(document["seeds"])
    _check_records(document["decision_identity"], document["records"])
    thresholds = _object(document["thresholds"], THRESHOLD_KEYS, "thresholds")
    for key in THRESHOLD_KEYS:
        if _number(thresholds[key], f"thresholds.{key}") < 0:
            raise ManifestRefused(f"thresholds.{key} must be nonnegative")
    if __package__:
        from .threat_score import check_scoring
    else:
        from tools.threat_score import check_scoring
    check_scoring(document["scoring"], [c["macro"] for c in document["candidates"]])
    _list(document["outputs"], "outputs")
    for rel in document["outputs"]:
        if safe_path(rel, root).exists():
            raise ManifestRefused(f"output already exists: {rel}")
    if "decisions" in document:
        by_id = {g["game_id"]: g for g in document["games"]}
        _check_decisions(document["decisions"], by_id, strata)
    reasons = []
    if fabricated:
        reasons.append("fabricated values")
    reasons += [f"open choice: family {fid} opponent" for fid in open_choices]
    if launch and reasons:
        raise ManifestRefused("not launchable: " + "; ".join(reasons))
    return reasons


def dry_run(document, root=ROOT):
    """Deterministic plan text from a validated manifest. Opens no engine and plays no game."""
    reasons = validate(document, root)
    canonical = json.dumps(document, sort_keys=True, separators=(",", ":"))
    families = {f["id"]: f for f in document["families"]}
    quota = document["quota"]["per_stratum_per_game"]
    strata = [s["id"] for s in document["strata"]]
    splits = {}
    for split in SPLITS:
        games = sorted(g["game_id"] for g in document["games"] if families[g["family"]]["split"] == split)
        splits[split] = {
            "families": sorted(f for f, v in families.items() if v["split"] == split),
            "games": games,
            "planned_decision_slots": len(games) * len(strata) * quota,
        }
    return {
        "manifest_sha256": hashlib.sha256(canonical.encode()).hexdigest(),
        "state": "NOT READY" if reasons else "READY",
        "not_ready_reasons": reasons,
        "launchable": False if reasons else True,
        "games_played": False,
        "backend": document["backend"],
        "candidates": [{"id": c["id"], "macro": c["macro"]} for c in document["candidates"]],
        "strata": strata,
        "horizons": document["horizons"],
        "seed_domains": {k: sorted(document["seeds"][k]) for k in ("selection", "judge")},
        "decision_identity": list(IDENTITY),
        "records": {name: document["records"][name]["fields"] for name in RECORD_NAMES},
        "splits": splits,
    }


def render(plan):
    lines = [f"{plan['state']}  manifest {plan['manifest_sha256'][:16]}  games_played false"]
    for reason in plan["not_ready_reasons"]:
        lines.append(f"  not ready: {reason}")
    lines.append("candidates: " + ", ".join(f"{c['id']}={c['macro']}" for c in plan["candidates"]))
    lines.append("strata: " + ", ".join(plan["strata"]))
    for split, info in plan["splits"].items():
        lines.append(f"{split}: families {','.join(info['families'])}; {len(info['games'])} games; "
                     f"{info['planned_decision_slots']} decision slots")
        lines.extend(f"  {gid}" for gid in info["games"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate")
    v.add_argument("manifest")
    v.add_argument("--launch", action="store_true")
    d = sub.add_parser("dry-run")
    d.add_argument("manifest")
    e = sub.add_parser("extract", help="decision rows from one simulator capture (needs the engine library)")
    e.add_argument("capture")
    e.add_argument("--out", required=True)
    b = sub.add_parser("branches", help="paired branch labels for one capture (needs the engine library)")
    b.add_argument("capture")
    b.add_argument("--out", required=True)
    b.add_argument("--family", required=True)
    b.add_argument("--candidates", required=True, help="comma-separated macro ids tried besides the executed action")
    b.add_argument("--selection-seeds", required=True)
    b.add_argument("--judge-seeds", required=True)
    b.add_argument("--rollouts", type=int, default=4)
    b.add_argument("--horizon", type=int, default=64)
    t = sub.add_parser("tables", help="decision-table rows for one capture (needs the engine library)")
    t.add_argument("capture")
    t.add_argument("--out", required=True, help="a new .jsonl file")
    t.add_argument("--manifest", help="take family, split, candidates, seeds, horizon and quota from this manifest")
    t.add_argument("--quota", type=int, default=None, help="decisions per stratum per game (default: the manifest's)")
    t.add_argument("--family")
    t.add_argument("--split", choices=("fitting", "calibration", "evaluation"))
    t.add_argument("--candidates")
    t.add_argument("--selection-seeds")
    t.add_argument("--judge-seeds")
    t.add_argument("--rollouts", type=int, default=4)
    t.add_argument("--horizon", type=int, default=64)
    j = sub.add_parser("jobs", help="the planned games of a manifest, one tab-separated line each")
    j.add_argument("manifest")
    j.add_argument("--smoke", action="store_true")
    c = sub.add_parser("capture-json", help="write capture.json for one planned game")
    c.add_argument("manifest")
    c.add_argument("game_id")
    c.add_argument("--out", required=True)
    m = sub.add_parser("merge-tables", help="concatenate per-capture tables and report the refused fraction")
    m.add_argument("directory")
    m.add_argument("--out", required=True)
    r = sub.add_parser("repin", help="rewrite code_pin from the working tree (a fabricated example's convention)")
    r.add_argument("manifest")
    args = parser.parse_args(argv)
    if args.cmd == "extract":
        result = extract_game(args.capture)
        write_records(result, args.out)
        print(json.dumps(result["coverage"], sort_keys=True))
        return 0
    if args.cmd == "tables":
        out = Path(args.out)
        if out.exists():
            print(f"refused: {out} already exists", file=sys.stderr)
            return 1
        if args.manifest:
            document = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
            game_id = json.loads((Path(args.capture) / "capture.json").read_text(encoding="utf-8"))["game_id"]
            job = next(j for j in game_jobs(document) if j["game_id"] == game_id)
            family, split = job["family"], job["split"]
            ids = [c["macro"] for c in document["candidates"]]
            seeds = {k: list(document["seeds"][k]) for k in ("selection", "judge")}
            horizon = document["horizons"]["branch"]
            quota = args.quota if args.quota is not None else document["quota"]["per_stratum_per_game"]
        else:
            if not (args.family and args.split and args.candidates and args.selection_seeds and args.judge_seeds):
                parser.error("tables needs --manifest, or --family --split --candidates and both seed lists")
            family, split, horizon, quota = args.family, args.split, args.horizon, args.quota
            ids = [int(x) for x in args.candidates.split(",")]
            seeds = {"selection": [int(x) for x in args.selection_seeds.split(",")],
                     "judge": [int(x) for x in args.judge_seeds.split(",")]}
        built = build_table(args.capture, family=family, split=split, candidates=ids, seeds=seeds,
                            rollouts=args.rollouts, horizon=horizon, quota=quota)
        out.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in built["rows"]), encoding="utf-8")
        summary = {"rows": len(built["rows"]), "eligible": built["eligible"], "refused": built["refused"],
                   "warmup_not_sampled": built["warmup_not_sampled"]}
        out.with_suffix(".meta.json").write_text(json.dumps(summary, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(summary))
        return 0
    if args.cmd == "jobs":
        document = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        for job in game_jobs(document, smoke=args.smoke):
            print("\t".join(str(job[k] if job[k] is not None else "-")
                            for k in ("game_id", "family", "split", "seat", "seed", "opponent")))
        return 0
    if args.cmd == "capture-json":
        document = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
        Path(args.out).write_text(json.dumps(capture_record(document, args.game_id), indent=1) + "\n",
                                  encoding="utf-8")
        return 0
    if args.cmd == "merge-tables":
        print(json.dumps(merge_tables(args.directory, args.out), sort_keys=True))
        return 0
    if args.cmd == "branches":
        def ints(text):
            return [int(part) for part in text.split(",")]
        seeds = {"selection": ints(args.selection_seeds), "judge": ints(args.judge_seeds)}
        result = extract_game(args.capture)
        branches = generate_branches(args.capture, result, family=args.family, candidates=ints(args.candidates),
                                     seeds=seeds, rollouts=args.rollouts, horizon=args.horizon)
        check_branches(branches["labels"], result["rows"], candidates=ints(args.candidates), seeds=seeds,
                       rollouts=args.rollouts, refusals=branches["refusals"])
        write_branches(branches, args.out)
        print(json.dumps(branches["coverage"], sort_keys=True))
        return 0
    document = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    if args.cmd == "repin":
        document["code_pin"] = current_pin()
        Path(args.manifest).write_text(json.dumps(document, indent=1) + "\n", encoding="utf-8")
        print(f"repinned {args.manifest} to {document['code_pin']['git']}")
        return 0
    try:
        if args.cmd == "validate":
            reasons = validate(document, launch=args.launch)
            print("valid" + (f" (not launchable: {'; '.join(reasons)})" if reasons else ""))
        else:
            sys.stdout.write(render(dry_run(document)))
    except ManifestRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
