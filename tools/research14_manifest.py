#!/usr/bin/env python3
"""Research line 14.0. Manifest, provenance and evaluation contract.

Schema 1 is the plan checked before 14.1a and 14.5a. It is not a general
experiment framework: the key set is closed, and later tickets add their
own fields here before launch. Hashes are recomputed from the files.
A name, a run id, or a hash that does not match the file is not approval.

M is the mean of each game's summed round HP margins. A match win is a
round majority. Draws are non-wins. Wilson intervals and seats stay
separate. A historical final-round W (`perf`) is not read as a win rate.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

if __package__:
    from .bridge_scoring import score_rounds
    from .eval_bridge import (
        abi_version, checkpoint_provenance, git_head, mean_interval,
        sha256_file, stat_block, wilson_interval,
    )
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from tools.bridge_scoring import score_rounds
    from tools.eval_bridge import (
        abi_version, checkpoint_provenance, git_head, mean_interval,
        sha256_file, stat_block, wilson_interval,
    )

ROOT = Path(__file__).resolve().parent.parent
SCHEMA_VERSION = 1
CONSUMERS = ("14.1a", "14.5a")
SPLITS = ("train", "calibration", "reserved")
OBS_SPEC = 3
OBS_SIZE = 264
DELAY = 14
CONTROLLER = "emitted_context_round_reset"
ENGINE_REL = "engine/fice.h"
CHECKSUMS = ROOT / "third_party" / "comp_ais.sha256"
DRY_RUN_PATH = ROOT / "eval" / "research" / "14.0" / "dry-run.json"
GIT_PIN = re.compile(r"^([0-9a-f]{40})(-dirty)?$")

# The ship execution recorded from the bridge defaults and the completed
# 13.2 fingerprint. This module does not play a game to rediscover them.
SHIP_WEIGHTS = "eval/bridge_checkpoints/s41c-ctl-d14-s101/0000000099614720.bin"
SHIP_PARENT = "eval/bridge_checkpoints/s39d-gen2-d14-s77/0000000299892736.bin"
DRY_OPPONENTS = (
    ("eval/bridge_checkpoints/s40a2-exp-picksearch-frompick-s99/0000000099614720.bin", "train"),
    ("eval/bridge_checkpoints/s32-exp-ship-s94/0000000099614720.bin", "reserved"),
)
PLAN_OUTPUTS = (
    "eval/research/14.0/planned/corpus.json",
    "eval/research/14.0/planned/coverage.json",
)
PLAN_SEEDS = (14011, 14012)

SCORING = {
    "M": "mean_hp_diff_sum",
    "match_win": "round_majority",
    "draws": "non_wins",
    "interval": "wilson",
    "seats": "separate",
    "historical_W": "not_a_match_win",
}
TOP_KEYS = (
    "schema_version", "consumer", "games_played", "code_pin", "checkpoint",
    "opponents", "source_games", "contract", "games", "outputs", "scoring",
)
CODE_PIN_KEYS = ("git", "engine", "engine_sha256", "abi")
CHECKPOINT_KEYS = (
    "weights", "weights_sha256", "sidecar", "sidecar_sha256", "lineage", "execution",
)
LINEAGE_REQUIRED = ("run_id", "step", "commit")
PARENT_KEYS = (
    "weights", "weights_sha256", "sidecar", "sidecar_sha256", "run_id", "step", "commit",
)
OPPONENT_KEYS = ("identity", "lineage", "split")
IDENTITY_KEYS = (
    "weights", "weights_sha256", "sidecar", "sidecar_sha256",
    "sampling", "obs_spec", "obs_size", "abi",
)
EXECUTION_KEYS = (
    "c1", "c2", "rounds", "round_frames", "delay", "action_repeat",
    "policy_cadence", "input_sync", "search", "honest", "search_threads",
    "search_lead", "sampling", "obs_spec", "obs_size", "abi",
    "hidden_size", "num_layers", "act_sizes",
)
CONTRACT_KEYS = (
    "obs_spec", "obs_size", "delay", "action_repeat", "policy_cadence", "controller",
)
SOURCE_KEYS = ("id", "split", "opponent_sha256")
GAMES_KEYS = ("seeds", "seats", "count_per_seat")


class ManifestRefused(ValueError):
    """The plan is missing provenance or fails an identity check."""


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield from _strings(key)
            yield from _strings(item)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)


def blackmamba_hashes(root=ROOT):
    """Published BlackMamba jar and data hashes. Refusal is by identity."""
    path = root / "third_party" / "comp_ais.sha256"
    found = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, rel = line.split(None, 1)
        if "blackmamba" in rel.lower():
            found.add(digest.lower())
    if not found:
        raise ManifestRefused(f"no BlackMamba checksums in {path}")
    return found


def _refuse_blackmamba(document, hashes):
    for text in _strings(document):
        if "blackmamba" in text.lower():
            raise ManifestRefused(f"BlackMamba development input refused: {text}")
        folded = text.lower()
        if len(folded) == 64 and folded in hashes and all(c in "0123456789abcdef" for c in folded):
            raise ManifestRefused("BlackMamba development input refused: checksum identity")


def _object(value, required, where, optional=()):
    if not isinstance(value, dict):
        raise ManifestRefused(f"missing required provenance: {where}")
    for key in required:
        if key not in value:
            raise ManifestRefused(f"missing required provenance: {where}.{key}")
    allowed = set(required) | set(optional)
    for key in value:
        if key not in allowed:
            raise ManifestRefused(f"unknown field {where}.{key}")
    return value


def _int(value, where):
    if isinstance(value, bool) or not isinstance(value, int):
        raise ManifestRefused(f"missing required provenance: {where}")
    return value


def _text(value, where):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ManifestRefused(f"missing required provenance: {where}")
    return value


def _hash(value, where):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ManifestRefused(f"missing required provenance: {where}")
    return value


def safe_path(rel, root=ROOT):
    """A repo-relative path with no parent segments."""
    if not isinstance(rel, str) or not rel or rel.startswith(("/", "\\")) or "\\" in rel:
        raise ManifestRefused(f"path must be repo-relative: {rel!r}")
    parts = Path(rel).parts
    if not parts or ".." in parts or rel.endswith("/"):
        raise ManifestRefused(f"path must be repo-relative: {rel!r}")
    return root.joinpath(*parts)


def _git_commit_exists(sha):
    proc = subprocess.run(
        ["git", "cat-file", "-e", f"{sha}^{{commit}}"],
        cwd=ROOT, capture_output=True, text=True,
    )
    return proc.returncode == 0


def _read_sidecar(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestRefused(f"sidecar {path} is not readable JSON") from exc
    if not isinstance(data, dict):
        raise ManifestRefused(f"sidecar {path} is not an object")
    return data


def prove_weights(rel):
    """Recompute checkpoint and sidecar hashes. The declared name is not enough."""
    path = safe_path(rel)
    if not path.is_file():
        raise ManifestRefused(f"missing artifact {rel}")
    try:
        loaded = checkpoint_provenance(str(path))
    except (OSError, ValueError) as exc:
        raise ManifestRefused(f"artifact identity refused for {rel}: {exc}") from exc
    digest = sha256_file(path)
    if digest != loaded["weights_sha256"]:
        raise ManifestRefused(f"checkpoint hash does not match {rel}")
    side = Path(loaded["sidecar"])
    return loaded, _read_sidecar(side), digest


def _identity_matches(loaded, sidecar, claimed, where):
    _hash(claimed["weights_sha256"], f"{where}.weights_sha256")
    _hash(claimed["sidecar_sha256"], f"{where}.sidecar_sha256")
    if claimed["weights_sha256"] != loaded["weights_sha256"]:
        raise ManifestRefused(f"checkpoint hash does not match {claimed['weights']}")
    side = safe_path(claimed["sidecar"]).resolve()
    if side != Path(loaded["sidecar"]).resolve():
        raise ManifestRefused(f"sidecar path does not match {claimed['weights']}")
    if claimed["sidecar_sha256"] != loaded["sidecar_sha256"]:
        raise ManifestRefused(f"sidecar hash does not match {claimed['sidecar']}")
    if claimed["sampling"] != sidecar["sampling"] or claimed["sampling"] != loaded["decoding"]:
        raise ManifestRefused(f"sampling does not match sidecar {claimed['sidecar']}")
    for key in ("obs_spec", "obs_size", "abi"):
        if claimed[key] != sidecar[key]:
            raise ManifestRefused(f"{key} does not match sidecar {claimed['sidecar']}")
    if claimed["obs_spec"] != OBS_SPEC or claimed["obs_size"] != OBS_SIZE:
        raise ManifestRefused(f"{where} is outside the delay-14 obs v3 contract")
    if claimed["abi"] != loaded["abi"]:
        raise ManifestRefused(f"abi does not match sidecar {claimed['sidecar']}")


def _lineage_fields(sidecar, lineage, where):
    _text(lineage["run_id"], f"{where}.run_id")
    _text(lineage["commit"], f"{where}.commit")
    step = _int(lineage["step"], f"{where}.step")
    if lineage["run_id"] != sidecar.get("run_id") or lineage["commit"] != sidecar.get("commit"):
        raise ManifestRefused(f"lineage does not match sidecar at {where}")
    if step != sidecar.get("global_step"):
        raise ManifestRefused(f"lineage step does not match sidecar at {where}")


def _lineage_matches(sidecar, lineage, where):
    _object(lineage, LINEAGE_REQUIRED, where, optional=("parent",))
    _lineage_fields(sidecar, lineage, where)
    if "parent" not in lineage:
        return
    parent = lineage["parent"]
    if not isinstance(parent, dict):
        raise ManifestRefused(
            f"artifact identity required; a parent name is not approval: {where}.parent"
        )
    _object(parent, PARENT_KEYS, f"{where}.parent")
    loaded, side, _digest = prove_weights(parent["weights"])
    claimed = {
        "weights": parent["weights"],
        "weights_sha256": parent["weights_sha256"],
        "sidecar": parent["sidecar"],
        "sidecar_sha256": parent["sidecar_sha256"],
        "sampling": side["sampling"],
        "obs_spec": side["obs_spec"],
        "obs_size": side["obs_size"],
        "abi": side["abi"],
    }
    _identity_matches(loaded, side, claimed, f"{where}.parent")
    _lineage_fields(side, parent, f"{where}.parent")


def _check_code_pin(pin, launch=False):
    _object(pin, CODE_PIN_KEYS, "code_pin")
    if pin["engine"] != ENGINE_REL:
        raise ManifestRefused("code_pin.engine must be engine/fice.h")
    match = GIT_PIN.fullmatch(pin["git"])
    if not match or not _git_commit_exists(match.group(1)):
        raise ManifestRefused("code_pin.git is not a commit in this repository")
    if launch and match.group(2):
        raise ManifestRefused("a launch manifest needs a clean commit")
    engine = safe_path(ENGINE_REL)
    _hash(pin["engine_sha256"], "code_pin.engine_sha256")
    if pin["engine_sha256"] != sha256_file(engine):
        raise ManifestRefused("code_pin.engine_sha256 does not match engine/fice.h")
    abi = _int(pin["abi"], "code_pin.abi")
    if abi != abi_version():
        raise ManifestRefused("code_pin.abi does not match engine/fice.h")


def _check_execution(execution, sidecar, contract):
    _object(execution, EXECUTION_KEYS, "checkpoint.execution")
    _text(execution["c1"], "checkpoint.execution.c1")
    _text(execution["c2"], "checkpoint.execution.c2")
    for key in ("rounds", "round_frames", "action_repeat", "hidden_size", "num_layers"):
        if _int(execution[key], f"checkpoint.execution.{key}") < 1:
            raise ManifestRefused(f"checkpoint.execution.{key} must be positive")
    if execution["delay"] != DELAY or execution["obs_spec"] != OBS_SPEC or execution["obs_size"] != OBS_SIZE:
        raise ManifestRefused("execution is outside the delay-14 obs v3 contract")
    if execution["policy_cadence"] not in ("frame", "decision"):
        raise ManifestRefused("checkpoint.execution.policy_cadence must be frame or decision")
    if not isinstance(execution["input_sync"], bool):
        raise ManifestRefused("missing required provenance: checkpoint.execution.input_sync")
    search = execution["search"]
    if search is None:
        for key in ("honest", "search_threads", "search_lead"):
            if execution[key] is not None:
                raise ManifestRefused(f"checkpoint.execution.{key} requires search")
    else:
        _text(search, "checkpoint.execution.search")
        if _int(execution["honest"], "checkpoint.execution.honest") < 1:
            raise ManifestRefused("checkpoint.execution.honest must be positive")
        if _int(execution["search_threads"], "checkpoint.execution.search_threads") < 1:
            raise ManifestRefused("checkpoint.execution.search_threads must be positive")
        if _int(execution["search_lead"], "checkpoint.execution.search_lead") < 0:
            raise ManifestRefused("checkpoint.execution.search_lead must be nonnegative")
    if execution["sampling"] not in ("sample", "argmax"):
        raise ManifestRefused("checkpoint.execution.sampling must be sample or argmax")
    act = execution["act_sizes"]
    if (not isinstance(act, list) or len(act) != 1 or isinstance(act[0], bool) or not isinstance(act[0], int)):
        raise ManifestRefused("checkpoint.execution.act_sizes must be one integer")
    for key in ("sampling", "obs_spec", "obs_size", "abi", "hidden_size", "num_layers", "act_sizes"):
        if execution[key] != sidecar[key]:
            raise ManifestRefused(f"checkpoint.execution.{key} does not match the sidecar")
    for key in CONTRACT_KEYS:
        if key == "controller":
            continue
        if contract[key] != execution[key]:
            raise ManifestRefused(f"contract.{key} does not match checkpoint.execution.{key}")


def _check_contract(contract):
    _object(contract, CONTRACT_KEYS, "contract")
    if contract["controller"] != CONTROLLER:
        raise ManifestRefused(
            "contract.controller must be emitted_context_round_reset "
            "(obs v3 entries 213-263, cleared on round reset)"
        )
    if contract["obs_spec"] != OBS_SPEC or contract["obs_size"] != OBS_SIZE or contract["delay"] != DELAY:
        raise ManifestRefused("contract is outside the delay-14 obs v3 contract")


def _check_games(games):
    _object(games, GAMES_KEYS, "games")
    seeds = games["seeds"]
    if not isinstance(seeds, list) or not seeds:
        raise ManifestRefused("missing required provenance: games.seeds")
    seen = set()
    for index, seed in enumerate(seeds):
        number = _int(seed, f"games.seeds[{index}]")
        if number < 0:
            raise ManifestRefused(f"games.seeds[{index}] must be nonnegative")
        if number in seen:
            raise ManifestRefused(f"duplicate game seed {number}")
        seen.add(number)
    seats = games["seats"]
    if not isinstance(seats, list) or not seats:
        raise ManifestRefused("missing required provenance: games.seats")
    seen_seats = set()
    for index, seat in enumerate(seats):
        number = _int(seat, f"games.seats[{index}]")
        if number not in (0, 1):
            raise ManifestRefused(f"games.seats[{index}] must be 0 or 1")
        if number in seen_seats:
            raise ManifestRefused(f"duplicate seat {number}")
        seen_seats.add(number)
    count = _int(games["count_per_seat"], "games.count_per_seat")
    if count != len(seeds):
        raise ManifestRefused("games.count_per_seat does not match the seed list")


def _check_outputs(outputs, root):
    if not isinstance(outputs, list) or not outputs:
        raise ManifestRefused("missing required provenance: outputs")
    seen = set()
    for rel in outputs:
        path = safe_path(rel, root)
        key = path.resolve()
        if key in seen:
            raise ManifestRefused(f"duplicate output: {rel}")
        seen.add(key)
        if path.exists():
            raise ManifestRefused(f"output already exists: {rel}")


def _check_sources(source_games, opponents):
    if not isinstance(source_games, list) or not source_games:
        raise ManifestRefused("missing required provenance: source_games")
    by_hash = {}
    for index, opponent in enumerate(opponents):
        digest = opponent["identity"]["weights_sha256"]
        if digest in by_hash:
            raise ManifestRefused(f"duplicate opponent identity {digest}")
        by_hash[digest] = opponent["split"]
    seen = {}
    for index, game in enumerate(source_games):
        _object(game, SOURCE_KEYS, f"source_games[{index}]")
        source_id = _text(game["id"], f"source_games[{index}].id")
        split = game["split"]
        if split not in SPLITS:
            raise ManifestRefused(f"source_games[{index}].split is not train, calibration, or reserved")
        digest = _hash(game["opponent_sha256"], f"source_games[{index}].opponent_sha256")
        if digest not in by_hash:
            raise ManifestRefused(
                f"source game {source_id} names an opponent hash that was not approved"
            )
        if by_hash[digest] != split:
            raise ManifestRefused(
                f"train/reserved source overlap: {source_id} split {split} "
                f"does not match opponent split {by_hash[digest]}"
            )
        if source_id in seen and seen[source_id] != split:
            raise ManifestRefused(f"train/reserved source overlap: {source_id}")
        if source_id in seen:
            raise ManifestRefused(f"duplicate source game: {source_id}")
        seen[source_id] = split


def _check_checkpoint(checkpoint, where, contract, pin_abi):
    checkpoint = _object(checkpoint, CHECKPOINT_KEYS, where)
    loaded, sidecar, _digest = prove_weights(checkpoint["weights"])
    claimed = {
        "weights": checkpoint["weights"],
        "weights_sha256": checkpoint["weights_sha256"],
        "sidecar": checkpoint["sidecar"],
        "sidecar_sha256": checkpoint["sidecar_sha256"],
        "sampling": sidecar["sampling"],
        "obs_spec": sidecar["obs_spec"],
        "obs_size": sidecar["obs_size"],
        "abi": sidecar["abi"],
    }
    _identity_matches(loaded, sidecar, claimed, where)
    _lineage_matches(sidecar, checkpoint["lineage"], f"{where}.lineage")
    _check_execution(checkpoint["execution"], sidecar, contract)
    if checkpoint["execution"]["abi"] != pin_abi:
        raise ManifestRefused(f"{where} abi does not match code_pin.abi")
    return checkpoint


def validate(document, root=ROOT, launch=False):
    """Return the document when schema 1 provenance holds.

    `launch` refuses a `-dirty` code pin. A diagnostic dry-run may keep one.
    `source_checkpoints`, when present, is the extra proven sources 14.1a
    captures beside `checkpoint`. The opponent split is this document's.
    """
    if not isinstance(document, dict):
        raise ManifestRefused("missing required provenance: manifest")
    _refuse_blackmamba(document, blackmamba_hashes(root))
    optional = ["source_checkpoints"]
    if isinstance(document, dict) and document.get("consumer") == "14.5a":
        optional.append("population")
    _object(document, TOP_KEYS, "manifest", optional=tuple(optional))
    if document["schema_version"] != SCHEMA_VERSION:
        raise ManifestRefused("schema_version must be 1")
    if document["consumer"] not in CONSUMERS:
        raise ManifestRefused("consumer must be 14.1a or 14.5a")
    if document["games_played"] is not False:
        raise ManifestRefused("games_played must be false; this manifest stores no results")
    if document["scoring"] != SCORING:
        raise ManifestRefused("scoring contract was changed; historical W is not a match win")
    _check_code_pin(document["code_pin"], launch=launch)
    _check_contract(document["contract"])
    _check_checkpoint(
        document["checkpoint"], "checkpoint", document["contract"], document["code_pin"]["abi"],
    )
    extras = document.get("source_checkpoints", [])
    if not isinstance(extras, list):
        raise ManifestRefused("source_checkpoints must be a list of proven checkpoints")
    for index, extra in enumerate(extras):
        _check_checkpoint(
            extra, f"source_checkpoints[{index}]", document["contract"], document["code_pin"]["abi"],
        )
    opponents = document["opponents"]
    if not isinstance(opponents, list) or not opponents:
        raise ManifestRefused("missing required provenance: opponents")
    checked = []
    for index, opponent in enumerate(opponents):
        _object(opponent, OPPONENT_KEYS, f"opponents[{index}]")
        if opponent["split"] not in SPLITS:
            raise ManifestRefused(f"opponents[{index}].split is not train, calibration, or reserved")
        identity = _object(opponent["identity"], IDENTITY_KEYS, f"opponents[{index}].identity")
        opp_loaded, opp_side, _opp_digest = prove_weights(identity["weights"])
        _identity_matches(opp_loaded, opp_side, identity, f"opponents[{index}].identity")
        _lineage_matches(opp_side, opponent["lineage"], f"opponents[{index}].lineage")
        checked.append(opponent)
    _check_sources(document["source_games"], checked)
    _check_games(document["games"])
    _check_outputs(document["outputs"], root)
    if document["consumer"] == "14.5a" and "population" in document:
        from tools.research14_population import validate_population
        validate_population(document["population"])
    return document


def validate_path(path, root=ROOT, launch=False):
    file_path = Path(path)
    try:
        document = json.loads(file_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ManifestRefused(f"manifest {file_path} is not readable JSON") from exc
    return validate(document, root, launch=launch)


def cross_manifests(documents, root=ROOT, launch=False):
    """One manifest per checkpoint still shares one family split.

    Source-game ids and output paths cannot repeat across the set.
    """
    if not isinstance(documents, list) or len(documents) < 2:
        raise ManifestRefused("a cross-manifest check needs at least two manifests")
    validated = [validate(document, root, launch=launch) for document in documents]
    splits = []
    sources = set()
    outputs = set()
    for document in validated:
        splits.append(tuple(sorted(
            (opponent["identity"]["weights_sha256"], opponent["split"])
            for opponent in document["opponents"]
        )))
        for game in document["source_games"]:
            if game["id"] in sources:
                raise ManifestRefused(f"source game repeats across manifests: {game['id']}")
            sources.add(game["id"])
        for path in document["outputs"]:
            if path in outputs:
                raise ManifestRefused(f"output path repeats across manifests: {path}")
            outputs.add(path)
    if len(set(splits)) != 1:
        raise ManifestRefused("frozen family split must be identical across manifests")
    return validated


def score_seat(games, *, expected_rounds):
    """Score one seat from round records.

    M is the mean of `hp_diff_sum` (each round's remaining-HP margin, summed).
    Match wins are round-majority. Draws are non-wins, so the Wilson count
    is wins over games, not a half-credit score. `perf` is ignored.
    """
    if isinstance(games, (str, bytes)) or not isinstance(games, list) or not games:
        raise ValueError("seat score needs at least one game; missing rounds are not guessed")
    margins = []
    wins = losses = draws = 0
    seats = set()
    for index, game in enumerate(games):
        if not isinstance(game, dict) or "round_results" not in game or "self_index" not in game:
            raise ValueError(
                f"game {index} has no round records; historical W is not a match win"
            )
        if "seat" in game:
            seats.add(game["seat"])
        scored = score_rounds(
            game["round_results"],
            self_index=game["self_index"],
            expected_rounds=expected_rounds,
        )
        margins.append(scored["hp_diff_sum"])
        if scored["match_outcome"] == "win":
            wins += 1
        elif scored["match_outcome"] == "loss":
            losses += 1
        else:
            draws += 1
    if len(seats) > 1:
        raise ValueError("score_seat got more than one seat; report seats separately")
    n = len(games)
    if n < 2:
        margin_block = {
            "mean": sum(float(margin) for margin in margins) / n,
            "low": None, "high": None, "n": n, "interval": "undefined",
        }
    else:
        mean, low, high = mean_interval([float(margin) for margin in margins])
        margin_block = stat_block(mean, low, high, n)
    proportion = wins / n
    win_low, win_high = wilson_interval(proportion, n)
    report = {
        "n": n,
        "M": margin_block,
        "match_wins": wins,
        "match_losses": losses,
        "match_draws": draws,
        "match_win_rate": stat_block(proportion, win_low, win_high, n, "value"),
    }
    if seats:
        report["seat"] = next(iter(seats))
    return report


def score_by_seat(games, *, expected_rounds):
    """One block per seat. There is no pooled match-win rate."""
    if isinstance(games, (str, bytes)) or not isinstance(games, list) or not games:
        raise ValueError("seat score needs at least one game; missing rounds are not guessed")
    groups = {}
    for index, game in enumerate(games):
        if not isinstance(game, dict) or "seat" not in game:
            raise ValueError(f"game {index} has no seat; seats are reported separately")
        seat = game["seat"]
        if seat not in (0, 1) or isinstance(seat, bool):
            raise ValueError(f"game {index} seat must be 0 or 1")
        groups.setdefault(seat, []).append(game)
    return {
        "seats": {
            str(seat): score_seat(groups[seat], expected_rounds=expected_rounds)
            for seat in sorted(groups)
        }
    }


def _artifact(rel_bin):
    """Identity fields from the files. Hashes are not typed in by hand."""
    path = safe_path(rel_bin)
    sidecar_rel = str(Path(rel_bin).with_suffix(".json"))
    sidecar = _read_sidecar(safe_path(sidecar_rel))
    return {
        "weights": rel_bin,
        "weights_sha256": sha256_file(path),
        "sidecar": sidecar_rel,
        "sidecar_sha256": sha256_file(safe_path(sidecar_rel)),
        "sampling": sidecar["sampling"],
        "obs_spec": sidecar["obs_spec"],
        "obs_size": sidecar["obs_size"],
        "abi": sidecar["abi"],
        "run_id": sidecar["run_id"],
        "step": sidecar["global_step"],
        "commit": sidecar["commit"],
        "hidden_size": sidecar["hidden_size"],
        "num_layers": sidecar["num_layers"],
        "act_sizes": sidecar["act_sizes"],
    }


def _lineage_block(artifact, parent=None):
    block = {
        "run_id": artifact["run_id"],
        "step": artifact["step"],
        "commit": artifact["commit"],
    }
    if parent is not None:
        block["parent"] = {
            "weights": parent["weights"],
            "weights_sha256": parent["weights_sha256"],
            "sidecar": parent["sidecar"],
            "sidecar_sha256": parent["sidecar_sha256"],
            "run_id": parent["run_id"],
            "step": parent["step"],
            "commit": parent["commit"],
        }
    return block


def build_dry_run():
    """A 14.1a diagnostic plan. It records real files and plays nothing.

    The opponent split is a fixture so the schema has both sides of the
    overlap check. It is not the reviewer-frozen family list.
    """
    ship = _artifact(SHIP_WEIGHTS)
    parent = _artifact(SHIP_PARENT)
    opponents = []
    sources = []
    for rel, split in DRY_OPPONENTS:
        artifact = _artifact(rel)
        opponents.append({
            "identity": {
                "weights": artifact["weights"],
                "weights_sha256": artifact["weights_sha256"],
                "sidecar": artifact["sidecar"],
                "sidecar_sha256": artifact["sidecar_sha256"],
                "sampling": artifact["sampling"],
                "obs_spec": artifact["obs_spec"],
                "obs_size": artifact["obs_size"],
                "abi": artifact["abi"],
            },
            "lineage": _lineage_block(artifact),
            "split": split,
        })
        sources.append({
            "id": f"planned-{split}-{artifact['run_id']}",
            "split": split,
            "opponent_sha256": artifact["weights_sha256"],
        })
    execution = {
        "c1": "ZEN",
        "c2": "ZEN",
        "rounds": 3,
        "round_frames": 3600,
        "delay": DELAY,
        "action_repeat": 4,
        "policy_cadence": "frame",
        "input_sync": True,
        "search": "3,4,16",
        "honest": 4,
        "search_threads": 2,
        "search_lead": 1,
        "sampling": ship["sampling"],
        "obs_spec": ship["obs_spec"],
        "obs_size": ship["obs_size"],
        "abi": ship["abi"],
        "hidden_size": ship["hidden_size"],
        "num_layers": ship["num_layers"],
        "act_sizes": ship["act_sizes"],
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "consumer": "14.1a",
        "games_played": False,
        "code_pin": {
            "git": git_head(),
            "engine": ENGINE_REL,
            "engine_sha256": sha256_file(safe_path(ENGINE_REL)),
            "abi": abi_version(),
        },
        "checkpoint": {
            "weights": ship["weights"],
            "weights_sha256": ship["weights_sha256"],
            "sidecar": ship["sidecar"],
            "sidecar_sha256": ship["sidecar_sha256"],
            "lineage": _lineage_block(ship, parent),
            "execution": execution,
        },
        "opponents": opponents,
        "source_games": sources,
        "contract": {
            "obs_spec": OBS_SPEC,
            "obs_size": OBS_SIZE,
            "delay": DELAY,
            "action_repeat": execution["action_repeat"],
            "policy_cadence": execution["policy_cadence"],
            "controller": CONTROLLER,
        },
        "games": {
            "seeds": list(PLAN_SEEDS),
            "seats": [0, 1],
            "count_per_seat": len(PLAN_SEEDS),
        },
        "outputs": list(PLAN_OUTPUTS),
        "scoring": dict(SCORING),
    }


def write_dry_run(path=DRY_RUN_PATH):
    document = validate(build_dry_run())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description="Validate a research line 14 manifest")
    parser.add_argument("manifest", nargs="?", help="schema 1 JSON manifest")
    parser.add_argument(
        "--write-dry-run", action="store_true",
        help="rewrite eval/research/14.0/dry-run.json from on-disk artifacts",
    )
    parser.add_argument(
        "--launch", action="store_true",
        help="refuse a -dirty code pin; required before a game, capture, or training launch",
    )
    args = parser.parse_args(argv)
    try:
        if args.write_dry_run:
            print(write_dry_run())
            return 0
        if not args.manifest:
            parser.error("manifest path required")
        validate_path(args.manifest, launch=args.launch)
    except ManifestRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print("ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
