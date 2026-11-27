#!/usr/bin/env python3
"""Task 15.3a.5. Fit the legal baselines and score the offline decision probe.

Input is a decision table: one row per labeled decision (tools/threat_probe.py `tables` builds it from simulator
captures, the fixture driver builds a synthetic one). Each row carries the legal features at the cutoff, the ship's
executed action and search candidates, and per tested action the paired gain over the executed action on the
selection domain (`sel_gain`) and on the judge domain (`judge_gain`).

    fit      uses only fitting-split rows and `sel_gain`; the margin is calibrated on calibration-split rows, also
             on `sel_gain`
    score    uses only evaluation-split rows and `judge_gain`, after the models and the action selections are fixed

Nothing here opens an engine. Changing a `judge_gain` changes the scores and nothing that was fitted or selected.
Every evaluation family and required stratum must be present with enough decisions or the verdict is NOT_EVALUABLE,
never a positive result.

    threat_score.py fixture --out DIR     the fixture driver: writes every deliverable into a fresh directory
    threat_score.py score MANIFEST TABLE.jsonl --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

if __package__:
    from .research14_manifest import ManifestRefused
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from tools.research14_manifest import ManifestRefused

ROOT = Path(__file__).resolve().parent.parent
SCORING_VERSION = 1

# Feature catalogue. A frozen manifest names the features it uses from here; nothing else is a legal input.
BASE_FEATURES = ("distance", "me_hp", "opp_hp", "me_energy", "opp_energy", "me_speed_x", "opp_speed_x",
                 "me_remaining_frame", "opp_remaining_frame", "me_control", "opp_control", "opp_is_rise")
HISTORY_FEATURES = ("hist_keys_nonzero", "hist_last_key_nonzero", "hist_distinct_macros", "hist_last_is_poke",
                    "hist_last_is_back_step", "hist_last_is_special", "ctrl_phase")
READ_FEATURES = tuple(f"rb{i}" for i in range(16))
ALL_FEATURES = BASE_FEATURES + HISTORY_FEATURES + READ_FEATURES
POKE, BACK_STEP, SPECIAL = (14, 15), (3,), (34,)

PREDICTORS = ("spacing", "v8", "history", "constant", "shuffled")
LEGAL_PREDICTORS = ("v8", "history")
SCORING_KEYS = ("version", "features", "spacing_rule", "estimator", "calibration", "bootstrap", "controls",
                "evidence")
FEATURE_KEYS = ("base", "history", "read_block")
RULE_KEYS = ("action", "distance_lo", "distance_hi")
ESTIMATOR_KEYS = ("kind", "ridge_lambda")
CALIBRATION_KEYS = ("margins",)
BOOTSTRAP_KEYS = ("resamples", "seed", "level")
CONTROL_KEYS = ("shuffle_seed", "shuffles")
EVIDENCE_KEYS = ("max_refused_fraction",)


# ---------------------------------------------------------------------------
# Features. Built from the legal record and the read block at the same delayed index, nothing else.
# ---------------------------------------------------------------------------

def legal_features(legal, read_block=None):
    """The catalogue's values for one decision, from `legal_input` (and the 16-float read block when the capture
    has one). The outcome, the branch labels and the future are not arguments."""
    f = legal["delayed_features"]
    me, opp = f["me"], f["opp"]
    hist = legal["controller_history"]
    keys, macros = hist["keys"], hist["macros"]
    last = macros[-1] if macros else -1
    out = {
        "distance": float(f["distance"]), "me_hp": float(me["hp"]), "opp_hp": float(opp["hp"]),
        "me_energy": float(me["energy"]), "opp_energy": float(opp["energy"]), "me_speed_x": float(me["speed_x"]),
        "opp_speed_x": float(opp["speed_x"]), "me_remaining_frame": float(me["remaining_frame"]),
        "opp_remaining_frame": float(opp["remaining_frame"]), "me_control": 1.0 if me["control"] else 0.0,
        "opp_control": 1.0 if opp["control"] else 0.0, "opp_is_rise": 1.0 if opp["action"] == "RISE" else 0.0,
        "hist_keys_nonzero": float(sum(1 for k in keys if k)),
        "hist_last_key_nonzero": 1.0 if keys and keys[-1] else 0.0,
        "hist_distinct_macros": float(len(set(macros))),
        "hist_last_is_poke": 1.0 if last in POKE else 0.0,
        "hist_last_is_back_step": 1.0 if last in BACK_STEP else 0.0,
        "hist_last_is_special": 1.0 if last in SPECIAL else 0.0,
        "ctrl_phase": float(hist["ctrl"]["phase"]),
    }
    block = list(read_block) if read_block is not None else [0.0] * 16
    for i in range(16):
        out[f"rb{i}"] = float(block[i])
    return out


# ---------------------------------------------------------------------------
# Ridge regression, standardised on the fitting rows only. Pure Python: the feature sets are a few dozen wide.
# ---------------------------------------------------------------------------

def _solve(a, b):
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-12:
            raise ManifestRefused("the ridge system is singular")
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(n):
            if r != col:
                factor = m[r][col] / m[col][col]
                if factor:
                    for c in range(col, n + 1):
                        m[r][c] -= factor * m[col][c]
    return [m[i][n] / m[i][i] for i in range(n)]


def fit_ridge(rows, targets, names, ridge_lambda):
    """rows: list of feature dicts; returns a plain-JSON model. With no names this is the training mean."""
    count = len(rows)
    if count < 3:
        return None
    means = [sum(r[n] for r in rows) / count for n in names]
    scales = []
    for i, n in enumerate(names):
        var = sum((r[n] - means[i]) ** 2 for r in rows) / count
        scales.append(math.sqrt(var) if var > 1e-12 else 1.0)
    x = [[(r[n] - means[i]) / scales[i] for i, n in enumerate(names)] for r in rows]
    y_mean = sum(targets) / count
    d = len(names)
    if d == 0:
        weights = []
    else:
        gram = [[sum(x[k][i] * x[k][j] for k in range(count)) + (ridge_lambda if i == j else 0.0)
                 for j in range(d)] for i in range(d)]
        rhs = [sum(x[k][i] * (targets[k] - y_mean) for k in range(count)) for i in range(d)]
        weights = _solve(gram, rhs)
    return {"names": list(names), "means": means, "scales": scales, "weights": weights, "intercept": y_mean,
            "n": count}


def predict(model, features):
    if model is None:
        return 0.0
    total = model["intercept"]
    for i, n in enumerate(model["names"]):
        total += model["weights"][i] * (features[n] - model["means"][i]) / model["scales"][i]
    return total


# ---------------------------------------------------------------------------
# Manifest section.
# ---------------------------------------------------------------------------

def check_scoring(scoring, candidates):
    """Closed key sets and value checks for the frozen `scoring` section. `candidates` are the macro ids."""
    def obj(value, keys, where):
        if not isinstance(value, dict) or set(value) != set(keys):
            raise ManifestRefused(f"{where} must have exactly the keys {list(keys)}")
        return value

    def number(value, where):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ManifestRefused(f"{where} must be a number")
        return value

    obj(scoring, SCORING_KEYS, "scoring")
    if scoring["version"] != SCORING_VERSION:
        raise ManifestRefused("scoring.version is not 1")
    feats = obj(scoring["features"], FEATURE_KEYS, "scoring.features")
    for key, catalogue in (("base", BASE_FEATURES), ("history", HISTORY_FEATURES)):
        names = feats[key]
        if not isinstance(names, list) or not names or len(set(names)) != len(names) \
                or any(n not in catalogue for n in names):
            raise ManifestRefused(f"scoring.features.{key} must be a nonempty list from the {key} catalogue")
    if not isinstance(feats["read_block"], bool):
        raise ManifestRefused("scoring.features.read_block must be a boolean")
    rule = obj(scoring["spacing_rule"], RULE_KEYS, "scoring.spacing_rule")
    if rule["action"] not in candidates:
        raise ManifestRefused("scoring.spacing_rule.action is not a candidate macro")
    if not number(rule["distance_lo"], "distance_lo") < number(rule["distance_hi"], "distance_hi"):
        raise ManifestRefused("scoring.spacing_rule needs distance_lo < distance_hi")
    est = obj(scoring["estimator"], ESTIMATOR_KEYS, "scoring.estimator")
    if est["kind"] != "ridge" or number(est["ridge_lambda"], "ridge_lambda") <= 0:
        raise ManifestRefused("scoring.estimator must be ridge with a positive ridge_lambda")
    margins = obj(scoring["calibration"], CALIBRATION_KEYS, "scoring.calibration")["margins"]
    if not isinstance(margins, list) or not margins or margins != sorted(set(margins)) \
            or any(number(m, "margins") < 0 for m in margins):
        raise ManifestRefused("scoring.calibration.margins must be a sorted, distinct, nonnegative list")
    boot = obj(scoring["bootstrap"], BOOTSTRAP_KEYS, "scoring.bootstrap")
    if not isinstance(boot["resamples"], int) or boot["resamples"] < 100 or not isinstance(boot["seed"], int) \
            or not 0.5 < number(boot["level"], "level") < 1:
        raise ManifestRefused("scoring.bootstrap needs integer resamples >= 100, an integer seed and 0.5 < level < 1")
    controls = obj(scoring["controls"], CONTROL_KEYS, "scoring.controls")
    if not isinstance(controls["shuffle_seed"], int) or not isinstance(controls["shuffles"], int) \
            or controls["shuffles"] < 1:
        raise ManifestRefused("scoring.controls needs an integer shuffle_seed and shuffles >= 1")
    frac = number(obj(scoring["evidence"], EVIDENCE_KEYS, "scoring.evidence")["max_refused_fraction"], "fraction")
    if not 0 <= frac <= 1:
        raise ManifestRefused("scoring.evidence.max_refused_fraction must be in [0, 1]")


# ---------------------------------------------------------------------------
# Decision table.
# ---------------------------------------------------------------------------

ROW_KEYS = ("game_id", "family", "split", "seat", "round_index", "decision_tick", "stratum", "features", "mask",
            "executed_action", "ship_candidates", "tested", "sel_gain", "judge_gain", "best_action",
            "branch_net", "realized_net")
SPLITS = ("fitting", "calibration", "evaluation")


def decision_id(row):
    return (row["game_id"], row["seat"], row["round_index"], row["decision_tick"])


def check_table(rows, families, strata):
    """families: {id: {"split", "role", "line14_reserved"}}. Refuses a table that leaks a game or a family across
    splits, uses a reserved family outside evaluation, names BlackMamba, repeats a decision or has a malformed row."""
    seen, game_family = set(), {}
    for fid, info in families.items():
        if "blackmamba" in fid.lower():
            raise ManifestRefused("BlackMamba is not a probe family")
        if info["split"] not in SPLITS or info["role"] not in ("pressure", "contrast"):
            raise ManifestRefused(f"family {fid} has no valid split and role")
        if info["line14_reserved"] and info["split"] != "evaluation":
            raise ManifestRefused(f"reserved family {fid} may only be evaluated")
    for row in rows:
        if set(row) != set(ROW_KEYS):
            raise ManifestRefused(f"a table row has the wrong keys: {sorted(set(row) ^ set(ROW_KEYS))}")
        fam = families.get(row["family"])
        if fam is None:
            raise ManifestRefused(f"row names unknown family {row['family']}")
        if row["split"] != fam["split"]:
            raise ManifestRefused(f"row {decision_id(row)} is in split {row['split']} but family "
                                  f"{row['family']} is {fam['split']}")
        if game_family.setdefault(row["game_id"], row["family"]) != row["family"]:
            raise ManifestRefused(f"game {row['game_id']} is in two families")
        if row["stratum"] not in strata:
            raise ManifestRefused(f"row names unknown stratum {row['stratum']}")
        if decision_id(row) in seen:
            raise ManifestRefused(f"duplicate decision {decision_id(row)}")
        seen.add(decision_id(row))
        if row["executed_action"] in row["sel_gain"] or row["executed_action"] in row["judge_gain"]:
            raise ManifestRefused("the executed action is the baseline: it has no gain entry")
        for table in (row["sel_gain"], row["judge_gain"]):
            if set(table) != {str(a) for a in row["tested"] if a != row["executed_action"]}:
                raise ManifestRefused(f"gain entries differ from the tested actions at {decision_id(row)}")
        missing = [n for n in ALL_FEATURES if n not in row["features"]]
        if missing:
            raise ManifestRefused(f"row lacks features {missing[:3]}")


# ---------------------------------------------------------------------------
# Fit, calibrate, select.
# ---------------------------------------------------------------------------

def _names(scoring, which):
    feats = scoring["features"]
    base = list(feats["base"])
    if which == "v8":
        return base + (list(READ_FEATURES) if feats["read_block"] else [])
    if which in ("history", "shuffled"):
        return base + list(feats["history"])
    if which == "constant":
        return []
    raise ValueError(which)


def fit_models(rows, scoring, candidates):
    """Frozen models per predictor and candidate action, from fitting-split rows and selection gains only."""
    fit_rows = [r for r in rows if r["split"] == "fitting"]
    lam = scoring["estimator"]["ridge_lambda"]
    def fit_one(which, rng=None):
        out = {}
        for action in candidates:
            sample = [r for r in fit_rows if str(action) in r["sel_gain"]]
            y = [r["sel_gain"][str(action)] for r in sample]
            if rng is not None:
                rng.shuffle(y)
            out[str(action)] = fit_ridge([r["features"] for r in sample], y, _names(scoring, which), lam)
        return out
    models = {which: fit_one(which) for which in ("v8", "history", "constant")}
    # The label-shuffled control is the history model refitted on shuffled selection gains, several times: one
    # shuffle can be lucky, the mean over many is what a model with no signal earns.
    models["shuffled"] = [fit_one("shuffled", random.Random(scoring["controls"]["shuffle_seed"] + i))
                          for i in range(scoring["controls"]["shuffles"])]
    return {"scoring_version": SCORING_VERSION, "fit_decisions": len(fit_rows), "models": models}


def _legal(row, action):
    return 0 <= action < len(row["mask"]) and row["mask"][action] == "1"


def choose(row, which, fitted, scoring, candidates, margin, shuffle=None):
    """The action a predictor plays at one decision: the executed action unless a legal tested candidate is
    predicted to gain more than the margin. Reads legal features and the mask only."""
    executed = row["executed_action"]
    if which == "ship":
        return executed
    if which == "spacing":
        rule = scoring["spacing_rule"]
        d = row["features"]["distance"]
        a = rule["action"]
        if rule["distance_lo"] <= d < rule["distance_hi"] and a != executed and a in row["tested"] \
                and _legal(row, a):
            return a
        return executed
    best, best_pred = executed, margin
    for action in candidates:
        if action == executed or action not in row["tested"] or not _legal(row, action):
            continue
        models = fitted["models"][which] if shuffle is None else fitted["models"][which][shuffle]
        p = predict(models[str(action)], row["features"])
        if p > best_pred:
            best, best_pred = action, p
    return best


def false_switch_rate(rows, picks, field):
    """Switches whose gain is not positive, per decision."""
    if not rows:
        return None
    bad = sum(1 for r, a in zip(rows, picks) if a != r["executed_action"] and r[field][str(a)] <= 0)
    return bad / len(rows)


def calibrate(rows, fitted, scoring, candidates, tolerance):
    """The smallest margin whose calibration-split false-switch rate (selection gains) is within tolerance, per
    model-based predictor; the largest margin and `calibrated` false when none is."""
    cal = [r for r in rows if r["split"] == "calibration"]
    out = {}

    def one(which, shuffle=None):
        chosen, ok, rates = scoring["calibration"]["margins"][-1], False, {}
        for margin in scoring["calibration"]["margins"]:
            picks = [choose(r, which, fitted, scoring, candidates, margin, shuffle) for r in cal]
            rate = false_switch_rate(cal, picks, "sel_gain")
            rates[str(margin)] = rate
            if rate is not None and rate <= tolerance:
                chosen, ok = margin, True
                break
        return {"margin": chosen, "calibrated": ok, "calibration_decisions": len(cal), "rates": rates}
    for which in ("v8", "history", "constant"):
        out[which] = one(which)
    out["shuffled"] = [one("shuffled", i) for i in range(len(fitted["models"]["shuffled"]))]
    return out


def select_actions(rows, fitted, calibration, scoring, candidates):
    """Every evaluation row's action under every rule. Uses no gain field."""
    picks = {}
    for which in ("ship",) + PREDICTORS:
        if which == "shuffled":
            picks[which] = [[choose(r, which, fitted, scoring, candidates, calibration[which][i]["margin"], i)
                             for r in rows] for i in range(len(calibration[which]))]
            continue
        margin = calibration[which]["margin"] if which in calibration else 0.0
        picks[which] = [choose(r, which, fitted, scoring, candidates, margin) for r in rows]
    return picks


# ---------------------------------------------------------------------------
# Scoring and bootstrap by game within family.
# ---------------------------------------------------------------------------

def _seed(base, label):
    return base + int(hashlib.sha256(label.encode()).hexdigest()[:8], 16)


def percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = q * (len(values) - 1)
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx < 1e-12 or sy < 1e-12:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def _by_game(items):
    games = {}
    for game, value in items:
        games.setdefault(game, []).append(value)
    return games


def bootstrap(groups, statistic, scoring, label):
    """groups: [{game_id: [values]}] one dict per family. Resamples games with replacement inside each family,
    pools the families, and returns the point estimate and the percentile interval of `statistic(values)`."""
    boot = scoring["bootstrap"]
    pooled = [v for fam in groups for vals in fam.values() for v in vals]
    point = statistic(pooled) if pooled else None
    if point is None:
        return {"n": 0, "point": None, "lo": None, "hi": None}
    rng = random.Random(_seed(boot["seed"], label))
    draws = []
    for _ in range(boot["resamples"]):
        sample = []
        for fam in groups:
            names = sorted(fam)
            for _g in names:
                sample.extend(fam[rng.choice(names)])
        stat = statistic(sample)
        if stat is not None:
            draws.append(stat)
    tail = (1 - boot["level"]) / 2
    return {"n": len(pooled), "games": sum(len(f) for f in groups), "point": point,
            "lo": percentile(draws, tail), "hi": percentile(draws, 1 - tail)}


def _mean(values):
    return sum(values) / len(values) if values else None


def _realised(row, action):
    return 0.0 if action == row["executed_action"] else row["judge_gain"][str(action)]


def score_cell(rows, picks_by_rule, scoring, label):
    """One family (or stratum) cell: best tested gain, candidate coverage, realised gain and false-switch rate
    per rule, each with a game-resampled interval."""
    index = {id(r): i for i, r in enumerate(rows)}
    groups = [_by_game((r["game_id"], r) for r in rows)]
    best = bootstrap([_by_game((r["game_id"], r["judge_gain"].get(str(r["best_action"]), 0.0)) for r in rows)],
                     _mean, scoring, f"{label}/best")
    n = len(rows)
    coverage = {
        "best_is_executed": sum(1 for r in rows if r["best_action"] == r["executed_action"]) / n if n else None,
        "best_in_ship_candidates": sum(1 for r in rows if r["best_action"] != r["executed_action"]
                                       and r["best_action"] in r["ship_candidates"]) / n if n else None,
        "best_outside_ship_candidates": sum(1 for r in rows if r["best_action"] != r["executed_action"]
                                            and r["best_action"] not in r["ship_candidates"]) / n if n else None,
    }
    rules = {}
    for rule, picks_any in picks_by_rule.items():
        # A rule with several pick lists (the shuffled control) pools them: every game contributes once per list.
        lists = picks_any if picks_any and isinstance(picks_any[0], list) else [picks_any]
        gains = _by_game((r["game_id"], _realised(r, p[index[id(r)]])) for p in lists for r in rows)
        flags = _by_game((r["game_id"], 1.0 if p[index[id(r)]] != r["executed_action"] else 0.0)
                         for p in lists for r in rows)
        bad = _by_game((r["game_id"], 1.0 if p[index[id(r)]] != r["executed_action"]
                        and r["judge_gain"][str(p[index[id(r)]])] <= 0 else 0.0) for p in lists for r in rows)
        rules[rule] = {"realized_gain": bootstrap([gains], _mean, scoring, f"{label}/{rule}/gain"),
                       "switch_rate": _mean([v for vals in flags.values() for v in vals]),
                       "false_switch": bootstrap([bad], _mean, scoring, f"{label}/{rule}/false")}
    return {"decisions": n, "games": len(groups[0]), "best_tested_gain": best, "candidate_coverage": coverage,
            "rules": rules}


def fidelity_cell(rows, scoring, label):
    """Continuation fidelity: the executed action's mean branch net HP against the realised net HP in the trace
    over the same interval. Reported, not gating."""
    rows = [r for r in rows if r["realized_net"] is not None]
    groups = _by_game((r["game_id"], (r["branch_net"], r["realized_net"])) for r in rows)

    def diff(pairs):
        return _mean([b - t for b, t in pairs]) if pairs else None

    def corr(pairs):
        return pearson([b for b, _ in pairs], [t for _, t in pairs])
    return {"decisions": len(rows), "mean_difference": bootstrap([groups], diff, scoring, f"{label}/fid-diff"),
            "correlation": bootstrap([groups], corr, scoring, f"{label}/fid-corr")}


def evidence_status(rows, families, strata, thresholds, refused_fraction, scoring):
    """Reasons the evidence is incomplete; empty when it is complete. An incomplete run is never a positive."""
    reasons = []
    for split in SPLITS:
        if not any(r["split"] == split for r in rows):
            reasons.append(f"no {split} decisions")
    evaluation = [f for f, i in families.items() if i["split"] == "evaluation"]
    if not any(families[f]["role"] == "contrast" for f in evaluation):
        reasons.append("no contrasting evaluation family")
    if not any(families[f]["role"] == "pressure" for f in evaluation):
        reasons.append("no pressure evaluation family")
    for fid in evaluation:
        mine = [r for r in rows if r["family"] == fid]
        if len(mine) < thresholds["min_decisions_per_family"]:
            reasons.append(f"family {fid} has {len(mine)} decisions, fewer than "
                           f"{thresholds['min_decisions_per_family']}")
        for sid in strata:
            if not any(r["stratum"] == sid for r in mine):
                reasons.append(f"family {fid} has no {sid} decisions")
    if refused_fraction is not None and refused_fraction > scoring["evidence"]["max_refused_fraction"]:
        reasons.append(f"refused fraction {refused_fraction:.3f} exceeds {scoring['evidence']['max_refused_fraction']}")
    return reasons


def _rule_gain(row, picks, rule, i):
    """One decision's realised judge gain under a rule; the shuffled control's is its mean over the shuffles."""
    value = picks[rule]
    if value and isinstance(value[0], list):
        return sum(_realised(row, p[i]) for p in value) / len(value)
    return _realised(row, value[i])


def earliest_usable(rows, picks, families, strata, thresholds, scoring, rule):
    """The earliest stratum (manifest order) where `rule` is useful. All four must hold in the stratum:
      1. its realised gain on the pressure evaluation families has an interval lower bound of at least min_gain_hp;
      2. the UPPER bound of its false-switch rate on the contrasting families is within false_switch_tolerance;
      3. its gain minus the shuffled control's, paired by decision on the same judge gains, has a lower bound above 0;
      4. its gain minus the spacing rule's, paired the same way, has a lower bound above 0.
    Intervals resample games within family. A stratum missing from either role is not assessable, not usable. The
    report keeps every figure so a failure names its rule."""
    index = {id(r): i for i, r in enumerate(rows)}
    out = {"stratum": None, "by_stratum": {}}
    for sid in strata:
        cells = {}
        for role in ("pressure", "contrast"):
            cells[role] = [r for r in rows if r["stratum"] == sid and r["split"] == "evaluation"
                           and families[r["family"]]["role"] == role]
        if not cells["pressure"] or not cells["contrast"]:
            out["by_stratum"][sid] = {"assessable": False}
            continue
        pressure_families = sorted({r["family"] for r in cells["pressure"]})

        def per_game(role, fams, value):
            return [{g: [value(r) for r in grp] for g, grp in _group_rows(cells[role], fam).items()}
                    for fam in fams]
        gain = bootstrap(per_game("pressure", pressure_families,
                                  lambda r: _rule_gain(r, picks, rule, index[id(r)])),
                         _mean, scoring, f"usable/{sid}/{rule}/gain")
        contrast_families = sorted({r["family"] for r in cells["contrast"]})
        false = bootstrap(per_game("contrast", contrast_families,
                                   lambda r: 1.0 if picks[rule][index[id(r)]] != r["executed_action"]
                                   and r["judge_gain"][str(picks[rule][index[id(r)]])] <= 0 else 0.0),
                          _mean, scoring, f"usable/{sid}/{rule}/false")
        versus = {}
        for other in ("shuffled", "spacing"):
            versus[other] = bootstrap(
                per_game("pressure", pressure_families,
                         lambda r, other=other: _rule_gain(r, picks, rule, index[id(r)])
                         - _rule_gain(r, picks, other, index[id(r)])),
                _mean, scoring, f"usable/{sid}/{rule}/vs-{other}")
        passes = {
            "gain_lower_bound": gain["lo"] is not None and gain["lo"] >= thresholds["min_gain_hp"],
            "false_switch_upper_bound": false["hi"] is not None and false["hi"] <= thresholds["false_switch_tolerance"],
            "beats_shuffled": versus["shuffled"]["lo"] is not None and versus["shuffled"]["lo"] > 0,
            "beats_spacing": versus["spacing"]["lo"] is not None and versus["spacing"]["lo"] > 0,
        }
        usable = all(passes.values())
        out["by_stratum"][sid] = {"assessable": True, "usable": usable, "passes": passes, "gain": gain,
                                  "false_switch": false, "minus_shuffled": versus["shuffled"],
                                  "minus_spacing": versus["spacing"]}
        if usable and out["stratum"] is None:
            out["stratum"] = sid
    return out


def _group_rows(rows, family):
    groups = {}
    for r in rows:
        if r["family"] == family:
            groups.setdefault(r["game_id"], []).append(r)
    return groups


# ---------------------------------------------------------------------------
# The whole pipeline.
# ---------------------------------------------------------------------------

def _slice(picks, idx):
    """The picks of every rule restricted to the evaluation rows at `idx` (a rule may hold several pick lists)."""
    out = {}
    for rule, value in picks.items():
        out[rule] = [[v[i] for i in idx] for v in value] if value and isinstance(value[0], list) \
            else [value[i] for i in idx]
    return out


def run(rows, families, strata, scoring, thresholds, candidates, refused_fraction=None):
    check_table(rows, families, strata)
    fitted = fit_models(rows, scoring, candidates)
    calibration = calibrate(rows, fitted, scoring, candidates, thresholds["false_switch_tolerance"])
    evaluation = [r for r in rows if r["split"] == "evaluation"]
    picks = select_actions(evaluation, fitted, calibration, scoring, candidates)
    reasons = evidence_status(rows, families, strata, thresholds, refused_fraction, scoring)
    per_family = {}
    for fid in sorted(f for f, i in families.items() if i["split"] == "evaluation"):
        mine = [r for r in evaluation if r["family"] == fid]
        sel = [i for i, r in enumerate(evaluation) if r["family"] == fid]
        cell = score_cell(mine, _slice(picks, sel), scoring, f"family/{fid}")
        cell["role"] = families[fid]["role"]
        cell["strata"] = {sid: sum(1 for r in mine if r["stratum"] == sid) for sid in strata}
        cell["by_stratum"] = {}
        for sid in strata:
            idx = [i for i, r in enumerate(evaluation) if r["family"] == fid and r["stratum"] == sid]
            if idx:
                cell["by_stratum"][sid] = score_cell([evaluation[i] for i in idx], _slice(picks, idx),
                                                     scoring, f"family/{fid}/{sid}")
        cell["fidelity"] = fidelity_cell(mine, scoring, f"family/{fid}")
        cell["fidelity_by_stratum"] = {sid: fidelity_cell([r for r in mine if r["stratum"] == sid], scoring,
                                                          f"family/{fid}/{sid}") for sid in strata
                                       if any(r["stratum"] == sid for r in mine)}
        per_family[fid] = cell
    usable = {rule: earliest_usable(evaluation, picks, families, strata, thresholds, scoring, rule)
              for rule in LEGAL_PREDICTORS}
    if reasons:
        verdict = "NOT_EVALUABLE"
    elif any(u["stratum"] is not None for u in usable.values()):
        verdict = "SIGNAL"
    else:
        verdict = "NO_SIGNAL"
    selections = [{"game_id": r["game_id"], "seat": r["seat"], "round_index": r["round_index"],
                   "decision_tick": r["decision_tick"],
                   **{k: (v[0][i] if v and isinstance(v[0], list) else v[i]) for k, v in picks.items()}}
                  for i, r in enumerate(evaluation)]
    report = {"scoring_version": SCORING_VERSION, "verdict": verdict, "incomplete": reasons,
              "thresholds": thresholds, "counts": {s: sum(1 for r in rows if r["split"] == s) for s in SPLITS},
              "calibration": calibration, "families": per_family, "earliest_usable_stratum": usable}
    return {"report": report, "fitted": fitted, "selections": selections}


def render(report):
    lines = [f"# Threat probe report: {report['verdict']}", ""]
    if report["incomplete"]:
        lines += ["Not evaluable, so no positive or negative claim:"] + [f"- {r}" for r in report["incomplete"]] + [""]
    lines += ["Decisions per split: " + ", ".join(f"{k} {v}" for k, v in report["counts"].items()), ""]

    def ci(cell):
        if cell["point"] is None:
            return "n/a"
        return f"{cell['point']:+.2f} [{cell['lo']:+.2f}, {cell['hi']:+.2f}]"
    for fid, fam in report["families"].items():
        lines += [f"## Family {fid} ({fam['role']})", "",
                  f"decisions {fam['decisions']}, games {fam['games']}, strata "
                  + ", ".join(f"{k} {v}" for k, v in fam["strata"].items()), "",
                  f"best tested action gain (judge): {ci(fam['best_tested_gain'])}", "",
                  "candidate coverage: " + ", ".join(
                      f"{k} {v:.2f}" for k, v in fam["candidate_coverage"].items() if v is not None), "",
                  "| rule | realised gain | switch rate | false-switch rate |", "|---|---|---|---|"]
        for rule, cell in fam["rules"].items():
            lines.append(f"| {rule} | {ci(cell['realized_gain'])} | "
                         f"{'n/a' if cell['switch_rate'] is None else f'{cell['switch_rate']:.2f}'} | "
                         f"{ci(cell['false_switch'])} |")
        fid_cell = fam["fidelity"]
        lines += ["", f"continuation fidelity (branch net minus realised net, {fid_cell['decisions']} decisions): "
                  f"difference {ci(fid_cell['mean_difference'])}, correlation {ci(fid_cell['correlation'])}", ""]
    lines += ["## Earliest stratum with a usable legal signal", ""]
    for rule, info in report["earliest_usable_stratum"].items():
        lines.append(f"- {rule}: {info['stratum'] or 'none'}")
    lines += ["", "A stratum is usable only if all four hold: realised gain lower bound >= min_gain_hp on the pressure "
              "families (gain), false-switch upper bound on the contrasting families within tolerance (false), "
              "gain minus the shuffled control above 0 (vs shuffled), gain minus the spacing rule above 0 "
              "(vs spacing); lower bounds, paired by decision, games resampled within family.", ""]
    for rule, info in report["earliest_usable_stratum"].items():
        lines += [f"### {rule}", "", "| stratum | gain | false-switch | vs shuffled | vs spacing | usable |",
                  "|---|---|---|---|---|---|"]
        for sid, cell in info["by_stratum"].items():
            if not cell["assessable"]:
                lines.append(f"| {sid} | not assessable | | | | no |")
                continue
            mark = {k: ("pass" if v else "FAIL") for k, v in cell["passes"].items()}
            lines.append(f"| {sid} | {ci(cell['gain'])} {mark['gain_lower_bound']} | "
                         f"{ci(cell['false_switch'])} {mark['false_switch_upper_bound']} | "
                         f"{ci(cell['minus_shuffled'])} {mark['beats_shuffled']} | "
                         f"{ci(cell['minus_spacing'])} {mark['beats_spacing']} | "
                         f"{'yes' if cell['usable'] else 'no'} |")
        lines.append("")
    return "\n".join(lines)


def write_outputs(result, out_dir, tables=None):
    out = Path(out_dir)
    if out.exists():
        raise ManifestRefused(f"output directory {out} already exists")
    out.mkdir(parents=True)
    (out / "report.json").write_text(json.dumps(result["report"], indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / "report.md").write_text(render(result["report"]), encoding="utf-8")
    (out / "fitted_models.json").write_text(json.dumps(result["fitted"], indent=1, sort_keys=True) + "\n",
                                            encoding="utf-8")
    (out / "selections.jsonl").write_text("".join(json.dumps(s, sort_keys=True) + "\n"
                                                  for s in result["selections"]), encoding="utf-8")
    if tables is not None:
        (out / "decision_table.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in tables),
                                                  encoding="utf-8")


# ---------------------------------------------------------------------------
# The fixture driver: a deterministic synthetic table with a known structure.
# ---------------------------------------------------------------------------

FIXTURE_STRATA = ("early_spacing", "approach", "wakeup", "contact")
FIXTURE_CANDIDATES = (14, 15, 3, 34)
FIXTURE_FAMILIES = {
    "exp1": {"split": "fitting", "role": "pressure", "line14_reserved": False},
    "exp2": {"split": "calibration", "role": "pressure", "line14_reserved": False},
    "s43a": {"split": "evaluation", "role": "pressure", "line14_reserved": True},
    "contrast": {"split": "evaluation", "role": "contrast", "line14_reserved": False},
}
FIXTURE_THRESHOLDS = {"min_gain_hp": 10.0, "false_switch_tolerance": 0.05, "min_decisions_per_family": 20}
FIXTURE_SCORING = {
    "version": 1,
    "features": {"base": ["distance", "opp_is_rise", "me_energy"], "history": ["hist_last_is_poke", "ctrl_phase"],
                 "read_block": True},
    "spacing_rule": {"action": 14, "distance_lo": 60.0, "distance_hi": 120.0},
    "estimator": {"kind": "ridge", "ridge_lambda": 1.0},
    "calibration": {"margins": [0, 5, 10, 20, 40]},
    "bootstrap": {"resamples": 400, "seed": 20261120, "level": 0.95},
    "controls": {"shuffle_seed": 17, "shuffles": 12},
    "evidence": {"max_refused_fraction": 0.25},
}


def synthetic_table(*, contrast_follows_pressure=False, drop_stratum=None, games_per_family=6, per_game=8, seed=3):
    """A table with a known structure; every action's gain averages about zero over the fitting rows, so a
    label-shuffled fit has nothing to find. Against the pressure families the special (34) gains +30 when the
    opponent is waking up and loses 10 otherwise; the poke (14) gains 40 when the previous own macro was a poke and
    loses 40 otherwise (a legal-history signal the v8 features cannot see); BACK_STEP (3) always loses 15. Against
    the contrasting family the special loses 30 even on a wake-up, so a predictor that learned the pressure
    preference makes false switches there. Gains carry fixed noise."""
    rng = random.Random(seed)
    rows = []
    for fam, info in FIXTURE_FAMILIES.items():
        for g in range(games_per_family):
            game = f"fx-{fam}-{g}"
            for d in range(per_game):
                stratum = FIXTURE_STRATA[(g + d) % len(FIXTURE_STRATA)]
                if stratum == drop_stratum and info["split"] == "evaluation":
                    continue
                rise = 1.0 if stratum == "wakeup" else 0.0
                poke = 1.0 if rng.random() < 0.5 else 0.0
                distance = {"early_spacing": 180.0, "approach": 90.0, "wakeup": 70.0, "contact": 30.0}[stratum]
                distance += rng.uniform(-15, 15)
                feats = {n: 0.0 for n in ALL_FEATURES}
                feats.update(distance=distance, opp_is_rise=rise, hist_last_is_poke=poke, me_energy=rng.uniform(0, 300),
                             ctrl_phase=float(rng.randrange(4)), rb0=rise * 0.5 + rng.uniform(0, 0.2))
                special_pref = 30.0 if rise else -10.0
                if info["role"] == "contrast" and not contrast_follows_pressure:
                    special_pref = -30.0 if rise else -10.0
                truth = {"14": 40.0 if poke else -40.0, "15": 0.0, "3": -15.0, "34": special_pref}
                executed = 15
                tested = [15, 14, 3, 34]
                noise = lambda: rng.uniform(-4, 4)
                sel = {a: truth[a] + noise() for a in truth if a != str(executed)}
                judge = {a: truth[a] + noise() for a in truth if a != str(executed)}
                best = int(max(sel, key=sel.get)) if max(sel.values()) > 0 else executed
                rows.append({
                    "game_id": game, "family": fam, "split": info["split"], "seat": 0, "round_index": 0,
                    "decision_tick": 4 * (d + 20), "stratum": stratum, "features": feats, "mask": "1" * 46,
                    "executed_action": executed, "ship_candidates": [15, 14] if rng.random() < 0.7 else [15],
                    "tested": tested, "sel_gain": {k: round(v, 3) for k, v in sel.items()},
                    "judge_gain": {k: round(v, 3) for k, v in judge.items()}, "best_action": best,
                    "branch_net": 40.0 + rng.uniform(-6, 6), "realized_net": 40.0 + rng.uniform(-12, 12)})
    return rows


def fixture_run(out_dir, **kwargs):
    rows = synthetic_table(**kwargs)
    result = run(rows, FIXTURE_FAMILIES, list(FIXTURE_STRATA), FIXTURE_SCORING, FIXTURE_THRESHOLDS,
                 list(FIXTURE_CANDIDATES))
    write_outputs(result, out_dir, rows)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fixture", help="the fixture driver: synthetic table, every deliverable, fresh directory")
    f.add_argument("--out", required=True)
    s = sub.add_parser("score", help="score a decision table under a frozen manifest")
    s.add_argument("manifest")
    s.add_argument("table")
    s.add_argument("--out", required=True)
    s.add_argument("--refused-fraction", type=float, default=None)
    args = parser.parse_args(argv)
    try:
        if args.cmd == "fixture":
            result = fixture_run(args.out)
        else:
            document = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
            from tools import threat_probe
            reasons = threat_probe.validate(document, launch=True)
            families = {f["id"]: {"split": f["split"], "role": f["role"], "line14_reserved": f["line14_reserved"]}
                        for f in document["families"]}
            rows = [json.loads(line) for line in Path(args.table).read_text(encoding="utf-8").splitlines() if line]
            result = run(rows, families, [s["id"] for s in document["strata"]], document["scoring"],
                         document["thresholds"], [c["macro"] for c in document["candidates"]],
                         args.refused_fraction)
            write_outputs(result, args.out, rows)
            del reasons
    except ManifestRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1
    print(f"verdict {result['report']['verdict']}: wrote {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
