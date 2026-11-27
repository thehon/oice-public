#!/usr/bin/env python3
"""17.6a qualification scorer. Reads the rows eval/research/17.6/qualify.sh wrote, applies the rule in the freeze file, writes a table.

A style qualifies when it is
  distinct   the total-variation distance of its action-start distribution from the ship's, and from every other style's, is at
             least freeze["tv_min"] (the reviewer sets it from the siblings' distances; this script prints them);
  not weak   its mean margin against the plain ship (agent HP minus ship HP per 3-round game) is at least freeze["margin_floor"].
Its STAND_D_DB_BB profile is reported, not gated: the ship's starts per game, stuffed share (interrupted / starts) and HP dealt in 60
frames per start, against the style, the siblings and (reference) the ship itself.
Half of the qualified styles are reserved for evaluation: sort the qualified by sha256(salt + id) and reserve the first n // 2; a lone
qualified style cannot be split and the script says so.

Without tv_min and margin_floor in the freeze file the script prints every number and the verdict "NO VERDICT: thresholds not frozen".

usage: qualify.py FREEZE.json [--out DIR]     (FREEZE: see freeze.example.json)
"""
import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def load_rows(rows_dir, agent):
    folder = Path(rows_dir) / agent
    return [json.loads(p.read_text()) for p in sorted(folder.glob("p*-*.json"))] if folder.is_dir() else []


def distribution(rows):
    counts = {}
    for r in rows:
        for action, n in r["starts"].items():
            counts[action] = counts.get(action, 0) + n
    total = sum(counts.values())
    return {a: n / total for a, n in counts.items()} if total else {}


def tv(p, q):
    return 0.5 * sum(abs(p.get(a, 0.0) - q.get(a, 0.0)) for a in set(p) | set(q))


def margin(rows):
    values = [r["margin"] for r in rows]
    mean = statistics.fmean(values)
    se = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else float("nan")
    return {"mean": mean, "ci95": [mean - 1.96 * se, mean + 1.96 * se] if se == se else None, "games": len(values)}


def profile(rows):
    """The ship's STAND_D_DB_BB against this agent."""
    starts = sum(r["ship"]["starts"] for r in rows)
    return {"games": len(rows), "starts_per_game": starts / len(rows),
            "stuffed_share": (sum(r["ship"]["interrupted"] for r in rows) / starts) if starts else None,
            "hp_per_start": (sum(r["ship"]["dealt60"] for r in rows) / starts) if starts else None}


def split(qualified, salt):
    ordered = sorted(qualified, key=lambda a: hashlib.sha256((salt + a).encode()).hexdigest())
    k = len(ordered) // 2
    return {"reserved": ordered[:k], "train": ordered[k:], "note":
            None if len(qualified) >= 2 else "fewer than two qualified styles: nothing to split, 17.6b has no train split"}


def score(freeze, rows_dir):
    need = ("styles", "siblings", "ship", "games", "salt")
    missing = [k for k in need if k not in freeze]
    if missing:
        raise SystemExit(f"freeze file lacks {', '.join(missing)}")
    agents = list(freeze["styles"]) + list(freeze["siblings"]) + [freeze["ship"]]
    rows = {a: load_rows(rows_dir, a) for a in agents}
    short = {a: len(r) for a, r in rows.items() if len(r) != 2 * freeze["games"]}
    out = {"partial": [f"{a}: {n} of {2 * freeze['games']} games" for a, n in short.items()]}
    dist = {a: distribution(r) for a, r in rows.items() if r}
    sib = list(freeze["siblings"])
    pairs = [tv(dist[a], dist[b]) for i, a in enumerate(sib) for b in sib[i + 1:] if a in dist and b in dist]
    to_ship = [tv(dist[a], dist[freeze["ship"]]) for a in sib if a in dist and freeze["ship"] in dist]
    out["sibling_tv"] = {"pairwise": pairs, "to_ship": to_ship,
                         "max_pairwise": max(pairs) if pairs else None,
                         "suggested_tv_min": 1.5 * max(pairs) if pairs else None}
    out["reference"] = {a: {"margin": margin(rows[a]), "ship_dbbb": profile(rows[a])} for a in sib + [freeze["ship"]] if rows[a]}
    styles = {}
    for s in freeze["styles"]:
        if not rows[s]:
            continue
        others = {o: tv(dist[s], dist[o]) for o in list(freeze["styles"]) + [freeze["ship"]] if o != s and o in dist}
        styles[s] = {"tv_to": others, "tv_min_over_all": min(others.values()) if others else None,
                     "margin": margin(rows[s]), "ship_dbbb": profile(rows[s])}
    out["styles"] = styles
    out["thresholds"] = {"tv_min": freeze.get("tv_min"), "margin_floor": freeze.get("margin_floor")}
    if out["partial"] or len(styles) != len(freeze["styles"]):
        out["verdict"] = "PARTIAL: no verdict (" + "; ".join(out["partial"][:4] or ["a style has no rows"]) + ")"
        return out
    if freeze.get("tv_min") is None or freeze.get("margin_floor") is None:
        out["verdict"] = "NO VERDICT: thresholds not frozen (tv_min, margin_floor)"
        return out
    for s, v in styles.items():
        v["distinct"] = v["tv_min_over_all"] >= freeze["tv_min"]
        v["not_weak"] = v["margin"]["mean"] >= freeze["margin_floor"]
        v["qualified"] = v["distinct"] and v["not_weak"]
    qualified = [s for s, v in styles.items() if v["qualified"]]
    out["qualified"] = qualified
    out["split"] = split(qualified, freeze["salt"])
    out["verdict"] = f"QUALIFIED {len(qualified)} of {len(styles)}: " + (", ".join(qualified) or "none")
    return out


def render(out):
    L = ["# 17.6a qualification (generated by qualify.py)", "", f"Verdict: {out['verdict']}", "",
         f"Thresholds: {out['thresholds']}. Sibling TV: pairwise {[round(x, 3) for x in out['sibling_tv']['pairwise']]}, "
         f"to ship {[round(x, 3) for x in out['sibling_tv']['to_ship']]}, suggested tv_min (1.5 x the largest pairwise) "
         f"{out['sibling_tv']['suggested_tv_min']}.", "",
         "| agent | margin vs ship (HP per game) | ship DB_BB starts/game | stuffed share | HP per start |",
         "| --- | ---: | ---: | ---: | ---: |"]
    def line(a, v):
        d = v["ship_dbbb"]
        f = lambda x, p=2: "-" if x is None else f"{x:.{p}f}"
        return f"| {a} | {v['margin']['mean']:.0f} | {d['starts_per_game']:.1f} | {f(d['stuffed_share'])} | {f(d['hp_per_start'], 1)} |"
    for a, v in out["reference"].items():
        L.append(line(a + " (reference)", v))
    for a, v in out["styles"].items():
        L.append(line(a, v))
    L += ["", "| style | TV min over ship and other styles | distinct | not weak | qualified |", "| --- | ---: | --- | --- | --- |"]
    for a, v in out["styles"].items():
        L.append(f"| {a} | {v['tv_min_over_all']:.3f} | {v.get('distinct', '-')} | {v.get('not_weak', '-')} | {v.get('qualified', '-')} |")
    if "split" in out:
        L += ["", f"Split (salt-hashed): reserved for evaluation {out['split']['reserved']}, train {out['split']['train']}."
              + (f" {out['split']['note']}" if out["split"]["note"] else "")]
    return "\n".join(L) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("freeze")
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)
    freeze = json.loads(Path(args.freeze).read_text())
    rows_dir = Path(freeze.get("rows", HERE / "qualify" / "rows"))
    if not rows_dir.is_absolute():
        rows_dir = ROOT / rows_dir
    out = score(freeze, rows_dir)
    text = render(out) if "reference" in out and out["styles"] else out["verdict"] + "\n"
    if args.out:
        Path(args.out).mkdir(parents=True, exist_ok=True)
        (Path(args.out) / "score.json").write_text(json.dumps(out, indent=1) + "\n")
        (Path(args.out) / "score.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
