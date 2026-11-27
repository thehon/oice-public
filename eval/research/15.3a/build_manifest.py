#!/usr/bin/env python3
"""Task 15.3a.6a. Writes eval/research/15.3a/manifest.json from the reviewer's 15.3a.6 freeze.

Every hash is recomputed from the files (prove_weights); the manifest is not fabricated. The code pin is the commit
this was run on, which must be a clean commit that contains the tools, so run it after committing them. Then
`manifest.sha256` is written beside it: run.sh refuses a manifest whose hash differs.

    .venv/bin/python eval/research/15.3a/build_manifest.py
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT))
from tools import threat_probe as tp  # noqa: E402
from tools.research14_manifest import prove_weights  # noqa: E402

CK = "eval/bridge_checkpoints"
SHIP = f"{CK}/s41c-ctl-d14-s101/0000000099614720.bin"
# id, role, split, line14_reserved, opponent weights, games (half per seat)
FAMILIES = (
    ("exp1", "pressure", "fitting", False, f"{CK}/s34a2-exp-shipsearch-s95/0000000099614720.bin", 40),
    ("s42c", "contrast", "fitting", False, f"{CK}/s42c-cont-d14-s104/0000000099614720.bin", 40),
    ("exp2", "pressure", "calibration", False, f"{CK}/s40b2-exp-picksearch-fromexp1-s99/0000000099614720.bin", 20),
    ("s42b", "contrast", "calibration", False, f"{CK}/s42b-cont-d14-s103/0000000099614720.bin", 20),
    ("s43a", "pressure", "evaluation", True, f"{CK}/s43a-atk-ship_plain-L1-s111/0000000099614720.bin", 20),
    ("s43c", "pressure", "evaluation", True, f"{CK}/s43c-atk-ship_searched-L1-s113/0000000099614720.bin", 20),
    ("s43e", "pressure", "evaluation", True, f"{CK}/s43e-atk-checkpoint_mixture-L1-s115/0000000099614720.bin", 20),
    ("s43g", "pressure", "evaluation", True, f"{CK}/s43g-atk-configuration_mixture-L1-s117/0000000099614720.bin", 20),
    ("self", "contrast", "evaluation", False, SHIP, 20),
    ("s42a", "contrast", "evaluation", False, f"{CK}/s42a-cont-d14-s102/0000000099614720.bin", 20),
)
FIRST_SEED, SEED_STEP = 170000, 1000


def identity(rel):
    loaded, sidecar, digest = prove_weights(rel)
    return {"weights": rel, "weights_sha256": digest, "sidecar": str(Path(loaded["sidecar"]).relative_to(ROOT)),
            "sidecar_sha256": loaded["sidecar_sha256"], "sampling": sidecar["sampling"],
            "obs_spec": sidecar["obs_spec"], "obs_size": sidecar["obs_size"], "abi": sidecar["abi"]}


def build():
    document = json.loads((ROOT / "eval/research/15.3a/manifest.example.json").read_text(encoding="utf-8"))
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()
    document["fabricated"] = False
    document["code_pin"] = dict(tp.current_pin(), git=head)
    document["backend"].update(rounds=1, round_frames=3600, search_threads=2)
    document["actor"] = identity(SHIP)
    document["families"], document["games"] = [], []
    for fid, role, split, reserved, weights, total in FAMILIES:
        document["families"].append({"id": fid, "role": role, "split": split, "line14_reserved": reserved,
                                     "opponent": dict(kind="checkpoint", **identity(weights))})
        for g in range(total // 2):
            for seat in (0, 1):
                seed = FIRST_SEED + SEED_STEP * g
                document["games"].append({"game_id": f"sim-{fid}-seat{seat}-seed{seed}", "family": fid,
                                          "seat": seat, "seed": seed})
    document["quota"] = {"per_stratum_per_game": 6}
    document["thresholds"]["min_decisions_per_family"] = 100
    document["outputs"] = ["eval/research/15.3a/run/score"]
    return document


def main():
    document = build()
    text = json.dumps(document, indent=1) + "\n"
    out = ROOT / "eval/research/15.3a/manifest.json"
    out.write_text(text, encoding="utf-8")
    (ROOT / "eval/research/15.3a/manifest.sha256").write_text(
        hashlib.sha256(text.encode()).hexdigest() + "  manifest.json\n", encoding="utf-8")
    print(f"wrote {out} ({len(document['games'])} games, pin {document['code_pin']['git'][:10]})")


if __name__ == "__main__":
    main()
