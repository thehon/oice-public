#!/usr/bin/env python3
"""17.7a identity check (b). The anchor's stored per-row probabilities against the evaluator's forward.

The trainer, run with FICE_ANCHOR_DUMP=PATH and --base.cudagraphs=-1, writes one JSON line per kept learner agent and rollout step of
buffer 0: the learner's full observation row "o", the 46-wide legality mask "m", "term" (the env's terminal flag that precedes the
row: the recurrent state is zeroed first) and the anchor's probabilities "q". This replays each agent's rows in order through the CPU
FicePolicy of the same checkpoint (engine/fice_policy.c, the evaluator's forward, reached through libfice.so as bridge/policy.py does),
resetting its state on "term", feeding it the row's first `obs_size` columns (the 264-column v3 prefix of a v8 row; the whole row
otherwise) and the mask, and compares the masked softmax with q. Rows must be consecutive (t = 0, 1, 2, ...) per agent.

    check_identity.py DUMP.jsonl CHECKPOINT.bin [--tol 1e-4] [--max-report 5]

--tol is for a float32 trainer build; use about 1e-2 for bf16 (the 0.9748 bf16 agreement of the F7 Task 30 note).
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def replay(dump, checkpoint, tol=1e-4, max_report=5):
    from bridge.fice import Engine
    from bridge.policy import CheckpointPolicy
    rows = [json.loads(x) for x in Path(dump).read_text().splitlines() if x.strip()]
    if not rows:
        return {"rows": 0, "ok": False, "problems": ["the dump is empty"]}
    policy = CheckpointPolicy(str(checkpoint), engine=Engine())
    width = {3: 264}.get(policy.obs_spec, len(rows[0]["o"]))
    by_agent = {}
    for r in rows:
        by_agent.setdefault(r["a"], []).append(r)
    worst, bad, problems, resets, uniform = 0.0, [], [], 0, 0
    for agent, seq in sorted(by_agent.items()):
        policy.reset()
        for i, r in enumerate(seq):
            if i and r["t"] != seq[i - 1]["t"] + 1:
                problems.append(f"agent {agent}: rows are not consecutive at t {seq[i - 1]['t']} -> {r['t']}")
                break
            if r["term"]:
                policy.reset()
                resets += 1
            obs, mask = r["o"][:width], r["m"]
            policy.observe(obs, mask)
            policy.store_probs(mask)
            want = policy._engine.policy_last_probs(policy._handle, macros=True)
            diff = max(abs(a - b) for a, b in zip(want, r["q"]))
            legal_q = [q for q, m in zip(r["q"], mask) if m]
            if len(legal_q) > 1 and max(legal_q) - min(legal_q) < 1e-6:
                uniform += 1
            worst = max(worst, diff)
            if diff > tol and len(bad) < max_report:
                bad.append({"agent": agent, "t": r["t"], "max_abs_diff": diff})
    if uniform == len(rows):
        problems.append("q is exactly uniform over the legal actions on every row: the anchor's output is constant (its weights did not load)")
    ok = not bad and not problems
    return {"rows": len(rows), "agents": len(by_agent), "terminal_resets": resets, "obs_columns_read": width,
            "uniform_rows": uniform, "max_abs_diff": worst, "tol": tol, "first_differing": bad, "problems": problems, "ok": ok}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dump")
    parser.add_argument("checkpoint")
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--max-report", type=int, default=5)
    args = parser.parse_args(argv)
    out = replay(args.dump, args.checkpoint, args.tol, args.max_report)
    print(json.dumps(out, indent=2))
    print("anchor identity: identical within tol" if out["ok"] else "anchor identity: DIFFERS")
    return 0 if out["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
