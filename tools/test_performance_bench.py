"""14P.0c. The smoke does not launch a trainer or a rental."""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from tools.performance_bench import (
    gpu_present, load_corpus, output_digest, run_mode, score_pair, smoke,
)


def _finished(kind="kernel", seconds=2.0, digest="abc", exit_code=0, completed=4,
              instrumented=False, flags=None):
    from tools.performance_bench import build_flags, sha256_bytes, canonical, sha256_file, CORPUS, source_hashes
    config = {
        "mode": "search",
        "kind": kind,
        "build_flags": flags if flags is not None else build_flags(),
        "corpus_sha256": sha256_file(CORPUS),
        "source": source_hashes(),
        "binary": None,
        "binary_sha256": None,
    }
    return {
        "mode": "search",
        "kind": kind,
        "exit": exit_code,
        "requested": completed,
        "completed": completed,
        "seconds": seconds,
        "digest": digest,
        "raw": "kept\n",
        "reason": None,
        "instrumented": instrumented,
        "config": config,
        "config_sha256": sha256_bytes(canonical(config)),
    }


class PerformanceBenchTest(unittest.TestCase):
    def test_corpus_covers_the_required_cases(self):
        rows = load_corpus()
        self.assertGreaterEqual(len(rows), 200)
        self.assertGreaterEqual(len(rows[0]["obs"]), 200)
        self.assertGreaterEqual(len(rows[0]["mask"]), 40)

    def test_a_wrong_output_changes_the_digest(self):
        original = '{"id":0,"action":1,"candidates":[1],"sums":[2]}\n'
        changed = '{"id":0,"action":9,"candidates":[1],"sums":[2]}\n'
        self.assertNotEqual(output_digest(original), output_digest(changed))

    def test_forbidden_names_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "corpus.json"
            payload = {"rows": [{"name": "BlackMamba", "seat": 0}]}
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_corpus(path)

    def test_trainer_mode_refuses_without_a_gpu(self):
        self.assertFalse(gpu_present())
        with tempfile.TemporaryDirectory() as tmp:
            record = run_mode("trainer", Path(tmp))
        self.assertEqual(record["reason"], "refused: no GPU")
        self.assertEqual(record["completed"], 0)
        scored = score_pair(record, record)
        self.assertFalse(scored["ok"])

    def test_scorer_keeps_kinds_apart_and_refuses_bad_work(self):
        digest = "abc"
        base = _finished(seconds=4.0, digest=digest)
        faster = _finished(seconds=2.0, digest=digest)
        scored = score_pair(base, faster)
        self.assertTrue(scored["ok"])
        self.assertEqual(scored["kind"], "kernel")
        self.assertEqual(scored["speedup"], 2.0)
        self.assertFalse(score_pair(base, _finished(kind="sampling", seconds=2.0, digest=digest))["ok"])
        self.assertFalse(score_pair(base, _finished(seconds=2.0, digest=digest, instrumented=True))["ok"])
        incomplete = _finished(seconds=2.0, digest=digest, completed=4)
        incomplete["completed"] = 3
        self.assertFalse(score_pair(base, incomplete)["ok"])
        failed = _finished(seconds=2.0, digest=digest, exit_code=1)
        self.assertFalse(score_pair(base, failed)["ok"])
        dropped = _finished(seconds=2.0, digest=digest)
        dropped["raw"] = None
        self.assertFalse(score_pair(base, dropped)["ok"])
        stale = _finished(seconds=2.0, digest=digest, flags={"ENV_EVAL_CFLAGS": "stale", "SEARCH_CFLAGS": "stale"})
        self.assertFalse(score_pair(base, stale)["ok"])
        self.assertFalse(score_pair(base, _finished(seconds=2.0, digest="other"))["ok"])
        self.assertFalse(score_pair(base, _finished(seconds=0.0, digest=digest))["ok"])
        same = _finished(seconds=2.0, digest=digest)
        refused = score_pair(same, _finished(seconds=2.0, digest=digest), reference="frozen-other")
        self.assertFalse(refused["ok"])
        self.assertIn("frozen reference", refused["reason"])

    def test_smoke(self):
        spec = importlib.util.spec_from_file_location(
            "score_14p0c", Path("eval/research/14P.0c/score.py"))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertIs(module.score_pair, score_pair)
        smoke()


if __name__ == "__main__":
    unittest.main()
