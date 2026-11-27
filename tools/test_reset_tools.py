"""14.3b. The table writer and the fidelity scorer, on fixtures."""
import gzip
import json
import random
import tempfile
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reset_archive as ra
import reset_fidelity as rf


def entry(i, tag="neutral_close", split="train", n=5, **over):
    e = {"source_id": f"g{i}", "tag": tag, "split": split, "opponent": f"o{i % 3}", "frame": 100 + i,
         "actions": [[i % 40, (i + 1) % 40] for _ in range(n)], "state_hash": "%016x" % (i + 1),
         "delay": 14, "action_repeat": 4, "rounds": 1, "round_frames": 3600,
         "java_round_start": 1, "mirror_spawn": 0, "c1": "ZEN", "c2": "ZEN"}
    e.update(over)
    return e


class TableTest(unittest.TestCase):
    def test_only_train_entries(self):
        kept, counts = ra.select([entry(1), entry(2, split="validation"), entry(3, split="reserved")])
        self.assertEqual([e["source_id"] for e in kept], ["g1"])
        self.assertEqual(counts, {"train": 1, "validation": 1, "reserved": 1})

    def test_validation_split_refused(self):
        with self.assertRaises(ra.TableRefused):
            ra.select([entry(1)], split="validation")
        with self.assertRaises(ra.TableRefused):
            ra.select([entry(1, split="validation")])

    def test_format_and_config_checks(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "t.txt"
            info = ra.write_table([entry(1), entry(2, tag="wakeup", n=2)], out)
            lines = out.read_text().splitlines()
            self.assertTrue(lines[0].startswith("#reset-table v1 delay=14 action_repeat=4 rounds=1"))
            self.assertEqual(lines[1].split()[:4], ["E", "0", "5", "0000000000000002"])
            self.assertEqual(len(lines[1].split()[4]), 4 * 5)
            self.assertEqual(lines[2].split()[1], "4")
            self.assertEqual(info["per_tag"]["wakeup"], 1)
            with self.assertRaises(ra.TableRefused):
                ra.write_table([entry(1), entry(2, delay=8)], out)
            with self.assertRaises(ra.TableRefused):
                ra.write_table([entry(1, rounds=3)], out)
            with self.assertRaises(ra.TableRefused):
                ra.write_table([entry(1, state_hash="abc")], out)


def probs(p):
    return [p, 1.0 - p]


def record(checkpoint, tag, i, w_shift, hp_shift=0.0, win_loss=0.0, rng=None):
    rng = rng or random.Random(i)
    ref_hp = [rng.gauss(0, 10) for _ in range(20)]
    ref = {"first_probs": probs(0.5), "next_probs": [probs(0.5)] * 8,
           "hp_diffs": ref_hp, "wins": [1.0 if h > 0 else 0.0 for h in ref_hp]}

    def arm(shift):
        return {"first_probs": probs(0.5 + shift), "next_probs": [probs(0.5 + shift)] * 8,
                "hp_diffs": [h + hp_shift for h in ref_hp],
                "wins": [max(0.0, w - win_loss) for w in ref["wins"]],
                "hidden_rel_l2": [0.01, 0.02]}
    return {"checkpoint": checkpoint, "tag": tag, "position": f"{tag}{i}",
            "arms": {"ref": ref, "32": arm(w_shift[0]), "64": arm(w_shift[1])}}


def document(shifts, **kw):
    cps = ["a", "b"]
    return {"checkpoints": cps, "records": [
        record(c, t, i, shifts, **kw) for c in cps for t in ("x", "y") for i in range(30)]}


class ScoreTest(unittest.TestCase):
    def test_kl(self):
        self.assertAlmostEqual(rf.kl([0.5, 0.5], [0.5, 0.5]), 0.0)
        self.assertGreater(rf.kl([0.9, 0.1], [0.5, 0.5]), 0.3)

    def test_w32_selected_when_it_passes(self):
        v = rf.score(document((0.0, 0.0)))
        self.assertEqual(v["selected_w"], 32)
        self.assertEqual(v["verdict"], "W32")
        cell = v["cells"]["32|a|x"]
        self.assertEqual(cell["hidden_rel_l2_by_layer"], [0.01, 0.02])

    def test_w64_when_only_it_passes(self):
        v = rf.score(document((0.3, 0.0)))
        self.assertEqual(v["selected_w"], 64)

    def test_neither_passing_is_full_prefix(self):
        v = rf.score(document((0.3, 0.3)))
        self.assertIsNone(v["selected_w"])
        self.assertEqual(v["verdict"], "full_prefix")

    def test_a_bad_tag_or_checkpoint_fails_the_arm(self):
        doc = document((0.0, 0.0))
        for r in doc["records"]:
            if r["checkpoint"] == "b" and r["tag"] == "y":
                r["arms"]["32"]["first_probs"] = probs(0.8)
        self.assertEqual(rf.score(doc)["selected_w"], 64)

    def test_closed_loop_gates(self):
        # A fixed HP loss of 8 against a reference SD near 10/sqrt(20) fails gate (c).
        self.assertIsNone(rf.score(document((0.0, 0.0), hp_shift=-8.0))["selected_w"])
        self.assertIsNone(rf.score(document((0.0, 0.0), win_loss=1.0))["selected_w"])

    def test_missing_cell_is_an_error(self):
        doc = document((0.0, 0.0))
        doc["records"] = [r for r in doc["records"] if not (r["checkpoint"] == "b" and r["tag"] == "y")]
        with self.assertRaises(ValueError):
            rf.score(doc)

    def test_lookup_joins_one_row_and_bots_are_named(self):
        row = entry(1, frame=10)
        found = rf.lookup_positions([row], [{
            "source_id": "g1", "tag": "neutral_close", "frame": 10, "opponent": "o1"}])
        self.assertEqual(found[0]["actions"], row["actions"])
        with self.assertRaises(ValueError):
            rf.lookup_positions([], [{"source_id": "g1", "tag": "neutral_close", "frame": 10,
                                      "opponent": "o1"}])
        self.assertEqual(rf.opponent_kind("bot8"), ("bot", 8))
        self.assertEqual(rf.opponent_kind("s39a-gen2-d14-s73"), ("weights", None))

    def test_fidelity_fixture_scores(self):
        import subprocess
        binary = Path("engine/build/fice_archive")
        fixture = Path("engine/build/fidelity_fixture.json")
        proc = subprocess.run([str(binary), "fidelity-self-test"], check=False,
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        document = json.loads(fixture.read_text(encoding="utf-8"))
        self.assertEqual(document["checkpoints"], ["fixture"])
        self.assertEqual(len(document["records"]), 2)
        arm = document["records"][1]["arms"]["32"]
        self.assertEqual(len(arm["first_probs"]), 42)
        self.assertEqual(len(arm["next_probs"]), 8)
        self.assertEqual(len(arm["hp_diffs"]), 20)
        self.assertEqual(len(arm["wins"]), 20)
        self.assertEqual(len(arm["hidden_rel_l2"]), 1)
        self.assertGreater(arm["hidden_rel_l2"][0], 0.0)
        verdict = rf.score(document)
        self.assertIn(verdict["verdict"], ("W32", "W64", "full_prefix"))

    def test_select_is_validation_only_stratified_and_seeded(self):
        entries = [entry(i, tag="wakeup", split="validation" if i % 2 else "train",
                         opponent=f"o{i % 4}") for i in range(2000)]
        picked = rf.select(entries, per_tag=40)
        self.assertEqual(len(picked), 40)
        self.assertTrue(all(e["split"] == "validation" for e in picked))
        self.assertEqual({e["opponent"] for e in picked}, {"o1", "o3"})
        self.assertEqual([e["source_id"] for e in picked],
                         [e["source_id"] for e in rf.select(entries, per_tag=40)])
        self.assertEqual(rf.SELECTION_SEED, 14302)


if __name__ == "__main__":
    unittest.main()
