import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from tools import pressure


class PressureManifestTest(unittest.TestCase):
    def test_family_is_disjoint_and_has_the_frozen_counts(self):
        family = pressure.load_family()
        counts = {}
        for item in family["validation"]["combinations"]:
            counts[item["style"]] = counts.get(item["style"], 0) + 1
        self.assertEqual(counts, {"poke": 12, "jump": 4, "whiff": 2, "throw": 2})
        self.assertFalse(family["train_ids"] & family["validation_ids"])
        self.assertEqual(len(family["train_ids"] | family["validation_ids"]), 80)

    def test_validation_is_lowest_hash_per_style(self):
        family = pressure.load_family()
        for style in pressure.STYLE_ORDER:
            rows = [item for item in pressure.combinations() if item["style"] == style]
            reserved = sorted(rows, key=lambda item: pressure.combination_hash(
                style, item["params"]))[:(len(rows) * 25 + 99) // 100]
            got = sorted(item["id"] for item in family["validation"]["combinations"]
                         if item["style"] == style)
            self.assertEqual(got, sorted(item["id"] for item in reserved))

    def test_reader_refuses_overlap_and_bad_parameters(self):
        family = pressure.load_family()
        train = family["train"]["combinations"]
        validation = family["validation"]["combinations"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "train.json").write_text(json.dumps({
                "version": pressure.VERSION, "split": "train",
                "sha256": hashlib.sha256(pressure.canonical(train).encode()).hexdigest(),
                "combinations": train}), encoding="utf-8")
            (root / "validation.json").write_text(json.dumps({
                "version": pressure.VERSION, "split": "validation",
                "sha256": hashlib.sha256(pressure.canonical(validation + train[:1]).encode()).hexdigest(),
                "combinations": validation + train[:1]}), encoding="utf-8")
            with self.assertRaises(ValueError):
                pressure.load_family(root)

    def test_reader_refuses_unknown_and_out_of_range(self):
        for change in ({"unknown": 1}, {"range": 999}):
            entries = [dict(item) for item in pressure.combinations()]
            entries[0]["params"].update(change)
            manifest = pressure._manifest(entries, "train")
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / "train.json"
                path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaises(ValueError):
                    pressure.load_manifest(path)

    def test_v2_is_calibrated_and_v1_is_superseded(self):
        family = pressure.load_family(version=2)
        self.assertEqual(len(family["train_ids"] | family["validation_ids"]), 80)
        self.assertEqual(family["validation"]["prefix"], "tal-pressure-v2:")
        v1 = pressure.load_family(version=1)
        self.assertEqual(v1["train"]["status"], "superseded")
        self.assertEqual(v1["train"]["superseded_by"], pressure.VERSION_V2)
        cal = pressure.load_calibration()
        poke = family["train"]["combinations"][0]
        while poke["style"] != "poke":
            poke = family["train"]["combinations"][
                family["train"]["combinations"].index(poke) + 1]
        self.assertLessEqual(poke["params"]["range"],
                             cal["attacks"][poke["params"]["opener"]]["max"])

    def test_calibration_has_every_attack_and_an_engine_commit(self):
        cal = pressure.load_calibration()
        self.assertEqual(set(cal["attacks"]), {
            "STAND_A", "STAND_B", "CROUCH_A", "CROUCH_B", "STAND_FB",
            "STAND_F_D_DFB", "STAND_D_DB_BB", "THROW_A"})
        self.assertRegex(cal["engine_commit"], r"^[0-9a-f]{40}$")
        for band in cal["attacks"].values():
            self.assertGreaterEqual(band["max"], 0)

    def test_audit_reports_intended_mechanics(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            report = pressure.audit(Path(tmp) / "audit.json", ids_filter=[10, 58, 74, 82])
        self.assertEqual(set(report["checks"]), {"10", "58", "74", "82"})
        self.assertTrue(all(item["pass"] for item in report["checks"].values()))

    def test_v3_forecast_manifests_keep_v2_params(self):
        v2 = {item["id"]: item for item in pressure.combinations(2)}
        v3 = pressure.combinations(3)
        self.assertEqual([item["id"] for item in v3], list(range(90, 154)))
        for index, item in enumerate(v3):
            source = v2[10 + index]
            self.assertEqual(item["params"], source["params"])
        family = pressure.load_family(version=3)
        self.assertEqual(len(family["train_ids"] | family["validation_ids"]), 64)
        self.assertEqual(family["validation"]["prefix"], "tal-pressure-v3:")

    def test_forecast_audit_smoke(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            report = pressure.audit(Path(tmp) / "audit-v3.json", ids_filter=[90, 138],
                                    version=3)
        self.assertTrue(all(item["pass"] for item in report["checks"].values()))

    def test_c_enum_has_one_id_per_combination(self):
        header = (pressure.ROOT / "engine/fice.h").read_text(encoding="utf-8")
        import re
        body = re.search(r"typedef enum \{(.*?)\}\s*FiceBotId;", header, re.S).group(1)
        names = re.findall(r"\bFICE_BOT_PRESS_(?:POKE|JUMP|WHIFF|THROW)_\d{2}\b", body)
        forecast = re.findall(r"\bFICE_BOT_PRESS_F(?:POKE|JUMP)_\d{2}\b", body)
        self.assertEqual(len(names), 80)
        self.assertEqual(len(forecast), 64)


if __name__ == "__main__":
    unittest.main()
