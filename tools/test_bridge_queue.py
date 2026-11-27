"""14P.0d queue fixtures. The lockstep test plays real short games. No rental."""
import json
import math
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path

from tools.bridge_queue import (
    CROSS_GAME, LOG_DIR, eval_bridge_play, hardlink_tree, lockstep_schedules,
    physical_cores, run_block, smoke_play,
)
from tools.fabricate_checkpoint import abi_version, weight_count


def _spec3(directory: Path) -> Path:
    path = directory / "w.bin"
    obs, hidden, layers, act = 264, 8, 1, 42
    count = weight_count(obs, hidden, layers, act)
    with path.open("wb") as handle:
        for i in range(count):
            handle.write(struct.pack("<f", math.sin((i + 3) * 0.41) * 0.8))
    path.with_suffix(".json").write_text(json.dumps({
        "obs_size": obs, "hidden_size": hidden, "num_layers": layers,
        "act_sizes": [act], "obs_spec": 3, "abi": abi_version(), "sampling": "sample",
    }) + "\n", encoding="utf-8")
    return path


class BridgeQueueTest(unittest.TestCase):
    def test_schedules_match(self):
        from tools.bridge_queue import self_test
        self_test()

    def test_worker_slots_reach_the_task(self):
        seen = []

        def spy(task, port):
            tree = Path(task["tree"])
            log = tree / LOG_DIR
            log.mkdir(parents=True)
            (log / "fight.txt").write_text("log", encoding="utf-8")
            seen.append((task.get("cores"), task.get("jvm_cores"), port, tree))
            return smoke_play(task, port)

        manifest = {"cells": [
            {"name": "bot", "kind": "bot", "seed": 1, "games": 1, "chunk": 1, "args": []},
            {"name": "lock", "kind": "lock", "seed": 1, "games": 1, "chunk": 1, "args": []},
        ]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "src"
            (source / "third_party/comp_ais").mkdir(parents=True)
            (source / "keep.txt").write_text("ok", encoding="utf-8")
            (source / "third_party/comp_ais/BlackMamba.jar").write_text("no", encoding="utf-8")
            run_block(manifest, root / "out", workers=1, play=spy, disk=lambda path: 0.1,
                      cores=["0", "1"], tree_source=source, trees_root=root / "cells")
            tree = root / "cells" / "w0"
            self.assertTrue((tree / "keep.txt").is_file())
            self.assertFalse((tree / "third_party/comp_ais/BlackMamba.jar").exists())
            self.assertFalse((tree / LOG_DIR).exists())
        self.assertEqual(seen[0][0], "0")
        self.assertEqual(seen[0][1], "1")
        self.assertEqual(seen[0][2], seen[1][2])
        self.assertEqual(seen[1][0], "0,1")
        self.assertIsNone(seen[1][1])
        self.assertEqual(seen[0][3], seen[1][3])
        self.assertEqual(seen[0][2], 34000)

    def test_slots_stay_exclusive_under_uneven_tasks(self):
        current = set()
        clashes = []
        ports = set()
        guard = threading.Lock()

        def spy(task, port):
            slot = task["slot"]
            with guard:
                if slot in current:
                    clashes.append(slot)
                current.add(slot)
                ports.add(port)
            time.sleep(0.12 if task["start"] % 2 == 0 else 0.01)
            with guard:
                current.discard(slot)
            return smoke_play(task, port)

        manifest = {"cells": [{
            "name": "mix", "kind": "lock", "seed": 1, "games": 6, "chunk": 1, "args": [],
        }]}
        with tempfile.TemporaryDirectory() as tmp:
            run_block(manifest, Path(tmp), workers=2, play=spy, disk=lambda path: 0.1,
                      cores=["0", "1", "2", "3"])
        self.assertEqual(clashes, [])
        self.assertEqual(ports, {34000, 34002})

    def test_trees_inside_the_source_are_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "src"
            source.mkdir()
            (source / "keep.txt").write_text("ok", encoding="utf-8")
            with self.assertRaises(ValueError):
                hardlink_tree(source, source / "cells" / "w0")

    def test_physical_cores_follow_the_affinity_mask(self):
        import os
        cores = physical_cores()
        allowed = os.sched_getaffinity(0)
        self.assertGreaterEqual(len(cores), 1)
        for group in cores:
            cpus = [int(part) for part in group.split(",")]
            self.assertTrue(all(cpu in allowed for cpu in cpus))

    def test_block_manifest_is_not_a_launch(self):
        path = Path("eval/research/14P.0d/block-14.2b.json")
        payload = json.loads(path.read_text(encoding="utf-8"))
        self.assertFalse(payload["launch"])
        self.assertEqual(len(payload["cells"]), 64)
        self.assertEqual(sum(cell["kind"] == "bot" for cell in payload["cells"]), 6)

    def test_lockstep_games_depend_only_on_the_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            weights = _spec3(Path(tmp))
            log = Path(tmp) / "one.log.gz"
            common = ["--weights", str(weights), "--opponent-weights", str(weights),
                      "--honest", "1", "--search-threads", "1", "--rounds", "1",
                      "--round-frames", "400", "--c1", "ZEN", "--c2", "ZEN"]
            seat0 = lockstep_schedules(common + ["--search", "3,2,4"], 14, log)
            self.assertGreater(log.stat().st_size, 0)
            seat1 = lockstep_schedules(common + ["--opponent-search", "3,2,4"], 14)
        for label, report in (("seat0", seat0), ("seat1", seat1)):
            self.assertEqual(report["one"], report["chunks"], label)
            self.assertEqual(report["one"], report["singles"], label)
            hps = {tuple(game[0]["remaining_hps"]) for game in report["one"]}
            self.assertGreater(len(hps), 1)
        print(
            f"restart_s={seat0['restart_s']:.4f} one_s={seat0['one_s']:.3f} "
            f"single_s={seat0['single_s']:.3f}")
        self.assertGreater(seat0["restart_s"], 0.0)
        self.assertEqual(CROSS_GAME["search_object"][:5], "reset")


if __name__ == "__main__":
    unittest.main()
