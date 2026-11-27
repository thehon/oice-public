#!/usr/bin/env python3
import json
import sys
with open(sys.argv[1]) as f: data = json.load(f)
if isinstance(data, dict):
    if "rounds" not in data:
        raise SystemExit("No per-round frame data found")
    # F0 log inspection: max_hp, character_names, and stage_size are run metadata.
    data = {"rounds": data["rounds"]}
print(json.dumps(data, sort_keys=True, separators=(",", ":")))
