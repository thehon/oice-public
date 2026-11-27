#!/usr/bin/env python3
"""Discard non-delayed agent diagnostics while preserving delay verification."""
import argparse
import gzip
import json
from pathlib import Path


CALL_FIELDS = ("call", "nd_frame", "nd_round", "is_control", "key", "delayed")


def open_input(path: Path):
    return gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with open_input(args.input) as source, args.output.open("w", encoding="utf-8") as destination:
        for line in source:
            if not line.strip():
                continue
            record = json.loads(line)
            if "call" in record:
                record = {field: record[field] for field in CALL_FIELDS if field in record}
            elif "round_end" in record:
                record = {"round_end": record["round_end"]}
            else:
                continue
            destination.write(json.dumps(record, sort_keys=True, separators=(",", ":")))
            destination.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
