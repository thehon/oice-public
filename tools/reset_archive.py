#!/usr/bin/env python3
"""14.3b. Turn a qualified position archive into the text table the env restores from.

    python3 tools/reset_archive.py build --archive eval/research/14.3a/archive2 \
        --out eval/research/14.3b/reset_table.txt

Only entries whose split is `train` are written. A validation or reserved entry
is never a training reset draw (14.3b amendment 2 and 6), so the writer refuses
to include one and the sidecar records the split counts. The archive must pass
position_archive.audit_archive (training_allowed), and every entry must agree
on the config the env checks at load time.

Table format (read by fice_reset_load in env/ocean/fice/fice.h):
    #reset-table v1 delay=14 action_repeat=4 rounds=1 round_frames=3600 java=1 mirror=0 c1=ZEN c2=ZEN
    E <tag index> <n decisions> <state hash, 16 hex> <2n action bytes, hex>
The tag index is the position in position_archive.TAGS.
"""
import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import position_archive as pa  # noqa: E402

CONFIG_KEYS = ("delay", "action_repeat", "rounds", "round_frames", "java_round_start",
               "mirror_spawn", "c1", "c2")


class TableRefused(ValueError):
    pass


def _actions(entry):
    raw = entry["actions"]
    if isinstance(raw, str):
        raw = json.loads(raw)
    out = []
    for pair in raw:
        a0, a1 = int(pair[0]), int(pair[1])
        if not (0 <= a0 < 256 and 0 <= a1 < 256):
            raise TableRefused("action does not fit a byte")
        out.append((a0, a1))
    return out


def select(entries, split="train"):
    """The entries a reset may draw. Anything not in `split` is dropped and counted."""
    if split != "train":
        raise TableRefused("a reset table is built from the train split only")
    kept, counts = [], {}
    for entry in entries:
        counts[entry.get("split")] = counts.get(entry.get("split"), 0) + 1
        if entry.get("split") == "train":
            kept.append(entry)
    if not kept:
        raise TableRefused("no train entries")
    return kept, counts


def config_of(entries):
    first = {key: entries[0].get(key) for key in CONFIG_KEYS}
    for entry in entries:
        for key in CONFIG_KEYS:
            if entry.get(key) != first[key]:
                raise TableRefused(f"entries disagree on {key}: {entry.get(key)} vs {first[key]}")
    if first["rounds"] != 1:
        raise TableRefused("a reset restores from the round start; the table needs rounds 1")
    if first["mirror_spawn"] != 0:
        raise TableRefused("the training env does not mirror the spawn")
    return first


def write_table(entries, out):
    config = config_of(entries)
    lines = [
        "#reset-table v1 delay=%d action_repeat=%d rounds=%d round_frames=%d java=%d mirror=%d c1=%s c2=%s"
        % (config["delay"], config["action_repeat"], config["rounds"], config["round_frames"],
           config["java_round_start"], config["mirror_spawn"], config["c1"], config["c2"])
    ]
    per_tag = {tag: 0 for tag in pa.TAGS}
    longest = 0
    for entry in entries:
        tag = entry["tag"]
        if tag not in pa.TAGS:
            raise TableRefused(f"unknown tag {tag}")
        actions = _actions(entry)
        if not actions:
            raise TableRefused("an entry has no decisions")
        digest = entry.get("state_hash")
        if not isinstance(digest, str) or len(digest) != 16:
            raise TableRefused("an entry has no 16-hex state_hash")
        hexed = "".join("%02x%02x" % pair for pair in actions)
        lines.append("E %d %d %s %s" % (pa.TAGS.index(tag), len(actions), digest, hexed))
        per_tag[tag] += 1
        longest = max(longest, len(actions))
    text = "\n".join(lines) + "\n"
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="ascii")
    return {"entries": len(entries), "per_tag": per_tag, "longest_decisions": longest,
            "config": config, "tags": list(pa.TAGS),
            "sha256": hashlib.sha256(text.encode("ascii")).hexdigest()}


def read_entries(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def build(archive_dir, out):
    archive_dir = Path(archive_dir)
    manifest_path = archive_dir / "manifest.json"
    entries_path = archive_dir / "entries.jsonl.gz"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    audit = pa.audit_archive(manifest)
    if not audit["training_allowed"]:
        raise TableRefused("archive may not train: " + "; ".join(audit["reasons"]))
    entries, split_counts = select(read_entries(entries_path))
    info = write_table(entries, out)
    info.update({
        "source_split_counts": split_counts,
        "split": "train",
        "archive_manifest_sha256": pa.sha256_file(manifest_path),
        "archive_entries_sha256": pa.sha256_file(entries_path),
        "audit": audit,
    })
    Path(str(out) + ".json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return info


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--archive", required=True)
    b.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    try:
        info = build(args.archive, args.out)
    except TableRefused as exc:
        print(f"reset_archive: refused: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({k: info[k] for k in ("entries", "per_tag", "longest_decisions", "sha256")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
