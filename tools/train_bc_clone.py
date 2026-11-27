#!/usr/bin/env python3
"""18.3b behavioural-cloning trainer: one held-in Java bot's 18.0b dataset in, one FICE_ABI_RESMLP clone out.

    train_bc_clone.py --bot Thunder2021 --dataset eval/research/18.0/dataset --out eval/research/18.3/clones
                      [--hidden 256 --layers 3 --epochs 8 --batch 1024 --lr 2e-3 --seed 0 --max-games 400 --max-rows 1500000]

Dependency: PyTorch (a CPU wheel is enough; the repo's .venv has none, so install it in a separate venv and run this with that
interpreter: `python3 -m venv ~/tv && ~/tv/bin/pip install torch numpy`; torch's CPU wheel does not bring numpy). The materializer, the dataset reader and the
exporter below are standard library only and are tested without torch; only `train()` imports it.

Rows. The 18.0b dataset holds per-game key streams and cc action labels, no observations (reviewer note 1 of 18.0b). Each game is
replayed through the C engine by engine/build/bc_materialize (engine/fice_bc_obs.h), which rebuilds the target seat's spec-9
row (752 floats, delay 14, cadence cc, use_live_control 0) and the legal mask at every decision frame. engine/tests/
test_bc_materialize.c proves those rows equal the cc env's bit for bit. Rows whose label is -1 (the bot's keys matched no macro) are
excluded, as are rows whose label is illegal under the mask; both counts are reported.

Net. The deployed resmlp actor of DESIGN_RESMLP.md section 2 at H=256, L=3: stem (fc1, fc2, LayerNorm), pre-LN residual blocks,
output LayerNorm, a bias-free (46+1)-row decoder whose value row is exported as zero (a clone has no critic). Loss: cross-entropy of
the label over the 46 actions with illegal actions masked, on decision rows only. The exported `.bin` is the flat float32 file of
section 2 with every tensor 8-float aligned, the `.json` its sidecar (abi 6, arch resmlp, obs_spec 9, cadence_mode cc,
use_live_control false, value_row zero), loadable by fice_policy_load.

BlackMamba is held out and refused in the bot name, the dataset path, every record and the sidecar.
"""
from __future__ import annotations

import argparse
import array
import gzip
import hashlib
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import bc_export  # noqa: E402

OBS = 752
ACTIONS = 46
ISSUABLE = 42
MASK_BYTES = 48
ROW_BYTES = 12 + MASK_BYTES + OBS * 4
CHARS = ROOT / "third_party/FightingICE7.1/data/characters"
MATERIALIZE = ROOT / "engine/build/bc_materialize"
CLONED = bc_export.CLONED
ROUND_FRAMES = 3600


class Refusal(SystemExit):
    pass


def refuse_blackmamba(text, where):
    if "blackmamba" in str(text).lower():
        print(f"REFUSED: {where} names BlackMamba. It is held out and is never cloned.", file=sys.stderr)
        raise Refusal(2)


def build_materializer():
    subprocess.run(["make", "-C", str(ROOT / "engine"), "build/bc_materialize"], check=True, capture_output=True)
    return MATERIALIZE


def games(dataset, bot, split):
    """The records of one bot's split, in shard order. A record naming BlackMamba anywhere is refused."""
    refuse_blackmamba(bot, "bot")
    refuse_blackmamba(dataset, "dataset path")
    root = Path(dataset) / bot / split
    if not root.is_dir():
        raise SystemExit(f"train_bc_clone: no {split} data for {bot} under {dataset}")
    for shard in sorted(root.glob("shard-*.jsonl.gz")):
        with gzip.open(shard, "rt") as fh:
            for line in fh:
                rec = json.loads(line)
                refuse_blackmamba(rec.get("bot", ""), f"record in {shard.name}")
                yield rec


def game_input(rec):
    """The materializer's text for one game: "round frame key_p1 key_p2 label is_decision" per frame."""
    lines, at = [], 0
    for rnd, length in enumerate(rec["round_lengths"]):
        for frame in range(length):
            lines.append(f"{rnd} {frame} {rec['keys_p1'][at]} {rec['keys_p2'][at]} {rec['cc_action_id'][at]} "
                         f"{rec['is_decision'][at]}\n")
            at += 1
    if at != len(rec["keys_p1"]) or at != len(rec["cc_action_id"]):
        raise SystemExit(f"train_bc_clone: game {rec.get('game')} round_lengths do not cover its frames")
    return "".join(lines)


def materialize_game(rec, binary=None, chars=CHARS, round_frames=ROUND_FRAMES, hp=400, live_control=0):
    """-> dict(rows, mismatches, labels, rounds, frames, masks, obs): rows decision frames with a label 0..41; masks is rows*48 bytes
    and obs rows*752 float32 as bytes. Raises on a materializer failure."""
    binary = binary or build_materializer()
    c1, c2 = rec["chars"]
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "game.txt", Path(tmp) / "rows.bin"
        src.write_text(game_input(rec))
        cmd = [str(binary), "--chars", str(chars), "--c1", str(c1), "--c2", str(c2), "--frames", str(round_frames),
               "--rounds", str(len(rec["round_lengths"])), "--seat", str(rec["target_seat"]), "--hp1", str(hp),
               "--hp2", str(hp), "--in", str(src), "--out", str(dst), "--live-control", "1" if live_control else "0"]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise SystemExit(f"train_bc_clone: bc_materialize failed on {rec.get('bot')} game {rec.get('game')}: "
                             f"{res.stderr.strip()[-300:]}")
        raw = dst.read_bytes()
    if raw[:4] != b"BCM1":
        raise SystemExit("train_bc_clone: bc_materialize output has no BCM1 header")
    rows, width, mismatches = struct.unpack("<iii", raw[4:16])
    if width != OBS or len(raw) != 16 + rows * ROW_BYTES:
        raise SystemExit(f"train_bc_clone: bc_materialize output is {len(raw)} bytes for {rows} rows of width {width}")
    labels, rounds, frames = [], [], []
    masks, obs = bytearray(), bytearray()
    for i in range(rows):
        base = 16 + i * ROW_BYTES
        label, rnd, frame = struct.unpack("<iii", raw[base:base + 12])
        labels.append(label)
        rounds.append(rnd)
        frames.append(frame)
        masks += raw[base + 12:base + 12 + MASK_BYTES]
        obs += raw[base + 12 + MASK_BYTES:base + ROW_BYTES]
    return {"rows": rows, "mismatches": mismatches, "labels": labels, "rounds": rounds, "frames": frames,
            "masks": bytes(masks), "obs": bytes(obs)}


# ---- the exported file ----------------------------------------------------------------------------------------------

def align8(n):
    return (n + 7) & ~7


def weight_count(obs, hidden, layers):
    """fice_resmlp_weight_count, DESIGN_RESMLP.md section 2."""
    n = 0
    for size in (hidden * obs, hidden * hidden, hidden, hidden, (ACTIONS + 1) * hidden):
        n = align8(n + size)
    for _ in range(layers):
        for size in (hidden, hidden, hidden * hidden, hidden * hidden):
            n = align8(n + size)
    return align8(align8(n + hidden) + hidden)


def assemble_resmlp(tensors, obs, hidden, layers):
    """tensors is a dict of flat float sequences: stem_fc1, stem_fc2, stem_ln_w, stem_ln_b, dec, then blk{l}_{ln_w,ln_b,fc1,fc2},
    out_ln_w, out_ln_b. Returns the file's bytes (float32, little endian, every tensor padded to 8 floats). Sizes are checked."""
    order = [("stem_fc1", hidden * obs), ("stem_fc2", hidden * hidden), ("stem_ln_w", hidden), ("stem_ln_b", hidden),
             ("dec", (ACTIONS + 1) * hidden)]
    for layer in range(layers):
        order += [(f"blk{layer}_ln_w", hidden), (f"blk{layer}_ln_b", hidden), (f"blk{layer}_fc1", hidden * hidden),
                  (f"blk{layer}_fc2", hidden * hidden)]
    order += [("out_ln_w", hidden), ("out_ln_b", hidden)]
    flat = array.array("f")
    for name, size in order:
        values = tensors[name]
        if len(values) != size:
            raise ValueError(f"{name} has {len(values)} floats, expected {size}")
        flat.extend(values)
        flat.extend([0.0] * (align8(len(flat)) - len(flat)))
    if len(flat) != weight_count(obs, hidden, layers):
        raise ValueError("assembled file does not match fice_resmlp_weight_count")
    if sys.byteorder != "little":
        flat.byteswap()
    return flat.tobytes()


def git_commit():
    res = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def clone_sidecar(bot, hidden, layers, run_id, extra=None, sampling="sample", live_control=False):
    side = {"abi": 6, "arch": "resmlp", "obs_size": OBS, "obs_spec": 9, "hidden_size": hidden, "num_layers": layers,
            "act_sizes": [ACTIONS], "hold_actions": False, "cadence_mode": "cc", "use_live_control": bool(live_control),
            "sampling": sampling, "value_row": "zero", "priv_critic": 0, "priv_critic_legal_only": 0,
            "aux_pred_coef": 0.0, "run_id": run_id, "global_step": 0, "commit": git_commit(), "bc_bot": bot}
    side.update(extra or {})
    refuse_blackmamba(json.dumps(side), "sidecar")
    return side


def write_clone(prefix, tensors, hidden, layers, bot, extra=None, live_control=False):
    """Writes <prefix>.bin and <prefix>.json. Row 46 of the decoder (the value) is zeroed: a clone has no critic."""
    refuse_blackmamba(prefix, "output path")
    dec = list(tensors["dec"])
    dec[ACTIONS * hidden:(ACTIONS + 1) * hidden] = [0.0] * hidden
    tensors = dict(tensors, dec=dec)
    prefix = Path(prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    blob = assemble_resmlp(tensors, OBS, hidden, layers)
    prefix.with_suffix(".bin").write_bytes(blob)
    side = clone_sidecar(bot, hidden, layers, prefix.stem, extra, live_control=live_control)
    prefix.with_suffix(".json").write_text(json.dumps(side, indent=1, sort_keys=True) + "\n")
    return prefix.with_suffix(".bin"), prefix.with_suffix(".json")


# ---- training (torch) -----------------------------------------------------------------------------------------------

def require_torch():
    try:
        import torch  # noqa: F401
        import numpy  # noqa: F401
    except ImportError:
        raise SystemExit("train_bc_clone: training needs PyTorch and numpy, and the repo .venv has neither. Install a CPU torch "
                         "wheel in a separate venv (python3 -m venv ~/tv && ~/tv/bin/pip install torch numpy) and run this script "
                         "with that interpreter.") from None
    import torch
    return torch


def build_net(torch, hidden, layers, seed):
    nn = torch.nn
    F = torch.nn.functional

    class ResMlp(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(OBS, hidden, bias=False)
            self.fc2 = nn.Linear(hidden, hidden, bias=False)
            self.ln = nn.LayerNorm(hidden, eps=1e-5)
            self.blocks = nn.ModuleList(nn.ModuleDict({
                "ln": nn.LayerNorm(hidden, eps=1e-5), "fc1": nn.Linear(hidden, hidden, bias=False),
                "fc2": nn.Linear(hidden, hidden, bias=False)}) for _ in range(layers))
            self.out_ln = nn.LayerNorm(hidden, eps=1e-5)
            self.dec = nn.Linear(hidden, ACTIONS + 1, bias=False)

        def forward(self, obs):
            x = self.ln(self.fc2(F.gelu(self.fc1(obs))))
            for block in self.blocks:
                x = x + block["fc2"](F.gelu(block["fc1"](block["ln"](x))))
            return self.dec(self.out_ln(x))

    torch.manual_seed(seed)
    net = ResMlp()
    for lin in [net.fc1, net.fc2] + [b["fc1"] for b in net.blocks]:
        nn.init.kaiming_normal_(lin.weight, a=0.0, nonlinearity="relu")
    for block in net.blocks:
        nn.init.zeros_(block["fc2"].weight)
    nn.init.kaiming_normal_(net.dec.weight, a=0.0, nonlinearity="linear")
    return net


def net_tensors(net, hidden, layers):
    def flat(t):
        return array.array("f", t.detach().cpu().float().flatten().tolist())
    out = {"stem_fc1": flat(net.fc1.weight), "stem_fc2": flat(net.fc2.weight), "stem_ln_w": flat(net.ln.weight),
           "stem_ln_b": flat(net.ln.bias), "dec": flat(net.dec.weight), "out_ln_w": flat(net.out_ln.weight),
           "out_ln_b": flat(net.out_ln.bias)}
    for layer, block in enumerate(net.blocks):
        out[f"blk{layer}_ln_w"] = flat(block["ln"].weight)
        out[f"blk{layer}_ln_b"] = flat(block["ln"].bias)
        out[f"blk{layer}_fc1"] = flat(block["fc1"].weight)
        out[f"blk{layer}_fc2"] = flat(block["fc2"].weight)
    return out


def load_split(torch, dataset, bot, split, max_games, max_rows, binary, seed, live_control=0):
    """-> (obs [n,752] float32, mask [n,46] bool, label [n] long, stats). Games are sampled in a seeded order; rows with a label
    outside 0..41 never leave the materializer, rows whose label is illegal under the mask are dropped here and counted."""
    import numpy
    recs = list(games(dataset, bot, split))
    random.Random(seed).shuffle(recs)
    recs = recs[:max_games]
    obs_parts, mask_parts, label_parts = [], [], []
    stats = {"games": len(recs), "rows": 0, "kept": 0, "illegal_label": 0, "mismatches": 0, "unmapped_decisions": 0,
             "decisions": 0}
    for rec in recs:
        out = materialize_game(rec, binary, live_control=live_control)
        stats["mismatches"] += out["mismatches"]
        stats["decisions"] += sum(rec["is_decision"])
        stats["unmapped_decisions"] += sum(1 for d, i in zip(rec["is_decision"], rec["cc_action_id"]) if d and i < 0)
        n = out["rows"]
        if n == 0:
            continue
        mask = numpy.frombuffer(out["masks"], dtype=numpy.uint8).reshape(n, MASK_BYTES)[:, :ACTIONS] != 0
        label = numpy.array(out["labels"], dtype=numpy.int64)
        legal = mask[numpy.arange(n), label]
        stats["rows"] += n
        stats["illegal_label"] += int((~legal).sum())
        keep = legal
        obs_parts.append(numpy.frombuffer(out["obs"], dtype=numpy.float32).reshape(n, OBS)[keep])
        mask_parts.append(mask[keep])
        label_parts.append(label[keep])
    if not obs_parts:
        raise SystemExit(f"train_bc_clone: no usable {split} rows for {bot}")
    obs = numpy.concatenate(obs_parts)
    mask = numpy.concatenate(mask_parts)
    label = numpy.concatenate(label_parts)
    if len(label) > max_rows:
        pick = numpy.sort(numpy.random.RandomState(seed).choice(len(label), max_rows, replace=False))
        obs, mask, label = obs[pick], mask[pick], label[pick]
    stats["kept"] = int(len(label))
    return (torch.from_numpy(obs), torch.from_numpy(mask), torch.from_numpy(label)), stats


def evaluate(torch, net, data, batch=4096):
    obs, mask, label = data
    total = len(label)
    ce = top1 = top3 = 0.0
    net.eval()
    with torch.no_grad():
        for start in range(0, total, batch):
            sl = slice(start, start + batch)
            logits = net(obs[sl])[:, :ACTIONS].masked_fill(~mask[sl], -1e9)
            ce += torch.nn.functional.cross_entropy(logits, label[sl], reduction="sum").item()
            top = logits.topk(3, dim=1).indices
            top1 += (top[:, 0] == label[sl]).sum().item()
            top3 += (top == label[sl].unsqueeze(1)).any(dim=1).sum().item()
    net.train()
    return {"ce": ce / total, "top1": top1 / total, "top3": top3 / total, "rows": total}


def fit(torch, net, train, val, epochs, batch, lr, seed, log=print):
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    obs, mask, label = train
    steps = max(1, math.ceil(len(label) / batch)) * epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    gen = torch.Generator().manual_seed(seed)
    history, best = [], None
    for epoch in range(epochs):
        order = torch.randperm(len(label), generator=gen)
        for start in range(0, len(label), batch):
            idx = order[start:start + batch]
            logits = net(obs[idx])[:, :ACTIONS].masked_fill(~mask[idx], -1e9)
            loss = torch.nn.functional.cross_entropy(logits, label[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        row = {"epoch": epoch + 1, "train": evaluate(torch, net, train), "val": evaluate(torch, net, val)}
        history.append(row)
        log(f"epoch {epoch + 1}: train ce {row['train']['ce']:.4f} top1 {row['train']['top1']:.4f} top3 {row['train']['top3']:.4f}"
            f" | val ce {row['val']['ce']:.4f} top1 {row['val']['top1']:.4f} top3 {row['val']['top3']:.4f}")
        if best is None or row["val"]["ce"] < best[0]:
            best = (row["val"]["ce"], {k: v.detach().clone() for k, v in net.state_dict().items()}, epoch + 1)
    net.load_state_dict(best[1])
    return history, best[2]


def train(bot, dataset, out_dir, hidden=256, layers=3, epochs=8, batch=1024, lr=2e-3, seed=0, max_games=400,
          max_rows=1_500_000, binary=None, log=print, live_control=0):
    refuse_blackmamba(bot, "bot")
    refuse_blackmamba(dataset, "dataset path")
    refuse_blackmamba(out_dir, "output path")
    if bot not in CLONED:
        raise SystemExit(f"train_bc_clone: {bot} is not a cloned held-in bot ({', '.join(CLONED)})")
    torch = require_torch()
    binary = binary or build_materializer()
    tr, tr_stats = load_split(torch, dataset, bot, "train", max_games, max_rows, binary, seed, live_control)
    va, va_stats = load_split(torch, dataset, bot, "val", max_games, max_rows, binary, seed + 1, live_control)
    net = build_net(torch, hidden, layers, seed)
    history, best_epoch = fit(torch, net, tr, va, epochs, batch, lr, seed, log)
    # 18.3b.1: a live-control clone carries -lc1 in its name; the default name is unchanged.
    prefix = Path(out_dir) / (f"bc-{bot}-h{hidden}l{layers}-s{seed}" + ("-lc1" if live_control else ""))
    final = history[best_epoch - 1]
    extra = {"bc_best_epoch": best_epoch, "bc_val_top1": round(final["val"]["top1"], 6),
             "bc_val_top3": round(final["val"]["top3"], 6), "bc_val_ce": round(final["val"]["ce"], 6),
             "bc_train_rows": tr_stats["kept"], "bc_seed": seed}
    bin_path, json_path = write_clone(prefix, net_tensors(net, hidden, layers), hidden, layers, bot, extra,
                                      live_control=bool(live_control))
    metrics = {"bot": bot, "hidden": hidden, "layers": layers, "epochs": epochs, "best_epoch": best_epoch, "seed": seed,
               "use_live_control": bool(live_control),
               "train_stats": tr_stats, "val_stats": va_stats, "history": history,
               "bin": str(bin_path), "sha256": hashlib.sha256(bin_path.read_bytes()).hexdigest()}
    prefix.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=1, sort_keys=True) + "\n")
    return metrics


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bot", required=True)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-games", type=int, default=400)
    parser.add_argument("--max-rows", type=int, default=1_500_000)
    parser.add_argument("--live-control", type=int, choices=(0, 1), default=0,
                        help="18.3b.1: the use_live_control of the rows and the sidecar (Phase 2 runs at 1)")
    args = parser.parse_args(argv)
    refuse_blackmamba(" ".join(sys.argv if argv is None else argv), "arguments")
    metrics = train(args.bot, args.dataset, args.out, args.hidden, args.layers, args.epochs, args.batch, args.lr, args.seed,
                    args.max_games, args.max_rows, live_control=args.live_control)
    print(json.dumps({k: metrics[k] for k in ("bot", "best_epoch", "bin", "sha256")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
