#!/usr/bin/env python3
"""Task 9.2g. The EMA file is the bias-corrected average, not the raw buffer.

The trainer starts the buffer at zero and, after t epochs, writes
ema / (1 - decay^t). decay 0 leaves the path idle in the trainer; the
same formula at decay 0 is the live weights. This is the host copy of
puf_ema_bias_scale and the lerp, in float32.
"""
from __future__ import annotations

import struct
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def f32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def bias_scale(decay: float, updates: int) -> float:
    """1 / (1 - decay^t). The product is the one in puf_ema_bias_scale."""
    acc = f32(1.0)
    step = f32(decay)
    for _ in range(updates):
        acc = f32(acc * step)
    return f32(f32(1.0) / f32(f32(1.0) - acc))


def written_ema(series: list[list[float]], decay: float) -> list[float]:
    """series[k] is the live weights after epoch k+1. The init is not a term."""
    if not series:
        raise SystemExit("ema form: no epochs")
    width = len(series[0])
    ema = [f32(0.0)] * width
    step = f32(decay)
    one_m = f32(f32(1.0) - step)
    for weights in series:
        if len(weights) != width:
            raise SystemExit("ema form: a weight vector changed width")
        nxt = []
        for prev, live in zip(ema, weights):
            nxt.append(f32(f32(step * f32(prev)) + f32(one_m * f32(live))))
        ema = nxt
    scale = bias_scale(decay, len(series))
    if scale == f32(1.0):
        return list(ema)
    return [f32(value * scale) for value in ema]


def closed_form(series: list[list[float]], decay: float) -> list[float]:
    """sum_k decay^(t-k) w_k / sum_j decay^j, in float64. decay 0 is w_t."""
    t = len(series)
    if decay == 0.0:
        return [float(value) for value in series[-1]]
    acc = [0.0] * len(series[0])
    for index, weights in enumerate(series):
        coef = decay ** (t - 1 - index)
        for i, value in enumerate(weights):
            acc[i] += coef * float(value)
    norm = sum(decay ** j for j in range(t))
    return [value / norm for value in acc]


def _write_bin(path: Path, values: list[float]) -> list[float]:
    path.write_bytes(struct.pack("<" + "f" * len(values), *[f32(v) for v in values]))
    raw = path.read_bytes()
    return list(struct.unpack("<" + "f" * (len(raw) // 4), raw))


def _max_abs(left: list[float], right: list[float]) -> float:
    return max(abs(a - b) for a, b in zip(left, right))


def self_test() -> None:
    patch = (ROOT / "tools/puffer_ema.patch").read_text(encoding="utf-8")
    if "cudaMemcpy(pufferl->ema_weights, primary->master_weights.data" in patch:
        raise SystemExit("ema form: the patch still copies the create-time weights")
    if "cudaMemset(pufferl->ema_weights, 0," not in patch:
        raise SystemExit("ema form: the patch does not zero the EMA buffer")
    if "puf_ema_bias_scale" not in patch or "p->ema_updates <= 0" not in patch:
        raise SystemExit("ema form: the save is not bias-corrected")
    local = ROOT / "third_party/PufferLib/src/pufferl.cu"
    if local.is_file() and "Task 9.2g" in local.read_text(encoding="utf-8"):
        text = local.read_text(encoding="utf-8")
        if "cudaMemcpy(pufferl->ema_weights, primary->master_weights.data" in text:
            raise SystemExit("ema form: the local trainer still copies the init")
        if "puf_ema_bias_scale" not in text:
            raise SystemExit("ema form: the local trainer save is not bias-corrected")

    # Fabricated live weights. The init below is the term the old copy kept.
    init = [3.0, -2.0, 0.5]
    series = [
        [1.0, 0.0, -1.0],
        [1.5, 0.25, -0.5],
        [2.0, -0.5, 0.0],
        [0.5, 1.0, 0.25],
        [1.25, 0.5, -0.25],
        [0.75, -0.25, 0.75],
        [1.1, 0.1, -0.1],
        [0.9, 0.4, 0.2],
    ]
    with tempfile.TemporaryDirectory(prefix="oice-ema-") as tmp:
        root = Path(tmp)
        for decay in (0.0, 0.5, 0.99):
            for t in (1, 2, len(series)):
                got = written_ema(series[:t], decay)
                written = _write_bin(root / f"d{decay}-t{t}.ema.bin", got)
                expect = closed_form(series[:t], decay)
                err = _max_abs(written, expect)
                if err > 1e-5:
                    raise SystemExit(
                        f"ema form: decay {decay} t {t} missed the closed form by {err}")
                if decay == 0.0 and written != [f32(v) for v in series[t - 1]]:
                    raise SystemExit(
                        f"ema form: decay 0 at t {t} was {written}, live {series[t - 1]}")
        # A 100M run is about 190 epochs. The init share of the old copy is
        # decay^190; the corrected file has none of it.
        long = [[0.2 * ((k % 5) - 2), 1.0 - 0.01 * k, -0.5 + 0.005 * k] for k in range(1, 191)]
        got = written_ema(long, 0.99)
        written = _write_bin(root / "long.ema.bin", got)
        err = _max_abs(written, closed_form(long, 0.99))
        if err > 1e-4:
            raise SystemExit(f"ema form: 190 epochs missed the closed form by {err}")
        old = [f32(v) for v in init]
        step = f32(0.99)
        one_m = f32(f32(1.0) - step)
        for weights in long:
            old = [f32(f32(step * prev) + f32(one_m * f32(live)))
                   for prev, live in zip(old, weights)]
        if _max_abs(written, old) < 1e-3:
            raise SystemExit("ema form: the corrected file still matches the init-seeded average")
    print("EMA FORM SELF-TEST ok: written EMA matches the closed form; decay 0 is the live weights")


if __name__ == "__main__":
    self_test()
