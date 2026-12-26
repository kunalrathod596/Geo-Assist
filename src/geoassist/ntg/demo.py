"""Small synthetic facies volume, to check an installation without real data."""

from __future__ import annotations

import os

import numpy as np

from ..seismic.segy import HeaderBytes


def write_demo(path, n_il: int = 60, n_xl: int = 50, n_t: int = 301, dt_ms: float = 2.0,
               smooth: bool = True, seed: int = 0) -> np.ndarray:
    """Write a layered 1/2/3 facies volume as SEG-Y and return the written cube.

    With ``smooth`` each time slice gets a 3 x 3 mean filter over live
    neighbours, which creates the fractional codes seen in the real volume.
    """
    import segyio
    rng = np.random.default_rng(seed)
    il, xl = np.arange(n_il), np.arange(n_xl)
    base = (n_t * 0.2 + 8 * np.sin(il / 12)[:, None] + 6 * np.cos(xl / 9)[None, :]).astype(int)
    k = np.arange(n_t)[None, None, :] - base[:, :, None]
    length = int(n_t * 0.6)
    layers = rng.choice([1, 2, 3], size=length // 6 + 1, p=[0.2, 0.35, 0.45])
    inside = (k >= 0) & (k < length)
    cube = np.where(inside, layers[np.clip(k, 0, length - 1) // 6], 0).astype(np.float32)
    channel = np.abs(xl[None, :] - n_xl / 2 - 8 * np.sin(il / 10)[:, None]) < 5
    cube[channel[:, :, None] & (k > length // 2) & (k < length // 2 + 15)] = 1
    cube[:3, :4] = 0                                     # a corner without data
    if smooth:
        live = np.pad(cube > 0, ((1, 1), (1, 1), (0, 0)))
        full = np.pad(cube, ((1, 1), (1, 1), (0, 0)))
        shifts = [(a, b) for a in range(3) for b in range(3)]
        total = sum(full[a:a + n_il, b:b + n_xl] for a, b in shifts)
        n = sum(live[a:a + n_il, b:b + n_xl].astype(np.float32) for a, b in shifts)
        cube = np.where(cube > 0, total / np.maximum(n, 1), 0).astype(np.float32)

    spec = segyio.spec()
    spec.format = 1
    spec.samples = np.arange(n_t) * dt_ms
    spec.tracecount = n_il * n_xl
    hb = HeaderBytes()
    with segyio.create(os.fspath(path), spec) as f:
        f.bin[segyio.BinField.Interval] = int(dt_ms * 1000)
        f.bin[segyio.BinField.Samples] = n_t
        for n in range(spec.tracecount):
            i, j = divmod(n, n_xl)
            f.header[n] = {hb.iline: 100 + i, hb.xline: 500 + j, hb.scalar: -100,
                           hb.x: int(round(100 * (600000 + 8.6 * i + 18.0 * j))),
                           hb.y: int(round(100 * (3000000 + 18.0 * i - 8.6 * j))),
                           segyio.TraceField.TRACE_SAMPLE_COUNT: n_t,
                           segyio.TraceField.TRACE_SAMPLE_INTERVAL: int(dt_ms * 1000)}
            f.trace[n] = cube[i, j]
    return cube
