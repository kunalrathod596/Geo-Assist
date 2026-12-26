"""Read-only SEG-Y access: open, scan, read geometry, stream traces in blocks.

Files are always opened read-only and never loaded whole.  Files whose
fixed-length trace flag (binary header bytes 3503-3504) is 0 open as they are,
so no corrected copy of the volume is needed.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

FORMATS = {1: "IBM float", 2: "int32", 3: "int16", 5: "IEEE float", 8: "int8"}


@dataclass(frozen=True)
class HeaderBytes:
    """First byte of each trace-header field (SEG-Y rev 1 positions)."""

    iline: int = 189
    xline: int = 193
    x: int = 181
    y: int = 185
    scalar: int = 71


@dataclass
class Geometry:
    """Inline, crossline and scaled coordinates (m) of every trace."""

    iline: np.ndarray
    xline: np.ndarray
    x: np.ndarray
    y: np.ndarray
    notes: list[str] = field(default_factory=list)
    max_residual_m: float = float("nan")   # misfit of X/Y to a regular IL/XL grid


@dataclass
class SegyInfo:
    path: str
    size_gb: float
    traces: int
    samples: int
    dt_ms: float
    t_first: float
    t_last: float
    format: str
    fixed_length_flag: int
    traces_scanned: int
    live_first: float
    live_last: float
    pct_zero: float
    values: np.ndarray
    counts: np.ndarray


def open_segy(path):
    """Open read-only, in trace order, tolerant of a missing regular geometry."""
    try:
        import segyio
    except ImportError as exc:   # pragma: no cover
        raise ImportError("this command needs segyio: pip install segyio") from exc
    f = segyio.open(os.fspath(path), "r", strict=False, ignore_geometry=True)
    f.mmap()
    return f


def sample_interval_ms(t: np.ndarray) -> float:
    if t.size < 2:
        raise ValueError("the file has fewer than two samples per trace")
    dt = float(t[1] - t[0])
    if not dt > 0:
        raise ValueError(f"bad sample interval in the headers: {dt} ms")
    return dt


def scan(path, n_traces: int = 2000) -> SegyInfo:
    """Headers plus value statistics from ``n_traces`` evenly spaced traces."""
    with open(path, "rb") as fh:
        fh.seek(3502)
        raw = fh.read(2)
    flag = struct.unpack(">H", raw)[0] if len(raw) == 2 else -1
    with open_segy(path) as f:
        t = np.asarray(f.samples, dtype=float)
        dt = sample_interval_ms(t)
        pick = np.unique(np.linspace(0, f.tracecount - 1, n_traces).astype(int))
        sample = np.stack([f.trace.raw[int(i)] for i in pick])
        fmt = int(f.format)
        ntr = f.tracecount
    live = (np.nan_to_num(sample) != 0).any(axis=0)
    values, counts = np.unique(sample, return_counts=True)
    return SegyInfo(
        path=os.fspath(path), size_gb=os.path.getsize(path) / 1e9, traces=ntr, samples=t.size,
        dt_ms=dt, t_first=t[0], t_last=t[-1], format=FORMATS.get(fmt, f"code {fmt}"),
        fixed_length_flag=flag, traces_scanned=pick.size,
        live_first=t[live][0] if live.any() else float("nan"),
        live_last=t[live][-1] if live.any() else float("nan"),
        pct_zero=100 * float(np.mean(sample == 0)), values=values, counts=counts)


def read_geometry(f, bytes_: HeaderBytes = HeaderBytes()) -> Geometry:
    """Inline, crossline, X, Y of every trace, with plain-language checks."""
    il = np.asarray(f.attributes(bytes_.iline)[:])
    xl = np.asarray(f.attributes(bytes_.xline)[:])
    s = np.asarray(f.attributes(bytes_.scalar)[:], dtype=float)
    scale = np.where(s < 0, 1.0 / np.where(s == 0, 1, np.abs(s)), np.where(s > 0, s, 1.0))
    x = np.asarray(f.attributes(bytes_.x)[:], dtype=float) * scale
    y = np.asarray(f.attributes(bytes_.y)[:], dtype=float) * scale
    g = Geometry(il, xl, x, y)

    if np.ptp(il) == 0 and np.ptp(xl) == 0:
        g.notes.append("Inline and crossline are the same on every trace: check the header "
                       "byte positions (--iline-byte, --xline-byte).")
        return g
    key = (il.astype(np.int64) << 32) + xl.astype(np.int64)
    dup = il.size - np.unique(key).size
    if dup:
        g.notes.append(f"{dup:,} traces repeat an inline/crossline already present.")
    if np.ptp(x) == 0 and np.ptp(y) == 0:
        g.notes.append("X and Y are the same on every trace: check --x-byte and --y-byte.")
        return g
    # X/Y should be a plane in inline/crossline; centred so the fit is well conditioned
    a = np.column_stack([np.ones(il.size), il - il.mean(), xl - xl.mean()])
    res = [v - v.mean() - a @ np.linalg.lstsq(a, v - v.mean(), rcond=None)[0] for v in (x, y)]
    g.max_residual_m = float(np.hypot(*res).max())
    if g.max_residual_m > 1.0:
        g.notes.append(f"X/Y depart from a regular grid by up to {g.max_residual_m:.1f} m: "
                       "check the coordinates before loading the maps elsewhere.")
    return g


def iter_traces(f, block: int = 4096) -> Iterator[tuple[int, np.ndarray]]:
    """Yield ``(first_trace, samples)`` blocks; memory stays at one block."""
    if block < 1:
        raise ValueError("block must be at least 1")
    for a in range(0, f.tracecount, block):
        yield a, f.trace.raw[a:min(a + block, f.tracecount)]
