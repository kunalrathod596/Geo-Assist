"""Net-to-gross per trace from a facies volume coded 1, 2, 3 ... (0 = no data).

    N/G = net / gross            both in ms two-way time

A facies volume that has been spatially smoothed holds fractional codes
("mixed" voxels).  A code of 1.4 is an average of neighbours, not a facies, and
an average of clean sand (1) and shale (3) is 2, which reads as shaly sand.  How
to treat mixed voxels is an interpretation choice, so it is an argument
(``mixed``) and every option can be compared from a single pass of the file.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from ..seismic.segy import (Geometry, HeaderBytes, iter_traces, open_segy, read_geometry,
                            sample_interval_ms)

MIXED = {
    "notebook": "as in the notebook: mixed voxels never count as clean sand, but those that "
                "round to another sand class do count as sand; all count in gross",
    "exclude": "mixed voxels are never net, but still count in gross",
    "round": "each mixed voxel takes its nearest facies code",
    "drop": "mixed voxels are left out of both net and gross",
}
GROSS = {
    "envelope": "first to last live sample, zeros in between included",
    "live": "live samples only",
}


@dataclass
class FaciesCounts:
    """Sample counts per trace; every net-to-gross option derives from these."""

    path: str
    geometry: Geometry
    dt_ms: float
    tmin: float                    # first and last sample actually used, ms
    tmax: float
    n_classes: int
    envelope: np.ndarray           # (traces,) first to last live sample
    live: np.ndarray               # (traces,)
    pure: np.ndarray               # (traces, classes) exact integer codes
    rounded: np.ndarray            # (traces, classes) nearest code
    live_outside_window: int
    live_first: float              # live range of the whole file, ms
    live_last: float
    ignored: int                   # NaN, negative, or above the highest class

    @property
    def pct_mixed(self) -> float:
        n = int(self.live.sum())
        return 100 * (n - int(self.pure.sum())) / n if n else float("nan")


@dataclass
class NetToGross:
    """Maps as one value per trace; NaN where the trace has no gross."""

    mixed: str
    gross_method: str
    clean: tuple[int, ...]
    sand: tuple[int, ...]
    gross_ms: np.ndarray
    net_clean_ms: np.ndarray
    net_sand_ms: np.ndarray
    ng_clean: np.ndarray = field(init=False)
    ng_sand: np.ndarray = field(init=False)

    def __post_init__(self):
        with np.errstate(invalid="ignore"):
            self.ng_clean = self.net_clean_ms / self.gross_ms
            self.ng_sand = self.net_sand_ms / self.gross_ms


def classify(v: np.ndarray, n_classes: int = 3) -> np.ndarray:
    """Nearest facies code: 0.5 <= v < 1.5 is 1, and so on; anything else is 0."""
    cls = np.zeros(v.shape, np.uint8)
    for c in range(1, n_classes + 1):
        cls += v >= c - 0.5
    cls[v >= n_classes + 0.5] = 0
    return cls


def count_facies(path, tmin: float | None = None, tmax: float | None = None, *,
                 n_classes: int = 3, bytes_: HeaderBytes = HeaderBytes(), block: int = 4096,
                 progress: Callable[[int, int], None] | None = None) -> FaciesCounts:
    """Stream the volume once and count facies samples per trace.

    ``tmin`` and ``tmax`` (ms TWT, inclusive) limit the interval; the default is
    the whole trace.  Memory use is one block of traces plus the counts.
    """
    if not 1 <= n_classes <= 250:
        raise ValueError("n_classes must be between 1 and 250")
    with open_segy(path) as f:
        t = np.asarray(f.samples, dtype=float)
        dt = sample_interval_ms(t)
        lo = 0 if tmin is None else int(np.searchsorted(t, tmin))
        hi = t.size if tmax is None else int(np.searchsorted(t, tmax, side="right"))
        if hi <= lo:
            raise ValueError(f"no samples between {tmin} and {tmax} ms; the file covers "
                             f"{t[0]:g}-{t[-1]:g} ms")
        geom = read_geometry(f, bytes_)
        n = f.tracecount
        envelope = np.zeros(n, np.int32)
        n_live = np.zeros(n, np.int32)
        pure = np.zeros((n, n_classes), np.int32)
        rounded = np.zeros((n, n_classes), np.int32)
        live_at = np.zeros(t.size, bool)
        outside = ignored = 0

        for a, v in iter_traces(f, block):
            b = a + v.shape[0]
            cls = classify(v, n_classes)
            live = cls > 0
            live_at |= live.any(axis=0)
            ignored += int(np.count_nonzero(~live & (v != 0)))
            total = np.count_nonzero(live)
            cls, live, v = cls[:, lo:hi], live[:, lo:hi], v[:, lo:hi]
            n_live[a:b] = live.sum(axis=1)
            outside += int(total - n_live[a:b].sum())
            last = hi - lo - live[:, ::-1].argmax(axis=1)
            envelope[a:b] = np.where(live.any(axis=1), last - live.argmax(axis=1), 0)
            for c in range(1, n_classes + 1):
                rounded[a:b, c - 1] = (cls == c).sum(axis=1)
                pure[a:b, c - 1] = (v == c).sum(axis=1)
            if progress:
                progress(b, n)

    if not n_live.any():
        raise ValueError(f"no facies codes 1-{n_classes} found between {t[lo]:g} and "
                         f"{t[hi - 1]:g} ms: is this a facies volume?")
    return FaciesCounts(os.fspath(path), geom, dt, t[lo], t[hi - 1], n_classes, envelope, n_live,
                        pure, rounded, outside, t[live_at][0], t[live_at][-1], ignored)


def net_to_gross(counts: FaciesCounts, mixed: str = "notebook", gross: str = "envelope",
                 clean: Sequence[int] = (1,), sand: Sequence[int] = (1, 2)) -> NetToGross:
    """Net, gross and N/G per trace for one treatment of the mixed voxels.

    ``clean`` and ``sand`` are the facies codes counted as clean sand and as all
    sand (clean plus shaly).  See :data:`MIXED` and :data:`GROSS` for the options.
    ``mixed="drop"`` always uses its own gross: the unmixed live samples.
    """
    if mixed not in MIXED:
        raise ValueError(f"mixed must be one of {', '.join(MIXED)}")
    if gross not in GROSS:
        raise ValueError(f"gross must be one of {', '.join(GROSS)}")
    clean, sand = tuple(sorted(set(clean))), tuple(sorted(set(sand)))
    for c in (*clean, *sand):
        if not 1 <= c <= counts.n_classes:
            raise ValueError(f"facies code {c} is outside 1-{counts.n_classes}")

    def total(table, codes):
        return table[:, [c - 1 for c in codes]].sum(axis=1)

    source = counts.rounded if mixed == "round" else counts.pure
    net_clean, net_sand = total(source, clean), total(source, sand)
    if mixed == "notebook":
        net_sand = (total(counts.pure, [c for c in sand if c in clean])
                    + total(counts.rounded, [c for c in sand if c not in clean]))
    if mixed == "drop":
        n_gross = counts.pure.sum(axis=1)
    else:
        n_gross = counts.envelope if gross == "envelope" else counts.live

    def ms(n):
        return np.where(n_gross > 0, n * counts.dt_ms, np.nan)

    return NetToGross(mixed, "unmixed live samples" if mixed == "drop" else gross, clean, sand,
                      ms(n_gross), ms(net_clean), ms(net_sand))


def compare_mixed(counts: FaciesCounts, **kwargs) -> pd.DataFrame:
    """Average N/G over all live traces for every treatment of the mixed voxels."""
    rows = []
    for m in MIXED:
        r = net_to_gross(counts, m, **kwargs)
        p10, p50, p90 = np.nanpercentile(r.ng_clean, [10, 50, 90]) \
            if np.isfinite(r.ng_clean).any() else (np.nan,) * 3
        rows.append({"mixed": m, "ng_clean_mean": _mean(r.ng_clean), "ng_clean_pct10": p10,
                     "ng_clean_pct50": p50, "ng_clean_pct90": p90,
                     "ng_sand_mean": _mean(r.ng_sand)})
    return pd.DataFrame(rows)


def _mean(a):
    a = a[np.isfinite(a)]
    return float(a.mean()) if a.size else float("nan")
