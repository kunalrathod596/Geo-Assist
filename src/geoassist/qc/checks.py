"""First-hand log QC: find problems, show them, and fix only what you approve.

Every check is a pure function that *flags*; nothing is changed until you
call :func:`apply_qc` with the actions you choose.  All checks are vectorised
(NumPy / pandas, no Python loop over samples).

Checks run on each curve's *own valid samples*, so files that interleave
several sample grids (every other row null) are handled correctly: a null row
between two valid samples of a coarser curve is not a gap and does not break
spike or flat-line detection.

Checks
------
coverage      valid interval, % missing inside it, percentiles
gaps          missing intervals inside a curve's valid range
range         samples outside physically plausible limits (per family)
spikes        Hampel filter: |x - rolling median| > n_sigma * 1.4826 * MAD
flat lines    runs of identical readings (stuck tool, pasted constant)
interpolated  straight-line segments (gaps filled by linear interpolation)
bad hole      caliper minus bit size above a washout threshold, |DRHO| too high
units         header unit vs the family's canonical unit, and a magnitude check
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..wells.depth import depth_grid_gate, depth_grid_report
from ..wells.mnemonics import FAMILY_BY_NAME, conversion_factor, guess_unit_from_values
from ..wells.well import Well

# ----------------------------------------------------------------------------
# small vectorised helpers
# ----------------------------------------------------------------------------


def _runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Start and end indices (inclusive) of runs of True."""
    m = np.concatenate(([False], np.asarray(mask, bool), [False]))
    dif = np.diff(m.astype(np.int8))
    return np.flatnonzero(dif == 1), np.flatnonzero(dif == -1) - 1


def _native_step(d: np.ndarray) -> float:
    s = np.diff(d)
    s = s[s > 0]
    return float(np.median(s)) if s.size else float("nan")


def _window_samples(window_m: float, step: float, minimum: int = 5) -> int:
    n = int(round(window_m / step)) if np.isfinite(step) and step > 0 else minimum
    n = max(n, minimum)
    return n + 1 if n % 2 == 0 else n


def rolling_median_mad(x: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    """Centred rolling median and MAD (exact, NaN-aware, vectorised)."""
    half = window // 2
    pad = np.pad(np.asarray(x, float), half, mode="constant", constant_values=np.nan)
    win = sliding_window_view(pad, window)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(win, axis=1)
        mad = np.nanmedian(np.abs(win - med[:, None]), axis=1)
    # too few valid neighbours (log ends, edges of gaps): no verdict
    thin = np.isfinite(win).sum(axis=1) < (window // 2 + 1)
    med[thin] = np.nan
    mad[thin] = np.nan
    return med, mad


def _curves(well: Well, curves: Iterable[str] | None, numeric_only: bool = True) -> list[str]:
    labs = list(curves) if curves is not None else well.labels
    if numeric_only:
        labs = [c for c in labs if not well.curves[c].is_categorical]
    return labs


def _to_curve_unit(well: Well, label: str) -> float | None:
    """Factor from the family's canonical unit to the curve's unit (None if unknown)."""
    info = well.curves[label]
    f = FAMILY_BY_NAME.get(info.family or "")
    if not f:
        return None
    if not info.unit:
        return 1.0          # blank unit: assume canonical (flagged by unit_check)
    return conversion_factor(f.unit, info.unit)


def _limits_for(well: Well, label: str, limits: dict | None) -> tuple[float, float] | None:
    """User limits (in the curve's unit) or family defaults converted to the
    curve's unit.  ``None`` when the unit cannot be related to the family."""
    fam = well.curves[label].family
    if limits:
        if label in limits:
            return tuple(limits[label])
        if fam and fam in limits:
            return tuple(limits[fam])
    f = FAMILY_BY_NAME.get(fam or "")
    if not f or not f.limits:
        return None
    k = _to_curve_unit(well, label)
    if k is None:
        return None
    return (f.limits[0] * k, f.limits[1] * k)


# ----------------------------------------------------------------------------
# individual checks
# ----------------------------------------------------------------------------


def coverage(well: Well, curves: Iterable[str] | None = None) -> pd.DataFrame:
    """Per-curve inventory: family, unit, valid interval and distribution."""
    d = well.depth
    rows = []
    for c in (list(curves) if curves is not None else well.labels):
        v = well.data[c].to_numpy()
        ok = np.isfinite(v)
        info = well.curves[c]
        row = {"well": well.name, "curve": c, "mnemonic": info.mnemonic,
               "family": info.family, "unit": info.original_unit, "n_valid": int(ok.sum())}
        if ok.any():
            dv, vv = d[ok], v[ok]
            step = _native_step(dv)
            span = dv[-1] - dv[0]
            sp = np.diff(dv)
            missing = float(sp[sp > 2.5 * step].sum()) if sp.size else 0.0
            p = np.percentile(vv, [1, 5, 50, 95, 99])
            row.update({"top": dv[0], "base": dv[-1], "thickness": span, "native_step": step,
                        "pct_missing_inside": round(100 * missing / span, 2) if span > 0 else 0.0,
                        "min": vv.min(), "p1": p[0], "p5": p[1], "p50": p[2], "p95": p[3],
                        "p99": p[4], "max": vv.max()})
        rows.append(row)
    return pd.DataFrame(rows)


def find_gaps(well: Well, curves: Iterable[str] | None = None, *, gap_factor: float = 2.5,
              min_thickness: float = 0.0) -> pd.DataFrame:
    """Missing intervals inside each curve's valid range.

    A gap is a spacing between two consecutive *valid* samples larger than
    ``gap_factor`` x the curve's native step (and at least ``min_thickness``).
    """
    d = well.depth
    rows = []
    for c in (list(curves) if curves is not None else well.labels):
        v = well.data[c].to_numpy()
        ok = np.isfinite(v)
        if ok.sum() < 3:
            continue
        dv = d[ok]
        step = _native_step(dv)
        sp = np.diff(dv)
        big = np.flatnonzero(sp > max(gap_factor * step, min_thickness))
        for i in big:
            rows.append({"well": well.name, "curve": c, "gap_top": dv[i], "gap_base": dv[i + 1],
                         "thickness": dv[i + 1] - dv[i],
                         "missing_samples": int(round(sp[i] / step)) - 1})
    return pd.DataFrame(rows, columns=["well", "curve", "gap_top", "gap_base", "thickness",
                                       "missing_samples"])


def range_check(well: Well, curves: Iterable[str] | None = None,
                limits: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag samples outside physical limits.

    ``limits`` overrides the family defaults; keys are curve labels or family
    names, values ``(low, high)`` in the curve's unit.  Returns a summary and a
    boolean mask (same shape as the checked curves).
    """
    labs = _curves(well, curves)
    mask = pd.DataFrame(False, index=well.data.index, columns=labs)
    rows = []
    for c in labs:
        lim = _limits_for(well, c, limits)
        if lim is None:
            continue
        v = well.data[c].to_numpy()
        lo, hi = lim
        m = np.isfinite(v) & ((v < lo) | (v > hi))
        mask[c] = m
        n_ok = int(np.isfinite(v).sum())
        rows.append({"well": well.name, "curve": c, "low": lo, "high": hi,
                     "n_below": int((np.isfinite(v) & (v < lo)).sum()),
                     "n_above": int((np.isfinite(v) & (v > hi)).sum()),
                     "pct_outside": round(100 * m.sum() / max(n_ok, 1), 3)})
    return pd.DataFrame(rows), mask


def detect_spikes(values: np.ndarray, *, window: int = 11, n_sigma: float = 5.0,
                  floor: float = 0.0, log: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Hampel spike detector on a 1-D series (NaNs are ignored, not filled).

    A sample is a spike when ``|x - median| > max(n_sigma * 1.4826 * MAD, floor)``
    inside a centred window of ``window`` samples.  ``floor`` stops a flat,
    noise-free interval (MAD close to 0) from flagging every small wiggle.
    With ``log=True`` the test runs on log10(x) (resistivity).

    Returns ``(is_spike, rolling_median)``, the median in the original units.
    """
    x = np.asarray(values, float)
    if log:
        with np.errstate(divide="ignore", invalid="ignore"):
            x = np.where(x > 0, np.log10(x), np.nan)
    med, mad = rolling_median_mad(x, window)
    thresh = np.maximum(n_sigma * 1.4826 * mad, floor)
    with np.errstate(invalid="ignore"):
        spike = np.isfinite(x) & (np.abs(x - med) > thresh)
    return spike, (10 ** med if log else med)


def spike_check(well: Well, curves: Iterable[str] | None = None, *, window_m: float = 3.0,
                n_sigma: float = 5.0, floors: dict | None = None, max_spike_m: float = 0.25
                ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run :func:`detect_spikes` on every numeric curve.

    The window is given in depth units and converted per curve from its
    native step.  ``floors`` overrides the minimum spike size per curve or
    family (defaults from :mod:`geoassist.wells.mnemonics`; resistivity
    floors are in log10 units).

    Outlier events thicker than ``max_spike_m`` are *not* called spikes: on
    real logs they are almost always thin beds (coal, calcite-cemented
    streaks, tight stringers) or short washouts.  They are returned in a
    separate ``thin_beds`` table for review and are never touched by
    :func:`apply_qc`.

    Returns ``(summary, mask, rolling_median, thin_beds)``.
    """
    d = well.depth
    labs = _curves(well, curves)
    mask = pd.DataFrame(False, index=well.data.index, columns=labs)
    medians = pd.DataFrame(np.nan, index=well.data.index, columns=labs)
    rows, beds = [], []
    for c in labs:
        v = well.data[c].to_numpy()
        ok = np.isfinite(v)
        if ok.sum() < 10:
            continue
        fam = FAMILY_BY_NAME.get(well.curves[c].family or "")
        default_floor = 0.0
        if fam:
            k = 1.0 if fam.log_scale else _to_curve_unit(well, c)
            default_floor = fam.spike_floor * k if k is not None else 0.0
        floor = (floors or {}).get(c, (floors or {}).get(well.curves[c].family or "",
                                                       default_floor))
        dv, vv = d[ok], v[ok]
        step = _native_step(dv)
        win = _window_samples(window_m, step)
        s, med = detect_spikes(vv, window=win, n_sigma=n_sigma, floor=floor,
                               log=bool(fam and fam.log_scale))
        starts, ends = _runs(s)
        thick = dv[ends] - dv[starts] + step
        n_bed = 0
        for a, b, t in zip(starts, ends, thick):     # loop over events, not samples
            if t > max_spike_m:
                s[a:b + 1] = False
                dev = vv[a:b + 1] - med[a:b + 1]
                j = int(np.nanargmax(np.abs(dev)))
                beds.append({"well": well.name, "curve": c, "top": dv[a], "base": dv[b],
                             "thickness": t, "peak_value": vv[a + j],
                             "local_median": med[a + j], "deviation": dev[j]})
                n_bed += 1
        full = np.zeros(v.size, bool)
        full[ok] = s
        mask[c] = full
        mfull = np.full(v.size, np.nan)
        mfull[ok] = med
        medians[c] = mfull
        n_ev = int(starts.size) - n_bed
        rows.append({"well": well.name, "curve": c, "window_samples": win,
                     "window_m": round(win * step, 3), "n_sigma": n_sigma, "floor": floor,
                     "max_spike_m": max_spike_m, "n_spikes": int(s.sum()), "n_events": n_ev,
                     "n_thin_beds": n_bed, "pct_flagged": round(100 * s.sum() / ok.sum(), 3)})
    bed_cols = ["well", "curve", "top", "base", "thickness", "peak_value", "local_median",
                "deviation"]
    return pd.DataFrame(rows), mask, medians, pd.DataFrame(beds, columns=bed_cols)


def flatline_check(well: Well, curves: Iterable[str] | None = None, *,
                   min_thickness: float = 1.5, tol: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Runs of (near-)identical consecutive valid readings at least
    ``min_thickness`` thick.  Typical of a stuck tool, a constant pasted over
    bad hole, or a curve spliced from a single value."""
    d = well.depth
    labs = [c for c in _curves(well, curves) if well.curves[c].family != "BS"]
    mask = pd.DataFrame(False, index=well.data.index, columns=labs)
    rows = []
    for c in labs:
        v = well.data[c].to_numpy()
        ok = np.flatnonzero(np.isfinite(v))
        if ok.size < 3:
            continue
        vv, dv = v[ok], d[ok]
        same = np.abs(np.diff(vv)) <= tol            # pair i, i+1 equal
        starts, ends = _runs(same)                   # in pair indices
        full = np.zeros(v.size, bool)
        for s, e in zip(starts, ends):              # loop over runs, not samples
            top, base = dv[s], dv[e + 1]
            if base - top >= min_thickness:
                full[ok[s]:ok[e + 1] + 1] = True
                rows.append({"well": well.name, "curve": c, "top": top, "base": base,
                             "thickness": base - top, "value": vv[s],
                             "n_samples": int(e - s + 2)})
        mask[c] = full & np.isfinite(v)
    return (pd.DataFrame(rows, columns=["well", "curve", "top", "base", "thickness", "value",
                                        "n_samples"]), mask)


def interpolated_check(well: Well, curves: Iterable[str] | None = None, *,
                       min_thickness: float = 1.5, tol: float = 2e-4
                       ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Straight-line segments: runs where the curve changes by the same amount
    every sample (second difference ~ 0) for at least ``min_thickness``.
    Typical of gaps that were filled by linear interpolation in another
    package ("Fill" curves, spliced runs).  Exact flat runs are left to
    :func:`flatline_check`.  ``tol`` is in curve units per sample (the files
    are usually written with 4 decimals, so rounding alone gives ~1e-4)."""
    d = well.depth
    labs = [c for c in _curves(well, curves) if well.curves[c].family != "BS"]
    mask = pd.DataFrame(False, index=well.data.index, columns=labs)
    rows = []
    for c in labs:
        v = well.data[c].to_numpy()
        ok = np.flatnonzero(np.isfinite(v))
        if ok.size < 5:
            continue
        vv, dv = v[ok], d[ok]
        t = max(tol, 1e-6 * float(np.nanmedian(np.abs(vv))))
        d1 = np.diff(vv)
        # normalise by spacing so an evenly sampled straight line has constant slope
        slope = d1 / np.diff(dv)
        lin = (np.abs(np.diff(slope)) * np.median(np.diff(dv)) <= 2 * t) & \
              (np.abs(d1[1:]) > t)                    # moving, not flat
        starts, ends = _runs(lin)                     # in second-difference indices
        full = np.zeros(v.size, bool)
        for a, b in zip(starts, ends):
            top, base = dv[a], dv[b + 2]
            if base - top >= min_thickness:
                full[ok[a]:ok[b + 2] + 1] = True
                rows.append({"well": well.name, "curve": c, "top": top, "base": base,
                             "thickness": base - top, "from_value": vv[a],
                             "to_value": vv[b + 2]})
        mask[c] = full & np.isfinite(v)
    return (pd.DataFrame(rows, columns=["well", "curve", "top", "base", "thickness",
                                        "from_value", "to_value"]), mask)


def _bit_size(well: Well) -> tuple[np.ndarray | None, str]:
    lab = well.find("BS")
    if lab:
        return well.data[lab].ffill().bfill().to_numpy(), f"curve {lab}"
    for sec in ("~P", "~W"):
        for key in ("BS", "BIT", "BITSIZE"):
            item = well.header.get(sec, {}).get(key)
            if item:
                try:
                    return np.full(len(well.data), float(item["value"])), f"header {key}"
                except (TypeError, ValueError):
                    pass
    return None, ""


def badhole_check(well: Well, *, bit_size: float | None = None, washout: float = 1.0,
                  drho_max: float = 0.15) -> tuple[pd.DataFrame, pd.Series, str]:
    """Flag bad-hole samples.

    * washout: ``CALI - BS > washout`` (inches).  Bit size comes from
      ``bit_size``, a BS curve, or a BS / BIT header item, in that order.
    * density correction: ``|DRHO| > drho_max`` (g/cc).

    Returns ``(intervals, mask, note)``; ``note`` says what could be checked.
    """
    d = well.depth
    mask = np.zeros(len(d), bool)
    notes = []
    cal = well.find("CALI")
    if cal:
        c = well.data[cal].to_numpy()
        if bit_size is not None:
            bs, src = np.full(len(d), float(bit_size)), "given"
        else:
            bs, src = _bit_size(well)
        if bs is not None:
            with np.errstate(invalid="ignore"):
                mask |= np.isfinite(c) & ((c - bs) > washout)
            notes.append(f"washout from {cal} - bit size ({src}) > {washout} in")
        else:
            notes.append(f"{cal} present but no bit size: pass bit_size= to check washouts")
    else:
        notes.append("no caliper: washouts not checked")
    dr = well.find("DRHO")
    if dr:
        v = well.data[dr].to_numpy()
        with np.errstate(invalid="ignore"):
            mask |= np.isfinite(v) & (np.abs(v) > drho_max)
        notes.append(f"|{dr}| > {drho_max} g/cc")
    starts, ends = _runs(mask)
    iv = pd.DataFrame({"well": well.name, "top": d[starts], "base": d[ends],
                       "thickness": d[ends] - d[starts]})
    return iv, pd.Series(mask, index=well.data.index, name="BADHOLE"), "; ".join(notes)


def unit_check(well: Well) -> pd.DataFrame:
    """Header unit vs canonical unit, plus a magnitude-based suggestion."""
    rep = well.unit_report()
    sugg = []
    for c in rep["curve"]:
        fam = well.curves[c].family
        v = well.data[c].to_numpy()
        med = float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")
        g = guess_unit_from_values(fam or "", med)
        sugg.append(f"values look like {g}" if g and g != well.curves[c].unit else "")
    rep["value_check"] = sugg
    return rep


# ----------------------------------------------------------------------------
# all checks together
# ----------------------------------------------------------------------------


@dataclass
class QCResult:
    """Everything :func:`run_qc` found for one well.  Tables are DataFrames;
    ``flags`` holds boolean masks aligned with ``well.data``."""

    well: str
    grid: dict
    grid_curves: pd.DataFrame
    coverage: pd.DataFrame
    units: pd.DataFrame
    gaps: pd.DataFrame
    ranges: pd.DataFrame
    spikes: pd.DataFrame
    thin_beds: pd.DataFrame
    flatlines: pd.DataFrame
    interpolated: pd.DataFrame
    badhole: pd.DataFrame
    flags: dict[str, pd.DataFrame | pd.Series] = field(default_factory=dict)
    spike_median: pd.DataFrame | None = None
    notes: list[str] = field(default_factory=list)
    params: dict = field(default_factory=dict)
    grid_gate: dict = field(default_factory=dict)   # depth_grid_gate() on the whole well

    def flag_summary(self) -> pd.DataFrame:
        """Samples flagged per curve and check."""
        out = {}
        for k in ("out_of_range", "spike", "flatline", "interpolated"):
            m = self.flags.get(k)
            if m is not None and len(m.columns):
                out[k] = m.sum()
        df = pd.DataFrame(out).fillna(0).astype(int)
        df.index.name = "curve"
        return df


def run_qc(well: Well, *, curves: Iterable[str] | None = None, top=None, base=None,
           limits: dict | None = None, spike_window_m: float = 3.0, spike_sigma: float = 5.0,
           spike_floors: dict | None = None, max_spike_m: float = 0.25, flat_min_m: float = 1.5, flat_tol: float = 0.0,
           gap_factor: float = 2.5, min_gap: float = 0.0, bit_size: float | None = None,
           washout: float = 1.0, drho_max: float = 0.15) -> QCResult:
    """Run every first-hand QC check on one well.

    ``top`` / ``base`` (depths or top names) restrict the checks to an
    interval.  All thresholds are arguments so the geoscientist sets them; the
    defaults are conservative starting points, not answers.
    """
    params = {k: v for k, v in locals().items() if k not in ("well",)}
    params["curves"] = list(curves) if curves is not None else None
    w = well.interval(top, base) if (top is not None or base is not None) else well
    # thickness thresholds are in metres; convert when the well is in feet
    zf = 1.0 / (conversion_factor(w.depth_unit, "m") or 1.0)
    spike_window_m, flat_min_m, min_gap = spike_window_m * zf, flat_min_m * zf, min_gap * zf
    grid, grid_curves = depth_grid_report(w)
    # the gate judges the file as a whole, not only the QC interval
    gate = depth_grid_gate(well) if w is not well else depth_grid_gate(w, grid, grid_curves)
    cov = coverage(w, curves)
    units = unit_check(w)
    gaps = find_gaps(w, curves, gap_factor=gap_factor, min_thickness=min_gap)
    ranges, rmask = range_check(w, curves, limits)
    spikes, smask, smed, thin = spike_check(w, curves, window_m=spike_window_m,
                                            n_sigma=spike_sigma, floors=spike_floors,
                                            max_spike_m=max_spike_m * zf)
    flats, fmask = flatline_check(w, curves, min_thickness=flat_min_m, tol=flat_tol)
    interp, imask = interpolated_check(w, curves, min_thickness=flat_min_m)
    bh, bmask, bh_note = badhole_check(w, bit_size=bit_size, washout=washout, drho_max=drho_max)

    notes = [f"depth-grid gate {gate['status']}: {gate['action']}", grid["verdict"]]
    for _, r in grid_curves.iterrows():
        if isinstance(r.get("sample_rates"), str) and "," in r["sample_rates"]:
            notes.append(f"{r['curve']}: mixed sample rates ({r['sample_rates']} "
                         f"{w.depth_unit}); spliced runs? regrid before filtering")
    if zf != 1.0:
        notes.append(f"depth in {w.depth_unit}: metre thresholds converted (x {zf:.4g})")
    for _, r in units.iterrows():
        if well.curves[r["curve"]].is_categorical:
            continue
        if r["action"].startswith("x "):
            notes.append(f"{r['curve']}: unit '{r['unit']}', canonical {r['canonical_unit']} "
                         f"({r['action']}; convert with --units / standardise_units)")
        elif r["action"] not in ("ok", "unrecognised curve"):
            notes.append(f"{r['curve']}: {r['action']} (canonical {r['canonical_unit']})")
        if r["value_check"]:
            notes.append(f"{r['curve']}: header unit '{r['unit']}' but {r['value_check']}")
    unrec = units.loc[units["action"] == "unrecognised curve", "curve"].tolist()
    if unrec:
        notes.append(f"not recognised (no limits or spike floor applied): {', '.join(unrec)}")
    for _, r in ranges.iterrows():
        if r["pct_outside"] > 0:
            notes.append(f"{r['curve']}: {r['pct_outside']:.2f}% outside "
                         f"{r['low']:g}-{r['high']:g}")
    for _, r in spikes.iterrows():
        if r["n_spikes"] or r["n_thin_beds"]:
            notes.append(f"{r['curve']}: {r['n_spikes']} spike samples in {r['n_events']} events"
                         + (f"; {r['n_thin_beds']} thicker outlier beds to review (not spikes)"
                            if r["n_thin_beds"] else ""))
    if len(flats):
        for c, g in flats.groupby("curve"):
            notes.append(f"{c}: {len(g)} flat runs, {g['thickness'].sum():.1f} "
                         f"{w.depth_unit} total")
    if len(interp):
        for c, g in interp.groupby("curve"):
            notes.append(f"{c}: {len(g)} straight-line (interpolated?) segments, "
                         f"{g['thickness'].sum():.1f} {w.depth_unit} total, longest "
                         f"{g['top'].iloc[g['thickness'].argmax()]:.1f}-"
                         f"{g['base'].iloc[g['thickness'].argmax()]:.1f}")
    if len(gaps):
        big = gaps[gaps["thickness"] > 5 * zf]
        for _, r in big.iterrows():
            notes.append(f"{r['curve']}: gap {r['gap_top']:.1f}-{r['gap_base']:.1f} "
                         f"({r['thickness']:.1f} {w.depth_unit})")
    notes.append(f"bad hole: {bh_note}; {int(bmask.sum())} samples flagged")
    absent = [f for f in ("GR", "RHOB", "NPHI", "DT", "DTS", "RT") if w.find(f) is None]
    if absent:
        notes.append(f"families not found: {', '.join(absent)}")

    return QCResult(well=w.name, grid=grid, grid_curves=grid_curves, coverage=cov, units=units,
                    gaps=gaps, ranges=ranges, spikes=spikes, thin_beds=thin, flatlines=flats,
                    interpolated=interp,
                    badhole=bh,
                    flags={"out_of_range": rmask, "spike": smask, "flatline": fmask,
                           "interpolated": imask,
                           "badhole": bmask},
                    spike_median=smed, notes=notes, params=params, grid_gate=gate)


def apply_qc(well: Well, qc: QCResult, *, spikes: str | None = None,
             out_of_range: str | None = None, flatline: str | None = None,
             interpolated: str | None = None,
             badhole: str | None = None, badhole_curves: Iterable[str] | None = None,
             curves: Iterable[str] | None = None, limits: dict | None = None) -> Well:
    """Apply the corrections *you* choose to the flags in ``qc``.

    spikes       ``"nan"`` (blank them) or ``"median"`` (replace with the local median)
    out_of_range ``"nan"`` or ``"clip"`` (clip to the limits)
    flatline     ``"nan"``
    interpolated ``"nan"`` (blank straight-line filled segments)
    badhole      ``"nan"`` on ``badhole_curves`` (default: density, neutron,
                 sonic families, the curves most affected by washouts)
    curves       restrict every action to these curves

    Returns a new well; the history records how many samples each action touched.
    """
    w = well.copy()
    idx = w.data.index
    touched: dict[str, dict[str, int]] = {}

    def allowed(c):
        return c in w.data.columns and (curves is None or c in curves)

    def aligned(mask_df, c):
        return mask_df[c].reindex(idx, fill_value=False).to_numpy(bool)

    if spikes:
        m_all = qc.flags["spike"]
        for c in m_all.columns:
            if not allowed(c):
                continue
            m = aligned(m_all, c)
            if spikes == "median":
                med = qc.spike_median[c].reindex(idx).to_numpy()
                w.data.loc[m, c] = med[m]
            elif spikes == "nan":
                w.data.loc[m, c] = np.nan
            else:
                raise ValueError("spikes must be 'nan' or 'median'")
            touched.setdefault("spikes_" + spikes, {})[c] = int(m.sum())
    if out_of_range:
        m_all = qc.flags["out_of_range"]
        for c in m_all.columns:
            if not allowed(c):
                continue
            m = aligned(m_all, c)
            if out_of_range == "nan":
                w.data.loc[m, c] = np.nan
            elif out_of_range == "clip":
                lo, hi = _limits_for(w, c, limits or qc.params.get("limits"))
                w.data[c] = w.data[c].clip(lo, hi)
            else:
                raise ValueError("out_of_range must be 'nan' or 'clip'")
            touched.setdefault("out_of_range_" + out_of_range, {})[c] = int(m.sum())
    if flatline:
        m_all = qc.flags["flatline"]
        for c in m_all.columns:
            if not allowed(c):
                continue
            m = aligned(m_all, c)
            w.data.loc[m, c] = np.nan
            touched.setdefault("flatline_nan", {})[c] = int(m.sum())
    if interpolated:
        m_all = qc.flags["interpolated"]
        for c in m_all.columns:
            if not allowed(c):
                continue
            m = aligned(m_all, c)
            w.data.loc[m, c] = np.nan
            touched.setdefault("interpolated_nan", {})[c] = int(m.sum())
    if badhole:
        m = qc.flags["badhole"].reindex(idx, fill_value=False).to_numpy(bool)
        targets = list(badhole_curves) if badhole_curves is not None else [
            c for c in w.labels if w.curves[c].family in ("RHOB", "NPHI", "DT", "DTS", "PEF")]
        for c in targets:
            if allowed(c):
                w.data.loc[m, c] = np.nan
                touched.setdefault("badhole_nan", {})[c] = int(m.sum())
    w.log("apply_qc", qc_params={k: v for k, v in qc.params.items() if v is not None},
          samples_changed=touched)
    return w


def despike(well: Well, curves: Iterable[str] | None = None, *, window_m: float = 3.0,
            n_sigma: float = 5.0, replace: str = "median", floors: dict | None = None) -> Well:
    """Shortcut: detect spikes and replace them in one call (history recorded)."""
    summary, mask, med, _ = spike_check(well, curves, window_m=window_m, n_sigma=n_sigma,
                                        floors=floors)
    w = well.copy()
    changed = {}
    for c in mask.columns:
        m = mask[c].to_numpy()
        w.data.loc[m, c] = med[c].to_numpy()[m] if replace == "median" else np.nan
        changed[c] = int(m.sum())
    w.log("despike", window_m=window_m, n_sigma=n_sigma, replace=replace, samples=changed)
    return w
