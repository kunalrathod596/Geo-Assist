"""Depth-grid diagnostics and regridding.

Exports from interpretation packages often merge several native sample grids
into one table (e.g. 0.1524 m elastic logs interleaved with 0.0762 m density,
so every other row of a curve is null).  ``df.dropna()`` on such a file
returns zero rows, which is exactly the blocker hit in the Residuals notebook.
:func:`depth_grid_report` makes this visible; :func:`regrid` fixes it on the
geoscientist's terms (chosen step, maximum gap to bridge, no extrapolation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .mnemonics import FAMILY_BY_NAME
from .well import Well


def _native_step(depth: np.ndarray) -> float:
    if depth.size < 2:
        return float("nan")
    d = np.diff(depth)
    d = d[d > 0]
    return float(np.median(d)) if d.size else float("nan")


def depth_grid_report(well: Well) -> tuple[dict, pd.DataFrame]:
    """Describe the depth axis of a well and the native grid of each curve.

    Returns
    -------
    summary : dict
        ``top``, ``base``, ``n_rows``, ``step_median``, ``step_min``,
        ``step_max``, ``pct_irregular`` (steps more than 1 % off the median),
        ``duplicate_depths``, ``interleaved`` (True when curves sit on
        different native grids) and a plain-language ``verdict``.
    per_curve : DataFrame
        For each curve: native step (median spacing of its *valid* samples),
        top/base of valid data, and ``pct_rows_null_inside`` (null rows inside
        its own valid range: high values with a regular pattern mean the curve
        lives on a coarser grid than the file).
    """
    d = well.depth
    steps = np.diff(d)
    med = float(np.median(steps)) if steps.size else float("nan")
    irregular = (np.abs(steps - med) > 0.01 * abs(med)) if steps.size else np.array([])
    rows = []
    for c in well.labels:
        v = well.data[c].to_numpy()
        ok = np.isfinite(v)
        if ok.sum() == 0:
            rows.append({"curve": c, "native_step": np.nan, "top": np.nan, "base": np.nan,
                         "n_valid": 0, "pct_rows_null_inside": np.nan})
            continue
        i0, i1 = np.argmax(ok), len(ok) - 1 - np.argmax(ok[::-1])
        inside = ok[i0:i1 + 1]
        sp = np.round(np.diff(d[ok]), 4)
        sp = sp[sp > 0]
        rates = ""
        if sp.size:
            vals, cnt = np.unique(sp, return_counts=True)
            # merge rates within 2 % of each other (rounding jitter: 0.1523/0.1524/0.1526)
            groups: list[list[float]] = []
            for v_, n_ in zip(vals, cnt):
                if groups and v_ <= groups[-1][0] * 1.02:
                    groups[-1][1] += n_
                    groups[-1][2] = v_ if n_ > groups[-1][3] else groups[-1][2]
                    groups[-1][3] = max(groups[-1][3], n_)
                else:
                    groups.append([v_, n_, v_, n_])        # [first, total, mode, mode_count]
            common = [g[2] for g in groups if g[1] >= max(0.1 * sp.size, 20)]
            rates = ", ".join(f"{x:g}" for x in common)
        rows.append({"curve": c, "native_step": _native_step(d[ok]), "sample_rates": rates,
                     "top": d[i0],
                     "base": d[i1], "n_valid": int(ok.sum()),
                     "pct_rows_null_inside": round(100 * (1 - inside.mean()), 2)})
    per = pd.DataFrame(rows)

    native = per["native_step"].dropna()
    # different native grids show either as a coarser curve step than the file step,
    # or as tiny file steps where offset grids interleave (e.g. 0.0001 m)
    smin = float(steps[steps > 0].min()) if (steps > 0).any() else med
    interleaved = bool(native.size and (native.max() > 1.5 * med or smin < 0.2 * native.min()))
    n_dup = int((steps == 0).sum())
    if interleaved:
        if native.max() > 1.5 * med:
            what = (f"native steps {native.min():.4f}-{native.max():.4f} vs file step "
                    f"{med:.4f}")
        else:
            what = (f"same step {native.min():.4f} but offset depths, file steps down to "
                    f"{smin:.4f}")
        verdict = (f"Curves sit on different depth grids ({what} {well.depth_unit}). "
                   "Regrid before combining curves (df.dropna() will lose most rows).")
    elif irregular.size and irregular.mean() > 0.05:
        verdict = "Irregular sampling. Regrid to a constant step before filtering."
    elif n_dup:
        verdict = f"{n_dup} duplicate depth rows. Inspect before regridding."
    else:
        verdict = "Regular single grid."
    summary = {"well": well.name, "top": float(d.min()) if d.size else np.nan,
               "base": float(d.max()) if d.size else np.nan, "n_rows": int(d.size),
               "step_median": med,
               "step_min": float(steps.min()) if steps.size else np.nan,
               "step_max": float(steps.max()) if steps.size else np.nan,
               "pct_irregular": round(100 * float(irregular.mean()), 2) if steps.size else 0.0,
               "duplicate_depths": n_dup, "interleaved": interleaved, "verdict": verdict}
    return summary, per


def regrid(well: Well, step: float | None = None, *, max_gap: float = 1.0,
           top: float | None = None, base: float | None = None,
           categorical: list[str] | None = None) -> Well:
    """Resample every curve onto one regular depth axis.

    * Continuous curves: linear interpolation between valid samples of that
      curve only (each curve on its own native grid).
    * Categorical curves (lithology, facies, zone; auto-detected, or pass
      ``categorical``): nearest valid sample, never averaged.
    * Never bridges a gap wider than ``max_gap`` (depth units) and never
      extrapolates beyond a curve's first / last valid sample.

    ``step`` defaults to the finest native step among the curves, rounded to
    0.1 mm, so no curve is decimated.
    """
    d = well.depth
    _, per = depth_grid_report(well)
    if step is None:
        native = per["native_step"].dropna()
        step = round(float(native.min()), 4) if native.size else _native_step(d)
    if not np.isfinite(step) or step <= 0:
        raise ValueError(f"{well.name}: cannot determine a regrid step; pass step=")
    t = float(np.nanmin(d)) if top is None else float(top)
    b = float(np.nanmax(d)) if base is None else float(base)
    new = t + step * np.arange(int(np.floor((b - t) / step + 1e-9)) + 1)

    if categorical is None:
        categorical = [c for c in well.labels if well.curves[c].is_categorical]
    out = {}
    for c in well.labels:
        v = well.data[c].to_numpy()
        m = np.isfinite(v)
        if m.sum() < 2:
            out[c] = np.full(new.size, np.nan)
            continue
        dv, vv = d[m], v[m]
        o = np.argsort(dv, kind="stable")
        dv, vv = dv[o], vv[o]
        j = np.searchsorted(dv, new).clip(1, len(dv) - 1)
        if c in categorical:
            take_left = np.abs(new - dv[j - 1]) <= np.abs(dv[j] - new)
            y = np.where(take_left, vv[j - 1], vv[j]).astype(float)
        else:
            y = np.interp(new, dv, vv)
        y[(dv[j] - dv[j - 1]) > max_gap] = np.nan
        y[(new < dv[0]) | (new > dv[-1])] = np.nan
        out[c] = y
    w = well.copy()
    w.data = pd.DataFrame(out, index=pd.Index(new, name="DEPTH"))
    w.log("regrid", step=step, max_gap=max_gap, top=t, base=b, categorical=categorical,
          rows_before=int(d.size), rows_after=int(new.size))
    return w


# ----------------------------------------------------------------------------
# depth-grid consistency gate
# ----------------------------------------------------------------------------

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"
_RANK = {SKIP: 0, PASS: 0, WARN: 1, FAIL: 2}


def _worst(statuses) -> str:
    statuses = list(statuses)
    return max(statuses, key=_RANK.__getitem__) if statuses else PASS


def _header_float(well: Well, key: str) -> float | None:
    item = well.header.get("~W", {}).get(key)
    if not isinstance(item, dict):
        return None
    try:
        return float(str(item.get("value", "")).split()[0])
    except (ValueError, IndexError):
        return None


def depth_grid_gate(well: Well, summary: dict | None = None,
                    per_curve: pd.DataFrame | None = None) -> dict:
    """Pass / warn / fail gate on the depth axis, run before any check that
    combines curves (Vsh, ND solver, ML features, cross-plots).

    The gate only reports.  It never changes the data; the usual fix for a
    FAIL is :func:`regrid` (``geoassist logs qc --regrid auto``).

    Checks
    ------
    ``depth_unit``      depth in m or ft (WARN otherwise).
    ``depth_order``     no duplicate depths (FAIL); depth increasing in the
                        file (WARN if it had to be sorted on read).
    ``single_grid``     all curves on one depth grid (FAIL if interleaved or
                        offset grids are merged into one table).
    ``regular_step``    constant step (WARN if more than 5 % of steps are
                        more than 1 % off the median).
    ``curve_rates``     each curve has one sample rate (WARN for spliced runs
                        such as 0.0762 m + 0.1 m in one curve).
    ``header``          ~Well STRT / STOP / STEP agree with the data (WARN).

    Returns
    -------
    dict with ``well``, ``status`` (worst of the checks), ``checks`` (list of
    ``{"check", "status", "detail"}``, status SKIP when a check cannot be
    assessed) and ``action`` (what to do next).
    """
    if summary is None or per_curve is None:
        summary, per_curve = depth_grid_report(well)
    step = summary["step_median"]
    checks: list[dict] = []

    def add(name, status, detail):
        checks.append({"check": name, "status": status, "detail": detail})

    unit = (well.depth_unit or "").lower()
    if unit in ("m", "ft"):
        add("depth_unit", PASS, f"depth in {well.depth_unit}")
    else:
        add("depth_unit", WARN, f"depth unit '{well.depth_unit}' not m or ft; check the header")

    sorted_on_read = any(h.get("action") == "sort_depth" for h in well.history)
    if summary["duplicate_depths"]:
        add("depth_order", FAIL, f"{summary['duplicate_depths']} duplicate depth rows")
    elif sorted_on_read:
        add("depth_order", WARN, "depth was not increasing in the file (sorted on read)")
    else:
        add("depth_order", PASS, "depth strictly increasing")

    if summary["interleaved"]:
        add("single_grid", FAIL, summary["verdict"])
    else:
        add("single_grid", PASS, "all curves on one grid")

    if summary["interleaved"]:
        add("regular_step", SKIP, "not assessed: grids are interleaved (see single_grid)")
    elif summary["pct_irregular"] > 5:
        add("regular_step", WARN, f"{summary['pct_irregular']:.1f}% of steps off the median "
                                  f"{step:.4f} {well.depth_unit}")
    else:
        add("regular_step", PASS, f"constant step {step:.4f} {well.depth_unit}")

    mixed = []
    if "sample_rates" in per_curve:
        mixed = [f"{r['curve']} ({r['sample_rates']})" for _, r in per_curve.iterrows()
                 if isinstance(r.get("sample_rates"), str) and "," in r["sample_rates"]]
    if mixed:
        add("curve_rates", WARN, "mixed sample rates (spliced runs?): " + "; ".join(mixed))
    else:
        add("curve_rates", PASS, "one sample rate per curve")

    if any(h.get("action") == "regrid" for h in well.history):
        add("header", PASS, "regridded: header values describe the original file")
    else:
        tol = max(2 * step, 0.01) if np.isfinite(step) else 0.01
        problems = []
        strt, stop, hstep = (_header_float(well, k) for k in ("STRT", "STOP", "STEP"))
        if strt is not None and abs(strt - summary["top"]) > tol:
            problems.append(f"STRT {strt:g} but data starts at {summary['top']:.4f}")
        if stop is not None and abs(stop - summary["base"]) > tol:
            problems.append(f"STOP {stop:g} but data ends at {summary['base']:.4f}")
        if hstep and np.isfinite(step) and abs(abs(hstep) - step) > 0.01 * step:
            problems.append(f"STEP {hstep:g} but median data step {step:.4f}")
        if problems:
            add("header", WARN, "; ".join(problems) + " (truncated export or stale header?)")
        elif strt is None and stop is None:
            add("header", PASS, "no STRT/STOP in header (CSV or minimal LAS)")
        else:
            add("header", PASS, "STRT/STOP/STEP agree with the data")

    status = _worst(c["status"] for c in checks)
    if status == FAIL:
        action = ("Do not combine curves yet. Regrid to one step "
                  "(`geoassist logs qc --regrid auto`, or regrid() in Python) and re-run QC.")
    elif status == WARN:
        action = "Usable, but review the warnings before multi-curve work."
    else:
        action = "Ready for multi-curve work."
    return {"well": well.name, "status": status, "checks": checks, "action": action}


def multiwell_grid_gate(wells) -> dict:
    """Cross-well part of the gate: do all wells share a depth unit and step?

    Multi-well work (normalisation, ML training, GMM) needs every well on the
    same step; different steps give WARN with the steps found.
    ``wells`` is a mapping ``{name: Well}``.
    """
    units, steps = {}, {}
    for name, w in wells.items():
        s, _ = depth_grid_report(w)
        units[name] = (w.depth_unit or "").lower()
        native = s["step_median"] if not s["interleaved"] else float("nan")
        steps[name] = round(native, 4) if np.isfinite(native) else None
    checks = []
    if len(set(units.values())) > 1:
        checks.append({"check": "common_unit", "status": WARN,
                       "detail": "depth units differ: " + ", ".join(f"{k} {v}" for k, v in units.items())
                                 + " (use --units to convert to m)"})
    else:
        checks.append({"check": "common_unit", "status": PASS,
                       "detail": f"all wells in {next(iter(units.values()), '?')}"})
    known = {k: v for k, v in steps.items() if v is not None}
    if len(known) < len(steps):
        checks.append({"check": "common_step", "status": SKIP,
                       "detail": "not assessed until these wells are regridded: "
                                 + ", ".join(k for k, v in steps.items() if v is None)})
    elif len(set(known.values())) > 1:
        checks.append({"check": "common_step", "status": WARN,
                       "detail": "steps differ: " + ", ".join(f"{k} {v:g}" for k, v in known.items())
                                 + "; regrid all wells to one step before multi-well work"})
    else:
        checks.append({"check": "common_step", "status": PASS,
                       "detail": f"all wells at {next(iter(known.values()), float('nan')):g}"})
    return {"status": _worst(c["status"] for c in checks), "checks": checks}
