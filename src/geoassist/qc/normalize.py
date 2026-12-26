"""Log normalisation across wells.

The industry-standard method is two-point (histogram) normalisation: pick a
low and a high percentile of a curve in each well (usually inside the same
stratigraphic interval), and map them linearly onto reference values from a
key well or the field.  It removes tool, vintage and borehole calibration
shifts, mostly on GR, without changing the shape of the log:

    x_norm = ref_low + (x - p_low) * (ref_high - ref_low) / (p_high - p_low)

The result is written to a *new* curve (``GR_NORM``) so the original stays
available, and the gain and shift for every well are returned for review.
A gain far from 1 usually means the interval does not hold the same
lithologies in every well, not that the tool is off; that is flagged.

Feature scaling for machine learning (z-score, min-max, robust) is in
:func:`scale_curve`; it is a different operation and is kept separate.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from ..wells.well import Well


def _resolve(well: Well, curve: str) -> str | None:
    if curve in well.data.columns:
        return curve
    return well.find(curve)


def curve_stats(wells: Mapping[str, Well], curve: str = "GR", *,
                percentiles: Iterable[float] = (1, 5, 10, 50, 90, 95, 99),
                top=None, base=None) -> pd.DataFrame:
    """Percentiles of one curve (label or family) in every well, optionally
    between ``top`` and ``base`` (depths or top names)."""
    pct = list(percentiles)
    rows = []
    for name, w in wells.items():
        lab = _resolve(w, curve)
        row = {"well": name, "curve": lab}
        if lab is not None:
            try:
                sub = w.interval(top, base) if (top is not None or base is not None) else w
            except KeyError as exc:
                row["note"] = str(exc)
                rows.append(row)
                continue
            v = sub.data[lab].dropna().to_numpy()
            row["n"] = v.size
            if v.size:
                row.update({f"p{p:g}": q for p, q in zip(pct, np.percentile(v, pct))})
                row["mean"], row["std"] = v.mean(), v.std()
        rows.append(row)
    return pd.DataFrame(rows)


def two_point_normalize(wells: Mapping[str, Well], curve: str = "GR", *,
                        percentiles: tuple[float, float] = (5.0, 95.0),
                        reference: str | tuple[float, float] | None = None,
                        top=None, base=None, suffix: str = "_NORM",
                        gain_warning: tuple[float, float] = (0.7, 1.3)
                        ) -> tuple[dict[str, Well], pd.DataFrame]:
    """Two-point normalisation of ``curve`` across ``wells``.

    Parameters
    ----------
    curve:
        Curve label or family (``"GR"``).
    percentiles:
        Low and high percentile defining the two points (P5 / P95 default).
    reference:
        A well name (its percentiles become the targets), explicit
        ``(low, high)`` values, or ``None`` for the median of all wells.
    top, base:
        Interval used to *compute* the percentiles (depths or top names).
        The correction is applied to the whole curve.
    suffix:
        Output curve is ``<label><suffix>``.

    Returns
    -------
    wells_out:
        Copies of the wells with the normalised curve added.
    table:
        Per well: percentiles, targets, gain, shift and a ``check`` column.
    """
    lo_p, hi_p = percentiles
    stats = curve_stats(wells, curve, percentiles=(lo_p, hi_p), top=top, base=base)
    klo, khi = f"p{lo_p:g}", f"p{hi_p:g}"
    if klo not in stats:
        raise ValueError(f"no well has curve {curve!r} in the requested interval")
    valid = stats.dropna(subset=[klo, khi])
    if isinstance(reference, str):
        r = valid.loc[valid["well"] == reference]
        if r.empty:
            raise KeyError(f"reference well {reference!r} has no valid {curve}")
        ref_lo, ref_hi = float(r[klo].iloc[0]), float(r[khi].iloc[0])
        ref_desc = f"well {reference}"
    elif reference is not None:
        ref_lo, ref_hi = map(float, reference)
        ref_desc = "given values"
    else:
        ref_lo, ref_hi = float(valid[klo].median()), float(valid[khi].median())
        ref_desc = "median of all wells"

    out, rows = {}, []
    for _, s in stats.iterrows():
        name = s["well"]
        w = wells[name].copy()
        row = {"well": name, "curve": s.get("curve"), "n": s.get("n"),
               klo: s.get(klo), khi: s.get(khi), "ref_low": ref_lo, "ref_high": ref_hi,
               "reference": ref_desc}
        p_lo, p_hi = s.get(klo), s.get(khi)
        if s.get("curve") is None or not np.isfinite(p_lo) or not np.isfinite(p_hi) \
                or p_hi <= p_lo:
            row["check"] = "skipped: curve missing or no spread in interval"
            out[name] = w
            rows.append(row)
            continue
        gain = (ref_hi - ref_lo) / (p_hi - p_lo)
        shift = ref_lo - p_lo * gain
        lab = s["curve"]
        new = f"{lab}{suffix}"
        info = w.curves[lab]
        w.set_curve(new, w.data[lab].to_numpy() * gain + shift, unit=info.original_unit,
                    family=info.family, description=f"{lab} two-point normalised",
                    mnemonic=new)
        w.log("two_point_normalize", curve=lab, output=new, percentiles=[lo_p, hi_p],
              interval=[top, base], reference=ref_desc, p_low=float(p_lo),
              p_high=float(p_hi), ref_low=ref_lo, ref_high=ref_hi, gain=float(gain),
              shift=float(shift))
        row.update({"gain": gain, "shift": shift, "output": new,
                    "check": "ok" if gain_warning[0] <= gain <= gain_warning[1] else
                    "gain outside {:.1f}-{:.1f}: check interval / lithology".format(*gain_warning)})
        out[name] = w
        rows.append(row)
    return out, pd.DataFrame(rows)


def scale_curve(well: Well, curve: str, method: str = "zscore", *,
                suffix: str | None = None, top=None, base=None) -> Well:
    """Feature scaling for ML inputs: ``zscore``, ``minmax`` or ``robust``
    (median / IQR).  Statistics come from ``[top, base]`` if given.  Adds a new
    curve and keeps the original."""
    w = well.copy()
    lab = _resolve(w, curve)
    if lab is None:
        raise KeyError(f"{well.name}: no curve {curve!r}")
    ref = (w.interval(top, base) if (top is not None or base is not None) else w).data[lab]
    v = w.data[lab]
    if method == "zscore":
        a, b = ref.mean(), ref.std()
    elif method == "minmax":
        a, b = ref.min(), ref.max() - ref.min()
    elif method == "robust":
        a, b = ref.median(), ref.quantile(0.75) - ref.quantile(0.25)
    else:
        raise ValueError("method must be zscore, minmax or robust")
    if not np.isfinite(b) or b == 0:
        raise ValueError(f"{well.name}: {lab} has no spread; cannot scale")
    new = f"{lab}{suffix or '_' + method.upper()}"
    w.set_curve(new, (v - a) / b, unit="", family=None, description=f"{lab} {method} scaled")
    w.log("scale_curve", curve=lab, output=new, method=method, center=float(a),
          scale=float(b), interval=[top, base])
    return w
