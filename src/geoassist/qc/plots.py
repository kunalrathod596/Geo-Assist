"""QC figures: log tracks with flags, data availability, normalisation check.

All functions return a matplotlib ``Figure`` and save it when ``path`` is
given.  They only read data; nothing is modified.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

from ..wells.mnemonics import FAMILY_BY_NAME
from ..wells.well import Well
from .checks import QCResult, _runs

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
CURVE = "#257de0"           # every log trace; identity comes from the track title
REFERENCE = "#257de0"
OTHER = "#b3b3b3"
FLAG = {"spike": "#ec4647", "out_of_range": "#f2a600", "flatline": "#6a4ce2",
        "interpolated": "#00b894", "badhole": "#d9d9d9", "gap": "#f4f4f4"}

TRACK_ORDER = ("GR", "SP", "CALI", "BS", "RT", "RS", "RHOB", "DRHO", "NPHI", "PEF", "DT", "DTS",
               "VP", "VS", "IP", "IS", "VPVS", "LITHO", "ZONE")


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=7)


def _default_tracks(well: Well, max_tracks: int) -> list[str]:
    fams = well.families()
    labs = []
    for f in TRACK_ORDER:
        labs += fams.get(f, [])
    labs += [c for c in well.labels if c not in labs]
    return labs[:max_tracks]


def plot_log_tracks(well: Well, qc: QCResult | None = None, *, curves: Iterable[str] | None = None,
                    top=None, base=None, max_tracks: int = 10, show_tops: bool = True,
                    path: str | None = None, title: str | None = None):
    """Classic depth-track display, one curve per track, with QC flags drawn on.

    Flags: spikes (red crosses), out-of-range samples (yellow dots), flat runs
    (violet bar beside the trace), bad hole (grey band across all tracks).
    """
    w = well.interval(top, base) if (top is not None or base is not None) else well
    labs = list(curves) if curves is not None else _default_tracks(w, max_tracks)
    if not labs:
        raise ValueError(f"{well.name}: nothing to plot")
    d = w.depth
    fig, axes = plt.subplots(1, len(labs), figsize=(1.7 * len(labs) + 0.8, 10), sharey=True,
                             squeeze=False)
    axes = axes[0]
    bad = None
    if qc is not None and "badhole" in qc.flags:
        bad = qc.flags["badhole"].reindex(w.data.index, fill_value=False).to_numpy(bool)
    for ax, c in zip(axes, labs):
        info = w.curves[c]
        fam = FAMILY_BY_NAME.get(info.family or "")
        v = w.data[c].to_numpy()
        ok = np.isfinite(v)
        if bad is not None and bad.any():
            s, e = _runs(bad)
            for a, b in zip(s, e):
                ax.axhspan(d[a], d[b], color=FLAG["badhole"], zorder=0, linewidth=0)
        # plot on the curve's own valid samples so interleaved grids draw as one line,
        # but break the line across real gaps
        dv, vv = d[ok], v[ok]
        if dv.size > 1:
            step = np.median(np.diff(dv))
            brk = np.flatnonzero(np.diff(dv) > 2.5 * step)
            dv = np.insert(dv, brk + 1, np.nan)
            vv = np.insert(vv, brk + 1, np.nan)
        if fam and fam.categorical:
            ax.fill_betweenx(dv, np.nanmin(vv), vv, step="post", color=CURVE, alpha=0.55,
                             linewidth=0)
        else:
            ax.plot(vv, dv, color=CURVE, linewidth=0.8)
        if fam and fam.log_scale:
            ax.set_xscale("log")
            ax.xaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0), numticks=12))
            ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.xaxis.set_minor_formatter(NullFormatter())
        if qc is not None:
            for key, kw in (("out_of_range", dict(marker="o", s=10, color=FLAG["out_of_range"],
                                                  linewidths=0)),
                            ("spike", dict(marker="x", s=16, color=FLAG["spike"],
                                           linewidths=1.0))):
                m = qc.flags.get(key)
                if m is not None and c in m.columns:
                    mm = m[c].reindex(w.data.index, fill_value=False).to_numpy(bool)
                    if mm.any():
                        ax.scatter(v[mm], d[mm], zorder=3, **kw)
            for key in ("flatline", "interpolated"):
                m = qc.flags.get(key)
                if m is None or c not in m.columns:
                    continue
                mm = m[c].reindex(w.data.index, fill_value=False).to_numpy(bool)[ok]
                if mm.any():
                    dok = d[ok]
                    s, e = _runs(mm)              # runs along the curve's own samples
                    for a, b in zip(s, e):
                        ax.plot([1.0, 1.0], [dok[a], dok[b]], transform=ax.get_yaxis_transform(),
                                color=FLAG[key], linewidth=4, solid_capstyle="butt",
                                clip_on=False)
        unit = info.original_unit or info.unit
        ax.set_title(f"{c}\n[{unit}]" if unit else c, fontsize=8, color=TEXT)
        _style(ax)
        if fam and fam.limits and not fam.log_scale and not fam.categorical and ok.any():
            lo, hi = np.nanpercentile(v, [0.5, 99.5])
            if qc is not None:                    # keep every flagged sample in view
                for key in ("spike", "out_of_range"):
                    m = qc.flags.get(key)
                    if m is not None and c in m.columns:
                        mm = m[c].reindex(w.data.index, fill_value=False).to_numpy(bool)
                        if mm.any():
                            lo, hi = min(lo, np.nanmin(v[mm])), max(hi, np.nanmax(v[mm]))
            pad = 0.05 * (hi - lo or 1)
            ax.set_xlim(lo - pad, hi + pad)
    if show_tops and w.tops:
        y0, y1 = np.nanmin(d), np.nanmax(d)
        for name, z in w.tops.items():
            if y0 <= z <= y1:
                for ax in axes:
                    ax.axhline(z, color=TEXT_2, linewidth=0.6, linestyle="--")
                axes[0].text(0.02, z, name, transform=axes[0].get_yaxis_transform(),
                             fontsize=6, color=TEXT, va="bottom")
    axes[0].set_ylabel(f"Depth [{w.depth_unit}]", color=TEXT, fontsize=8)
    axes[0].invert_yaxis()
    if qc is not None:
        handles = [Line2D([], [], color=CURVE, linewidth=1, label="log"),
                   Line2D([], [], marker="x", linestyle="", color=FLAG["spike"], label="spike"),
                   Line2D([], [], marker="o", linestyle="", color=FLAG["out_of_range"],
                          label="outside limits"),
                   Line2D([], [], color=FLAG["flatline"], linewidth=4, label="flat run"),
                   Line2D([], [], color=FLAG["interpolated"], linewidth=4,
                          label="straight-line fill"),
                   Patch(color=FLAG["badhole"], label="bad hole")]
        fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8)
    fig.suptitle(title or f"{w.name}: log QC", color=TEXT, fontsize=11)
    fig.tight_layout(rect=(0, 0.03, 1, 0.97))
    if path:
        fig.savefig(path, dpi=130)
    return fig


def plot_availability(wells: Mapping[str, Well], families: Iterable[str] | None = None, *,
                      path: str | None = None):
    """Which well has which log over which depth: one panel per family, one
    bar per well, solid where the curve has valid data."""
    fams = list(families) if families is not None else [
        f for f in ("GR", "RHOB", "NPHI", "DT", "DTS", "RT", "CALI")
        if any(w.find(f) for w in wells.values())]
    names = list(wells)
    fig, axes = plt.subplots(1, max(len(fams), 1), figsize=(max(2.2 * len(fams), 4),
                                                            max(4, 0.25 * len(names) + 3)),
                             sharey=True, squeeze=False)
    axes = axes[0]
    for ax, f in zip(axes, fams):
        for i, n in enumerate(names):
            w = wells[n]
            lab = w.find(f)
            if lab is None:
                continue
            v = w.data[lab].to_numpy()
            d = w.depth
            ok = np.isfinite(v)
            dv = d[ok]
            if dv.size < 2:
                continue
            step = np.median(np.diff(dv))
            brk = np.flatnonzero(np.diff(dv) > 2.5 * step)
            starts = np.r_[0, brk + 1]
            ends = np.r_[brk, dv.size - 1]
            for a, b in zip(starts, ends):
                ax.plot([i, i], [dv[a], dv[b]], color=CURVE, linewidth=5, solid_capstyle="butt")
        ax.set_title(f, fontsize=9, color=TEXT)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=90, fontsize=7)
        ax.set_xlim(-0.7, len(names) - 0.3)
        _style(ax)
        ax.grid(False, axis="x")
    axes[0].set_ylabel("Depth", color=TEXT, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Log availability (gaps shown as breaks)", color=TEXT, fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig


def plot_normalization(before: Mapping[str, Well], after: Mapping[str, Well],
                       table: pd.DataFrame, *, curve: str = "GR", suffix: str = "_NORM",
                       bins: int = 80, path: str | None = None):
    """Histograms of every well before and after two-point normalisation, and a
    dot plot of each well's low/high percentile against the reference."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8),
                             gridspec_kw={"width_ratios": [1, 1, 0.9]})
    allv = []
    for w in before.values():
        lab = w.find(curve) if curve not in w.data.columns else curve
        if lab:
            allv.append(w.data[lab].dropna().to_numpy())
    if not allv:
        raise ValueError(f"no {curve} to plot")
    lo, hi = np.percentile(np.concatenate(allv), [0.5, 99.5])
    edges = np.linspace(lo, hi, bins + 1)
    ref_desc = table["reference"].iloc[0] if len(table) else ""
    ref_well = ref_desc[5:] if ref_desc.startswith("well ") else None
    for ax, wells, title, suf in ((axes[0], before, "before", ""),
                                  (axes[1], after, "after", suffix)):
        for n, w in wells.items():
            base_lab = w.find(curve) if curve not in w.data.columns else curve
            if base_lab is None:
                continue
            lab = base_lab + suf if suf else base_lab
            if suf and lab not in w.data.columns:
                lab = next((c for c in w.data.columns if c.endswith(suf)), None)
                if lab is None:
                    continue
            h, _ = np.histogram(w.data[lab].dropna(), bins=edges, density=True)
            is_ref = n == ref_well
            ax.stairs(h, edges, color=REFERENCE if is_ref else OTHER,
                      linewidth=2 if is_ref else 0.8, zorder=3 if is_ref else 2)
        if len(table):
            for x in (table["ref_low"].iloc[0], table["ref_high"].iloc[0]):
                ax.axvline(x, color=TEXT_2, linestyle="--", linewidth=0.8)
        ax.set_title(f"{curve} {title}" + (f"  (blue: {ref_well}, grey: other wells)"
                                            if ref_well else "  (grey: each well)"),
                     fontsize=10, color=TEXT)
        ax.set_yticks([])
        _style(ax)
    ax = axes[2]
    t = table.dropna(subset=["gain"]) if "gain" in table else table.iloc[0:0]
    klo, khi = [c for c in table.columns if c.startswith("p")][:2] if len(table) else ("", "")
    y = np.arange(len(t))
    if len(t):
        ax.hlines(y, t[klo], t[khi], color=OTHER, linewidth=1)
        ax.scatter(t[klo], y, color=CURVE, s=18, zorder=3, label=klo)
        ax.scatter(t[khi], y, color=CURVE, marker="s", s=18, zorder=3, label=khi)
        ax.axvline(t["ref_low"].iloc[0], color=TEXT_2, linestyle="--", linewidth=0.8)
        ax.axvline(t["ref_high"].iloc[0], color=TEXT_2, linestyle="--", linewidth=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{n}  (gain {g:.2f})" for n, g in zip(t["well"], t["gain"])],
                           fontsize=7)
        ax.invert_yaxis()
        ax.legend(frameon=False, fontsize=7, loc="lower right")
    ax.set_title(f"per-well {klo}/{khi} vs reference ({ref_desc})", fontsize=9, color=TEXT)
    _style(ax)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=130)
    return fig
