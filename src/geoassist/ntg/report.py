"""Write a net-to-gross run to a folder.

    <out>/NG_SUMMARY.md           findings, settings and the mixed-voxel comparison
    <out>/ng_maps.png             the four maps
    <out>/NG_clean_sand.xyz       X Y ratio
    <out>/NG_sand.xyz             X Y ratio, clean plus shaly sand
    <out>/Net_clean_sand_ms.xyz   X Y net clean sand, ms TWT
    <out>/Net_sand_ms.xyz         X Y net sand, ms TWT
    <out>/Gross_ms.xyz            X Y gross, ms TWT
    <out>/ng_traces.csv           all of the above with inline and crossline
    <out>/run_parameters.json     settings, for repeating the run
"""

from __future__ import annotations

import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

from .. import __version__
from .compute import GROSS, MIXED, FaciesCounts, NetToGross, compare_mixed


def findings(c: FaciesCounts) -> list[str]:
    """Plain-language points to check before using the maps."""
    out = list(c.geometry.notes)
    if c.pct_mixed > 1:
        out.append(f"{c.pct_mixed:.1f} % of live voxels are mixed (fractional codes), so the "
                   "result depends on how they are treated: compare the rows below. An unsmoothed "
                   "facies volume avoids the question.")
    total = int(c.live.sum())
    if c.live_outside_window:
        pct = 100 * c.live_outside_window / (total + c.live_outside_window)
        out.append(f"{pct:.1f} % of live voxels lie outside {c.tmin:g}-{c.tmax:g} ms and are not "
                   f"counted. The file is live from {c.live_first:g} to {c.live_last:g} ms.")
    holes = int(c.envelope.sum()) - total
    if holes:
        out.append(f"{100 * holes / c.envelope.sum():.1f} % of the envelope gross has no facies "
                   "code (zeros between live samples). Use --gross live to leave them out.")
    if c.ignored:
        out.append(f"{c.ignored:,} voxels are negative, below 0.5, above {c.n_classes}.5 or not "
                   "a number, and are treated as no data.")
    dead = int((c.live == 0).sum())
    if dead:
        out.append(f"{dead:,} of {c.live.size:,} traces have no facies in the window and are left "
                   "out of the maps.")
    return out


def plot_maps(c: FaciesCounts, r: NetToGross, path=None):
    """Four maps on the inline/crossline grid, or None if there is no usable grid."""
    import matplotlib.pyplot as plt
    g = c.geometry
    il, xl = np.unique(g.iline), np.unique(g.xline)
    if il.size < 2 or xl.size < 2 or il.size * xl.size > 20 * g.iline.size:
        return None
    i, j = np.searchsorted(il, g.iline), np.searchsorted(xl, g.xline)

    # cell positions from the plane through the trace coordinates, so gaps have a position too
    a = np.column_stack([np.ones(i.size), g.iline - il[0], g.xline - xl[0]])
    x0, y0 = g.x.mean(), g.y.mean()
    cx = np.linalg.lstsq(a, g.x - x0, rcond=None)[0]
    cy = np.linalg.lstsq(a, g.y - y0, rcond=None)[0]
    di, dj = (il - il[0])[:, None], (xl - xl[0])[None, :]
    gx = x0 + cx[0] + cx[1] * di + cx[2] * dj
    gy = y0 + cy[0] + cy[1] * di + cy[2] * dj

    panels = [(r.ng_clean, "N/G clean sand", "ratio"), (r.ng_sand, "N/G all sand", "ratio"),
              (r.net_clean_ms, "Net clean sand", "ms TWT"), (r.net_sand_ms, "Net sand", "ms TWT")]
    fig, axes = plt.subplots(2, 2, figsize=(14, 12), sharex=True, sharey=True,
                             constrained_layout=True)
    for ax, (v, title, unit) in zip(axes.flat, panels):
        grid = np.full((il.size, xl.size), np.nan)
        grid[i, j] = v
        ok = v[np.isfinite(v)]
        top = float(np.percentile(ok, 99)) if ok.size else 0.0
        top = top if top > 0 else 1.0
        m = ax.pcolormesh(gx, gy, grid, shading="auto", cmap="viridis", vmin=0, vmax=top,
                          rasterized=True)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.ticklabel_format(style="plain", useOffset=False)
        ax.tick_params(axis="x", labelrotation=30)
        over = ok.size and ok.max() > top
        fig.colorbar(m, ax=ax, shrink=0.8, label=unit, extend="max" if over else "neither")
    for ax in axes[1]:
        ax.set_xlabel("Easting (m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Northing (m)")
    fig.suptitle(f"Net-to-gross, {c.tmin:g}-{c.tmax:g} ms TWT, mixed voxels: {r.mixed}")
    if path:
        fig.savefig(path, dpi=160)
        plt.close(fig)
    return fig


def write_report(c: FaciesCounts, r: NetToGross, out) -> pd.DataFrame:
    """Write every output file and return the mixed-voxel comparison table."""
    os.makedirs(out, exist_ok=True)
    g = c.geometry
    ok = np.isfinite(r.ng_clean)
    maps = {"NG_clean_sand": (r.ng_clean, "NG_clean"), "NG_sand": (r.ng_sand, "NG_sand"),
            "Net_clean_sand_ms": (r.net_clean_ms, "Net_clean_ms_TWT"),
            "Net_sand_ms": (r.net_sand_ms, "Net_sand_ms_TWT"),
            "Gross_ms": (r.gross_ms, "Gross_ms_TWT")}
    for name, (v, label) in maps.items():
        np.savetxt(os.path.join(out, f"{name}.xyz"), np.column_stack([g.x[ok], g.y[ok], v[ok]]),
                   fmt="%.2f %.2f %.4f", header=f"X Y {label}")
    table = {"inline": g.iline[ok], "crossline": g.xline[ok], "x": g.x[ok], "y": g.y[ok]}
    table.update({label: v[ok] for v, label in maps.values()})
    pd.DataFrame(table).to_csv(os.path.join(out, "ng_traces.csv"), index=False,
                               float_format="%.4f")

    gross_kw = r.gross_method if r.gross_method in GROSS else "envelope"
    cmp = compare_mixed(c, gross=gross_kw, clean=r.clean, sand=r.sand)
    params = {"geoassist": __version__, "file": os.path.abspath(c.path),
              "file_size_bytes": os.path.getsize(c.path), "run_at": datetime.now().isoformat(
                  timespec="seconds"),
              "first_sample_ms": c.tmin, "last_sample_ms": c.tmax, "dt_ms": c.dt_ms,
              "n_classes": c.n_classes, "clean_codes": list(r.clean), "sand_codes": list(r.sand),
              "mixed": r.mixed, "gross": r.gross_method}
    with open(os.path.join(out, "run_parameters.json"), "w", encoding="utf-8") as fh:
        json.dump(params, fh, indent=2)

    has_map = plot_maps(c, r, os.path.join(out, "ng_maps.png")) is not None
    notes = findings(c)
    if not has_map:
        notes.append("No map image: the headers do not describe a filled inline/crossline grid.")
    lines = [
        "# Net-to-gross summary", "",
        f"- File: `{os.path.basename(c.path)}`, {c.live.size:,} traces",
        f"- Interval: {c.tmin:g} to {c.tmax:g} ms TWT, {c.dt_ms:g} ms samples",
        f"- Clean sand codes: {', '.join(map(str, r.clean))}. "
        f"All sand codes: {', '.join(map(str, r.sand))}",
        f"- Mixed voxels: **{r.mixed}** ({MIXED[r.mixed]})",
        f"- Gross: **{r.gross_method}**"
        + (f" ({GROSS[r.gross_method]})" if r.gross_method in GROSS else ""), "",
        "## Check before using the maps", "",
        *([f"- {n}" for n in notes] or ["- Nothing flagged."]), "",
        "## N/G for each treatment of mixed voxels", "",
        "Averages over traces. The marked row is the one written to the maps. Percentiles are of "
        "the map values (10 % = low), not exceedance probabilities.", "",
        "| Mixed voxels | Clean mean | Clean 10 % | Clean 50 % | Clean 90 % | All sand mean |",
        "|---|---|---|---|---|---|"]
    for row in cmp.itertuples(index=False):
        mark = f"**{row.mixed}** (used)" if row.mixed == r.mixed else row.mixed
        lines.append(f"| {mark} | {row.ng_clean_mean:.3f} | {row.ng_clean_pct10:.3f} | "
                     f"{row.ng_clean_pct50:.3f} | {row.ng_clean_pct90:.3f} | "
                     f"{row.ng_sand_mean:.3f} |")
    lines += ["", *[f"- `{k}`: {v}" for k, v in MIXED.items()], "",
              f"geoassist {__version__}", ""]
    with open(os.path.join(out, "NG_SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return cmp
