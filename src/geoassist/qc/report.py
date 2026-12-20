"""Multi-well QC run that writes a reviewable report folder.

Output layout::

    <out>/QC_SUMMARY.md        plain-language findings per well
    <out>/inventory.csv        every curve of every well: interval, % missing, percentiles
    <out>/units.csv            unit found vs canonical, suggested conversions
    <out>/depth_grid.csv       sampling of each well, interleaved-grid warning
    <out>/depth_grid_gate.csv  PASS / WARN / FAIL per well and check (plus cross-well)
    <out>/gaps.csv             missing intervals inside each curve
    <out>/ranges.csv           samples outside physical limits, per curve
    <out>/spikes.csv           spike counts per curve, with window and threshold used
    <out>/thin_beds.csv        thicker outlier events (beds, washouts): review, not auto-fixed
    <out>/flagged_samples.csv  every flagged sample (well, depth, curve, check, value)
    <out>/flatlines.csv        flat runs
    <out>/interpolated.csv     straight-line (linearly filled) segments
    <out>/badhole.csv          bad-hole intervals
    <out>/plots/availability.png
    <out>/plots/<well>_tracks.png
"""

from __future__ import annotations

import os
from typing import Mapping

import numpy as np
import pandas as pd

from ..wells.well import Well
from ..wells.depth import multiwell_grid_gate
from .checks import QCResult, run_qc


def flagged_samples(well: Well, qc: QCResult) -> pd.DataFrame:
    """Long table of every flagged sample, for review in a spreadsheet."""
    frames = []
    for key in ("spike", "out_of_range", "flatline", "interpolated"):
        m = qc.flags.get(key)
        if m is None or not len(m.columns):
            continue
        pos_r, pos_c = np.nonzero(m.to_numpy())
        if pos_r.size == 0:
            continue
        sub = well.data
        cols = np.array(m.columns)
        values = sub[m.columns].to_numpy()[pos_r, pos_c]
        df = pd.DataFrame({"well": well.name, "depth": m.index.to_numpy()[pos_r],
                           "curve": cols[pos_c], "check": key, "value": values})
        if key == "spike" and qc.spike_median is not None:
            df["local_median"] = qc.spike_median.reindex(m.index)[m.columns].to_numpy()[pos_r, pos_c]
        frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["well", "depth", "curve", "check", "value", "local_median"])
    return pd.concat(frames, ignore_index=True).sort_values(["curve", "depth"])


def gate_markdown(results: Mapping[str, QCResult], multi: dict | None = None) -> str:
    """The depth-grid gate as a Markdown section (table + failing / warning checks)."""
    out = ["## Depth-grid gate\n",
           "Checked before anything that combines curves or wells. "
           "FAIL means: regrid first (`geoassist logs qc --regrid auto`).\n",
           "| Well | Gate | Next step |", "|---|---|---|"]
    for name, qc in results.items():
        g = qc.grid_gate
        out.append(f"| {name} | **{g['status']}** | {g['action']} |")
    if multi:
        out.append(f"| (all wells) | **{multi['status']}** | "
                   + {"PASS": "Same unit and step in every well.",
                      "WARN": "Wells differ in depth unit or step: see below."}.get(
                          multi["status"], "") + " |")
    out.append("")
    for name, qc in results.items():
        for c in qc.grid_gate["checks"]:
            if c["status"] in ("WARN", "FAIL"):
                out.append(f"- {name}, {c['check']}: **{c['status']}**, {c['detail']}")
    if multi:
        for c in multi["checks"]:
            if c["status"] in ("WARN", "FAIL"):
                out.append(f"- all wells, {c['check']}: **{c['status']}**, {c['detail']}")
    return "\n".join(out) + "\n\n"


def qc_wells(wells: Mapping[str, Well], out_dir: str, *, plots: bool = True,
             track_curves=None, **qc_kwargs) -> dict[str, QCResult]:
    """Run :func:`~geoassist.qc.run_qc` on every well and write the report folder.
    ``qc_kwargs`` are passed to ``run_qc`` (thresholds, interval)."""
    os.makedirs(out_dir, exist_ok=True)
    results: dict[str, QCResult] = {}
    tables: dict[str, list[pd.DataFrame]] = {k: [] for k in
                                             ("inventory", "units", "gaps", "ranges", "spikes", "thin_beds", "interpolated",
                                              "flatlines", "badhole", "flagged_samples")}
    grid_rows = []
    for name, w in wells.items():
        qc = run_qc(w, **qc_kwargs)
        results[name] = qc
        tables["inventory"].append(qc.coverage)
        tables["units"].append(qc.units.assign(well=name))
        for k in ("gaps", "ranges", "spikes", "thin_beds", "interpolated", "flatlines", "badhole"):
            tables[k].append(getattr(qc, k))
        sub = w.interval(qc_kwargs.get("top"), qc_kwargs.get("base")) \
            if (qc_kwargs.get("top") is not None or qc_kwargs.get("base") is not None) else w
        tables["flagged_samples"].append(flagged_samples(sub, qc))
        grid_rows.append(qc.grid)

    for k, frames in tables.items():
        frames = [f for f in frames if len(f)]
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        df.to_csv(os.path.join(out_dir, f"{k}.csv"), index=False, float_format="%.4f")
    pd.DataFrame(grid_rows).to_csv(os.path.join(out_dir, "depth_grid.csv"), index=False,
                                   float_format="%.4f")
    multi = multiwell_grid_gate(wells) if len(wells) > 1 else None
    gate_rows = [{"well": name, **c} for name, qc in results.items()
                 for c in qc.grid_gate["checks"]]
    if multi:
        gate_rows += [{"well": "(all wells)", **c} for c in multi["checks"]]
    pd.DataFrame(gate_rows, columns=["well", "check", "status", "detail"]).to_csv(
        os.path.join(out_dir, "depth_grid_gate.csv"), index=False)

    if plots:
        import matplotlib.pyplot as plt
        from .plots import plot_availability, plot_log_tracks
        pdir = os.path.join(out_dir, "plots")
        os.makedirs(pdir, exist_ok=True)
        fig = plot_availability(wells, path=os.path.join(pdir, "availability.png"))
        plt.close(fig)
        for name, w in wells.items():
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
            fig = plot_log_tracks(w, results[name], curves=track_curves,
                                  top=qc_kwargs.get("top"), base=qc_kwargs.get("base"),
                                  path=os.path.join(pdir, f"{safe}_tracks.png"))
            plt.close(fig)

    with open(os.path.join(out_dir, "QC_SUMMARY.md"), "w", encoding="utf-8") as fh:
        fh.write("# Well log QC summary\n\n")
        params = next(iter(results.values())).params if results else {}
        shown = {k: v for k, v in params.items() if v is not None}
        fh.write("Thresholds used: " + ", ".join(f"`{k}={v}`" for k, v in shown.items()) + "\n\n")
        fh.write("Nothing has been changed in the data. Review the flags, then apply the "
                 "corrections you agree with (`geoassist logs clean` or `apply_qc`).\n\n")
        fh.write(gate_markdown(results, multi))
        for name, qc in results.items():
            fh.write(f"## {name}\n\n")
            g = qc.grid
            fh.write(f"{g['top']:.2f} to {g['base']:.2f}, {g['n_rows']} rows, median step "
                     f"{g['step_median']:.4f}.\n\n")
            for n in qc.notes:
                fh.write(f"- {n}\n")
            fh.write("\n")
    return results
