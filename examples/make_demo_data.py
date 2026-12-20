"""Write SYNTHETIC demo wells that reproduce the quirks of the project's real files.

The project folder holds notebooks only, not the LAS files, so this script
builds look-alike data to exercise every reader path and QC check:

* DEMO-1.las  vendor export ("Name = ... - Type = ..."), duplicated mnemonics,
               two interleaved grids (0.1524 m logs, 0.0762 m density),
               ~Tops section, -999.25 nulls, injected spikes, a stuck-tool flat
               run, a logging gap, a washout (CALI vs BS in ~Parameter)
* DEMO-2.las  standard mnemonics, depth in FEET, NPHI in %, DT in us/m,
               GR with a calibration shift (for normalisation)
* DEMO-3.csv  CSV with a units row, -9999 nulls, GR shifted the other way

All values are invented.  Run:  python examples/make_demo_data.py <out_dir>
"""

import os
import sys

import numpy as np

rng = np.random.default_rng(7)


def synth_logs(depth):
    """Smooth sand/shale sequence with plausible GR, RHOB, NPHI, DT, DTS, RT."""
    n = depth.size
    vsh = np.clip(0.5 + 0.35 * np.sin(depth / 7.0) + 0.15 * np.sin(depth / 1.9)
                  + rng.normal(0, 0.03, n), 0, 1)
    gr = 25 + 110 * vsh + rng.normal(0, 3, n)
    rhob = 2.30 + 0.25 * vsh + 0.0001 * (depth - depth[0]) + rng.normal(0, 0.015, n)
    nphi = 0.12 + 0.22 * vsh + rng.normal(0, 0.01, n)
    dt = 95 - 0.01 * (depth - depth[0]) + 20 * vsh + rng.normal(0, 1.5, n)
    dts = dt * (1.75 + 0.25 * vsh)
    rt = 10 ** (1.3 - 1.0 * vsh + rng.normal(0, 0.05, n))
    return gr, rhob, nphi, dt, dts, rt


def vendor_las(path):
    step = 0.0762
    depth = np.round(1000.0 + step * np.arange(int(400 / step)), 4)    # 1000-1400 m
    gr, rhob, nphi, dt, dts, rt = synth_logs(depth)
    cali = 8.5 + 0.2 * rng.normal(0, 1, depth.size)
    lith = np.where(gr > 80, 2.0, 1.0)
    coarse = (np.arange(depth.size) % 2) == 0                           # 0.1524 m grid
    for a in (gr, nphi, dt, dts, rt, lith):
        a[~coarse] = np.nan
    # injected problems
    for i in rng.choice(np.flatnonzero(coarse & (depth > 1050)), 6, replace=False):
        gr[i] += 120.0                                                  # GR spikes
    for i in rng.choice(np.arange(200, depth.size - 200), 5, replace=False):
        rhob[i] -= 0.6                                                  # density spikes
    flat = (depth >= 1200) & (depth < 1204)
    dt[flat & coarse] = 88.0                                            # stuck sonic
    gap = (depth >= 1300) & (depth < 1312)
    rhob[gap] = np.nan
    nphi[gap] = np.nan                                                  # logging gap
    wash = (depth >= 1150) & (depth < 1156)
    cali[wash] = 11.5
    rhob[wash] -= 0.25                                                  # washout
    rhob[depth < 1010] = 3.6                                            # bad top data
    cols = [depth, gr, rhob, nphi, dt, dts, rt, cali, lith, dt.copy()]
    dt_pred = cols[-1]
    dt_pred[np.isfinite(dt_pred)] *= 1.01
    data = np.column_stack(cols)
    data = np.where(np.isfinite(data), data, -999.25)
    hdr = f"""~Version Information
 VERS.                 2.0 : CWLS LOG ASCII STANDARD - VERSION 2.0
 WRAP.                  NO : One line per depth step
~Well Information
 STRT.M          {depth[0]:.4f} : Start depth
 STOP.M          {depth[-1]:.4f} : Stop depth
 STEP.M             0.0000 : Step
 NULL.            -999.2500 : Null value
 WELL.              DEMO-1 : Well name
 FLD .        SYNTHETIC : Field
 EKB .M           85.0 : Kelly bushing
~Curve Information
 DEPTH.M                  : Name = Domain Curve - Type = Depth
 GR   .gAPI               : Name = Gamma Ray - Type = Gamma Ray
 RHOB .G/C3               : Name = Density - Type = Density
 NPHI .V/V                : Name = Neutron Porosity - Type = Neutron
 DT   .US/F               : Name = P-wave - Type = Sonic
 DT   .US/F               : Name = S-wave - Type = Sonic
 RT   .OHMM               : Name = Deep Resistivity - Type = Resistivity
 CALI .IN                 : Name = Caliper - Type = Caliper
 LITH .                   : Name = Lithology Final - Type = Lithology
 DT   .US/F               : Name = P-wave Pred_corr - Type = Sonic
~Parameter Information
 BS   .IN          8.5000 : Bit size
~Tops Information
 Bandah_25.M      1040.00
 Inversion-Top.M  1100.00
 Pariwar_25.M     1250.00
 Inversion-Base.M 1380.00
~A  DEPTH  GR  RHOB  NPHI  DT  DT  RT  CALI  LITH  DT
"""
    with open(path, "w") as fh:
        fh.write(hdr)
        np.savetxt(fh, data, fmt="%12.4f")


def standard_las_feet(path):
    step_ft = 0.5
    depth_ft = 3300.0 + step_ft * np.arange(int(1300 / step_ft))     # 3300-4600 ft
    depth_m = depth_ft * 0.3048
    gr, rhob, nphi, dt, dts, rt = synth_logs(depth_m)
    gr = gr * 1.25 + 12.0                                              # mis-calibrated GR
    nphi_pct = nphi * 100.0
    dt_usm = dt / 0.3048
    data = np.column_stack([depth_ft, gr, rhob, nphi_pct, dt_usm, rt])
    data[-200:, 4] = -999.25                                           # sonic stops early
    hdr = f"""~VERSION INFORMATION
VERS.   2.0 : CWLS LOG ASCII STANDARD VERSION 2.0
WRAP.   NO  : ONE LINE PER DEPTH STEP
~WELL INFORMATION
STRT.F  {depth_ft[0]:.2f} : START DEPTH
STOP.F  {depth_ft[-1]:.2f} : STOP DEPTH
STEP.F  {step_ft:.2f} : STEP
NULL.   -999.25 : NULL VALUE
WELL.   DEMO-2 : WELL NAME
~CURVE INFORMATION
DEPT.F       : Depth
GR  .GAPI    : Gamma Ray
RHOB.G/CC    : Bulk density
NPHI.PU      : Neutron porosity
DT  .US/M    : Sonic
ILD .OHMM    : Deep induction
~A
"""
    with open(path, "w") as fh:
        fh.write(hdr)
        np.savetxt(fh, data, fmt="%10.4f")


def csv_well(path):
    depth = np.round(950.0 + 0.1524 * np.arange(2600), 4)
    gr, rhob, nphi, dt, dts, rt = synth_logs(depth)
    gr = gr * 0.85 - 4.0
    rhob[100:140] = -9999.0
    with open(path, "w") as fh:
        fh.write("DEPTH,GR,RHOB,NPHI,DTC,DTS\n")
        fh.write("m,API,g/cc,v/v,us/ft,us/ft\n")
        np.savetxt(fh, np.column_stack([depth, gr, rhob, nphi, dt, dts]), fmt="%.4f",
                   delimiter=",")


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "demo_data"
    os.makedirs(out, exist_ok=True)
    vendor_las(os.path.join(out, "DEMO-1.las"))
    standard_las_feet(os.path.join(out, "DEMO-2.las"))
    csv_well(os.path.join(out, "DEMO-3_logs.csv"))
    print(f"synthetic demo wells written to {out}")
