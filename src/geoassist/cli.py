"""Command line interface.

    geoassist logs inventory  <files/folders>                what is in the files
    geoassist logs qc         <files/folders> -o qc_report   flag problems, write report
                              [--regrid auto] [--strict-grid]
    geoassist logs clean      <files/folders> -o cleaned --spikes median --out-of-range nan
    geoassist logs normalize  <files/folders> -o norm --curve GR --reference BNK-4
    geoassist logs convert    <files/folders> -o out --to las|csv [--regrid 0.1524]
    geoassist logs plot       <file> -o tracks.png [--top X --base Y]
    geoassist ng scan         <facies.sgy>                   headers, live window, facies codes
    geoassist ng run          <facies.sgy> -o ng_out         net-to-gross maps and summary
                              [--tmin 582 --tmax 1670] [--mixed exclude] [--gross live]
    geoassist ng demo         demo.sgy                       write a small synthetic volume

Every command that writes data also writes the processing history into the
output (LAS ~Other section) so the result can be traced back to the source.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings

import pandas as pd

from . import __version__


def _load(args):
    from .wells import load_wells
    kw = {}
    if getattr(args, "null", None) is not None:
        kw["null"] = args.null
    wells = load_wells(args.paths, recursive=getattr(args, "recursive", False), **kw)
    if not wells:
        sys.exit("no readable LAS/CSV files found in: " + " ".join(args.paths))
    if getattr(args, "units", False):
        wells = {k: w.standardise_units() for k, w in wells.items()}
    return wells


def _depth_arg(v):
    if v is None:
        return None
    try:
        return float(v)
    except ValueError:
        return v  # a top name


def _step_arg(v):
    """--regrid value: a step in depth units, or 'auto' (finest native step)."""
    if str(v).lower() == "auto":
        return "auto"
    try:
        step = float(v)
    except ValueError:
        raise argparse.ArgumentTypeError("--regrid takes a step (e.g. 0.1524) or 'auto'")
    if step <= 0:
        raise argparse.ArgumentTypeError("--regrid step must be > 0")
    return step


def _maybe_regrid(w, args):
    if not getattr(args, "regrid", None):
        return w
    from .wells import regrid
    return regrid(w, None if args.regrid == "auto" else args.regrid, max_gap=args.max_gap)


def _qc_kwargs(args) -> dict:
    limits = None
    if args.limits:
        with open(args.limits, encoding="utf-8") as fh:
            limits = {k: tuple(v) for k, v in json.load(fh).items()}
    return dict(top=_depth_arg(args.top), base=_depth_arg(args.base), limits=limits,
                spike_window_m=args.spike_window, spike_sigma=args.spike_sigma,
                max_spike_m=args.max_spike,
                flat_min_m=args.flat_min, bit_size=args.bit_size, washout=args.washout,
                drho_max=args.drho_max, gap_factor=args.gap_factor)


def _add_common(p, out_required=False):
    p.add_argument("paths", nargs="+", help="LAS/CSV files, folders or glob patterns")
    p.add_argument("-r", "--recursive", action="store_true", help="search folders recursively")
    p.add_argument("--null", type=float, help="override the NULL value in the files")
    p.add_argument("--units", action="store_true",
                   help="convert recognised curves and depth to canonical units first")
    if out_required:
        p.add_argument("-o", "--out", required=True, help="output folder")


def _add_qc_options(p):
    g = p.add_argument_group("QC thresholds")
    g.add_argument("--top", help="top of QC interval (depth or top name)")
    g.add_argument("--base", help="base of QC interval (depth or top name)")
    g.add_argument("--spike-window", type=float, default=3.0,
                   help="spike window length in depth units (default 3.0)")
    g.add_argument("--spike-sigma", type=float, default=5.0,
                   help="spike threshold in robust sigmas (default 5)")
    g.add_argument("--max-spike", type=float, default=0.25,
                   help="outliers thicker than this (m) are thin beds, not spikes (default 0.25)")
    g.add_argument("--flat-min", type=float, default=1.5,
                   help="minimum thickness of a flat run (default 1.5)")
    g.add_argument("--gap-factor", type=float, default=2.5,
                   help="gap = spacing > factor x native step (default 2.5)")
    g.add_argument("--bit-size", type=float, help="bit size in inches (if not in file)")
    g.add_argument("--washout", type=float, default=1.0,
                   help="caliper - bit size washout threshold, in (default 1.0)")
    g.add_argument("--drho-max", type=float, default=0.15,
                   help="|DRHO| bad-hole threshold, g/cc (default 0.15)")
    g.add_argument("--limits", help='JSON file of limits, e.g. {"GR": [0, 250], "RHOB": [1.8, 3]}')


def cmd_inventory(args):
    from .qc import coverage
    from .wells import depth_grid_report
    wells = _load(args)
    inv = pd.concat([coverage(w) for w in wells.values()], ignore_index=True)
    cols = ["well", "curve", "family", "unit", "top", "base", "native_step",
            "pct_missing_inside", "p5", "p50", "p95"]
    with pd.option_context("display.max_rows", 500, "display.width", 200,
                           "display.float_format", "{:.3f}".format):
        print(inv[[c for c in cols if c in inv]].to_string(index=False))
        print()
        for w in wells.values():
            g, _ = depth_grid_report(w)
            tops = f", {len(w.tops)} tops" if w.tops else ""
            print(f"{w.name:<12} {g['top']:.2f}-{g['base']:.2f} {w.depth_unit}{tops}: "
                  f"{g['verdict']}")
    if args.csv:
        inv.to_csv(args.csv, index=False, float_format="%.4f")
        print(f"\nwritten {args.csv}")


def cmd_qc(args):
    import matplotlib
    matplotlib.use("Agg")
    from .qc import qc_wells
    wells = _load(args)
    wells = {k: _maybe_regrid(w, args) for k, w in wells.items()}
    res = qc_wells(wells, args.out, plots=not args.no_plots, **_qc_kwargs(args))
    for name, qc in res.items():
        print(f"\n{name}")
        for n in qc.notes:
            print(f"  - {n}")
    print("\nDepth-grid gate")
    for name, qc in res.items():
        print(f"  {qc.grid_gate['status']:<5} {name}")
    print(f"\nreport written to {os.path.abspath(args.out)} (start with QC_SUMMARY.md)")
    if args.strict_grid and any(qc.grid_gate["status"] == "FAIL" for qc in res.values()):
        sys.exit(2)


def cmd_clean(args):
    from .qc import apply_qc, run_qc
    from .wells import regrid, write_csv, write_las
    if not any([args.spikes, args.out_of_range, args.flatline, args.interpolated, args.badhole,
                args.regrid]):
        sys.exit("choose at least one action: --spikes, --out-of-range, --flatline, "
                 "--badhole or --regrid (nothing is changed by default)")
    wells = _load(args)
    os.makedirs(args.out, exist_ok=True)
    curves = args.curves.split(",") if args.curves else None
    for name, w in wells.items():
        w = _maybe_regrid(w, args)
        qc = run_qc(w, **{**_qc_kwargs(args), "top": None, "base": None})
        c = apply_qc(w, qc, spikes=args.spikes, out_of_range=args.out_of_range,
                     flatline=args.flatline, interpolated=args.interpolated,
                     badhole=args.badhole, curves=curves)
        changed = c.history[-1]["samples_changed"]
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
        path = os.path.join(args.out, f"{safe}{args.suffix}.{args.to}")
        (write_las if args.to == "las" else write_csv)(c, path)
        parts = []
        for k, v in changed.items():
            items = ", ".join(f"{cv}={n}" for cv, n in v.items() if n)
            if items:
                parts.append(f"{k}: {items}")
        summary = "; ".join(parts) or "no samples changed"
        print(f"{name:<12} -> {path}  ({summary})")


def cmd_normalize(args):
    import matplotlib
    matplotlib.use("Agg")
    from .qc import two_point_normalize
    from .qc.plots import plot_normalization
    from .wells import write_csv, write_las
    wells = _load(args)
    ref = args.reference
    if args.ref_values:
        ref = tuple(args.ref_values)
    out, table = two_point_normalize(wells, args.curve, percentiles=tuple(args.pct),
                                     reference=ref, top=_depth_arg(args.top),
                                     base=_depth_arg(args.base), suffix=args.suffix)
    os.makedirs(args.out, exist_ok=True)
    table.to_csv(os.path.join(args.out, f"{args.curve}_normalization.csv"), index=False,
                 float_format="%.4f")
    with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
        print(table.drop(columns=["reference"]).to_string(index=False))
    plot_normalization(wells, out, table, curve=args.curve, suffix=args.suffix,
                       path=os.path.join(args.out, f"{args.curve}_normalization.png"))
    if not args.table_only:
        for name, w in out.items():
            safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
            (write_las if args.to == "las" else write_csv)(
                w, os.path.join(args.out, f"{safe}.{args.to}"))
    print(f"\nwritten to {os.path.abspath(args.out)}")


def cmd_convert(args):
    from .wells import regrid, write_csv, write_las
    wells = _load(args)
    os.makedirs(args.out, exist_ok=True)
    for name, w in wells.items():
        w = _maybe_regrid(w, args)
        safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
        path = os.path.join(args.out, f"{safe}.{args.to}")
        (write_las if args.to == "las" else write_csv)(w, path)
        print(f"{name:<12} -> {path}")


def cmd_plot(args):
    import matplotlib
    matplotlib.use("Agg")
    from .qc import run_qc
    from .qc.plots import plot_log_tracks
    from .wells import load_well
    w = load_well(args.path)
    if args.units:
        w = w.standardise_units()
    qc = None if args.no_flags else run_qc(w, **_qc_kwargs(args))
    plot_log_tracks(w, qc, curves=args.curves.split(",") if args.curves else None,
                    top=_depth_arg(args.top), base=_depth_arg(args.base), path=args.out)
    print(f"written {args.out}")


def _codes_arg(v):
    try:
        return tuple(int(c) for c in v.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError("give facies codes separated by commas, e.g. 1,2")


def cmd_ng_scan(args):
    from .seismic import scan
    i = scan(args.path, args.traces)
    print(f"File            {i.path} ({i.size_gb:.2f} GB)")
    print(f"Traces          {i.traces:,} x {i.samples:,} samples, {i.format}")
    print(f"Time            {i.t_first:g} to {i.t_last:g} ms, every {i.dt_ms:g} ms")
    print(f"Fixed length    flag = {i.fixed_length_flag} (either value is fine, no copy needed)")
    print(f"Live window     {i.live_first:g} to {i.live_last:g} ms "
          f"(from {i.traces_scanned:,} evenly spaced traces)")
    print(f"Zeros           {i.pct_zero:.1f} %")
    print(f"Distinct values {i.values.size:,}")
    live = i.counts[i.values != 0].sum()
    order = sorted((-c, v) for v, c in zip(i.values.tolist(), i.counts.tolist()) if v != 0)[:12]
    for c, v in order:
        print(f"  {v:>10.4f}  {-100 * c / live:6.2f} % of non-zero samples")


def cmd_ng_run(args):
    import matplotlib
    matplotlib.use("Agg")
    from .ntg import count_facies, net_to_gross, write_report
    from .ntg.report import findings
    from .seismic import HeaderBytes

    def progress(done, total):
        if sys.stderr.isatty():
            print(f"\r  {100 * done / total:5.1f} % of traces", end="" if done < total else "\n",
                  file=sys.stderr, flush=True)

    hb = HeaderBytes(args.iline_byte, args.xline_byte, args.x_byte, args.y_byte, args.scalar_byte)
    counts = count_facies(args.path, args.tmin, args.tmax, n_classes=args.classes, bytes_=hb,
                          progress=progress)
    r = net_to_gross(counts, args.mixed, args.gross, args.clean, args.sand)
    table = write_report(counts, r, args.out)
    print(f"Interval {counts.tmin:g}-{counts.tmax:g} ms, mixed voxels: {args.mixed}")
    for n in findings(counts):
        print(f"  - {n}")
    print()
    print(table.to_string(index=False, float_format="{:.3f}".format))
    print(f"\nwritten to {os.path.abspath(args.out)} (start with NG_SUMMARY.md)")


def cmd_ng_demo(args):
    from .ntg.demo import write_demo
    if os.path.exists(args.path):
        sys.exit(f"{args.path} already exists; choose another name")
    write_demo(args.path)
    print(f"written {args.path} (synthetic, 60 x 50 traces)")


def _add_ng(sub):
    from .ntg.compute import GROSS, MIXED
    ng = sub.add_parser("ng", help="net-to-gross from a facies volume (SEG-Y)")
    ns = ng.add_subparsers(dest="cmd", required=True)

    s = ns.add_parser("scan", help="headers, live time window and facies codes")
    s.add_argument("path", help="SEG-Y file (opened read-only)")
    s.add_argument("--traces", type=int, default=2000, help="traces to sample (default 2000)")
    s.set_defaults(func=cmd_ng_scan)

    s = ns.add_parser("run", help="net-to-gross maps and a summary",
                      formatter_class=argparse.RawDescriptionHelpFormatter,
                      epilog="mixed voxels (fractional codes left by smoothing):\n"
                      + "\n".join(f"  {k:<9} {v}" for k, v in MIXED.items())
                      + "\n\ngross:\n" + "\n".join(f"  {k:<9} {v}" for k, v in GROSS.items()))
    s.add_argument("path", help="SEG-Y file (opened read-only)")
    s.add_argument("-o", "--out", required=True, help="output folder")
    s.add_argument("--tmin", type=float, help="top of the interval, ms TWT (default: whole trace)")
    s.add_argument("--tmax", type=float, help="base of the interval, ms TWT, inclusive")
    s.add_argument("--mixed", choices=list(MIXED), default="notebook",
                   help="treatment of mixed voxels (default notebook; all are compared)")
    s.add_argument("--gross", choices=list(GROSS), default="envelope",
                   help="definition of gross (default envelope)")
    s.add_argument("--clean", type=_codes_arg, default=(1,), help="clean sand codes (default 1)")
    s.add_argument("--sand", type=_codes_arg, default=(1, 2), help="all sand codes (default 1,2)")
    s.add_argument("--classes", type=int, default=3, help="highest facies code (default 3)")
    g = s.add_argument_group("trace header bytes")
    g.add_argument("--iline-byte", type=int, default=189)
    g.add_argument("--xline-byte", type=int, default=193)
    g.add_argument("--x-byte", type=int, default=181)
    g.add_argument("--y-byte", type=int, default=185)
    g.add_argument("--scalar-byte", type=int, default=71)
    s.set_defaults(func=cmd_ng_run)

    s = ns.add_parser("demo", help="write a small synthetic facies volume to test with")
    s.add_argument("path", help="SEG-Y file to create")
    s.set_defaults(func=cmd_ng_demo)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="geoassist", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=f"geoassist {__version__}")
    sub = p.add_subparsers(dest="group", required=True)
    _add_ng(sub)
    logs = sub.add_parser("logs", help="well log import and QC")
    ls = logs.add_subparsers(dest="cmd", required=True)

    s = ls.add_parser("inventory", help="list wells, curves, families, units, intervals")
    _add_common(s)
    s.add_argument("--csv", help="also write the inventory to this CSV file")
    s.set_defaults(func=cmd_inventory)

    s = ls.add_parser("qc", help="run first-hand QC and write a report folder")
    _add_common(s, out_required=True)
    _add_qc_options(s)
    s.add_argument("--no-plots", action="store_true")
    s.add_argument("--regrid", type=_step_arg, metavar="STEP|auto",
                   help="regrid to this step (or the finest native step) before QC")
    s.add_argument("--max-gap", type=float, default=1.0, help="max gap bridged by regrid")
    s.add_argument("--strict-grid", action="store_true",
                   help="exit with code 2 if any well fails the depth-grid gate")
    s.set_defaults(func=cmd_qc)

    s = ls.add_parser("clean", help="apply chosen QC corrections and write new files")
    _add_common(s, out_required=True)
    _add_qc_options(s)
    s.add_argument("--spikes", choices=["nan", "median"])
    s.add_argument("--out-of-range", choices=["nan", "clip"])
    s.add_argument("--flatline", choices=["nan"])
    s.add_argument("--interpolated", choices=["nan"], help="blank straight-line filled segments")
    s.add_argument("--badhole", choices=["nan"],
                   help="blank density, neutron, sonic and PEF in bad hole")
    s.add_argument("--curves", help="comma-separated curves to touch (default: all)")
    s.add_argument("--regrid", type=_step_arg, metavar="STEP|auto", help="regrid to this step before QC")
    s.add_argument("--max-gap", type=float, default=1.0, help="max gap bridged by regrid")
    s.add_argument("--to", choices=["las", "csv"], default="las")
    s.add_argument("--suffix", default="_qc", help="file name suffix (default _qc)")
    s.set_defaults(func=cmd_clean)

    s = ls.add_parser("normalize", help="two-point (histogram) normalisation across wells")
    _add_common(s, out_required=True)
    s.add_argument("--curve", default="GR", help="curve label or family (default GR)")
    s.add_argument("--pct", nargs=2, type=float, default=[5, 95], metavar=("LOW", "HIGH"))
    s.add_argument("--reference", help="reference well name (default: median of all wells)")
    s.add_argument("--ref-values", nargs=2, type=float, metavar=("LOW", "HIGH"),
                   help="explicit target values instead of a reference well")
    s.add_argument("--top", help="interval top for statistics (depth or top name)")
    s.add_argument("--base", help="interval base for statistics (depth or top name)")
    s.add_argument("--suffix", default="_NORM")
    s.add_argument("--to", choices=["las", "csv"], default="las")
    s.add_argument("--table-only", action="store_true", help="write the table and plot only")
    s.set_defaults(func=cmd_normalize)

    s = ls.add_parser("convert", help="LAS <-> CSV, optionally regridded")
    _add_common(s, out_required=True)
    s.add_argument("--to", choices=["las", "csv"], required=True)
    s.add_argument("--regrid", type=_step_arg, metavar="STEP|auto", help="regrid step (depth units) or auto")
    s.add_argument("--max-gap", type=float, default=1.0)
    s.set_defaults(func=cmd_convert)

    s = ls.add_parser("plot", help="log tracks with QC flags for one well")
    s.add_argument("path")
    s.add_argument("-o", "--out", required=True, help="PNG file")
    s.add_argument("--curves", help="comma-separated curves (default: main families)")
    s.add_argument("--no-flags", action="store_true")
    s.add_argument("--units", action="store_true")
    _add_qc_options(s)
    s.set_defaults(func=cmd_plot)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        try:
            args.func(args)
        except (OSError, ValueError, ImportError) as exc:
            if args.group != "ng":
                raise
            sys.exit(f"geoassist: {exc}")


if __name__ == "__main__":
    main()
