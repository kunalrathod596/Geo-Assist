# geoassist: Module 1, well log import and first-hand QC

Linux, Python 3.10+.  Dependencies: numpy, pandas, matplotlib.  `lasio` is
optional (only for wrapped LAS 2.0 and LAS 3.0 files).

The tool follows the project rule **assist, don't automate**: every check only
*flags*; nothing in your data changes until you choose an action, and every
change is written into the file's history (LAS `~Other` section).

## Install

See the [Quick start in the main README](../README.md#quick-start). Optional extras:
`pip install -e ".[las]"` (lasio) and `pip install -e ".[test]"` (test suite).

## Command line

```bash
# 1. What is in the files?  (curves, recognised family, unit, interval, % missing,
#    and a warning when curves sit on different interleaved depth grids)
geoassist logs inventory /data/Ghotaru/LAS/

# 2. Run QC and write a report folder (nothing is changed)
geoassist logs qc /data/Ghotaru/LAS/ -o qc_report
geoassist logs qc /data/Ghotaru/LAS/ -o qc_zoi --top Inversion-Top --base Inversion-Base \
       --spike-window 3 --spike-sigma 5 --bit-size 8.5
#    -> qc_report/QC_SUMMARY.md (depth-grid gate first), depth_grid_gate.csv, inventory.csv, gaps.csv, ranges.csv, spikes.csv,
#       flagged_samples.csv (every flagged depth, for review), flatlines.csv,
#       badhole.csv, units.csv, depth_grid.csv, plots/<well>_tracks.png,
#       plots/availability.png

# 3. Look at one well with flags drawn on the tracks
geoassist logs plot /data/Ghotaru/LAS/BNK-4.las -o BNK-4.png --top 1150 --base 1480

# 4. Apply only the corrections you agree with (writes new files, originals untouched)
geoassist logs clean /data/Ghotaru/LAS/ -o cleaned --spikes median --out-of-range nan \
       --curves GR,RHOB --units

# 5. Two-point GR normalisation against a key well, statistics from one interval
geoassist logs normalize /data/Ghotaru/LAS/ -o gr_norm --curve GR --reference BNK-4 \
       --top Bandah_25 --base Pariwar_25 --pct 5 95

# 6. Convert / regrid
geoassist logs convert /data/Ghotaru/LAS/ -o csv_out --to csv --regrid 0.1524 --max-gap 1.0
```

`--units` converts recognised curves and depth to canonical units first
(ft to m, % to v/v, kg/m3 to g/cc, us/m to us/ft, km/s to m/s, mm to in).
Without it, units are reported and limits are converted to the curve's own unit.

## Python

```python
from geoassist.wells import load_wells, regrid, write_las
from geoassist.qc import run_qc, apply_qc, two_point_normalize, qc_wells
from geoassist.qc.plots import plot_log_tracks

wells = load_wells("/data/Ghotaru/LAS")                 # {"BNK-4": Well, ...}
w = wells["BNK-4"]
w.tops["Inversion-Top"], w.families(), w.unit_report()

w = regrid(w, step=0.1524, max_gap=1.0)                 # merge interleaved grids
qc = run_qc(w, top="Inversion-Top", base="Inversion-Base")
qc.notes                                                # plain-language findings
qc.spikes, qc.gaps, qc.ranges, qc.flatlines, qc.badhole # tables
plot_log_tracks(w, qc, path="BNK-4_qc.png")

clean = apply_qc(w, qc, spikes="median", out_of_range="nan")  # your choice
clean.history                                           # audit trail
write_las(clean, "BNK-4_qc.las")

normed, table = two_point_normalize(wells, "GR", reference="BNK-4",
                                    top="Bandah_25", base="Pariwar_25")
```

## What the QC checks do

| Check | Method | Default (all are arguments) |
|---|---|---|
| Coverage | valid interval, % missing inside it, P1/P5/P50/P95/P99 per curve | |
| Gaps | spacing between consecutive valid samples > factor x native step | 2.5 x step |
| Range | outside physical limits per family, converted to the curve's unit | GR 0-300 gAPI, RHOB 1.5-3.2 g/cc, NPHI -0.15-1 v/v, DT 40-240 us/ft, DTS 60-650 us/ft, RT 0.05-20000 ohm.m, VPVS 1.42-4, IP 2000-22000 |
| Spikes | Hampel: \|x - rolling median\| > n x 1.4826 x MAD and > a family floor; resistivity in log10 | 3 m window, 5 sigma; floors GR 8 gAPI, RHOB 0.05 g/cc, NPHI 0.03, DT 5 us/ft |
| Thin beds | outlier events thicker than `max_spike` are listed in `thin_beds.csv` for review, never auto-fixed (real logs: coal, tight streaks) | 0.25 m |
| Flat lines | runs of identical readings (stuck tool, pasted constants, zero-filled gaps) | >= 1.5 m |
| Interpolated | straight-line segments (gaps filled by linear interpolation, "Fill" curves) | >= 1.5 m |
| Bad hole | CALI - bit size > washout; \|DRHO\| > limit. Bit size from argument, BS curve or BS/BIT header | 1.0 in, 0.15 g/cc |
| Units | header unit vs canonical, plus a magnitude check (NPHI in %, RHOB in kg/m3 ...) | |
| Depth grid | median step, irregular steps, duplicates, interleaved or offset native grids, mixed sample rates per curve (spliced runs) | |
| **Depth-grid gate** | PASS / WARN / FAIL per well (see below), plus a cross-well check that all wells share one unit and step | |

**Depth-grid gate.** Before any step that combines curves (ND Vsh, ML
features, cross-plots) or wells (normalisation, multi-well training), every
well passes through a gate. It only reports; it never changes data.

| Check | FAIL | WARN |
|---|---|---|
| `single_grid` | curves on different (interleaved or offset) grids | |
| `depth_order` | duplicate depth rows | depth had to be sorted on read |
| `regular_step` | | > 5 % of steps more than 1 % off the median |
| `curve_rates` | | one curve with two sample rates (spliced runs) |
| `header` | | ~Well STRT / STOP / STEP disagree with the data |
| `depth_unit` | | depth not in m or ft |
| `common_step` (all wells) | | wells on different steps |
| `common_unit` (all wells) | | wells in different depth units |

The result is at the top of `QC_SUMMARY.md` and in `depth_grid_gate.csv`.
`geoassist logs qc ... --regrid auto` (or `--regrid 0.1524`) regrids first and
shows the gate after regridding; `--strict-grid` exits with code 2 when any
well fails, for scripts. In Python: `depth_grid_gate(well)`,
`multiwell_grid_gate(wells)`, or `run_qc(well).grid_gate`.

Thickness thresholds are in metres and are converted automatically when a
well's depth is in feet.  All checks run on each curve's own valid samples, so
interleaved grids (every other row null) do not create false gaps or spikes.

**Normalisation.** Two-point histogram normalisation,
`x_norm = ref_low + (x - p_low) * (ref_high - ref_low) / (p_high - p_low)`,
with the reference from a key well, explicit values, or the median of all
wells.  It writes a new `GR_NORM` curve and reports gain and shift per well;
gains outside 0.7-1.3 are flagged because they usually mean the interval holds
different lithology, not a tool problem.  `scale_curve` (z-score / min-max /
robust) is separate and meant for ML features.

## Fixes relative to the notebooks

* One reader for both header styles: the vendor `Name = ... - Type = ...`
  export (duplicate mnemonics kept apart, family taken from the name, so a
  second `DT` labelled S-wave is recognised as shear) and standard LAS.  The
  ND notebook parser broke on standard files; this one does not.
* `~Tops` parsed (lasio ignores it) and written back out.
* NULL from the header plus -999.25 / -9999 / -99999 and |x| > 1e7.
* Regridding never bridges gaps wider than `max_gap`, never extrapolates,
  and takes categorical curves by nearest sample (no averaged lithology
  codes, no `np.interp` smearing across NaN gaps as in FaciesAnalysis).
* LAS writer: vectorised (`np.savetxt`), correct paths on Linux, keeps every
  curve and its unit (LAS_WRITER cell 6 wrote sonic only, labelled m/s).
* No hard-coded Windows paths; everything is an argument.

## Tests

```bash
pip install -e .[test]
pytest -q                      # 24 tests, ~7 s
python examples/make_demo_data.py demo_data   # synthetic wells with known problems
```

The demo wells are **synthetic**: they copy the quirks of the Ghotaru exports
(interleaved grids, vendor names, tops, washout, stuck sonic, gaps, spikes, a
mis-calibrated GR, feet and % units) so every path can be checked against a
known answer.  50,000-sample wells read in about 0.1 s and QC in about 0.3 s.

## Checked on real wells (20 Dec 2026)

BNK-4, CWD-2, GTR-4, MT-16, MT-18 (Ghotaru exports, X/Y masked) read without
changes, and the values are identical to `MyLAS.LASReader` on every sample.
MyLAS cannot read files with a `~Tops` section (raises "Unknown section") and
cannot hold duplicate mnemonics; geoassist handles both.  Defaults were tuned
on these wells: the thin-bed rule and the interpolated-segment check were
added because of what they showed.

## Layout

```
src/geoassist/
  wells/   mnemonics.py (families, units, limits)  well.py (Well, history)
           las_io.py  csv_io.py  loader.py  depth.py (grid report, regrid)
  qc/      checks.py (all checks, run_qc, apply_qc)  normalize.py  plots.py  report.py
  cli.py
tests/    test_logs.py
examples/ make_demo_data.py (synthetic wells with known problems)
```
