import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from geoassist.qc import (apply_qc, detect_spikes, find_gaps, flatline_check, range_check,
                          run_qc, two_point_normalize)
from geoassist.wells import (depth_grid_report, identify_family, load_well, load_wells,
                             read_csv, read_las, regrid, write_csv, write_las)
from geoassist.wells.las_io import _parse_header_line

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "examples"))
import make_demo_data  # noqa: E402


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    make_demo_data.rng = np.random.default_rng(7)
    make_demo_data.vendor_las(str(d / "DEMO-1.las"))
    make_demo_data.standard_las_feet(str(d / "DEMO-2.las"))
    make_demo_data.csv_well(str(d / "DEMO-3_logs.csv"))
    return d


# --------------------------------------------------------------------- reading
def test_header_line():
    h = _parse_header_line("RESISTIVITY.ohm.m  00 000 00 00   : Resistivity")
    assert h["mnemonic"] == "RESISTIVITY" and h["unit"] == "ohm.m"
    assert h["value"] == "00 000 00 00" and h["descr"] == "Resistivity"
    h = _parse_header_line("NULL.    -999.25 : NULL VALUE")
    assert h["unit"] == "" and h["value"] == "-999.25"
    h = _parse_header_line("UWI .    ABC-1 : UNIQUE WELL ID")
    assert h["mnemonic"] == "UWI" and h["value"] == "ABC-1"


def test_family_recognition():
    assert identify_family("GR_F") == "GR"
    assert identify_family("SONIC_F") == "DT"
    assert identify_family("DT", "Name = S-wave - Type = Sonic", prefer_description=True) == "DTS"
    assert identify_family("X", "P-Impedance_Residual") is None
    assert identify_family("ILD") == "RT"
    assert identify_family("NPHI") == "NPHI"


def test_vendor_las(demo):
    w = read_las(demo / "DEMO-1.las")
    assert w.name == "DEMO-1"
    assert "S-wave" in w.labels and w.curves["S-wave"].family == "DTS"
    assert w.curves["P-wave"].family == "DT"
    assert w.tops["Inversion-Top"] == 1100.0 and len(w.tops) == 4
    assert np.nanmin(w.data.to_numpy()) > -999            # nulls gone
    assert w.find("GR") == "Gamma Ray"
    summary, per = depth_grid_report(w)
    assert summary["interleaved"]
    assert w.header["~P"]["BS"]["value"] == "8.5000"


def test_units_and_feet(demo):
    w = read_las(demo / "DEMO-2.las")
    assert w.depth_unit == "ft"
    s = w.standardise_units()
    assert s.depth_unit == "m"
    assert abs(s.depth[0] - 3300 * 0.3048) < 1e-6
    assert 0.05 < s["NPHI"].median() < 0.5                # % -> v/v
    assert 80 < s["DT"].median() < 130                    # us/m -> us/ft
    assert w["NPHI"].median() > 5                          # original untouched
    assert s.history[-1]["action"] == "standardise_units"


def test_csv_unit_row(demo):
    w = read_csv(demo / "DEMO-3_logs.csv")
    assert w.name == "DEMO-3"
    assert w.curves["GR"].unit == "gAPI" and w.curves["DTC"].family == "DT"
    assert w["RHOB"].isna().sum() == 40                    # -9999 nulls


def test_csv_units_in_names(tmp_path):
    p = tmp_path / "W1_x.csv"
    p.write_text("Depth (m);GR [API];RHOB(g/cc)\n100;50;2.3\n100.5;60;-999.25\n101;55;2.4\n")
    w = read_csv(p)
    assert w.labels == ["GR", "RHOB"]
    assert w.curves["RHOB"].unit == "g/cc" and w["RHOB"].isna().sum() == 1


def test_load_wells_skips_backup(demo, tmp_path):
    wells = load_wells(demo)
    assert set(wells) == {"DEMO-1", "DEMO-2", "DEMO-3"}


def test_wrapped_las_uses_lasio(tmp_path):
    pytest.importorskip("lasio")
    p = tmp_path / "wrap.las"
    p.write_text("""~V
VERS. 2.0 :
WRAP. YES :
~W
STRT.M 100 :
STOP.M 100.5 :
STEP.M 0.5 :
NULL. -999.25 :
WELL. WRAP-1 :
~C
DEPT.M :
GR.GAPI :
RHOB.G/CC :
~A
100.0
 50.0 2.30
100.5
 -999.25 2.40
""")
    w = read_las(p)
    assert w.name == "WRAP-1" and len(w.data) == 2 and np.isnan(w["GR"].iloc[1])


# ------------------------------------------------------------------- writing
def test_las_roundtrip_and_lasio(demo, tmp_path):
    w = read_las(demo / "DEMO-1.las")
    out = write_las(w, tmp_path / "rt.las")
    r = read_las(out)
    assert r.labels == w.labels
    assert r.tops == w.tops
    np.testing.assert_allclose(r.data.to_numpy(), w.data.to_numpy(), atol=1e-4)
    lasio = pytest.importorskip("lasio")
    l = lasio.read(out)
    assert l.df().shape == (len(w.data), len(w.labels))


def test_csv_roundtrip(demo, tmp_path):
    w = read_las(demo / "DEMO-2.las")
    r = read_csv(write_csv(w, tmp_path / "DEMO-2.csv"))
    assert r.labels == w.labels and r.curves["NPHI"].unit == "%"
    np.testing.assert_allclose(r.data.to_numpy(), w.data.to_numpy(), atol=1e-4)


# ------------------------------------------------------------------- regrid
def test_regrid_no_bridge_no_extrapolation(demo):
    w = read_las(demo / "DEMO-1.las")
    g = regrid(w, 0.1524, max_gap=1.0)
    d = g.depth
    gap = (d > 1301) & (d < 1311)
    assert g["Density"][gap].isna().all()
    assert set(np.unique(g["Lithology Final"].dropna())) <= {1.0, 2.0}  # never averaged
    assert g.data.dropna().shape[0] > 0.9 * len(g.data)                   # grids merged
    s, _ = depth_grid_report(g)
    assert not s["interleaved"]


# ------------------------------------------------------------------------ QC
def test_hampel_detects_injected_spikes():
    rng = np.random.default_rng(1)
    x = 60 + 10 * np.sin(np.arange(3000) / 40) + rng.normal(0, 3, 3000)
    idx = rng.choice(np.arange(50, 2950), 15, replace=False)
    x[idx] += 80
    s, med = detect_spikes(x, window=21, n_sigma=5, floor=8)
    found = set(np.flatnonzero(s))
    assert set(idx) <= found                           # every real spike found
    assert len(found - set(idx)) <= 3                  # <= 0.1 % false alarms on noise


def test_qc_on_vendor_well(demo):
    w = read_las(demo / "DEMO-1.las")
    qc = run_qc(w)
    sp = qc.spikes.set_index("curve")["n_spikes"]
    assert sp["Gamma Ray"] == 6                        # all 6 injected GR spikes
    assert sp["Density"] >= 5
    fl = qc.flatlines
    assert ((fl["curve"] == "P-wave") & (fl["value"] == 88.0)).any()
    gaps = qc.gaps[qc.gaps["curve"] == "Density"]
    assert ((gaps["gap_top"] < 1300.1) & (gaps["gap_base"] > 1311.9)).any()
    # interleaved grid must not produce gaps on the coarse curves
    assert not (qc.gaps["curve"] == "Gamma Ray").any()
    assert qc.flags["badhole"].sum() > 0
    assert qc.ranges.set_index("curve").loc["Density", "n_above"] > 0


def test_limits_follow_curve_units(demo):
    w = read_las(demo / "DEMO-2.las")                  # NPHI in %, DT in us/m
    summary, _ = range_check(w)
    s = summary.set_index("curve")
    assert s.loc["NPHI", "pct_outside"] == 0 and s.loc["DT", "pct_outside"] == 0


def test_apply_qc_is_explicit_and_logged(demo):
    w = read_las(demo / "DEMO-1.las")
    before = w.data.copy()
    qc = run_qc(w)
    c = apply_qc(w, qc, spikes="nan")
    pd.testing.assert_frame_equal(w.data, before)      # original untouched
    assert c["Gamma Ray"].isna().sum() == w["Gamma Ray"].isna().sum() + 6
    assert c.history[-1]["action"] == "apply_qc"
    m = apply_qc(w, qc, spikes="median")
    assert m["Gamma Ray"].max() < 200


def test_two_point_normalization(demo):
    wells = {k: v.standardise_units() for k, v in load_wells(demo).items()}
    out, t = two_point_normalize(wells, "GR", reference="DEMO-1")
    t = t.set_index("well")
    assert t.loc["DEMO-1", "gain"] == pytest.approx(1.0)
    # DEMO-2 GR = 1.25 GR + 12 -> gain ~ 0.8
    assert t.loc["DEMO-2", "gain"] == pytest.approx(0.8, abs=0.05)
    n2 = out["DEMO-2"]["GR_NORM"]
    p5, p95 = np.nanpercentile(n2, [5, 95])
    assert p5 == pytest.approx(t.loc["DEMO-1", "p5"], abs=0.01)
    assert p95 == pytest.approx(t.loc["DEMO-1", "p95"], abs=0.01)
    assert "GR" in out["DEMO-2"].labels                 # original kept


# ----------------------------------------------------------------------- CLI
def test_cli_qc_and_clean(demo, tmp_path):
    exe = [sys.executable, "-m", "geoassist.cli", "logs"]
    r = subprocess.run(exe + ["qc", str(demo), "-o", str(tmp_path / "qc")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    for f in ("QC_SUMMARY.md", "inventory.csv", "flagged_samples.csv", "plots/availability.png",
              "plots/DEMO-1_tracks.png"):
        assert (tmp_path / "qc" / f).exists(), f
    r = subprocess.run(exe + ["clean", str(demo), "-o", str(tmp_path / "c"), "--spikes",
                              "median"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "~Other" in (tmp_path / "c" / "DEMO-1_qc.las").read_text()
    r = subprocess.run(exe + ["clean", str(demo), "-o", str(tmp_path / "c2")],
                       capture_output=True, text=True)
    assert r.returncode != 0                           # refuses to act without a choice


def test_interpolated_segment_detected():
    from geoassist.qc import interpolated_check
    from geoassist.wells import Well
    rng = np.random.default_rng(3)
    d = 1000 + 0.1524 * np.arange(1000)
    v = 150 + rng.normal(0, 5, d.size)
    v[400:470] = np.round(np.linspace(v[399], v[470], 70), 4)    # 10.7 m linear fill
    w = Well("X", pd.DataFrame({"DTS": v}, index=d))
    w.curves["DTS"].family = "DTS"
    t, m = interpolated_check(w)
    assert len(t) == 1 and 10 < t["thickness"].iloc[0] < 11
    assert m["DTS"].sum() >= 68


def test_thin_beds_are_not_spikes():
    from geoassist.qc import spike_check
    from geoassist.wells import Well
    rng = np.random.default_rng(4)
    d = 1000 + 0.0762 * np.arange(4000)
    v = 2.3 + rng.normal(0, 0.01, d.size)
    v[1000:1010] += 0.4                      # 0.76 m tight streak: geology
    v[2000] -= 0.6                           # one-sample spike: tool
    w = Well("X", pd.DataFrame({"RHOB": v}, index=d))
    w.curves["RHOB"].family = "RHOB"
    summary, mask, _, beds = spike_check(w)
    assert mask["RHOB"].to_numpy()[2000] and mask["RHOB"].sum() == 1
    assert len(beds) == 1 and beds["top"].iloc[0] == pytest.approx(d[1000])


# ------------------------------------------------------------ depth-grid gate
def _synthetic_well(depth, **curves):
    from geoassist.wells import Well
    return Well("SYN-1", pd.DataFrame(curves, index=pd.Index(depth, name="DEPTH")))


def test_grid_gate_pass_on_regular_well():
    from geoassist.wells import depth_grid_gate
    d = 1000 + 0.1524 * np.arange(500)
    g = depth_grid_gate(_synthetic_well(d, GR=np.linspace(20, 120, 500)))
    assert g["status"] == "PASS"
    assert {c["check"] for c in g["checks"]} >= {"single_grid", "depth_order", "header"}


def test_grid_gate_fails_interleaved_then_passes_after_regrid(demo):
    from geoassist.wells import depth_grid_gate
    w = read_las(demo / "DEMO-1.las")                 # interleaved 0.1524 / 0.0762 grids
    g = depth_grid_gate(w)
    assert g["status"] == "FAIL"
    assert any(c["check"] == "single_grid" and c["status"] == "FAIL" for c in g["checks"])
    assert depth_grid_gate(regrid(w, 0.1524))["status"] in ("PASS", "WARN")
    assert not any(c["status"] == "FAIL" for c in depth_grid_gate(regrid(w, 0.1524))["checks"])


def test_grid_gate_duplicates_and_header(tmp_path):
    from geoassist.wells import depth_grid_gate
    d = 1000 + 0.1524 * np.arange(200)
    d[50] = d[49]                                      # duplicate depth row
    g = depth_grid_gate(_synthetic_well(d, GR=np.ones(200)))
    assert g["status"] == "FAIL"
    w = _synthetic_well(1000 + 0.1524 * np.arange(200), GR=np.ones(200))
    w.header["~W"] = {"STRT": {"value": "1000"}, "STOP": {"value": "1100"},
                      "STEP": {"value": "0.1524"}}   # STOP beyond the data
    g = depth_grid_gate(w)
    hdr = next(c for c in g["checks"] if c["check"] == "header")
    assert g["status"] == "WARN" and hdr["status"] == "WARN" and "STOP" in hdr["detail"]


def test_multiwell_gate_flags_different_steps():
    from geoassist.wells import multiwell_grid_gate
    a = _synthetic_well(1000 + 0.1524 * np.arange(100), GR=np.ones(100))
    b = _synthetic_well(1000 + 0.0762 * np.arange(200), GR=np.ones(200))
    assert multiwell_grid_gate({"A": a, "B": b})["status"] == "WARN"
    assert multiwell_grid_gate({"A": a, "C": a.copy()})["status"] == "PASS"


def test_cli_gate_in_report_and_strict_exit(demo, tmp_path):
    exe = [sys.executable, "-m", "geoassist.cli", "logs", "qc", str(demo), "--no-plots"]
    r = subprocess.run(exe + ["-o", str(tmp_path / "q1"), "--strict-grid"],
                       capture_output=True, text=True)
    assert r.returncode == 2                           # DEMO-1 is interleaved
    summary = (tmp_path / "q1" / "QC_SUMMARY.md").read_text()
    assert "## Depth-grid gate" in summary and "**FAIL**" in summary
    gate = pd.read_csv(tmp_path / "q1" / "depth_grid_gate.csv")
    assert set(gate["status"]) <= {"PASS", "WARN", "FAIL", "SKIP"}
    r = subprocess.run(exe + ["-o", str(tmp_path / "q2"), "--strict-grid", "--regrid", "auto"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
