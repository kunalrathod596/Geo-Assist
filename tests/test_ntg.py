"""Net-to-gross: checked against the notebook's own cube calculation."""

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from geoassist.ntg import MIXED, classify, compare_mixed, count_facies, net_to_gross
from geoassist.ntg.demo import write_demo
from geoassist.seismic import scan


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    path = tmp_path_factory.mktemp("ng") / "demo.sgy"
    cube = write_demo(path)
    return path, cube


def notebook_ng(cube, dt_ms):
    """Cells 24 and 28 of the N/G notebook, unchanged apart from variable input."""
    facies_raw = cube
    facies = np.digitize(facies_raw, [0.5, 1.5, 2.5, 3.5]).astype(np.uint8)
    facies[facies == 4] = 0
    live = facies > 0
    mixed = live & (facies_raw != np.rint(facies_raw))
    facies_pure = np.where(mixed, 0, facies).astype(np.uint8)
    n_t = facies.shape[2]
    first = live.argmax(axis=2)
    last = n_t - 1 - live[:, :, ::-1].argmax(axis=2)
    has = live.any(axis=2)
    gross = np.where(has, (last - first + 1) * dt_ms, np.nan)
    net_clean = (facies_pure == 1).sum(axis=2, dtype=np.int32) * dt_ms
    net_sand = ((facies_pure == 1) | (facies == 2)).sum(axis=2, dtype=np.int32) * dt_ms
    return (gross, np.where(has, net_clean / gross, np.nan),
            np.where(has, net_sand / gross, np.nan))


@pytest.mark.parametrize("window", [(None, None), (150, 402)])
def test_matches_notebook(demo, window):
    path, cube = demo
    t = np.arange(cube.shape[2]) * 2.0
    lo, hi = (0 if window[0] is None else window[0]), (1e9 if window[1] is None else window[1])
    gross, clean, sand = notebook_ng(cube[:, :, (t >= lo) & (t <= hi)], 2.0)
    r = net_to_gross(count_facies(path, *window, block=701))
    np.testing.assert_allclose(r.gross_ms, gross.ravel())
    np.testing.assert_allclose(r.ng_clean, clean.ravel())
    np.testing.assert_allclose(r.ng_sand, sand.ravel())
    assert np.isnan(r.ng_clean).sum() == 12              # the corner without data


def test_classify_matches_digitize():
    v = np.array([-1, 0, 0.49999997, 0.5, 1.4999999, 1.5, 2.5, 3.4, 3.5, 9, np.nan], np.float32)
    assert classify(v).tolist() == [0, 0, 0, 1, 1, 2, 3, 3, 0, 0, 0]


def _one_trace(tmp_path, values):
    import segyio
    p = tmp_path / "t.sgy"
    spec = segyio.spec()
    spec.format, spec.samples, spec.tracecount = 5, np.arange(len(values)) * 4.0, 2
    with segyio.create(str(p), spec) as f:
        f.bin[segyio.BinField.Interval] = 4000
        for n in range(2):
            f.header[n] = {189: 1, 193: n + 1, 181: 10 * n, 185: 0, 117: 4000}
            f.trace[n] = np.asarray(values, np.float32)
    return p


def test_hand_calculated_options(tmp_path):
    #            gross envelope = 8 samples, live = 7, unmixed = 5
    p = _one_trace(tmp_path, [0, 1, 1, 1.4, 0, 2, 1.8, 3, 3, 0])
    c = count_facies(p)
    expect = {"notebook": (2 / 8, 4 / 8), "exclude": (2 / 8, 3 / 8), "round": (3 / 8, 5 / 8),
              "drop": (2 / 5, 3 / 5)}
    for m, (clean, sand) in expect.items():
        r = net_to_gross(c, m)
        assert r.ng_clean[0] == pytest.approx(clean) and r.ng_sand[0] == pytest.approx(sand), m
    r = net_to_gross(c, "round", "live")
    assert r.ng_clean[0] == pytest.approx(3 / 7) and r.gross_ms[0] == 28
    assert c.pct_mixed == pytest.approx(200 / 7)


def test_unsmoothed_volume_gives_one_answer(tmp_path):
    p = tmp_path / "pure.sgy"
    write_demo(p, 12, 10, smooth=False)
    c = count_facies(p)
    assert c.pct_mixed == 0
    assert compare_mixed(c).drop(columns="mixed").round(12).nunique().eq(1).all()


def test_scan_and_errors(demo, tmp_path):
    path, _ = demo
    info = scan(path)
    assert (info.traces, info.samples, info.dt_ms) == (3000, 301, 2.0)
    with pytest.raises(ValueError, match="no samples"):
        count_facies(path, 5000, 6000)
    with pytest.raises(ValueError, match="outside 1-3"):
        net_to_gross(count_facies(path), sand=(1, 4))
    with pytest.raises(ValueError, match="facies volume"):
        count_facies(_one_trace(tmp_path, [0, 0, 0, 0]))


def test_cli_run(demo, tmp_path):
    path, _ = demo
    before = os.stat(path).st_mtime_ns, path.read_bytes()
    out = tmp_path / "out"
    r = subprocess.run([sys.executable, "-m", "geoassist.cli", "ng", "run", str(path), "-o",
                        str(out), "--tmin", "150", "--mixed", "round"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (os.stat(path).st_mtime_ns, path.read_bytes()) == before      # input untouched
    text = (out / "NG_SUMMARY.md").read_text()
    assert all(m in text for m in MIXED) and "**round** (used)" in text
    assert (out / "ng_maps.png").stat().st_size > 10_000
    xyz = np.loadtxt(out / "NG_clean_sand.xyz")
    table = pd.read_csv(out / "ng_traces.csv")
    assert xyz.shape == (len(table), 3) == (2988, 3)
    np.testing.assert_allclose(xyz[0, :2], [600000 + 18.0 * 4, 3000000 - 8.6 * 4], atol=0.01)
    np.testing.assert_allclose(xyz[:, 2], table["NG_clean"], atol=1e-4)

    r = subprocess.run([sys.executable, "-m", "geoassist.cli", "ng", "run", "missing.sgy", "-o",
                        str(out)], capture_output=True, text=True)
    assert r.returncode == 1 and "Traceback" not in r.stderr
