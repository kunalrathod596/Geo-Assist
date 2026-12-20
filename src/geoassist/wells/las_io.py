"""LAS 2.0 reading and writing.

Why not just ``lasio.read``?  The Ghotaru and MATAR exports have three habits
that lasio does not handle the way a QC workflow needs:

1. Vendor curve descriptions of the form ``Name = P-wave Pred_corr - Type = ...``
   where the *mnemonics* repeat and only the description tells curves apart.
2. A ``~Tops`` section with formation tops, which lasio does not expose.
3. Several native sample grids interleaved in one ~A block (rows where most
   curves are null).  That is not a reader problem, but the reader must not
   hide it; see :func:`geoassist.wells.depth.depth_grid_report`.

This reader handles unwrapped LAS 1.2 / 2.0 directly (fast: the ~A block goes
through pandas' C parser in one call).  Wrapped files and LAS 3.0 are passed
to lasio when it is installed.
"""

from __future__ import annotations

import io
import os
import re
import warnings
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .mnemonics import identify_family, normalise_unit
from .well import CurveInfo, Well

DEFAULT_NULL = -999.25
#: Values treated as missing in addition to the header NULL.
EXTRA_NULLS: tuple[float, ...] = (-999.25, -9999.0, -99999.0)
#: Absolute values above this are treated as missing (corrupt sentinels).
MAX_ABS = 1.0e7

_VENDOR_NAME_RE = re.compile(r"Name\s*=\s*(?P<name>.+?)\s*-\s*Type\s*=\s*(?P<type>.*?)\s*$")
_NUMBER_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


# ---------------------------------------------------------------------------
# header parsing
# ---------------------------------------------------------------------------

def _parse_header_line(line: str) -> dict[str, str] | None:
    """Split ``MNEM.UNIT  VALUE : DESCRIPTION`` into its four fields."""
    s = line.strip()
    if not s or s.startswith("#") or "." not in s:
        return None
    mnem, _, rest = s.partition(".")
    if rest[:1].isspace() or rest == "":
        unit, remainder = "", rest
    else:
        parts = rest.split(None, 1)
        unit, remainder = parts[0], (parts[1] if len(parts) > 1 else "")
    if ":" in remainder:
        value, _, descr = remainder.rpartition(":")
    else:
        value, descr = remainder, ""
    return {"mnemonic": mnem.strip(), "unit": unit.strip(),
            "value": value.strip(), "descr": descr.strip()}


def _section_key(line: str) -> str:
    """'~Well Information' -> '~W', '~Tops' -> '~T', '~ASCII' -> '~A'."""
    return line.strip()[:2].upper()


def _parse_top(line: str) -> tuple[str, float] | None:
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    h = _parse_header_line(s)
    if h:
        nums = _NUMBER_RE.findall(h["value"])
        if h["mnemonic"] and nums:
            return h["mnemonic"], float(nums[0])
    # "TOPNAME   1150.0" without a unit dot: last number on the line
    nums = list(_NUMBER_RE.finditer(s))
    if nums:
        name = s[: nums[-1].start()].strip(" .:\t")
        if name:
            return name, float(nums[-1].group())
    return None


# ---------------------------------------------------------------------------
# reader
# ---------------------------------------------------------------------------

def read_las(path: str | os.PathLike, *, null: float | None = None,
             extra_nulls: Iterable[float] = EXTRA_NULLS, max_abs: float = MAX_ABS,
             label_from: str = "auto", well_name: str | None = None) -> Well:
    """Read a LAS file into a :class:`~geoassist.wells.Well`.

    Parameters
    ----------
    path:
        LAS 1.2 / 2.0 file.  Wrapped files and LAS 3.0 need ``lasio``.
    null:
        Override the header NULL value.
    extra_nulls:
        Further sentinel values to treat as missing (default -999.25, -9999,
        -99999).  Pass ``()`` to trust the header NULL only.
    max_abs:
        Absolute values above this are treated as missing.
    label_from:
        How columns are named.  ``"mnemonic"`` uses the mnemonic,
        ``"description"`` the vendor ``Name = ...`` text, ``"auto"`` (default)
        uses the vendor name when the file has it and the mnemonic otherwise.
        Duplicate labels get ``#2``, ``#3`` ... appended.
    well_name:
        Override the ~W WELL value.
    """
    path = os.fspath(path)
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        text = fh.read()

    sections: dict[str, dict[str, dict[str, str]]] = {"~V": {}, "~W": {}, "~C": {}, "~P": {}}
    other: list[str] = []
    curve_lines: list[dict[str, str]] = []
    tops: dict[str, float] = {}
    a_offset = None
    section = None
    offset = 0
    for line in text.splitlines(keepends=True):
        s = line.strip()
        if s.startswith("~"):
            section = _section_key(s)
            if section == "~A":
                a_offset = offset + len(line)
                break
        elif s and not s.startswith("#") and section is not None:
            if section == "~T":
                t = _parse_top(s)
                if t:
                    tops[t[0]] = t[1]
            elif section == "~O":
                other.append(s)
            else:
                h = _parse_header_line(s)
                if h:
                    sections.setdefault(section, {})[h["mnemonic"].upper()] = h
                    if section == "~C":
                        h["raw"] = s
                        curve_lines.append(h)
        offset += len(line)

    version = sections["~V"].get("VERS", {}).get("value", "2.0")
    wrapped = sections["~V"].get("WRAP", {}).get("value", "NO").upper().startswith("Y")
    if wrapped or version.startswith("3"):
        return _read_with_lasio(path, null=null, extra_nulls=extra_nulls, max_abs=max_abs,
                                tops=tops, well_name=well_name,
                                reason="wrapped" if wrapped else "LAS 3.0")
    if a_offset is None:
        raise ValueError(f"{path}: no ~A (data) section found")
    if not curve_lines:
        raise ValueError(f"{path}: no ~C (curve) section found")

    # --- the data block: one C-parser call, no Python loop over rows --------
    raw = pd.read_csv(io.StringIO(text[a_offset:]), sep=r"\s+", header=None,
                      comment="#", dtype=str, engine="c", on_bad_lines="warn")
    arr = raw.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float, copy=True)
    n_curves = len(curve_lines)
    if arr.shape[1] != n_curves:
        warnings.warn(f"{os.path.basename(path)}: ~C lists {n_curves} curves but ~A has "
                      f"{arr.shape[1]} columns; using the first {min(n_curves, arr.shape[1])}.")
    n = min(n_curves, arr.shape[1])
    arr, curve_lines = arr[:, :n], curve_lines[:n]

    # --- nulls ---------------------------------------------------------------
    hdr_null = _float(sections["~W"].get("NULL", {}).get("value"), DEFAULT_NULL)
    nulls = [null if null is not None else hdr_null, *extra_nulls]
    is_null = np.zeros(arr.shape, dtype=bool)
    for v in nulls:
        is_null |= np.isclose(arr, v, rtol=0.0, atol=1e-6 * max(1.0, abs(v)))
    is_null |= np.abs(arr) > max_abs
    n_nonnumeric = int(np.isnan(arr).sum())
    null_counts = is_null.sum(axis=0)
    arr[is_null] = np.nan

    # --- labels ------------------------------------------------------------
    use_vendor = label_from == "description" or (
        label_from == "auto" and any(_VENDOR_NAME_RE.search(c["descr"]) for c in curve_lines))
    labels, seen, infos = [], {}, []
    for i, c in enumerate(curve_lines):
        m = _VENDOR_NAME_RE.search(c["descr"])
        vendor_name = m.group("name").strip() if m else ""
        lab = (vendor_name if (use_vendor and vendor_name) else c["mnemonic"]) or f"CURVE{i}"
        if i == 0 and lab.lower() in ("domain curve", "dept", "depth", "md"):
            lab = "DEPTH"
        seen[lab] = seen.get(lab, 0) + 1
        if seen[lab] > 1:
            lab = f"{lab}#{seen[lab]}"
        labels.append(lab)
        fam = identify_family(c["mnemonic"], vendor_name or c["descr"], lab,
                              prefer_description=bool(use_vendor and vendor_name))
        if i == 0:
            fam = "DEPTH"
        infos.append(CurveInfo(label=lab, mnemonic=c["mnemonic"],
                               unit=normalise_unit(c["unit"]), description=c["descr"],
                               family=fam, original_unit=c["unit"]))

    depth = arr[:, 0]
    keep = np.isfinite(depth)
    depth_unit = normalise_unit(infos[0].original_unit or
                                sections["~W"].get("STRT", {}).get("unit", "m")) or "m"
    df = pd.DataFrame(arr[keep, 1:], columns=labels[1:], index=pd.Index(depth[keep], name="DEPTH"))
    curves = {c.label: c for c in infos[1:]}

    name = (well_name or sections["~W"].get("WELL", {}).get("value", "").strip()
            or os.path.splitext(os.path.basename(path))[0].split("_")[0])
    header = {k: v for k, v in sections.items() if k != "~C"}
    if other:
        header["~O"] = other
    header["depth_curve"] = {"mnemonic": infos[0].mnemonic, "unit": infos[0].original_unit,
                             "descr": infos[0].description}

    well = Well(name=name, data=df, curves=curves, header=header, tops=tops,
                depth_unit=depth_unit, source=path)
    well.log("read_las", file=os.path.basename(path), version=version,
             rows=int(arr.shape[0]), curves=len(curves), tops=len(tops),
             null_value=nulls[0], extra_nulls=list(extra_nulls), max_abs=max_abs,
             nulls_replaced={lab: int(c) for lab, c in zip(labels, null_counts) if c},
             non_numeric_cells=n_nonnumeric, rows_without_depth=int((~keep).sum()),
             labels_from="vendor description" if use_vendor else "mnemonic")
    return _sort_depth(well)


def _read_with_lasio(path, *, null, extra_nulls, max_abs, tops, well_name, reason) -> Well:
    try:
        import lasio
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise ImportError(f"{path} is {reason}; install lasio (pip install lasio) "
                          "to read it") from exc
    las = lasio.read(path, null_policy="none")
    arr = np.array(las.data, dtype=float)
    hdr_null = _float(getattr(las.well, "NULL", None) and las.well.NULL.value, DEFAULT_NULL)
    is_null = np.zeros(arr.shape, dtype=bool)
    for v in [null if null is not None else hdr_null, *extra_nulls]:
        is_null |= np.isclose(arr, v, rtol=0.0, atol=1e-6 * max(1.0, abs(v)))
    is_null |= np.abs(arr) > max_abs
    arr[is_null] = np.nan
    labels, seen, infos = [], {}, []
    for i, c in enumerate(las.curves):
        lab = "DEPTH" if i == 0 else (c.mnemonic.split(":")[0] or f"CURVE{i}")
        seen[lab] = seen.get(lab, 0) + 1
        if seen[lab] > 1:
            lab = f"{lab}#{seen[lab]}"
        labels.append(lab)
        infos.append(CurveInfo(lab, c.original_mnemonic, normalise_unit(c.unit), c.descr,
                               "DEPTH" if i == 0 else identify_family(c.original_mnemonic,
                                                                      c.descr, lab), c.unit))
    keep = np.isfinite(arr[:, 0])
    df = pd.DataFrame(arr[keep, 1:], columns=labels[1:],
                      index=pd.Index(arr[keep, 0], name="DEPTH"))
    header = {"~W": {i.mnemonic.upper(): {"mnemonic": i.mnemonic, "unit": i.unit,
                                          "value": str(i.value), "descr": i.descr}
                     for i in las.well},
              "~P": {i.mnemonic.upper(): {"mnemonic": i.mnemonic, "unit": i.unit,
                                          "value": str(i.value), "descr": i.descr}
                     for i in las.params}}
    name = well_name or (str(las.well.WELL.value).strip() if "WELL" in las.well else "") \
        or os.path.splitext(os.path.basename(path))[0].split("_")[0]
    well = Well(name=name, data=df, curves={c.label: c for c in infos[1:]}, header=header,
                tops=tops, depth_unit=normalise_unit(infos[0].original_unit) or "m",
                source=path)
    well.log("read_las", file=os.path.basename(path), engine="lasio", reason=reason,
             rows=int(arr.shape[0]), curves=len(infos) - 1, tops=len(tops),
             nulls_replaced={lab: int(c) for lab, c in zip(labels, is_null.sum(0)) if c})
    return _sort_depth(well)


def _sort_depth(well: Well) -> Well:
    d = well.depth
    if len(d) > 1 and np.any(np.diff(d) < 0):
        n_back = int((np.diff(d) < 0).sum())
        well.data = well.data.sort_index(kind="stable")
        well.log("sort_depth", reason="depth not increasing in file",
                 backward_steps=n_back)
    return well


def _float(x: Any, default: float) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


# ---------------------------------------------------------------------------
# writer
# ---------------------------------------------------------------------------

_SAFE_MNEM = re.compile(r"[^A-Za-z0-9_\-+/]")


def _mnem(label: str) -> str:
    return _SAFE_MNEM.sub("_", label.replace("#", "_")) or "CURVE"


def write_las(well: Well, path: str | os.PathLike, *, curves: Iterable[str] | None = None,
              null: float = DEFAULT_NULL, decimals: int = 5,
              include_history: bool = True) -> str:
    """Write a well to LAS 2.0 (unwrapped).

    Header items read from the source file are kept.  Tops go in a ``~Tops``
    section (before ~A, so lasio and Petrel still read the file) and the
    processing history goes in ``~Other`` so the file explains itself.
    The data block is written in one vectorised ``np.savetxt`` call.
    """
    path = os.fspath(path)
    labels = list(curves) if curves is not None else well.labels
    data = well.data[labels]
    depth = well.depth
    steps = np.diff(depth)
    step = float(np.median(steps)) if len(steps) else 0.0
    if len(steps) and not np.allclose(steps, step, rtol=1e-3, atol=1e-4):
        step = 0.0                                            # irregular sampling
    du = well.depth_unit or "m"

    w_items = {k: dict(v) for k, v in well.header.get("~W", {}).items()}
    for k in ("STRT", "STOP", "STEP", "NULL", "WELL"):
        w_items.pop(k, None)

    def line(mn, unit, value, descr):
        return f"{mn + '.' + unit:<22} {str(value):<30} : {descr}\n"

    out = io.StringIO()
    out.write("~Version Information\n")
    out.write(line("VERS", "", "2.0", "CWLS LOG ASCII STANDARD - VERSION 2.0"))
    out.write(line("WRAP", "", "NO", "One line per depth step"))
    out.write("~Well Information\n")
    out.write("#MNEM.UNIT             DATA                           : DESCRIPTION\n")
    out.write(line("STRT", du, f"{depth[0]:.{decimals}f}" if len(depth) else 0, "START DEPTH"))
    out.write(line("STOP", du, f"{depth[-1]:.{decimals}f}" if len(depth) else 0, "STOP DEPTH"))
    out.write(line("STEP", du, f"{step:.{decimals}f}", "STEP (0 = irregular)"))
    out.write(line("NULL", "", null, "NULL VALUE"))
    out.write(line("WELL", "", well.name, "WELL NAME"))
    for v in w_items.values():
        out.write(line(_mnem(v.get("mnemonic", "X")), v.get("unit", ""), v.get("value", ""),
                       v.get("descr", "")))
    out.write("~Curve Information\n")
    out.write("#MNEM.UNIT             API CODE                       : DESCRIPTION\n")
    out.write(line("DEPTH", du, "", "Measured depth"))
    for lab in labels:
        info = well.curves[lab]
        descr = info.description or (info.family or "")
        out.write(line(_mnem(lab), info.unit or "", "", descr))
    params = well.header.get("~P", {})
    if params:
        out.write("~Parameter Information\n")
        for v in params.values():
            out.write(line(_mnem(v.get("mnemonic", "X")), v.get("unit", ""),
                           v.get("value", ""), v.get("descr", "")))
    previous = well.header.get("~O", [])
    if include_history and (well.history or previous):
        out.write("~Other Information\n")
        for ln in previous:
            out.write(ln + "\n")
        out.write("geoassist processing history (oldest first):\n")
        for h in well.history:
            items = ", ".join(f"{k}={v}" for k, v in h.items() if k not in ("time", "action"))
            out.write(f"{h.get('time', '')} {h.get('action', '')}: {items}\n")
    if well.tops:
        out.write("~Tops Information\n")
        out.write("#NAME.UNIT             DEPTH                          : DESCRIPTION\n")
        for name, d in sorted(well.tops.items(), key=lambda kv: kv[1]):
            out.write(line(name.replace(".", "_"), du, f"{d:.4f}", ""))
    out.write("~A  " + "  ".join(["DEPTH", *(_mnem(c) for c in labels)]) + "\n")

    block = np.column_stack([depth, data.to_numpy(dtype=float)]) if len(labels) else depth[:, None]
    block = np.where(np.isfinite(block), block, null)
    np.savetxt(out, block, fmt=f"%.{decimals}f", delimiter="  ")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(out.getvalue())
    return path
