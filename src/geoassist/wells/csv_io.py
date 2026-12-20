"""CSV / delimited-text well logs.

Accepted layouts (detected automatically, all can be overridden):

* one header row: ``DEPTH,GR,RHOB,...``
* units inside the header: ``DEPTH (m),GR [gAPI],RHOB(g/cc)``
* a second header row with units: ``DEPTH,GR,RHOB`` then ``m,gAPI,g/cc``
* comma, semicolon, tab or whitespace delimited
"""

from __future__ import annotations

import csv
import io
import os
import re
from typing import Iterable

import numpy as np
import pandas as pd

from .las_io import DEFAULT_NULL, EXTRA_NULLS, MAX_ABS
from .mnemonics import identify_family, normalise_unit
from .well import CurveInfo, Well

_UNIT_IN_NAME = re.compile(r"^\s*(?P<name>.*?)\s*[\(\[\{](?P<unit>[^\)\]\}]*)[\)\]\}]\s*$")


def _sniff(sample: str) -> str | None:
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return None  # whitespace


def read_csv(path: str | os.PathLike, *, well_name: str | None = None,
             depth_col: str | int | None = None, units: dict[str, str] | None = None,
             depth_unit: str | None = None, delimiter: str | None = None,
             null: float = DEFAULT_NULL, extra_nulls: Iterable[float] = EXTRA_NULLS,
             max_abs: float = MAX_ABS, columns: Iterable[str] | None = None) -> Well:
    """Read a delimited log file into a :class:`~geoassist.wells.Well`.

    Parameters
    ----------
    well_name:
        Defaults to the file name up to the first ``_`` (``BNK-4_logs.csv`` ->
        ``BNK-4``), the convention used in the project notebooks.
    depth_col:
        Name or position of the depth column.  Default: the first column
        recognised as depth, otherwise the first column.
    units:
        ``{column: unit}``; overrides units found in the file.
    columns:
        Keep only these columns (plus depth).
    """
    path = os.fspath(path)
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        head = [fh.readline() for _ in range(5)]
    sample = "".join(head)
    sep = delimiter or _sniff(sample)
    read_sep = sep if sep else r"\s+"

    first = pd.read_csv(io.StringIO(sample), sep=read_sep, header=None, nrows=3, dtype=str,
                        engine="python")
    names_raw = [str(x).strip() for x in first.iloc[0].tolist()]
    second = [str(x).strip() for x in first.iloc[1].tolist()] if len(first) > 1 else []
    filled = [x for x in second if x not in ("", "nan", "None")]
    has_unit_row = bool(filled) and all(_not_number(x) for x in filled)

    names, found_units = [], {}
    for i, n in enumerate(names_raw):
        m = _UNIT_IN_NAME.match(n)
        nm, un = (m.group("name"), m.group("unit")) if m else (n, "")
        if has_unit_row and i < len(second) and second[i] not in ("", "nan"):
            un = second[i]
        nm = nm or f"COL{i}"
        names.append(nm)
        found_units[nm] = un.strip()
    # de-duplicate
    seen, uniq = {}, []
    for n in names:
        seen[n] = seen.get(n, 0) + 1
        uniq.append(n if seen[n] == 1 else f"{n}#{seen[n]}")
    names = uniq

    df = pd.read_csv(path, sep=read_sep, header=None, names=names,
                     skiprows=2 if has_unit_row else 1, dtype=str,
                     engine="c", skipinitialspace=bool(sep))
    arr = df.apply(pd.to_numeric, errors="coerce")

    if depth_col is None:
        depth_col = next((c for c in names if identify_family(c, "", c) == "DEPTH"), names[0])
    elif isinstance(depth_col, int):
        depth_col = names[depth_col]
    if depth_col not in arr.columns:
        raise KeyError(f"{path}: depth column {depth_col!r} not in {names}")

    if columns is not None:
        keep_cols = [c for c in columns if c in arr.columns and c != depth_col]
        arr = arr[[depth_col, *keep_cols]]

    values = arr.to_numpy(dtype=float, copy=True)
    is_null = np.zeros(values.shape, dtype=bool)
    for v in [null, *extra_nulls]:
        is_null |= np.isclose(values, v, rtol=0.0, atol=1e-6 * max(1.0, abs(v)))
    is_null |= np.abs(values) > max_abs
    values[is_null] = np.nan
    arr = pd.DataFrame(values, columns=arr.columns)

    depth = arr.pop(depth_col).to_numpy()
    keep = np.isfinite(depth)
    data = arr.loc[keep].set_index(pd.Index(depth[keep], name="DEPTH"))
    # drop non-numeric columns entirely (e.g. a WELL name column)
    text_cols = [c for c in data.columns if data[c].isna().all() and df[c].notna().any()]
    data = data.drop(columns=text_cols)

    units = {**found_units, **(units or {})}
    curves = {}
    for c in data.columns:
        u = units.get(c, "")
        curves[c] = CurveInfo(label=c, mnemonic=c, unit=normalise_unit(u), description="",
                              family=identify_family(c, "", c), original_unit=u)

    name = well_name or os.path.splitext(os.path.basename(path))[0].split("_")[0]
    du = normalise_unit(depth_unit or units.get(depth_col, "") or "m") or "m"
    well = Well(name=name, data=data, curves=curves, header={}, tops={}, depth_unit=du,
                source=path)
    well.log("read_csv", file=os.path.basename(path), delimiter=sep or "whitespace",
             unit_row=has_unit_row, depth_column=depth_col, rows=int(len(depth)),
             curves=len(curves), dropped_text_columns=text_cols,
             null_cells_replaced=int(is_null.sum()))
    from .las_io import _sort_depth
    return _sort_depth(well)


def _not_number(x: str) -> bool:
    try:
        float(x)
        return False
    except ValueError:
        return True


def write_csv(well: "Well", path: str | os.PathLike, *, curves: Iterable[str] | None = None,
              units_in_header: bool = True, null: float | None = None) -> str:
    """Write a well to CSV.  Units go in the header as ``GR [gAPI]`` by default;
    NaN is written as an empty field unless ``null`` is given."""
    path = os.fspath(path)
    labels = list(curves) if curves is not None else well.labels
    df = well.data[labels].copy()
    if units_in_header:
        df.columns = [f"{c} [{well.curves[c].unit}]" if well.curves[c].unit else c
                      for c in labels]
    df.index.name = f"DEPTH [{well.depth_unit}]" if units_in_header else "DEPTH"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    df.to_csv(path, na_rep="" if null is None else str(null), float_format="%.5f")
    return path
