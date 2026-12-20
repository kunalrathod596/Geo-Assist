"""The :class:`Well` container: log data plus everything needed to trust it.

A ``Well`` keeps

* ``data``: a :class:`pandas.DataFrame` indexed by depth (index name ``DEPTH``),
  one float column per curve, missing values as ``NaN``;
* ``curves``: per-column metadata (original mnemonic, unit, description,
  recognised family);
* ``header``: the ~Well / ~Parameter values as read;
* ``tops``: formation tops ``{name: depth}``;
* ``history``: an audit trail.  Every function in geoassist that changes a
  well appends what it did and with which parameters, so a QC'd file can
  always be explained.

Functions never modify a well in place unless their name says so; they
return a new ``Well`` and leave the original untouched.
"""

from __future__ import annotations

import copy
import datetime as _dt
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable

import numpy as np
import pandas as pd

from .mnemonics import FAMILY_BY_NAME, conversion_factor, normalise_unit


@dataclass
class CurveInfo:
    """Metadata for one curve (one column of ``Well.data``)."""

    label: str                  # column name in Well.data (unique)
    mnemonic: str               # mnemonic as found in the file
    unit: str = ""              # unit (canonical spelling where recognised)
    description: str = ""       # description as found in the file
    family: str | None = None   # recognised family (GR, RHOB, ...) or None
    original_unit: str = ""     # unit string exactly as found in the file

    @property
    def is_categorical(self) -> bool:
        fam = FAMILY_BY_NAME.get(self.family or "")
        return bool(fam and fam.categorical)


@dataclass
class Well:
    name: str
    data: pd.DataFrame
    curves: dict[str, CurveInfo] = field(default_factory=dict)
    header: dict[str, Any] = field(default_factory=dict)
    tops: dict[str, float] = field(default_factory=dict)
    depth_unit: str = "m"
    source: str = ""
    history: list[dict[str, Any]] = field(default_factory=list)

    # ------------------------------------------------------------------ basics
    def __post_init__(self) -> None:
        self.data.index.name = "DEPTH"
        for col in self.data.columns:
            if col not in self.curves:
                self.curves[col] = CurveInfo(label=col, mnemonic=col)

    def __repr__(self) -> str:
        d = self.depth
        rng = f"{d.min():.2f}-{d.max():.2f} {self.depth_unit}" if len(d) else "empty"
        return (f"Well({self.name!r}, {len(self.data)} samples, {rng}, "
                f"{self.data.shape[1]} curves, {len(self.tops)} tops)")

    @property
    def depth(self) -> np.ndarray:
        return self.data.index.to_numpy(dtype=float)

    def copy(self) -> "Well":
        return Well(self.name, self.data.copy(), copy.deepcopy(self.curves),
                    copy.deepcopy(self.header), dict(self.tops), self.depth_unit,
                    self.source, copy.deepcopy(self.history))

    def log(self, action: str, **params: Any) -> None:
        """Append one entry to the audit trail."""
        self.history.append({"time": _dt.datetime.now().isoformat(timespec="seconds"),
                             "action": action, **params})

    # ------------------------------------------------------------ curve access
    @property
    def labels(self) -> list[str]:
        return list(self.data.columns)

    def families(self) -> dict[str, list[str]]:
        """``{family: [labels]}`` for every recognised curve."""
        out: dict[str, list[str]] = {}
        for lab in self.data.columns:
            fam = self.curves[lab].family
            if fam:
                out.setdefault(fam, []).append(lab)
        return out

    def find(self, family: str) -> str | None:
        """Label of the first curve of ``family`` with the most valid samples."""
        labs = self.families().get(family.upper(), [])
        if not labs:
            return None
        return max(labs, key=lambda c: int(self.data[c].notna().sum()))

    def __getitem__(self, key: str) -> pd.Series:
        """``well["GR"]`` returns the column ``GR`` if it exists, otherwise the
        best curve of family ``GR``."""
        if key in self.data.columns:
            return self.data[key]
        lab = self.find(key)
        if lab is None:
            raise KeyError(f"{self.name}: no curve or family {key!r}. "
                           f"Curves: {self.labels}")
        return self.data[lab]

    def set_curve(self, label: str, values: Iterable[float], *, unit: str = "",
                  family: str | None = None, description: str = "",
                  mnemonic: str | None = None) -> None:
        """Add or replace a curve in place (used by QC functions on their copy)."""
        self.data[label] = np.asarray(values, dtype=float)
        self.curves[label] = CurveInfo(label=label, mnemonic=mnemonic or label,
                                       unit=normalise_unit(unit), description=description,
                                       family=family, original_unit=unit)

    def drop_curves(self, labels: Iterable[str]) -> "Well":
        w = self.copy()
        labels = [c for c in labels if c in w.data.columns]
        w.data = w.data.drop(columns=labels)
        for c in labels:
            w.curves.pop(c, None)
        w.log("drop_curves", curves=labels)
        return w

    # ---------------------------------------------------------- depth helpers
    def interval(self, top: float | str | None = None,
                 base: float | str | None = None) -> "Well":
        """Return a copy cut to ``[top, base]``.  Either bound may be a depth or
        the name of a formation top in ``self.tops``."""
        t = self._resolve_depth(top, default=-np.inf)
        b = self._resolve_depth(base, default=np.inf)
        w = self.copy()
        d = w.depth
        w.data = w.data.loc[(d >= t) & (d <= b)]
        w.log("interval", top=top, base=base, top_depth=float(t), base_depth=float(b))
        return w

    def _resolve_depth(self, value: float | str | None, default: float) -> float:
        if value is None:
            return default
        if isinstance(value, str):
            if value in self.tops:
                return float(self.tops[value])
            low = {k.lower(): v for k, v in self.tops.items()}
            if value.lower() in low:
                return float(low[value.lower()])
            try:
                return float(value)
            except ValueError:
                raise KeyError(f"{self.name}: no top named {value!r}. "
                               f"Tops: {sorted(self.tops)}") from None
        return float(value)

    # ------------------------------------------------------------------ units
    def unit_report(self) -> pd.DataFrame:
        """One row per curve: unit found, canonical unit of its family, and the
        conversion factor that :meth:`standardise_units` would apply."""
        rows = []
        for lab, info in self.curves.items():
            fam = FAMILY_BY_NAME.get(info.family or "")
            target = fam.unit if fam else ""
            factor = conversion_factor(info.unit, target) if (fam and info.unit) else None
            rows.append({"curve": lab, "family": info.family, "unit": info.original_unit,
                         "canonical_unit": target,
                         "action": ("ok" if factor == 1.0 else
                                    f"x {factor:g}" if factor is not None else
                                    "no unit in file" if fam and not info.unit else
                                    "unknown conversion" if fam else "unrecognised curve")})
        return pd.DataFrame(rows)

    def standardise_units(self, curves: Iterable[str] | None = None,
                          depth: bool = True) -> "Well":
        """Convert recognised curves (and depth) to canonical units.

        Only linear conversions that are certain are applied (ft->m, %->v/v,
        kg/m3->g/cc, us/m->us/ft, km/s->m/s, ft/s->m/s, mm->in).  Curves with a
        blank or unknown unit are left alone and listed in the history entry.
        """
        w = self.copy()
        done, skipped = {}, []
        targets = list(curves) if curves is not None else list(w.data.columns)
        for lab in targets:
            info = w.curves[lab]
            fam = FAMILY_BY_NAME.get(info.family or "")
            if not fam or fam.categorical:
                continue
            f = conversion_factor(info.unit, fam.unit) if info.unit else None
            if f is None:
                skipped.append(lab)
            elif f != 1.0:
                w.data[lab] = w.data[lab] * f
                done[lab] = f"{info.unit} -> {fam.unit} (x {f:g})"
                info.unit = fam.unit
        if depth and w.depth_unit != "m":
            f = conversion_factor(w.depth_unit, "m")
            if f is not None:
                w.data.index = w.data.index * f
                w.data.index.name = "DEPTH"
                w.tops = {k: v * f for k, v in w.tops.items()}
                done["DEPTH"] = f"{w.depth_unit} -> m (x {f:g})"
                w.depth_unit = "m"
        w.log("standardise_units", converted=done, left_unchanged=skipped)
        return w

    # ------------------------------------------------------------------ export
    def to_frame(self, with_depth: bool = True) -> pd.DataFrame:
        """Plain DataFrame copy (depth as a column when ``with_depth``)."""
        df = self.data.copy()
        return df.reset_index() if with_depth else df

    def curve_table(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(c) for c in self.curves.values()])
