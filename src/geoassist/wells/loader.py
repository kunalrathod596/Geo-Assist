"""Load one well or a folder of wells, whatever the format."""

from __future__ import annotations

import glob
import os
import warnings
from typing import Iterable

from .csv_io import read_csv
from .las_io import read_las
from .well import Well

LAS_EXT = (".las",)
CSV_EXT = (".csv", ".txt", ".tsv", ".dat", ".asc")


def load_well(path: str | os.PathLike, **kwargs) -> Well:
    """Read a LAS or CSV well log file.  Extra keyword arguments go to
    :func:`read_las` or :func:`read_csv`."""
    path = os.fspath(path)
    ext = os.path.splitext(path)[1].lower()
    if ext in LAS_EXT:
        return read_las(path, **kwargs)
    if ext in CSV_EXT:
        return read_csv(path, **kwargs)
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        start = fh.read(2048).lstrip()
    if start.startswith("~"):
        return read_las(path, **kwargs)
    return read_csv(path, **kwargs)


def find_log_files(paths: str | os.PathLike | Iterable[str | os.PathLike],
                   recursive: bool = False) -> list[str]:
    """Expand files, folders and glob patterns into a sorted list of log files.
    Editor backups such as ``W-KRWA-4.LAS~`` are skipped."""
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]
    files: list[str] = []
    for p in map(os.fspath, paths):
        if os.path.isdir(p):
            pattern = os.path.join(p, "**", "*") if recursive else os.path.join(p, "*")
            cands = glob.glob(pattern, recursive=recursive)
            files += [f for f in cands if os.path.isfile(f)
                      and os.path.splitext(f)[1].lower() in LAS_EXT + CSV_EXT]
        elif any(ch in p for ch in "*?["):
            files += [f for f in glob.glob(p, recursive=recursive) if os.path.isfile(f)]
        else:
            files.append(p)
    return sorted({f for f in files if not f.endswith("~")})


def load_wells(paths, *, recursive: bool = False, on_error: str = "warn",
               **kwargs) -> dict[str, Well]:
    """Load many wells into ``{well_name: Well}``.

    Wells are keyed by the header well name.  When two files carry the same
    name the second gets its file name appended, and a warning says so,
    so nothing is overwritten silently.  ``on_error="raise"`` stops at the
    first unreadable file; ``"warn"`` (default) skips it with a warning.
    """
    wells: dict[str, Well] = {}
    for f in find_log_files(paths, recursive=recursive):
        try:
            w = load_well(f, **kwargs)
        except Exception as exc:  # noqa: BLE001 - reported to the user
            if on_error == "raise":
                raise
            warnings.warn(f"skipped {f}: {exc}")
            continue
        key = w.name
        if key in wells:
            key = f"{w.name} ({os.path.basename(f)})"
            warnings.warn(f"well name {w.name!r} appears in more than one file; "
                          f"{os.path.basename(f)} loaded as {key!r}")
        wells[key] = w
    return wells
