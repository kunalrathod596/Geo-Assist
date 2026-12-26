"""SEG-Y access shared by the seismic modules (needs ``segyio``)."""

from .segy import Geometry, HeaderBytes, SegyInfo, iter_traces, open_segy, read_geometry, scan

__all__ = ["Geometry", "HeaderBytes", "SegyInfo", "iter_traces", "open_segy", "read_geometry",
           "scan"]
